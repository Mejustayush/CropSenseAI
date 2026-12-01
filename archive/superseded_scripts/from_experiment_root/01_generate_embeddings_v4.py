#!/usr/bin/env python3
"""
01_generate_embeddings_v4.py
-----------------------------
Load 32x32 Sentinel-2 patches from DACIA5, pass through Foundation Models,
save frozen embeddings as .npy arrays.

v4 changes over v3:
  - Band selection is automatic per model from config.MODELS_CONFIG;
    no more --band-select flag or model-name conditionals scattered in main().
  - --resume flag: if {model}_train_X.npy already exists in embeddings/, skip
    re-generation for that model (useful when running multiple models in sequence
    on the GPU server after an interruption).
  - DOFA path reads wavelengths_um from config.MODELS_CONFIG["dofa"] instead of
    hardcoding config.S2_WAVELENGTHS_UM.
  - Class names JSON now includes the full CROP_LEGEND mapping so downstream
    scripts can resolve numeric codes without importing config.

Usage:
    python 01_generate_embeddings_v4.py --models prithvi
    python 01_generate_embeddings_v4.py --models dofa prithvi --resume
    python 01_generate_embeddings_v4.py --models prithvi --max-samples 200
    python 01_generate_embeddings_v4.py --models prithvi --pooling masked_grid
"""
from __future__ import annotations

import sys
import os
import math
import argparse
import json
import time
import logging
import traceback
from pathlib import Path
from glob import glob

import numpy as np
import rasterio
from PIL import Image
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import config_v4 as config

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "01_embeddings_v4.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)


# ── Mask loading ───────────────────────────────────────────────────────────────

def load_binary_mask(mask_root_dir: str, patch_filename: str) -> np.ndarray | None:
    parts = Path(patch_filename).stem.split("_")
    if len(parts) < 5:
        return None
    year, cls, patch_id = parts[2][:4], parts[3], parts[4]
    mask_path = Path(mask_root_dir) / f"patches_{year}" / f"mask_{year}_{cls}_{patch_id}.png"
    if not mask_path.exists():
        return None
    try:
        rgb   = np.array(Image.open(mask_path).convert("RGB"))
        binary = (rgb.sum(axis=2) > 0).astype(np.float32)
        return np.ones_like(binary) if binary.sum() == 0 else binary
    except Exception as e:
        log.warning(f"Could not load mask {mask_path}: {e}")
        return None


# ── Patch loading ──────────────────────────────────────────────────────────────

def load_patches(
    patches_dir: str,
    csv_path: str,
    max_samples: int | None = None,
    band_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Returns X (N,C,32,32), M (N,32,32) masks, y (N,) labels, class_names list.
    band_indices: subset of the 12 S2 bands to keep; None = all 12.
    """
    patches_dir = Path(patches_dir)
    csv_path    = Path(csv_path)

    if not patches_dir.exists():
        raise FileNotFoundError(f"Patches dir not found: {patches_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    log.info(f"Loaded CSV: {csv_path.name} ({len(df)} rows)")

    labels_map = {}
    for _, row in df.iterrows():
        tif_name    = str(row["filenameS2"]).replace(".mat", ".tif")
        target_code = int(row["target"])
        labels_map[tif_name] = config.CROP_LEGEND.get(target_code, f"Unknown_{target_code}")

    tiff_files = sorted(glob(str(patches_dir / "*.tif")) + glob(str(patches_dir / "*.tiff")))
    if not tiff_files:
        raise FileNotFoundError(f"No .tif files in {patches_dir}")

    csv_names  = set(labels_map.keys())
    tiff_files = sorted(f for f in tiff_files if Path(f).name in csv_names)
    log.info(f"Matched {len(tiff_files)} tiff files to CSV labels")

    if not tiff_files:
        raise RuntimeError("No matching files between CSV and tiff directory!")

    if max_samples and len(tiff_files) > max_samples:
        rng   = np.random.default_rng(config.RANDOM_SEED)
        idxs  = rng.choice(len(tiff_files), max_samples, replace=False)
        tiff_files = [tiff_files[i] for i in sorted(idxs)]
        log.info(f"Subsampled to {max_samples} patches")

    patches, masks, labels = [], [], []
    skipped = real_masks = 0

    for tf in tqdm(tiff_files, desc="Loading patches"):
        fname = Path(tf).name
        label = labels_map.get(fname)
        if label is None:
            skipped += 1
            continue
        try:
            with rasterio.open(tf) as src:
                patch = src.read()   # (C, H, W)
            if band_indices is not None:
                patch = patch[band_indices]
            c, h, w = patch.shape
            if h != config.PATCH_SIZE or w != config.PATCH_SIZE:
                new = np.zeros((c, config.PATCH_SIZE, config.PATCH_SIZE), dtype=patch.dtype)
                new[:, :min(h, config.PATCH_SIZE), :min(w, config.PATCH_SIZE)] = (
                    patch[:, :min(h, config.PATCH_SIZE), :min(w, config.PATCH_SIZE)]
                )
                patch = new
            patch_f = patch.astype(np.float32) / config.S2_SCALE_FACTOR

            bmask = load_binary_mask(config.RGB_PATCHES_ROOT, fname)
            if bmask is not None:
                real_masks += 1
            else:
                bmask = np.ones((config.PATCH_SIZE, config.PATCH_SIZE), dtype=np.float32)

            patches.append(patch_f)
            masks.append(bmask)
            labels.append(label)
        except Exception as e:
            log.warning(f"Failed {fname}: {e}")
            skipped += 1

    if skipped:
        log.warning(f"Skipped {skipped} patches")
    if not patches:
        raise RuntimeError("No patches loaded!")

    X   = np.stack(patches)   # (N, C, H, W)
    M   = np.stack(masks)     # (N, H, W)
    y_r = np.array(labels)

    class_names   = sorted(set(y_r))
    label_to_idx  = {n: i for i, n in enumerate(class_names)}
    y             = np.array([label_to_idx[l] for l in y_r], dtype=np.int64)

    pct = 100.0 * real_masks / len(X)
    log.info(f"Loaded {len(X)} patches | {X.shape} | {len(class_names)} classes")
    log.info(f"Real GT masks found: {real_masks}/{len(X)} ({pct:.1f}%)")
    if pct < 50.0:
        log.warning("Less than 50% of patches have a real GT mask - masking path is mostly no-op")

    return X, M, y, class_names


# ── Grid layout normalization ──────────────────────────────────────────────────

def to_chw_grid(grid_emb: np.ndarray, expected_channels: int) -> np.ndarray:
    """Normalize rs-embed grid output to (C, H, W) without flattening."""
    arr = np.asarray(grid_emb)
    if arr.ndim == 3:
        c_axes = [i for i, s in enumerate(arr.shape) if s == expected_channels]
        if len(c_axes) != 1:
            raise ValueError(f"Cannot locate channel axis of size {expected_channels} in {arr.shape}")
        return np.moveaxis(arr, c_axes[0], 0)
    if arr.ndim == 2:
        if arr.shape[1] == expected_channels:
            tokens = arr
        elif arr.shape[0] == expected_channels:
            tokens = arr.T
        else:
            raise ValueError(f"No channel dim of size {expected_channels} in {arr.shape}")
        n, c  = tokens.shape
        side  = int(round(math.sqrt(n)))
        if side * side != n:
            raise ValueError(f"Token count {n} is not a perfect square")
        return np.moveaxis(tokens.reshape(side, side, c), 2, 0)
    raise ValueError(f"Unsupported grid ndim={arr.ndim}")


def apply_masked_pooling(grid_chw: np.ndarray, mask_32: np.ndarray) -> np.ndarray:
    c, h, w = grid_chw.shape
    g = torch.from_numpy(np.ascontiguousarray(grid_chw)).unsqueeze(0).float()
    m = torch.from_numpy(mask_32.astype(np.float32)).view(1, 1, 32, 32)
    m = F.interpolate(m, size=(h, w), mode="nearest")
    valid = m.sum()
    pooled = (g * m).sum(dim=(2, 3)) / valid if valid > 0 else g.mean(dim=(2, 3))
    return pooled.squeeze(0).numpy()


# ── Embedding generation ───────────────────────────────────────────────────────

def generate_embeddings(
    model_id: str,
    X_patches: np.ndarray,
    M_masks: np.ndarray,
    y: np.ndarray,
    pooling_mode: str,
    embed_dim: int,
    wavelengths_um: list[float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (X_emb, y_aligned) where X_emb is (N, D) and y_aligned has failed
    patches removed.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Generating embeddings: model={model_id} pooling={pooling_mode} device={device}")
    log.info(f"Input shape: {X_patches.shape}")

    embeddings: list[np.ndarray] = []
    failed: list[int] = []
    t0 = time.time()
    shape_logged = False

    if model_id == "dofa" or pooling_mode == "direct":
        # Direct DOFA path - bypasses rs-embed to get a clean pooled vector
        from rs_embed.embedders.onthefly_dofa import (
            _load_dofa_model,
            _dofa_forward_tokens_and_pooled_batch,
        )
        log.info("Loading DOFA model (direct path)...")
        dofa_model, _ = _load_dofa_model(variant="base", device=device)
        dofa_model.eval()

        wv = wavelengths_um or config.S2_WAVELENGTHS_UM
        if len(wv) != X_patches.shape[1]:
            log.warning(
                f"Wavelength list length ({len(wv)}) does not match number of input bands "
                f"({X_patches.shape[1]}). Using the first {X_patches.shape[1]} wavelengths."
            )
            wv = wv[:X_patches.shape[1]]

        for i in tqdm(range(len(X_patches)), desc=f"  {model_id}"):
            patch = X_patches[i].astype(np.float32)
            try:
                patch_t   = torch.from_numpy(patch).unsqueeze(0)
                patch_224 = F.interpolate(patch_t, size=(224, 224), mode="bilinear",
                                          align_corners=False).numpy()
                _, pooled, _ = _dofa_forward_tokens_and_pooled_batch(
                    model=dofa_model, x_bchw=patch_224,
                    wavelengths_um=wv, device=device,
                )
                embeddings.append(pooled[0])
            except Exception as e:
                failed.append(i)
                if len(failed) <= 5:
                    log.warning(f"Failed patch {i}: {e}")

    else:
        # Standard rs-embed path (Prithvi, ScaleMAE, SatMAE, ...)
        from rs_embed.core.registry import get_embedder_cls
        from rs_embed.core.specs import PointBuffer, OutputSpec
        from rs_embed.providers.base import ProviderBase
        from rs_embed.providers import register_provider, has_provider

        if not has_provider("dummy"):
            class DummyProvider(ProviderBase):
                def fetch_array_chw(self, **kwargs):
                    raise NotImplementedError
                def ensure_ready(self):
                    pass
            register_provider("dummy", DummyProvider)

        embedder_cls = get_embedder_cls(model_id)
        embedder     = embedder_cls()
        output_spec  = OutputSpec.grid() if pooling_mode == "masked_grid" else OutputSpec.pooled()

        for i in tqdm(range(len(X_patches)), desc=f"  {model_id}"):
            patch = X_patches[i]
            try:
                emb_obj = embedder.get_embedding(
                    spatial=PointBuffer(lon=25.6, lat=45.6, buffer_m=config.SPATIAL_RES),
                    temporal=None,
                    sensor=None,
                    output=output_spec,
                    backend="dummy",
                    device=device,
                    input_chw=patch.astype(np.float32),
                )

                if pooling_mode == "masked_grid":
                    raw_grid = np.array(emb_obj.data)
                    if not shape_logged:
                        log.info(f"Raw grid shape from rs-embed: {raw_grid.shape}")
                    grid_chw = to_chw_grid(raw_grid, expected_channels=embed_dim)
                    if not shape_logged:
                        log.info(f"Normalized channel-first: {grid_chw.shape}")
                        shape_logged = True
                    pooled_emb = apply_masked_pooling(grid_chw, M_masks[i])
                else:
                    pooled_emb = np.array(emb_obj.data).flatten()
                    if not shape_logged:
                        log.info(f"Pooled embedding shape: {pooled_emb.shape}")
                        shape_logged = True

                embeddings.append(pooled_emb)

            except Exception as e:
                failed.append(i)
                if len(failed) <= 5:
                    log.warning(f"Failed patch {i}: {e}")

    elapsed = time.time() - t0

    if failed:
        log.warning(f"{len(failed)}/{len(X_patches)} patches failed")
        ok = np.ones(len(X_patches), dtype=bool)
        ok[failed] = False
        y = y[ok]

    if not embeddings:
        raise RuntimeError(f"No embeddings generated for {model_id}!")

    X_emb = np.array(embeddings, dtype=np.float32)
    log.info(f"{model_id.upper()} done: {X_emb.shape} | {elapsed:.1f}s "
             f"({elapsed/len(X_emb)*1000:.1f} ms/sample)")
    return X_emb, y


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate DACIA5 FM embeddings (v4)")
    parser.add_argument("--models", nargs="+", default=["prithvi"],
                        help="FM IDs to run (default: prithvi)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit patches for quick testing")
    parser.add_argument("--pooling", choices=["masked_grid", "pooled"],
                        default=None,
                        help="Override pooling strategy (default: from MODELS_CONFIG)")
    parser.add_argument("--train-only", action="store_true",
                        help="Skip test set")
    parser.add_argument("--resume", action="store_true",
                        help="Skip models whose embeddings already exist in embeddings/")
    args = parser.parse_args()

    config.set_seed()
    t_total = time.time()

    print("=" * 60)
    print("Step 1: Generate FM Embeddings (v4)")
    print(f"Models:  {args.models}")
    print(f"Resume:  {args.resume}")
    print("=" * 60)

    # Verify data paths
    for path, label in [(config.TRAIN_S2_DIR, "Train S2"),
                        (config.TEST_S2_DIR,  "Test S2"),
                        (config.TRAIN_CSV,    "Train CSV"),
                        (config.TEST_CSV,     "Test CSV")]:
        ok = os.path.exists(path)
        print(f"  {'OK' if ok else 'MISSING'} {label}: {path}")
        if not ok:
            print(f"\nERROR: path not found: {path}")
            sys.exit(1)

    metadata: dict = {
        "dataset": "AI4AGRI_DACIA5",
        "problem": "problem1_crop_classification",
        "patch_size": config.PATCH_SIZE,
        "models": {},
    }

    for model_id in args.models:
        # Resume check
        train_out = config.EMBEDDINGS_DIR / f"{model_id}_train_X.npy"
        test_out  = config.EMBEDDINGS_DIR / f"{model_id}_test_X.npy"
        if args.resume and train_out.exists() and (args.train_only or test_out.exists()):
            log.info(f"Skipping {model_id} (embeddings already exist, --resume)")
            metadata["models"][model_id] = {"skipped": True, "reason": "resume"}
            continue

        # Resolve model config
        mcfg         = config.MODELS_CONFIG.get(model_id, {})
        band_indices  = mcfg.get("band_indices", config.DEFAULT_BAND_INDICES)
        embed_dim     = mcfg.get("embed_dim",    config.DEFAULT_EMBED_DIM)
        wavelengths   = mcfg.get("wavelengths_um", None)
        pooling       = args.pooling or mcfg.get("pooling", config.POOLING_MODE)

        log.info(f"\n{'='*55}")
        log.info(f"Model: {model_id.upper()} | bands={band_indices} | pooling={pooling}")
        log.info(f"{'='*55}")

        # Load patches
        print(f"\nLoading TRAIN patches for {model_id}...")
        X_train, M_train, y_train, cn_train = load_patches(
            config.TRAIN_S2_DIR, config.TRAIN_CSV,
            max_samples=args.max_samples, band_indices=band_indices,
        )

        if not args.train_only:
            max_test = args.max_samples // 4 if args.max_samples else None
            print(f"Loading TEST patches for {model_id}...")
            X_test, M_test, y_test, cn_test = load_patches(
                config.TEST_S2_DIR, config.TEST_CSV,
                max_samples=max_test, band_indices=band_indices,
            )
        else:
            X_test = M_test = y_test = None
            cn_test = []

        # Merge class name ordering across train+test
        class_names  = sorted(set(cn_train) | set(cn_test))
        lbl_to_idx   = {n: i for i, n in enumerate(class_names)}

        def re_encode(y_old: np.ndarray, old_names: list[str]) -> np.ndarray:
            return np.array([lbl_to_idx[old_names[j]] for j in y_old], dtype=np.int64)

        y_train = re_encode(y_train, cn_train)
        if X_test is not None:
            y_test = re_encode(y_test, cn_test)

        try:
            # Train embeddings
            X_emb_tr, y_emb_tr = generate_embeddings(
                model_id=model_id, X_patches=X_train, M_masks=M_train, y=y_train,
                pooling_mode=pooling, embed_dim=embed_dim, wavelengths_um=wavelengths,
            )
            np.save(train_out, X_emb_tr)
            np.save(config.EMBEDDINGS_DIR / "train_labels_y.npy", y_emb_tr)
            log.info(f"Saved {train_out.name}")

            # Test embeddings
            if X_test is not None:
                X_emb_te, y_emb_te = generate_embeddings(
                    model_id=model_id, X_patches=X_test, M_masks=M_test, y=y_test,
                    pooling_mode=pooling, embed_dim=embed_dim, wavelengths_um=wavelengths,
                )
                np.save(test_out, X_emb_te)
                np.save(config.EMBEDDINGS_DIR / "test_labels_y.npy", y_emb_te)
                log.info(f"Saved {test_out.name}")

            # Save combined labels + class names
            np.save(config.EMBEDDINGS_DIR / "labels_y.npy",
                    np.concatenate([y_emb_tr, y_emb_te] if X_test is not None else [y_emb_tr]))

            with open(config.EMBEDDINGS_DIR / "class_names.json", "w") as f:
                json.dump(class_names, f, indent=2)

            metadata["models"][model_id] = {
                "embedding_dim": int(X_emb_tr.shape[1]),
                "num_train":     int(X_emb_tr.shape[0]),
                "num_test":      int(X_emb_te.shape[0]) if X_test is not None else 0,
                "band_indices":  band_indices,
                "pooling":       pooling,
            }

        except Exception as e:
            log.error(f"FAILED {model_id}: {e}")
            traceback.print_exc()
            metadata["models"][model_id] = {"error": str(e)}

    metadata["total_time_sec"] = round(time.time() - t_total, 2)
    with open(config.EMBEDDINGS_DIR / "metadata_v4.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone. Total time: {metadata['total_time_sec']:.1f}s")
    print(f"Embeddings saved to: {config.EMBEDDINGS_DIR}")


if __name__ == "__main__":
    main()
