#!/usr/bin/env python3
"""
01c_generate_universat_embeddings.py
-------------------------------------
Bypasses rs-embed and uses PyTorch Hub to load UniverSat directly.
Fuses 12-band Sentinel-2 + 2-band Sentinel-1 (14 bands total) and extracts
embeddings using the Universal Patch Encoder.

FIXES applied (2026-06-26):
  - BUG 1: Hub name corrected → "universat_b" (NOT "universat_base").
           Confirmed from gastruc/UniverSat Quick Start documentation.
  - BUG 2: Band order FIXED → S1 (VV, VH) FIRST, then S2 (12 bands).
           This matches FUSED_WAVELENGTHS_UM in config_v4.py:
           [0.056(VV), 0.056(VH), 0.443...2.190 (S2 B01-B12)]
  - BUG 3: S1 bands now normalized via config.normalize_s1_band() (dB conversion).
           Previously S1 was left at raw linear power values (wildly out of range).
  - BUG 4: Per-model label files (not shared). Saves universat_train_labels_y.npy.
  - FEAT : Timestamped log file (RUN_ID).
  - FEAT : Per-model NAS subdirectory via config.get_model_emb_dir().
  - FEAT : Batch inference mode (BATCH_SIZE patches at a time) to avoid OOM.

Usage:
    python 01c_generate_universat_embeddings.py
    python 01c_generate_universat_embeddings.py --batch-size 32 --max-samples 200
"""
import os
import sys
import time
import json
import logging
from pathlib import Path
from glob import glob
from datetime import datetime

import numpy as np
import rasterio
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn.functional as F

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

# ── Run ID & Logging ───────────────────────────────────────────────────────────
RUN_ID   = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = config.LOGS_DIR / f"01c_universat_{RUN_ID}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, mode="w"),
    ],
)
log = logging.getLogger(__name__)
log.info(f"Run ID: {RUN_ID} | Log: {LOG_FILE}")

MODEL_ID   = "universat"
BATCH_SIZE = 16   # patches per forward pass; reduce if OOM


def load_fused_patches(s2_dir: str, csv_path: str, max_samples=None):
    """
    Loads 14-band patches by fusing S1 (2 bands) and S2 (12 bands).

    CRITICAL: Band order = [S1_VV, S1_VH, S2_B01, ..., S2_B12]
    This matches config.FUSED_WAVELENGTHS_UM which lists S1 wavelengths FIRST.

    Returns:
        patches: np.ndarray [N, 14, 32, 32] float32 (normalised)
        labels:  list[str]
    """
    df    = pd.read_csv(csv_path)
    s2_dir = Path(s2_dir)
    # S1 directory is sibling of S2 directory (same parent)
    s1_dir = s2_dir.parent / "sentinel1_patches_tiff"

    if not s1_dir.exists():
        log.error(f"S1 directory not found: {s1_dir}")
        log.error("Cannot create fused 14-band tensor without S1 patches.")
        sys.exit(1)

    # Build lookup maps from CSV
    labels_map = {}
    s1_map     = {}
    for _, row in df.iterrows():
        s2_tif = str(row["filenameS2"]).replace(".mat", ".tif")
        s1_tif = str(row["filenameS1"]).replace(".mat", ".tif")
        target_code = int(row["target"])
        label = config.CROP_LEGEND.get(target_code, f"Unknown_{target_code}")
        labels_map[s2_tif] = label
        s1_map[s2_tif]     = s1_tif

    s2_files = sorted(glob(str(s2_dir / "*.tif")) + glob(str(s2_dir / "*.tiff")))

    if max_samples and len(s2_files) > max_samples:
        rng     = np.random.default_rng(config.RANDOM_SEED)
        indices = rng.choice(len(s2_files), max_samples, replace=False)
        s2_files = [s2_files[i] for i in sorted(indices)]
        log.info(f"Subsampled to {max_samples} patches.")

    patches  = []
    labels   = []
    skipped  = 0

    for s2_tf in tqdm(s2_files, desc="Loading fused S1+S2 patches"):
        fname_s2 = Path(s2_tf).name
        label    = labels_map.get(fname_s2)
        fname_s1 = s1_map.get(fname_s2)

        if label is None or fname_s1 is None:
            skipped += 1
            continue

        s1_tf = s1_dir / fname_s1
        if not s1_tf.exists():
            skipped += 1
            continue

        try:
            with rasterio.open(s2_tf) as src2, rasterio.open(s1_tf) as src1:
                patch_s2 = src2.read().astype(np.float32)  # (12, H, W) raw S2 DN
                patch_s1 = src1.read().astype(np.float32)  # (2, H, W)  raw S1 linear

            # ── Pad/crop to exactly 32×32 ──────────────────────────────────
            def ensure_32(arr):
                c, h, w = arr.shape
                if h != 32 or w != 32:
                    out = np.zeros((c, 32, 32), dtype=np.float32)
                    out[:, :min(h, 32), :min(w, 32)] = arr[:, :min(h, 32), :min(w, 32)]
                    return out
                return arr

            patch_s2 = ensure_32(patch_s2)
            patch_s1 = ensure_32(patch_s1)

            # ── Normalize ──────────────────────────────────────────────────
            # S2: DN → reflectance [0, 1]
            patch_s2 = np.clip(patch_s2 / config.S2_SCALE_FACTOR, 0.0, 1.0)

            # S1: raw linear power → normalized dB via config utility
            # FIX BUG 3: S1 was previously left raw; now properly normalized.
            patch_s1 = config.normalize_s1_band(patch_s1)

            # ── Fuse bands: S1 FIRST, then S2 ─────────────────────────────
            # FIX BUG 2: was np.concatenate([patch_s2, patch_s1]) → WRONG ORDER.
            # Must match FUSED_WAVELENGTHS_UM = [0.056(VV), 0.056(VH), 0.443...2.190]
            patch_fused = np.concatenate([patch_s1, patch_s2], axis=0)  # (14, 32, 32)

            patches.append(patch_fused)
            labels.append(label)

        except Exception as e:
            log.warning(f"Failed loading {fname_s2}: {e}")
            skipped += 1

    if skipped > 0:
        log.warning(f"Skipped {skipped} patches (missing S1/label or read error).")
    if not patches:
        raise RuntimeError("No patches loaded! Check S1/S2 directories and CSV paths.")

    return np.stack(patches), np.array(labels)


def generate_universat_embeddings(X_patches: np.ndarray, model, device: str):
    """
    Extract UniverSat embeddings in batches.

    UniverSat forward pass returns [B, N, D] where N = patch tokens.
    We mean-pool across the token dimension to get [B, D].

    Args:
        X_patches: [N, 14, H, W] float32 normalised patches
        model: loaded UniverSat model
        device: "cuda" or "cpu"
    Returns:
        embeddings: [N, D] float32
    """
    embeddings = []
    n = len(X_patches)

    log.info(f"Extracting UniverSat embeddings from {n} patches "
             f"(batch_size={BATCH_SIZE}, device={device})")

    for start in tqdm(range(0, n, BATCH_SIZE), desc="UniverSat forward pass"):
        batch = X_patches[start: start + BATCH_SIZE]              # (B, 14, 32, 32)
        batch_t = torch.from_numpy(batch).to(device)               # (B, 14, 32, 32)

        # Our 14-band patch order is exactly [S1_VV, S1_VH, S2_B1..B12]
        custom_wl = ['VV', 'VH', 0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 
                     0.783, 0.842, 0.865, 0.945, 1.610, 2.190]

        with torch.no_grad():
            features, _ = model.encode(
                {"fused": batch_t},
                wavelengths={"fused": custom_wl},
                input_res={"fused": 10},
                patch_size=320,  # 32px * 10m/px = 320m physical patch size
            )
            emb = features.mean(dim=1)  # pool over tokens

            embeddings.append(emb.float().cpu().numpy())

    return np.concatenate(embeddings, axis=0).astype(np.float32)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="UniverSat Embedding Extraction")
    parser.add_argument("--batch-size",  type=int, default=BATCH_SIZE,
                        help=f"Patches per GPU forward pass (default: {BATCH_SIZE})")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit patches for quick testing")
    args = parser.parse_args()

    config.set_seed()
    t_total = time.time()

    log.info("=" * 60)
    log.info(f"UniverSat Embedding Extraction | Run ID: {RUN_ID}")
    log.info("=" * 60)

    # ── Step 1: Check NAS ─────────────────────────────────────────────────────
    if not config.EMBEDDINGS_DIR.exists():
        log.error(f"Embeddings base dir missing: {config.EMBEDDINGS_DIR}")
        log.error("Is NAS mounted? Run: ls /home/priyanka/nas/")
        sys.exit(1)

    emb_dir = config.get_model_emb_dir(MODEL_ID)
    log.info(f"Output dir: {emb_dir}")

    # ── Step 2: Detect device ─────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Using device: {device}")

    # ── Step 3: Load UniverSat via torch.hub ──────────────────────────────────
    # FIX BUG 1: Correct hub name is "universat_b" (NOT "universat_base").
    # Confirmed from: https://github.com/gastruc/UniverSat (Quick Start section)
    hub_repo = config.MODELS_CONFIG["universat"]["hub_repo"]  # "gastruc/UniverSat"
    hub_name = config.MODELS_CONFIG["universat"]["hub_name"]  # "universat_b"

    log.info(f"Loading {hub_repo} / {hub_name} via torch.hub...")
    try:
        model = torch.hub.load(hub_repo, hub_name)
        model = model.to(device).eval()
        log.info("✅ UniverSat loaded successfully.")
    except Exception as e:
        log.error(f"Failed to load UniverSat: {e}")
        log.error("Check internet connection and torch.hub cache.")
        sys.exit(1)

    # ── Step 4: Load patches ──────────────────────────────────────────────────
    log.info("Loading fused 14-band TRAIN patches (S1 first, then S2)...")
    X_train, y_train_labels = load_fused_patches(
        config.TRAIN_S2_DIR, config.TRAIN_CSV, args.max_samples
    )
    log.info(f"Train patches: {X_train.shape}  |  Band order: [S1_VV, S1_VH, S2_B01..B12]")

    log.info("Loading fused 14-band TEST patches...")
    max_test = args.max_samples // 4 if args.max_samples else None
    X_test, y_test_labels = load_fused_patches(
        config.TEST_S2_DIR, config.TEST_CSV, max_test
    )
    log.info(f"Test patches:  {X_test.shape}")

    # ── Step 5: Build class mapping ───────────────────────────────────────────
    class_names  = sorted(list(set(y_train_labels) | set(y_test_labels)))
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    log.info(f"Classes ({len(class_names)}): {class_names}")

    # Shared class_names.json in base dir
    class_names_path = config.EMBEDDINGS_DIR / "class_names.json"
    with open(class_names_path, "w") as f:
        json.dump(class_names, f, indent=2)

    y_train_idx = np.array([label_to_idx[l] for l in y_train_labels], dtype=np.int64)
    y_test_idx  = np.array([label_to_idx[l] for l in y_test_labels],  dtype=np.int64)

    # ── Step 6: Extract embeddings ────────────────────────────────────────────
    log.info("Extracting TRAIN embeddings...")
    X_train_emb = generate_universat_embeddings(X_train, model, device)

    train_X_path = emb_dir / f"{MODEL_ID}_train_X.npy"
    train_y_path = emb_dir / f"{MODEL_ID}_train_labels_y.npy"   # per-model labels!
    np.save(train_X_path, X_train_emb)
    np.save(train_y_path, y_train_idx)
    log.info(f"Saved: {train_X_path.name} {X_train_emb.shape}")

    log.info("Extracting TEST embeddings...")
    X_test_emb = generate_universat_embeddings(X_test, model, device)

    test_X_path = emb_dir / f"{MODEL_ID}_test_X.npy"
    test_y_path = emb_dir / f"{MODEL_ID}_test_labels_y.npy"     # per-model labels!
    np.save(test_X_path, X_test_emb)
    np.save(test_y_path, y_test_idx)
    log.info(f"Saved: {test_X_path.name} {X_test_emb.shape}")

    # ── Step 7: Save metadata ─────────────────────────────────────────────────
    elapsed = time.time() - t_total
    meta = {
        "model_id":      MODEL_ID,
        "hub_repo":      hub_repo,
        "hub_name":      hub_name,
        "run_id":        RUN_ID,
        "train_shape":   list(X_train_emb.shape),
        "test_shape":    list(X_test_emb.shape),
        "embed_dim":     int(X_train_emb.shape[1]),
        "n_train":       int(X_train_emb.shape[0]),
        "n_test":        int(X_test_emb.shape[0]),
        "input_bands":   14,
        "band_order":    "S1_VV, S1_VH, S2_B01..B12",
        "s2_normalized": "div_10000_clip_0_1",
        "s1_normalized": "log10_dB_then_zscore",
        "n_classes":     len(class_names),
        "class_names":   class_names,
        "device":        device,
        "batch_size":    args.batch_size,
        "total_time_s":  round(elapsed, 2),
        "route":         "torch_hub_direct",
    }
    with open(emb_dir / f"{MODEL_ID}_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    log.info(f"\n✅ Done. Total time: {elapsed:.1f}s")
    log.info(f"All embeddings saved to: {emb_dir}")


if __name__ == "__main__":
    main()
