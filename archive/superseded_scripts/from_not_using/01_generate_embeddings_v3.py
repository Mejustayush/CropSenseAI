#!/usr/bin/env python3
"""
01_generate_embeddings_v3.py
─────────────────────────────
Load pre-extracted 32×32 Sentinel-2 patches from the AI4AGRI DACIA5 dataset,
pass them through Foundation Models via rs-embed, and save the frozen embeddings.

DACIA5 CSV format:
    filenameS1,filenameS2,target
    S1_patch_20200219_101_1.mat, S2_patch_20200218_101_1.mat, 101

The CSV references .mat filenames; the tiff directory has identical names with
.tif extension. We handle this conversion automatically.

Input:  data/DACIA5/Dataset_DACIA5/32x32_patches/.../sentinel2_patches_tiff/
Output: embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy, etc.

Usage:
    python scripts/01_generate_embeddings_v3.py
    python scripts/01_generate_embeddings_v3.py --models prithvi satmae
    python scripts/01_generate_embeddings_v3.py --max-samples 200  # quick test
    python scripts/01_generate_embeddings_v3.py --pooling pooled   # sanity-check baseline
    python scripts/01_generate_embeddings_v3.py --pooling masked_grid  # default

────────────────────────────────────────────────────────────────────────────
APPROACH (v2)
────────────────────────────────────────────────────────────────────────────
Pipeline stage: frozen-FM embedding extraction with mask-aware spatial
pooling. For each patch we pull a (N_tokens, C) or (C, H, W) grid embedding
from rs-embed (NOT the simple globally-pooled embedding), resize the
pixel-level ground-truth crop mask (Labels_mask_YYYY.png) down to the grid's
spatial resolution, and average only the feature vectors that fall inside
the true-crop region — so the final per-patch embedding represents "what
the foundation model saw at the actual crop pixels," not the whole 32×32
tile (which may include background/other classes). `--pooling pooled` is
kept as an escape hatch to bypass grid+mask entirely and reproduce the
older, simpler globally-pooled-embedding path as a sanity check.

────────────────────────────────────────────────────────────────────────────
2026-06-18 FIX NOTES (read this if you're comparing against the v1 script)
────────────────────────────────────────────────────────────────────────────
The previous version of `apply_masked_pooling` did:

    raw_grid = np.array(emb_obj.data).flatten()
    ...
    grid_t = torch.from_numpy(raw_grid).view(1, C, spatial_dim, spatial_dim)

`.flatten()` followed by `.view(1, C, H, W)` is only correct if the *original*
array's memory layout was already channel-first (C, H, W). Many ViT-style
grid/token outputs are actually (H, W, C) or (N_tokens, C) — channels last,
per spatial position. The old code never checked this; it only verified that
`C * H * W` matched the element count, which is true regardless of axis order.
So the reshape "succeeded" but silently scrambled which feature vector
belonged to which spatial position. Combined with masking, this meant the
mask was being applied to effectively random slots instead of the slots that
actually correspond to the crop pixels — which is worse than no masking,
and explains why accuracy fell *below* the older, simpler pooled-embedding
baseline (~0.42) instead of staying flat or improving.

The fix below (`to_chw_grid`) never blindly reshapes a flattened array. It
inspects the *actual* shape rs-embed hands back and locates the channel axis
by size, or — for a genuine (N_tokens, C) token sequence — reshapes from the
real 2D array (which is a safe, order-preserving operation) rather than from
a 1D flattened buffer.

We've also added mask-coverage diagnostics: `load_patches` now reports what
fraction of patches actually found a real ground-truth mask file vs. silently
fell back to an all-ones (no-op) mask. If that number is low, your masking
step isn't doing anything useful regardless of the reshape fix, and you
should double check the naming convention in `load_binary_mask` against the
real DACIA5 `32x32_RGB_patches` directory.

Use `--pooling pooled` to bypass grid+mask entirely and reproduce the
known-good global-average-pooled embedding path, as a sanity check.

────────────────────────────────────────────────────────────────────────────
2026-06-18 v3 NOTE — re: supervisor's "224x224 / 150,528-dim" observation
────────────────────────────────────────────────────────────────────────────
The supervisor's notes describe rs-embed internally resizing the 32x32
patch up to 224x224 before tokenizing it, which (at Prithvi/ViT patch_size=16)
produces a 14x14=196-token grid, i.e. 196 * 768 = 150,528 elements if you
naively flatten it — this matches that number exactly, so it's the same
mechanism we already diagnosed.

The suggested fix — resize the mask to the token grid's resolution, overlay
it, average only the active tokens — is exactly what `to_chw_grid()` +
`apply_masked_pooling()` already do, generically: `apply_masked_pooling`
reads the *actual* (h, w) of whatever grid comes back (14x14 in this case,
or 2x2 if the model is ever swapped for one that doesn't upsample) and
resizes the 32x32 mask down to that exact resolution via `F.interpolate`
before averaging. No hardcoded "14x14" assumption needed — check the
"[DEBUG] Normalized to channel-first" log line on your next run to confirm
the actual shape coming back (it should print something like (768, 14, 14)
for Prithvi).

The supervisor also floated a *stronger* alternative: bypass the 224x224
upsample entirely and force the ViT to tokenize the native 32x32 patch as a
2x2 grid of 16x16 tokens, the same way the DOFA branch above bypasses the
rs-embed wrapper and calls the underlying PyTorch model directly. This is
plausible (rs-embed's Prithvi embedder almost certainly has an equivalent
internal `_load_prithvi_model` / forward-tokens helper under
`rs_embed.embedders.onthefly_prithvi`, by analogy with the DOFA module
imported above), but we don't have rs-embed installed in this environment
to confirm the exact module/function names, so we have NOT implemented this
here to avoid guessing at an import path that would just crash. If you want
to pursue it: run `python -c "import rs_embed.embedders.onthefly_prithvi as m; print(dir(m))"`
on your machine and send us the output — we can then wire up a bypass branch
for Prithvi exactly like the existing DOFA one.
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

# Add parent dir for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
import config_v3 as config

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "01_embeddings.log", mode="w"),
    ]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# DACIA5 Crop Legend
# ─────────────────────────────────────────────────────────────────────────────

def get_crop_name(target_code: int) -> str:
    """Convert DACIA5 numeric target code to human-readable crop name."""
    return config.CROP_LEGEND.get(target_code, f"Unknown_{target_code}")



# ─────────────────────────────────────────────────────────────────────────────
# MASK: Build binary mask from RGB ground-truth patch
# ─────────────────────────────────────────────────────────────────────────────
def load_binary_mask(mask_root_dir: str, patch_filename: str) -> np.ndarray | None:
    parts = Path(patch_filename).stem.split('_')
    if len(parts) < 5:
        return None

    year = parts[2][:4]
    cls = parts[3]
    patch_id = parts[4]
    mask_name = f"mask_{year}_{cls}_{patch_id}.png"
    mask_path = Path(mask_root_dir) / f"patches_{year}" / mask_name

    if not mask_path.exists():
        return None

    try:
        rgb_img  = np.array(Image.open(mask_path).convert("RGB"))  # (H, W, 3)
        binary = (rgb_img.sum(axis=2) > 0).astype(np.float32)

        if binary.sum() == 0:
            return np.ones(binary.shape, dtype=np.float32)
        return binary
    except Exception as e:
        log.warning(f"Could not load mask {mask_path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading (S2 Optical)
# ─────────────────────────────────────────────────────────────────────────────
def load_patches(
    patches_dir: str,
    csv_path: str,
    max_samples: int | None = None,
    band_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Load pre-extracted 32×32 Sentinel-2 patches from the DACIA5 dataset.

    The CSV has columns: filenameS1, filenameS2, target
    - filenameS2 = S2_patch_YYYYMMDD_CLASS_ID.mat (we swap .mat → .tif)
    - target = numeric crop code (101=Wheat, 108=Alfalfa, etc.)

    Args:
        patches_dir:  Path to sentinel2_patches_tiff/ directory
        csv_path:     Path to CSV file (train.csv or test.csv)
        max_samples:  Limit number of patches (for testing)
        band_indices: Which bands to select (e.g., [1,2,3,8,10,11] for Prithvi)

    Returns:
        X:           (N, C, 32, 32) array of patches
        M:           (N, 32, 32) array of binary masks (real mask if found, else all-ones)
        y:           (N,) integer labels (re-encoded 0..K-1)
        class_names: sorted list of human-readable class name strings
    """
    patches_dir = Path(patches_dir)
    csv_path = Path(csv_path)

    # ── Validate paths ────────────────────────────────────────────────────────
    if not patches_dir.exists():
        raise FileNotFoundError(
            f"Patches directory not found: {patches_dir}\n"
            f"Download the DACIA5 dataset and extract into: {config.DACIA5_ROOT}\n"
            f"Expected structure: data/DACIA5/Dataset_DACIA5/32x32_patches/..."
        )
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Label CSV not found: {csv_path}\n"
            f"Expected train.csv/test.csv inside the training/test folder."
        )

    # ── Read CSV (filenameS1, filenameS2, target) ─────────────────────────────
    df = pd.read_csv(csv_path)
    log.info(f"Loaded CSV: {csv_path} ({len(df)} rows)")
    log.info(f"  Columns: {list(df.columns)}")

    # Build filename-to-label mapping
    # CSV has .mat filenames, tiff folder has .tif files → swap extension
    labels_map = {}
    for _, row in df.iterrows():
        mat_name = str(row["filenameS2"])                      # S2_patch_20200218_101_1.mat
        tif_name = mat_name.replace(".mat", ".tif")             # S2_patch_20200218_101_1.tif
        target_code = int(row["target"])                        # 101
        crop_name = get_crop_name(target_code)                  # "Wheat"
        labels_map[tif_name] = crop_name

    log.info(f"  Built label map: {len(labels_map)} entries")

    ## ── Find all TIFF patch files ─────────────────────────────────────────────
    tiff_files = sorted(glob(str(patches_dir / "*.tif")) +
                        glob(str(patches_dir / "*.tiff")))
    if not tiff_files:
        raise FileNotFoundError(f"No .tif files found in {patches_dir}")

    log.info(f"  Found {len(tiff_files)} tiff files in {patches_dir}")

    # Cross-check: how many tiff files have labels in CSV?
    tiff_names = {Path(f).name for f in tiff_files}
    csv_names = set(labels_map.keys())
    matched = tiff_names & csv_names
    log.info(f"  CSV↔TIFF matched: {len(matched)} / tiff={len(tiff_names)} / csv={len(csv_names)}")

    if len(matched) == 0:
        # Debug: show samples
        log.error(f"  Sample TIFF names: {list(tiff_names)[:5]}")
        log.error(f"  Sample CSV names:  {list(csv_names)[:5]}")
        raise RuntimeError("No matching files between CSV and tiff directory!")

    # Only process matched files
    tiff_files = sorted([f for f in tiff_files if Path(f).name in csv_names])

    # ── Limit samples for testing ─────────────────────────────────────────────
    if max_samples and len(tiff_files) > max_samples:
        rng = np.random.default_rng(config.RANDOM_SEED)
        indices = rng.choice(len(tiff_files), max_samples, replace=False)
        tiff_files = [tiff_files[i] for i in sorted(indices)]
        log.info(f"  Subsampled to {max_samples} patches for testing")

   # # ── Read patches ──────────────────────────────────────────────────────────
    patches = []
    masks = []
    labels = []
    skipped = 0
    real_mask_count = 0       # ★ diagnostic: how many patches found a real GT mask
    empty_mask_count = 0      # ★ diagnostic: real mask file found but it was all-zero

    for tf in tqdm(tiff_files, desc="Loading patches"):
        fname = Path(tf).name
        label = labels_map.get(fname)
        if label is None:
            skipped += 1
            continue

        try:
            with rasterio.open(tf) as src:
                patch = src.read()  # Shape: (C, H, W)

                # Select specific bands if requested
                if band_indices is not None:
                    patch = patch[band_indices]

                # Ensure correct spatial dimensions
                c, h, w = patch.shape
                if h != config.PATCH_SIZE or w != config.PATCH_SIZE:
                    new_patch = np.zeros((c, config.PATCH_SIZE, config.PATCH_SIZE),
                                        dtype=patch.dtype)
                    min_h = min(h, config.PATCH_SIZE)
                    min_w = min(w, config.PATCH_SIZE)
                    new_patch[:, :min_h, :min_w] = patch[:, :min_h, :min_w]
                    patch = new_patch

                # Scale pixel values from 0-10000 (uint16) to 0.0-1.0 (float32)
                patch_refl = patch.astype(np.float32) / 10000.0

                # ★ MASK-OUT: load binary crop mask for this patch
                bmask = load_binary_mask(config.RGB_PATCHES_ROOT, fname)
                if bmask is None:
                    bmask = np.ones((config.PATCH_SIZE, config.PATCH_SIZE), dtype=np.float32)
                else:
                    real_mask_count += 1
                    if bmask.sum() >= bmask.size:  # effectively all-ones (no-op) mask
                        empty_mask_count += 1

                # Collect unmasked patch and separate mask
                patches.append(patch_refl)
                masks.append(bmask)
                labels.append(label)

        except Exception as e:
            log.warning(f"Failed to read {fname}: {e}")
            skipped += 1

    if skipped > 0:
        log.warning(f"Skipped {skipped} patches (missing labels or read errors)")

    if not patches:
        raise RuntimeError("No patches loaded! Check your data directory and CSV.")

    X = np.stack(patches, axis=0)  # (N, C, H, W)
    M = np.stack(masks, axis=0)    # (N, H, W)
    y_raw = np.array(labels)

    # Encode string labels to integers (sorted alphabetically)
    class_names = sorted(list(set(y_raw)))
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    y = np.array([label_to_idx[l] for l in y_raw], dtype=np.int64)

    log.info(f"\n  ✅ Loaded {len(X)} patches | Shape: {X.shape} | Classes: {len(class_names)}")

    # ★ Mask-coverage diagnostic — THIS IS THE NUMBER TO CHECK FIRST.
    pct_real = 100.0 * real_mask_count / len(X)
    log.info(
        f"  🔎 Mask coverage: {real_mask_count}/{len(X)} patches ({pct_real:.1f}%) found a "
        f"real ground-truth mask file. The other {len(X) - real_mask_count} fall back to a "
        f"no-op all-ones mask (no masking effect for that patch)."
    )
    if empty_mask_count:
        log.info(
            f"     Of the real masks found, {empty_mask_count} were entirely empty/zero "
            f"(also treated as no-op)."
        )
    if pct_real < 50.0:
        log.warning(
            "     ⚠️  Less than half your patches have a real mask. Double-check the "
            "filename convention in load_binary_mask() against your actual "
            "32x32_RGB_patches directory structure — masking is likely doing very "
            "little right now regardless of the pooling fix."
        )

    log.info(f"  Class distribution:")
    for name in class_names:
        count = (y_raw == name).sum()
        log.info(f"    {label_to_idx[name]:2d}: {name:<20s} → {count:5d} patches ({count/len(y)*100:.1f}%)")

    return X, M, y, class_names

# ─────────────────────────────────────────────────────────────────────────────
# Grid-shape normalization (THE CORE FIX)
# ─────────────────────────────────────────────────────────────────────────────

def to_chw_grid(grid_emb: np.ndarray, expected_channels: int) -> np.ndarray:
    """
    Normalize a raw grid embedding array of *unknown* axis order into (C, H, W).

    We deliberately never flatten the array and reshape it back using a guessed
    axis order — that operation only checks total element count, not whether the
    guessed order matches the original memory layout, and is exactly what caused
    silent feature/spatial scrambling in the previous version of this script.

    Instead we inspect the real shape rs-embed gives us:
      - 3D array: find the axis whose size equals `expected_channels` and move it
        to the front. This works whether the model gives us (C,H,W) or (H,W,C).
      - 2D array (a token sequence, e.g. (N_tokens, C) or (C, N_tokens)): reshape
        from the genuine 2D array (safe, order-preserving) into (H, W, C) assuming
        a square token grid, then move channels to the front.
    """
    arr = np.asarray(grid_emb)

    if arr.ndim == 3:
        axes_matching_c = [i for i, s in enumerate(arr.shape) if s == expected_channels]
        if len(axes_matching_c) != 1:
            raise ValueError(
                f"Cannot unambiguously locate the channel axis in grid shape "
                f"{arr.shape} (expected exactly one axis of size {expected_channels})."
            )
        c_axis = axes_matching_c[0]
        return np.moveaxis(arr, c_axis, 0)  # -> (C, H, W)

    elif arr.ndim == 2:
        if arr.shape[1] == expected_channels:
            tokens_first = arr                       # (N_tokens, C)
        elif arr.shape[0] == expected_channels:
            tokens_first = arr.T                      # (C, N_tokens) -> (N_tokens, C)
        else:
            raise ValueError(
                f"Cannot find a channel dimension of size {expected_channels} "
                f"in grid shape {arr.shape}."
            )
        n_tokens, c = tokens_first.shape
        side = int(round(math.sqrt(n_tokens)))
        if side * side != n_tokens:
            raise ValueError(
                f"Token count {n_tokens} is not a perfect square — cannot infer a "
                f"square spatial grid. Got grid shape {arr.shape}."
            )
        # Reshaping a genuine (N_tokens, C) array along its real first axis is safe
        # (this is not a flatten-then-guess reshape — row-major token order is
        # preserved exactly).
        hw_c = tokens_first.reshape(side, side, c)     # (H, W, C)
        return np.moveaxis(hw_c, 2, 0)                 # -> (C, H, W)

    else:
        raise ValueError(f"Unsupported grid embedding ndim={arr.ndim}, shape={arr.shape}")


def apply_masked_pooling(grid_chw: np.ndarray, mask_32_np: np.ndarray) -> np.ndarray:
    """
    grid_chw:   (C, H, W) feature grid, already normalized to channel-first layout.
    mask_32_np: (32, 32) binary mask in the original patch's pixel grid.
    Returns:    (C,) embedding, averaged only over the mask==1 locations
                (falls back to a plain spatial mean if the mask is empty).
    """
    c, h, w = grid_chw.shape
    grid_t = torch.from_numpy(np.ascontiguousarray(grid_chw)).unsqueeze(0).float()  # (1,C,H,W)
    mask_t = torch.from_numpy(mask_32_np.astype(np.float32)).view(1, 1, 32, 32)

    mask_resized = F.interpolate(mask_t, size=(h, w), mode="nearest")
    masked_grid = grid_t * mask_resized
    valid_pixels = mask_resized.sum()

    if valid_pixels > 0:
        pooled = masked_grid.sum(dim=(2, 3)) / valid_pixels
    else:
        pooled = grid_t.mean(dim=(2, 3))

    return pooled.squeeze(0).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Embedding Generation
# ─────────────────────────────────────────────────────────────────────────────


def generate_embeddings_for_model(
    model_id: str,
    X_patches: np.ndarray,
    M_masks: np.ndarray,
    y: np.ndarray,
    class_names: list[str],
    pooling_mode: str = "masked_grid",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Pass all patches through a Foundation Model (via rs-embed) and extract
    frozen embeddings.

    Args:
        model_id:     rs-embed model identifier (e.g., "prithvi")
        X_patches:    (N, C, H, W) array of image patches
        M_masks:      (N, H, W) array of binary masks
        y:            (N,) integer labels
        class_names:  list of class name strings
        pooling_mode: "masked_grid" (grid + mask-weighted pooling) or
                      "pooled" (model's own global-average pooling, no mask —
                      use this to sanity-check against the older baseline).

    Returns:
        X_emb:       (N, D) embedding matrix (D = model embedding dim)
        y:           (N,) integer labels (unchanged)
        class_names: list of class name strings (unchanged)
    """
    from rs_embed.core.registry import get_embedder_cls
    from rs_embed.core.specs import PointBuffer, OutputSpec, TemporalSpec
    from rs_embed.providers.base import ProviderBase
    from rs_embed.providers import register_provider, has_provider

    log.info(f"Generating embeddings with {model_id.upper()}  (pooling_mode={pooling_mode})...")
    log.info(f"  Input patches: {X_patches.shape}")

    # Detect device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"  Device: {device}")

    embeddings = []
    failed_indices = []
    t_start = time.time()
    shape_logged = False

    if model_id == "dofa":
        # ── BYPASS rs-embed WRAPPER FOR DOFA ──
        # (DOFA's helper already returns a pooled vector, not a raw spatial grid,
        #  so the grid-layout bug above does not apply to this branch.)
        from rs_embed.embedders.onthefly_dofa import (
            _load_dofa_model, 
            _dofa_forward_tokens_and_pooled_batch
        )
        
        log.info("  Loading raw DOFA PyTorch model (bypassing rs-embed wrapper)...")
        dofa_model, _ = _load_dofa_model(variant="base", device=device)
        dofa_model.eval()

        for i in tqdm(range(len(X_patches)), desc=f"  {model_id} (raw)"):
            patch = X_patches[i].astype(np.float32)  # (C, H, W)
            try:
                # Determine custom wavelengths
                if patch.shape[0] == 14:
                    wv = config.FUSED_WAVELENGTHS_UM
                elif patch.shape[0] == 12:
                    wv = config.S2_WAVELENGTHS_UM
                else:
                    wv = [config.S2_WAVELENGTHS_UM[idx] for idx in config.PRITHVI_BAND_INDICES]

                # DOFA is a Vision Transformer expecting 224x224 patches.
                # We interpolate our 32x32 local patches.
                patch_t = torch.from_numpy(patch).unsqueeze(0)  # (1, C, H, W)
                patch_224 = F.interpolate(patch_t, size=(224, 224), mode="bilinear", align_corners=False).numpy()

                # Call internal forward function
                _, pooled, _ = _dofa_forward_tokens_and_pooled_batch(
                    model=dofa_model,
                    x_bchw=patch_224,
                    wavelengths_um=wv,
                    device=device
                )
                
                embeddings.append(pooled[0])

            except Exception as e:
                failed_indices.append(i)
                if len(failed_indices) <= 5:
                    log.warning(f"  Failed patch {i}: {e}")

    else:
        # ── STANDARD rs-embed FOR OTHER MODELS (e.g. Prithvi) ──
        if not has_provider("dummy"):
            class DummyProvider(ProviderBase):
                def fetch_array_chw(self, **kwargs):
                    raise NotImplementedError("Dummy")
                def ensure_ready(self):
                    pass
            register_provider("dummy", DummyProvider)

        embedder_cls = get_embedder_cls(model_id)
        embedder = embedder_cls()
        output_spec = OutputSpec.grid() if pooling_mode == "masked_grid" else OutputSpec.pooled()

        for i in tqdm(range(len(X_patches)), desc=f"  {model_id}"):
            patch = X_patches[i]  # (C, H, W)
            try:
                spatial_spec = PointBuffer(lon=25.6, lat=45.6, buffer_m=config.SPATIAL_RES)

                kwargs = {
                    "spatial": spatial_spec,
                    "temporal": None,
                    "sensor": None,
                    "output": output_spec,
                    "backend": "dummy",
                    "device": device,
                    "input_chw": patch.astype(np.float32),
                }

                emb_obj = embedder.get_embedding(**kwargs)

                if pooling_mode == "masked_grid":
                    raw_grid = np.array(emb_obj.data)  # ★ do NOT flatten here
                    if not shape_logged:
                        log.info(f"  [DEBUG] Raw grid embedding shape from rs-embed: {raw_grid.shape}")
                    grid_chw = to_chw_grid(raw_grid, expected_channels=config.EXPECTED_EMBED_CHANNELS)
                    if not shape_logged:
                        log.info(f"  [DEBUG] Normalized to channel-first: {grid_chw.shape}")
                        shape_logged = True
                    pooled_emb = apply_masked_pooling(grid_chw, M_masks[i])
                else:
                    # OutputSpec.pooled() already returns a flat global-average
                    # vector with no ambiguous spatial axis — flatten is safe here.
                    pooled_emb = np.array(emb_obj.data).flatten()
                    if not shape_logged:
                        log.info(f"  [DEBUG] Pooled embedding shape from rs-embed: {pooled_emb.shape}")
                        shape_logged = True

                embeddings.append(pooled_emb)

            except Exception as e:
                failed_indices.append(i)
                if len(failed_indices) <= 5:
                    log.warning(f"  Failed patch {i}: {e}")

    elapsed = time.time() - t_start

    if failed_indices:
        log.warning(f"  {len(failed_indices)}/{len(X_patches)} patches failed")

    if not embeddings:
        raise RuntimeError(f"No embeddings generated for {model_id}!")

    X_emb = np.array(embeddings, dtype=np.float32)

    # Remove failed samples from labels to keep alignment
    if failed_indices:
        success_mask = np.ones(len(X_patches), dtype=bool)
        success_mask[failed_indices] = False
        y = y[success_mask]
        log.info(f"  Removed {len(failed_indices)} failed indices from labels")

    log.info(f"  ✅ {model_id.upper()}: X={X_emb.shape}, emb_dim={X_emb.shape[1]}")
    log.info(f"  ⏱  Embedding time: {elapsed:.1f}s "
             f"({elapsed/len(X_emb)*1000:.1f} ms/sample)")

    return X_emb, y, class_names


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate embeddings from Foundation Models (DACIA5 dataset)")
    parser.add_argument("--models", nargs="+", default=["dofa"],
                        help="List of rs-embed model IDs (default: dofa)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit patches for quick testing")
    parser.add_argument("--band-select", action="store_true", default=False,
                        help="Select Prithvi-compatible 6 bands from 12-band input")
    parser.add_argument("--train-only", action="store_true", default=False,
                        help="Only process training set (skip test)")
    parser.add_argument("--pooling", choices=["masked_grid", "pooled"],
                        default=config.POOLING_MODE,
                        help="masked_grid = grid+mask pooling (experimental). "
                             "pooled = model's own global-average pooling, no mask "
                             "(use to sanity-check against the older ~0.42 baseline).")
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()

    print("=" * 60)
    print("🚀 Step 1: Generate Embeddings from Foundation Models")
    print("   Dataset: AI4AGRI DACIA5 (32×32 Sentinel-2 patches)")
    print(f"   Train dir: {config.TRAIN_S2_DIR}")
    print(f"   Test dir:  {config.TEST_S2_DIR}")
    print(f"   Pooling:   {args.pooling}")
    print("=" * 60)

    # ── Verify data paths exist ───────────────────────────────────────────────
    for path, label in [(config.TRAIN_S2_DIR, "Train S2 dir"),
                         (config.TEST_S2_DIR, "Test S2 dir"),
                         (config.TRAIN_CSV, "Train CSV"),
                         (config.TEST_CSV, "Test CSV")]:
        exists = os.path.exists(path)
        status = "✅" if exists else "❌"
        print(f"   {status} {label}: {path}")
        if not exists:
            print(f"\n❌ Path not found: {path}")
            print(f"   Please check your DACIA5 dataset extraction.")
            sys.exit(1)

    # ── Load patches ──────────────────────────────────────────────────────────
    if args.band_select or "prithvi" in [m.lower() for m in args.models]:
        band_indices = config.PRITHVI_BAND_INDICES
        print("\n🔪 Auto-selected 6 bands for Prithvi compatibility!")
    else:
        band_indices = None

    print(f"\n📂 Loading S2 TRAIN patches...")
    X_train, M_train, y_train, class_names_train = load_patches(
        patches_dir=config.TRAIN_S2_DIR,
        csv_path=config.TRAIN_CSV,
        max_samples=args.max_samples,
        band_indices=band_indices,
    )

    if not args.train_only:
        max_test = args.max_samples // 4 if args.max_samples else None
        print(f"\n📂 Loading S2 TEST patches...")
        X_test, M_test, y_test, class_names_test = load_patches(
            patches_dir=config.TEST_S2_DIR,
            csv_path=config.TEST_CSV,
            max_samples=max_test,
            band_indices=band_indices,
        )
    else:
        X_test, M_test, y_test, class_names_test = None, None, None, []

    # ── Merge class names (train is superset of test) ─────────────────────────
    class_names = sorted(list(set(class_names_train) | set(class_names_test or [])))
    label_to_idx = {name: i for i, name in enumerate(class_names)}

    # Re-encode labels to use the merged class ordering
    def re_encode(y_old, old_names):
        return np.array([label_to_idx[old_names[i]] for i in y_old], dtype=np.int64)

    y_train = re_encode(y_train, class_names_train)
    if X_test is not None:
        y_test = re_encode(y_test, class_names_test)

    # Merge for embedding generation
    if X_test is not None:
        X_all = np.concatenate([X_train, X_test], axis=0)
        M_all = np.concatenate([M_train, M_test], axis=0)
        y_all = np.concatenate([y_train, y_test], axis=0)
        n_train = len(X_train)
    else:
        X_all = X_train
        M_all = M_train
        y_all = y_train
        n_train = len(X_train)

    print(f"\n📊 Dataset Summary:")
    print(f"   Train: {len(X_train)} patches")
    if X_test is not None:
        print(f"   Test:  {len(X_test)} patches")
    print(f"   Total: {len(X_all)} patches")
    print(f"   Bands: {X_all.shape[1]} (after selection)")
    print(f"   Classes: {len(class_names)}")
    for i, name in enumerate(class_names):
        count = (y_all == i).sum()
        print(f"     {i:2d}: {name:<20s} → {count:5d} patches")

    # ── Generate embeddings for each FM ───────────────────────────────────────
    metadata = {
        "dataset": "AI4AGRI_DACIA5",
        "problem": "problem1_crop_classification",
        "patch_size": config.PATCH_SIZE,
        "pooling_mode": args.pooling,
        "num_bands_input": int(X_all.shape[1]),
        "total_patches": int(X_all.shape[0]),
        "num_train": n_train,
        "num_test": int(len(X_all) - n_train),
        "num_classes": len(class_names),
        "class_names": class_names,
        "crop_legend": {str(k): v for k, v in config.CROP_LEGEND.items()},
        "models": {},
    }

    for model_id in args.models:
        print(f"\n{'─' * 60}")
        print(f"🔬 Embedding Model: {model_id.upper()}")
        print(f"{'─' * 60}")

        try:
            X_emb, y_emb, names = generate_embeddings_for_model(
                model_id=model_id,
                X_patches=X_all,
                M_masks=M_all,
                y=y_all.copy(),
                class_names=class_names,
                pooling_mode=args.pooling,
            )

            # ── Save embeddings ───────────────────────────────────────────────
            # Save combined
            x_path = config.EMBEDDINGS_DIR / f"{model_id}_X.npy"
            np.save(x_path, X_emb)
            log.info(f"  💾 Saved: {x_path}")

            # Also save train/test split separately for downstream scripts
            if X_test is not None and len(X_emb) == len(X_all):
                np.save(config.EMBEDDINGS_DIR / f"{model_id}_train_X.npy",
                        X_emb[:n_train])
                np.save(config.EMBEDDINGS_DIR / f"{model_id}_test_X.npy",
                        X_emb[n_train:])
                log.info(f"  💾 Saved train/test splits: "
                         f"{n_train} train + {len(X_emb)-n_train} test")

            # Save labels (shared across models, overwrite to ensure correctness)
            y_path = config.EMBEDDINGS_DIR / "labels_y.npy"
            np.save(y_path, y_emb)
            log.info(f"  💾 Saved: {y_path}")

            # Save train/test label splits
            if X_test is not None:
                np.save(config.EMBEDDINGS_DIR / "train_labels_y.npy",
                        y_emb[:n_train])
                np.save(config.EMBEDDINGS_DIR / "test_labels_y.npy",
                        y_emb[n_train:])

            # Save class names
            names_path = config.EMBEDDINGS_DIR / "class_names.json"
            with open(names_path, "w") as f:
                json.dump(names, f, indent=2)
            log.info(f"  💾 Saved: {names_path}")

            metadata["models"][model_id] = {
                "embedding_dim": int(X_emb.shape[1]),
                "num_samples": int(X_emb.shape[0]),
            }

        except Exception as e:
            log.error(f"  ❌ FAILED: {model_id} — {e}")
            traceback.print_exc()
            metadata["models"][model_id] = {"error": str(e)}

    # ── Save metadata ─────────────────────────────────────────────────────────
    meta_path = config.EMBEDDINGS_DIR / "metadata.json"
    metadata["total_time_sec"] = round(time.time() - t_start, 2)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"✅ Embedding generation complete!")
    print(f"   Total time: {metadata['total_time_sec']:.1f}s")
    print(f"   Saved to: {config.EMBEDDINGS_DIR}")
    print(f"   Log: {config.LOGS_DIR / '01_embeddings.log'}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()