#!/usr/bin/env python3
"""
01_generate_embeddings_v5.py
------------------------------
Master embedding script for ALL foundation models in the DACIA5 pipeline.

Replaces the fragmented v4/b/c scripts with a single unified entry point.
All embeddings are routed to the NAS per-model subdirectory. Per-model label
files prevent any cross-model label collision.

ROUTING LOGIC:
  gse / tessera            → Cloud GEE precomputed path   (no local pixels)
  universat                → torch.hub direct path        (14-band fused input)
  dofa                     → Direct HF/internal bypass    (wavelength-conditioned)
  All others               → Standard rs-embed path       (band-sliced from patches)
      (prithvi, croma, agrifm, terramind, terrafm)

OUTPUT LAYOUT on NAS:
  /home/priyanka/nas/.../embeddings/
      {model_id}/
          {model_id}_train_X.npy          ← embeddings [N_train, D]
          {model_id}_test_X.npy           ← embeddings [N_test,  D]
          {model_id}_train_labels_y.npy   ← integer labels [N_train]
          {model_id}_test_labels_y.npy    ← integer labels [N_test]
          {model_id}_metadata.json        ← timing, shape, run_id
      class_names.json                    ← shared, union of all class names
      metadata_v5.json                    ← master run metadata

Usage:
    # Run all 8 models
    python 01_generate_embeddings_v5.py --models prithvi dofa croma agrifm terramind terrafm

    # Quick test (50 samples, skip completed)
    python 01_generate_embeddings_v5.py --models prithvi --max-samples 50 --resume

    # Cloud models (need GEE auth first: earthengine authenticate)
    python 01_generate_embeddings_v5.py --models gse tessera

    # UniverSat (needs S1 patches alongside S2)
    python 01_generate_embeddings_v5.py --models universat

    # Full pipeline, all models, resume after interruption
    python 01_generate_embeddings_v5.py --models prithvi dofa croma agrifm terramind terrafm gse tessera universat --resume

Pre-requisites:
    Standard models:   pip install rs-embed
    TerraMind:         pip install "rs-embed[terratorch]"
    Cloud models:      earthengine authenticate
    UniverSat:         torch.hub.load('gastruc/UniverSat', 'universat_b')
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
from datetime import datetime

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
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
LOG_FILE = config.LOGS_DIR / f"01_embeddings_v5_{RUN_ID}.log"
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

# ── Cloud models that bypass local pixel loading ───────────────────────────────
CLOUD_MODELS   = {"gse", "tessera", "gse_annual", "copernicus"}
# Models using torch.hub directly (not rs-embed)
TORCH_HUB_MODELS = {"universat"}
# DOFA direct path (wavelength-conditioned, bypasses rs-embed wrapper)
DOFA_MODELS    = {"dofa"}


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 1: Patch Loading (for local-pixel models)
# ════════════════════════════════════════════════════════════════════════════════

def load_patches(
    patches_dir: str,
    csv_path: str,
    max_samples: int | None = None,
    band_indices: list[int] | None = None,
    also_load_s1: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load S2 (and optionally S1) patches from disk.

    Returns:
        X:        np.ndarray [N, C, 32, 32] float32, normalised to [0,1]
        y_labels: np.ndarray [N,] str  (crop name strings)
        filenames: list[str] for coordinate extraction if needed
    """
    patches_dir = Path(patches_dir)
    csv_path    = Path(csv_path)

    df = pd.read_csv(csv_path)
    log.info(f"CSV: {csv_path.name} ({len(df)} rows)")

    labels_map: dict[str, str] = {}
    for _, row in df.iterrows():
        tif_name    = str(row["filenameS2"]).replace(".mat", ".tif")
        target_code = int(row["target"])
        labels_map[tif_name] = config.CROP_LEGEND.get(target_code, f"Unknown_{target_code}")

    tiff_files = sorted(
        glob(str(patches_dir / "*.tif")) + glob(str(patches_dir / "*.tiff"))
    )
    tiff_files = [f for f in tiff_files if Path(f).name in labels_map]
    log.info(f"Matched {len(tiff_files)} tiff files to CSV")

    if not tiff_files:
        raise FileNotFoundError(f"No matching .tif files in {patches_dir}")

    if max_samples and len(tiff_files) > max_samples:
        rng       = np.random.default_rng(config.RANDOM_SEED)
        idxs      = rng.choice(len(tiff_files), max_samples, replace=False)
        tiff_files = [tiff_files[i] for i in sorted(idxs)]
        log.info(f"Subsampled to {max_samples}")

    patches:   list[np.ndarray] = []
    y_labels:  list[str]        = []
    filenames: list[str]        = []
    skipped = 0

    for tf in tqdm(tiff_files, desc=f"Loading {patches_dir.parent.name}"):
        fname = Path(tf).name
        label = labels_map.get(fname)
        if label is None:
            skipped += 1
            continue
        try:
            with rasterio.open(tf) as src:
                patch = src.read().astype(np.float32)   # (C, H, W)
            if band_indices is not None:
                patch = patch[band_indices]
            c, h, w = patch.shape
            if h != config.PATCH_SIZE or w != config.PATCH_SIZE:
                new = np.zeros((c, config.PATCH_SIZE, config.PATCH_SIZE), dtype=np.float32)
                new[:, :min(h, 32), :min(w, 32)] = patch[:, :min(h, 32), :min(w, 32)]
                patch = new
            patch = np.clip(patch / config.S2_SCALE_FACTOR, 0.0, 1.0)

            patches.append(patch)
            y_labels.append(label)
            filenames.append(tf)
        except Exception as e:
            log.warning(f"Failed {fname}: {e}")
            skipped += 1

    if skipped:
        log.warning(f"Skipped {skipped} patches")

    X = np.stack(patches)
    return X, np.array(y_labels), filenames


def load_fused_patches(
    s2_dir: str,
    csv_path: str,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load 14-band fused [S1_VV, S1_VH, S2_B01..B12] patches for UniverSat.
    S1 FIRST to match FUSED_WAVELENGTHS_UM in config.
    """
    s2_dir  = Path(s2_dir)
    s1_dir  = s2_dir.parent / "sentinel1_patches_tiff"
    df      = pd.read_csv(csv_path)

    if not s1_dir.exists():
        raise FileNotFoundError(f"S1 directory not found: {s1_dir}")

    labels_map: dict[str, str] = {}
    s1_map:     dict[str, str] = {}
    for _, row in df.iterrows():
        s2_name = str(row["filenameS2"]).replace(".mat", ".tif")
        s1_name = str(row.get("filenameS1", "")).replace(".mat", ".tif")
        code    = int(row["target"])
        labels_map[s2_name] = config.CROP_LEGEND.get(code, f"Unknown_{code}")
        s1_map[s2_name]     = s1_name

    s2_files = sorted(glob(str(s2_dir / "*.tif")) + glob(str(s2_dir / "*.tiff")))
    s2_files = [f for f in s2_files if Path(f).name in labels_map]

    if max_samples and len(s2_files) > max_samples:
        rng      = np.random.default_rng(config.RANDOM_SEED)
        s2_files = [s2_files[i] for i in sorted(rng.choice(len(s2_files), max_samples, replace=False))]

    patches: list[np.ndarray] = []
    labels:  list[str]        = []
    skipped = 0

    for tf in tqdm(s2_files, desc="Loading fused 14-band patches"):
        fname_s2 = Path(tf).name
        label    = labels_map.get(fname_s2)
        fname_s1 = s1_map.get(fname_s2, "")
        s1_path  = s1_dir / fname_s1

        if label is None or not s1_path.exists():
            skipped += 1
            continue
        try:
            with rasterio.open(tf) as s2, rasterio.open(s1_path) as s1:
                p2 = s2.read().astype(np.float32)    # (12, H, W)
                p1 = s1.read().astype(np.float32)    # (2,  H, W)

            def pad32(arr):
                c, h, w = arr.shape
                if h != 32 or w != 32:
                    out = np.zeros((c, 32, 32), dtype=np.float32)
                    out[:, :min(h,32), :min(w,32)] = arr[:, :min(h,32), :min(w,32)]
                    return out
                return arr

            p2 = pad32(p2)
            p1 = pad32(p1)
            p2 = np.clip(p2 / config.S2_SCALE_FACTOR, 0.0, 1.0)
            p1 = config.normalize_s1_band(p1)
            # S1 FIRST to match FUSED_WAVELENGTHS_UM
            fused = np.concatenate([p1, p2], axis=0)   # (14, 32, 32)
            patches.append(fused)
            labels.append(label)
        except Exception as e:
            log.warning(f"Failed fused {fname_s2}: {e}")
            skipped += 1

    if skipped:
        log.warning(f"Fused load: skipped {skipped}")
    if not patches:
        raise RuntimeError("No fused patches loaded!")

    return np.stack(patches), np.array(labels)


def extract_coords_from_tifs(patches_dir: str, csv_path: str, filenames: list[str]):
    """
    Extract (lon, lat, year) for each matched .tif file (for cloud GEE fetch).
    Returns list of (lon, lat, label, year).
    """
    df = pd.read_csv(csv_path)
    labels_map: dict[str, str] = {}
    for _, row in df.iterrows():
        tif_name    = str(row["filenameS2"]).replace(".mat", ".tif")
        target_code = int(row["target"])
        labels_map[tif_name] = config.CROP_LEGEND.get(target_code, f"Unknown_{target_code}")

    results = []
    for tf in tqdm(filenames or glob(os.path.join(patches_dir, "*.tif")),
                   desc="Extracting coordinates"):
        fname = Path(tf).name
        label = labels_map.get(fname, "Unknown")
        try:
            date_str = fname.split('_')[2]
            year     = int(date_str[:4])
        except Exception:
            year = 2022

        try:
            with rasterio.open(tf) as src:
                bounds = src.bounds
                lon_min, lat_min, lon_max, lat_max = transform_bounds(
                    src.crs, "EPSG:4326", *bounds
                )
                results.append(((lon_min + lon_max) / 2, (lat_min + lat_max) / 2, label, year))
        except Exception as e:
            log.warning(f"CRS error for {fname}: {e}")
    return results


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 2: Embedding Generation (per-route)
# ════════════════════════════════════════════════════════════════════════════════

def _run_dofa(X_patches: np.ndarray, wavelengths_um: list[float],
              embed_dim: int, y: np.ndarray, device: str):
    """Direct DOFA path (wavelength-conditioned ViT)."""
    from rs_embed.embedders.onthefly_dofa import (
        _load_dofa_model,
        _dofa_forward_tokens_and_pooled_batch,
    )
    dofa_model, _ = _load_dofa_model(variant="base", device=device)
    dofa_model.eval()

    wv = wavelengths_um
    if len(wv) != X_patches.shape[1]:
        log.warning(f"DOFA: wavelength count mismatch — truncating to {X_patches.shape[1]} bands")
        wv = wv[:X_patches.shape[1]]

    embeddings: list[np.ndarray] = []
    failed: list[int] = []

    for i in tqdm(range(len(X_patches)), desc="dofa"):
        try:
            patch_t   = torch.from_numpy(X_patches[i]).unsqueeze(0)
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
                log.warning(f"DOFA patch {i} failed: {e}")

    if failed:
        ok = np.ones(len(X_patches), dtype=bool)
        ok[failed] = False
        y = y[ok]

    return np.array(embeddings, dtype=np.float32), y


def _run_croma(X_patches: np.ndarray, embed_dim: int, y: np.ndarray, device: str):
    """Direct CROMA path loading via use_croma.py."""
    import sys
    from pathlib import Path
    from huggingface_hub import hf_hub_download
    
    # Add project root to path for use_croma.py import
    _croma_dir = Path(__file__).resolve().parent
    for _c in (_croma_dir, _croma_dir.parent):
        if (_c / "use_croma.py").exists():
            sys.path.insert(0, str(_c))
            break
    from use_croma import PretrainedCROMA
    
    # Download weights if not present
    try:
        ckpt_path = hf_hub_download(repo_id="antofuller/CROMA", filename="CROMA_base.pt")
    except Exception as e:
        log.error(f"Failed to download CROMA weights: {e}")
        raise e
    
    # Initialize CROMA
    croma_model = PretrainedCROMA(pretrained_path=ckpt_path, size='base', modality='optical', image_resolution=32)
    croma_model = croma_model.to(device)
    croma_model.eval()

    embeddings: list[np.ndarray] = []
    failed: list[int] = []

    for i in tqdm(range(len(X_patches)), desc="croma"):
        try:
            # CROMA expects input shape (B, C, H, W)
            patch_t = torch.from_numpy(X_patches[i]).unsqueeze(0).to(device)
            with torch.no_grad():
                out = croma_model(optical_images=patch_t)
                pooled = out['optical_GAP'].cpu().numpy()[0]
            embeddings.append(pooled)
        except Exception as e:
            failed.append(i)
            if len(failed) <= 5:
                log.warning(f"CROMA patch {i} failed: {e}")

    if failed:
        ok = np.ones(len(X_patches), dtype=bool)
        ok[failed] = False
        y = y[ok]

    return np.array(embeddings, dtype=np.float32), y


def _run_rs_embed_standard(model_id: str, X_patches: np.ndarray,
                            embed_dim: int, y: np.ndarray, device: str,
                            input_scale: float | None = None):
    """Standard rs-embed pooled path (prithvi, croma, agrifm,
    terramind, terrafm).

    `input_scale` multiplies the patch before it reaches the model. `load_patches`
    hands over reflectance in [0,1], but TerraMind and AgriFM standardise for raw
    Sentinel-2 DN; given [0,1] they quantise whole groups of distinct patches to
    one identical embedding (agrifm collapsed 77.6% of DACIA train, terramind
    25.8%). Scaling by S2_SCALE_FACTOR undoes the loader's own division. Set it
    per model in MODELS_CONFIG; models that are already 100% distinct must not
    get it. See config_v4.MODELS_CONFIG["terramind"] for the measurements."""
    from rs_embed.core.registry import get_embedder_cls
    from rs_embed.core.specs import PointBuffer, OutputSpec
    from rs_embed.providers.base import ProviderBase
    from rs_embed.providers import register_provider, has_provider

    # Register a dummy provider so rs-embed doesn't complain about no GEE backend
    if not has_provider("dummy"):
        class DummyProvider(ProviderBase):
            def fetch_array_chw(self, **kw):
                raise NotImplementedError
            def ensure_ready(self):
                pass
        register_provider("dummy", DummyProvider)

    embedder_cls = get_embedder_cls(model_id)
    embedder     = embedder_cls()
    output_spec  = OutputSpec.pooled()

    embeddings: list[np.ndarray] = []
    failed: list[int] = []
    shape_logged = False

    if input_scale:
        log.info(f"{model_id}: scaling patches by {input_scale} before embedding "
                 f"(model expects raw DN, not [0,1] reflectance)")

    for i in tqdm(range(len(X_patches)), desc=model_id):
        try:
            patch = X_patches[i].astype(np.float32)
            if input_scale:
                patch = patch * np.float32(input_scale)
            emb_obj = embedder.get_embedding(
                spatial=PointBuffer(lon=25.6, lat=45.6, buffer_m=config.SPATIAL_RES),
                temporal=None,
                sensor=None,
                output=output_spec,
                backend="dummy",
                device=device,
                input_chw=patch,
            )
            vec = np.array(emb_obj.data).flatten()
            if not shape_logged:
                log.info(f"{model_id}: embedding shape = {vec.shape}")
                shape_logged = True
            embeddings.append(vec)
        except Exception as e:
            failed.append(i)
            if len(failed) <= 5:
                log.warning(f"{model_id} patch {i} failed: {e}")

    if failed:
        ok = np.ones(len(X_patches), dtype=bool)
        ok[failed] = False
        y = y[ok]

    if not embeddings:
        raise RuntimeError(f"No embeddings produced for {model_id}!")

    return np.array(embeddings, dtype=np.float32), y


def _run_cloud(model_id: str, patches_dir: str, csv_path: str,
               max_samples: int | None, device: str):
    """
    Cloud GEE precomputed path (gse / tessera).
    Reads Lat/Lon from .tif metadata, fetches from GEE precomputed layers.
    """
    from rs_embed.core.registry import get_embedder_cls
    from rs_embed.core.specs import PointBuffer, OutputSpec, TemporalSpec
    import concurrent.futures

    canonical_id = config.resolve_model_id(model_id)
    log.info(f"Cloud fetch: {model_id} → canonical ID: {canonical_id}")

    embedder = get_embedder_cls(canonical_id)()

    # Build coordinate list from tif patches
    df = pd.read_csv(csv_path)
    labels_map: dict[str, str] = {}
    for _, row in df.iterrows():
        tif = str(row["filenameS2"]).replace(".mat", ".tif")
        labels_map[tif] = config.CROP_LEGEND.get(int(row["target"]), "Unknown")

    tiff_files = sorted(
        glob(os.path.join(patches_dir, "*.tif")) + glob(os.path.join(patches_dir, "*.tiff"))
    )
    tiff_files = [f for f in tiff_files if Path(f).name in labels_map]

    if max_samples and len(tiff_files) > max_samples:
        rng = np.random.default_rng(config.RANDOM_SEED)
        tiff_files = [tiff_files[i] for i in sorted(rng.choice(len(tiff_files), max_samples, replace=False))]

    coords_data = []
    for tf in tqdm(tiff_files, desc=f"Extracting coords for {model_id}"):
        fname = Path(tf).name
        label = labels_map.get(fname, "Unknown")
        try:
            date_str = fname.split('_')[2]
            year     = int(date_str[:4])
        except Exception:
            year = 2022
        try:
            with rasterio.open(tf) as src:
                b = src.bounds
                lon_min, lat_min, lon_max, lat_max = transform_bounds(src.crs, "EPSG:4326", *b)
                coords_data.append(((lon_min + lon_max) / 2, (lat_min + lat_max) / 2, label, year))
        except Exception as e:
            log.warning(f"CRS error {fname}: {e}")

    embeddings: list[np.ndarray] = []
    labels:     list[str]        = []
    failed = 0

    def _fetch_single(args):
        lon, lat, lbl, yr = args
        try:
            spatial  = PointBuffer(lon=lon, lat=lat,
                                   buffer_m=config.SPATIAL_RES * config.PATCH_SIZE / 2.0)
            temporal = TemporalSpec.year(yr)
            emb = embedder.get_embedding(
                spatial=spatial, temporal=temporal,
                output=OutputSpec.pooled(),
                backend="auto", sensor=None,   # precomputed models need backend='auto'
            )
            return (np.array(emb.data).flatten(), lbl, None)
        except Exception as e:
            return (None, None, (lon, lat, yr, str(e)))

    failed_msgs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(_fetch_single, c) for c in coords_data]
        for future in tqdm(futures, total=len(coords_data), desc=f"Fetching {model_id} from GEE (parallel)"):
            emb_vec, lbl, err = future.result()
            if err is not None:
                failed += 1
                if failed <= 5:
                    failed_msgs.append(err)
            else:
                embeddings.append(emb_vec)
                labels.append(lbl)

    for (lon, lat, yr, e_str) in failed_msgs:
        log.warning(f"{model_id} failed ({lon:.4f},{lat:.4f}) year={yr}: {e_str}")

    if not embeddings:
        raise RuntimeError(f"No embeddings fetched for {model_id}! Check GEE auth.")

    log.info(f"{model_id}: fetched {len(embeddings)}, failed {failed}")
    return np.array(embeddings, dtype=np.float32), np.array(labels)


def _run_universat(X_patches: np.ndarray, y: np.ndarray, device: str,
                   batch_size: int = 16):
    """
    torch.hub direct path for UniverSat.
    Input: [N, 14, 32, 32] fused S1+S2 patches (S1 FIRST).
    """
    hub_repo = config.MODELS_CONFIG["universat"]["hub_repo"]
    hub_name = config.MODELS_CONFIG["universat"]["hub_name"]   # "universat_b"

    log.info(f"Loading {hub_repo}/{hub_name} via torch.hub...")
    model = torch.hub.load(hub_repo, hub_name)
    model = model.to(device).eval()
    log.info("✅ UniverSat loaded.")

    embeddings: list[np.ndarray] = []
    n = len(X_patches)
    for start in tqdm(range(0, n, batch_size), desc="universat"):
        batch = torch.from_numpy(X_patches[start: start + batch_size]).to(device)
        
        # Our 14-band patch order is exactly [S1_VV, S1_VH, S2_B1..B12]
        custom_wl = ['VV', 'VH', 0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 
                     0.783, 0.842, 0.865, 0.945, 1.610, 2.190]
        
        with torch.no_grad():
            features, _ = model.encode(
                {"fused": batch},
                wavelengths={"fused": custom_wl},
                input_res={"fused": 10},
                patch_size=320,  # 32px * 10m/px = 320m physical patch size
            )
            # features is [B, N, D]
            emb = features.mean(dim=1)  # mean-pool over tokens
            
        embeddings.append(emb.float().cpu().numpy())

    return np.concatenate(embeddings, axis=0).astype(np.float32), y


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 3: Label Encoding Helpers
# ════════════════════════════════════════════════════════════════════════════════

def encode_labels(y_str: np.ndarray, class_names: list[str]) -> np.ndarray:
    lbl_to_idx = {n: i for i, n in enumerate(class_names)}
    return np.array([lbl_to_idx.get(l, -1) for l in y_str], dtype=np.int64)


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 4: Main
# ════════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Generate DACIA5 FM Embeddings (v5 — Master)")
    parser.add_argument(
        "--models", nargs="+",
        default=["prithvi"],
        help="Model IDs to run. "
             "Standard: prithvi dofa croma agrifm terramind terrafm. "
             "Cloud:    gse tessera. "
             "Hub:      universat."
    )
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit patches per split (for quick smoke tests)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size for UniverSat forward pass (default: 16)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip models whose {model_id}_train_X.npy already exists")
    parser.add_argument("--train-only", action="store_true",
                        help="Skip test set generation")
    args = parser.parse_args()

    config.set_seed()
    t_run = time.time()

    log.info("=" * 60)
    log.info(f"DACIA5 FM Embedding Generation v5 | Run ID: {RUN_ID}")
    log.info(f"Models : {args.models}")
    log.info(f"Resume : {args.resume}")
    log.info(f"NAS dir: {config.EMBEDDINGS_DIR}")
    log.info("=" * 60)

    # ── Sanity check paths ────────────────────────────────────────────────────
    if not config.EMBEDDINGS_DIR.exists():
        log.error(f"Embeddings dir missing: {config.EMBEDDINGS_DIR}")
        if os.name != 'nt':
            log.error("Check NAS mount: ls /home/priyanka/nas/")
        sys.exit(1)

    for label, path in [("Train S2", config.TRAIN_S2_DIR),
                         ("Test S2",  config.TEST_S2_DIR),
                         ("Train CSV", config.TRAIN_CSV),
                         ("Test CSV",  config.TEST_CSV)]:
        ok = os.path.exists(path)
        log.info(f"  {'OK' if ok else 'MISSING'} {label}: {path}")
        if not ok:
            log.error(f"Required path missing: {path}")
            sys.exit(1)

    # ── Auto-detect device ────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Device : {device}")

    # ── Master metadata accumulator ───────────────────────────────────────────
    master_meta: dict = {
        "run_id":  RUN_ID,
        "dataset": "AI4AGRI_DACIA5",
        "problem": "problem1_crop_classification",
        "device":  device,
        "models":  {},
    }

    # ── Collect all labels for class_names.json ────────────────────────────────
    # Load the union of all labels once (needed for consistent class_names.json)
    log.info("Building global class name list from CSVs...")
    all_labels: set[str] = set()
    for csv_path in [config.TRAIN_CSV, config.TEST_CSV]:
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            code = int(row["target"])
            all_labels.add(config.CROP_LEGEND.get(code, f"Unknown_{code}"))
    class_names = sorted(all_labels)
    log.info(f"Global class names ({len(class_names)}): {class_names}")

    # Save shared class_names.json once in the base dir
    class_names_json = config.EMBEDDINGS_DIR / "class_names.json"
    with open(class_names_json, "w") as f:
        json.dump(class_names, f, indent=2)

    # ── Per-model embedding loop ──────────────────────────────────────────────
    for model_id in args.models:
        canonical_id = config.resolve_model_id(model_id)  # resolve aliases
        if canonical_id != model_id:
            log.info(f"Alias resolved: {model_id} → {canonical_id}")

        emb_dir = config.get_model_emb_dir(canonical_id)
        train_X_path  = emb_dir / f"{canonical_id}_train_X.npy"
        train_y_path  = emb_dir / f"{canonical_id}_train_labels_y.npy"
        test_X_path   = emb_dir / f"{canonical_id}_test_X.npy"
        test_y_path   = emb_dir / f"{canonical_id}_test_labels_y.npy"

        # ── Resume check ──────────────────────────────────────────────────────
        if args.resume and train_X_path.exists() and (args.train_only or test_X_path.exists()):
            log.info(f"[SKIP] {canonical_id} — embeddings exist (--resume)")
            master_meta["models"][canonical_id] = {"status": "skipped_resume"}
            continue

        mcfg         = config.MODELS_CONFIG.get(canonical_id, {})
        route        = mcfg.get("route", "rs_embed_standard")
        band_indices = mcfg.get("band_indices", config.DEFAULT_BAND_INDICES)
        embed_dim    = mcfg.get("embed_dim",    config.DEFAULT_EMBED_DIM)
        wavelengths  = mcfg.get("wavelengths_um", None)

        log.info(f"\n{'='*55}")
        log.info(f"  [{args.models.index(model_id)+1}/{len(args.models)}] "
                 f"{canonical_id.upper()} | route={route} | dim={embed_dim}")
        log.info(f"{'='*55}")

        t_model = time.time()

        try:
            # ────────────────────────────────────────────────────────────────
            # ROUTE A: Cloud GEE precomputed (gse, tessera)
            # ────────────────────────────────────────────────────────────────
            if route == "rs_embed_cloud" or canonical_id in CLOUD_MODELS:
                X_emb_tr, y_tr_str = _run_cloud(
                    canonical_id, config.TRAIN_S2_DIR, config.TRAIN_CSV,
                    args.max_samples, device
                )
                y_emb_tr = encode_labels(y_tr_str, class_names)
                np.save(train_X_path, X_emb_tr)
                np.save(train_y_path, y_emb_tr)
                log.info(f"Saved {train_X_path.name} {X_emb_tr.shape}")

                if not args.train_only:
                    max_test = args.max_samples // 4 if args.max_samples else None
                    X_emb_te, y_te_str = _run_cloud(
                        canonical_id, config.TEST_S2_DIR, config.TEST_CSV,
                        max_test, device
                    )
                    y_emb_te = encode_labels(y_te_str, class_names)
                    np.save(test_X_path, X_emb_te)
                    np.save(test_y_path, y_emb_te)
                    log.info(f"Saved {test_X_path.name} {X_emb_te.shape}")

            # ────────────────────────────────────────────────────────────────
            # ROUTE B: torch.hub (universat)
            # ────────────────────────────────────────────────────────────────
            elif route == "torch_hub" or canonical_id in TORCH_HUB_MODELS:
                log.info("Loading fused 14-band TRAIN patches (S1-first)...")
                X_train14, y_tr_str = load_fused_patches(
                    config.TRAIN_S2_DIR, config.TRAIN_CSV, args.max_samples
                )
                X_emb_tr, y_emb_tr_str = _run_universat(
                    X_train14, y_tr_str, device, args.batch_size
                )
                y_emb_tr = encode_labels(y_emb_tr_str, class_names)
                np.save(train_X_path, X_emb_tr)
                np.save(train_y_path, y_emb_tr)
                log.info(f"Saved {train_X_path.name} {X_emb_tr.shape}")

                if not args.train_only:
                    max_test = args.max_samples // 4 if args.max_samples else None
                    log.info("Loading fused 14-band TEST patches...")
                    X_test14, y_te_str = load_fused_patches(
                        config.TEST_S2_DIR, config.TEST_CSV, max_test
                    )
                    X_emb_te, y_emb_te_str = _run_universat(
                        X_test14, y_te_str, device, args.batch_size
                    )
                    y_emb_te = encode_labels(y_emb_te_str, class_names)
                    np.save(test_X_path, X_emb_te)
                    np.save(test_y_path, y_emb_te)
                    log.info(f"Saved {test_X_path.name} {X_emb_te.shape}")

            # ────────────────────────────────────────────────────────────────
            # ROUTE C: DOFA direct (wavelength-conditioned)
            # ────────────────────────────────────────────────────────────────
            elif route == "rs_embed_dofa" or canonical_id in DOFA_MODELS:
                wv = wavelengths or config.S2_WAVELENGTHS_UM
                log.info("Loading TRAIN patches for DOFA...")
                X_train, y_tr_str, _ = load_patches(
                    config.TRAIN_S2_DIR, config.TRAIN_CSV, args.max_samples, band_indices
                )
                y_tr_idx = encode_labels(y_tr_str, class_names)
                X_emb_tr, y_emb_tr = _run_dofa(X_train, wv, embed_dim, y_tr_idx, device)
                np.save(train_X_path, X_emb_tr)
                np.save(train_y_path, y_emb_tr)
                log.info(f"Saved {train_X_path.name} {X_emb_tr.shape}")

                if not args.train_only:
                    max_test = args.max_samples // 4 if args.max_samples else None
                    log.info("Loading TEST patches for DOFA...")
                    X_test, y_te_str, _ = load_patches(
                        config.TEST_S2_DIR, config.TEST_CSV, max_test, band_indices
                    )
                    y_te_idx = encode_labels(y_te_str, class_names)
                    X_emb_te, y_emb_te = _run_dofa(X_test, wv, embed_dim, y_te_idx, device)
                    np.save(test_X_path, X_emb_te)
                    np.save(test_y_path, y_emb_te)
                    log.info(f"Saved {test_X_path.name} {X_emb_te.shape}")

            # ────────────────────────────────────────────────────────────────
            # ROUTE D: Direct CROMA bypass (loads use_croma.py)
            # ────────────────────────────────────────────────────────────────
            elif route == "direct_croma" or canonical_id == "croma":
                log.info("Loading TRAIN patches for CROMA...")
                X_train, y_tr_str, _ = load_patches(
                    config.TRAIN_S2_DIR, config.TRAIN_CSV, args.max_samples, band_indices
                )
                y_tr_idx = encode_labels(y_tr_str, class_names)
                X_emb_tr, y_emb_tr = _run_croma(X_train, embed_dim, y_tr_idx, device)
                np.save(train_X_path, X_emb_tr)
                np.save(train_y_path, y_emb_tr)
                log.info(f"Saved {train_X_path.name} {X_emb_tr.shape}")

                if not args.train_only:
                    max_test = args.max_samples // 4 if args.max_samples else None
                    log.info("Loading TEST patches for CROMA...")
                    X_test, y_te_str, _ = load_patches(
                        config.TEST_S2_DIR, config.TEST_CSV, max_test, band_indices
                    )
                    y_te_idx = encode_labels(y_te_str, class_names)
                    X_emb_te, y_emb_te = _run_croma(X_test, embed_dim, y_te_idx, device)
                    np.save(test_X_path, X_emb_te)
                    np.save(test_y_path, y_emb_te)
                    log.info(f"Saved {test_X_path.name} {X_emb_te.shape}")

            # ────────────────────────────────────────────────────────────────
            # ROUTE E: Standard rs-embed (prithvi, agrifm,
            #          terramind, terrafm)
            # ────────────────────────────────────────────────────────────────
            else:
                log.info(f"Loading TRAIN patches (bands={band_indices})...")
                X_train, y_tr_str, _ = load_patches(
                    config.TRAIN_S2_DIR, config.TRAIN_CSV, args.max_samples, band_indices
                )
                y_tr_idx = encode_labels(y_tr_str, class_names)
                X_emb_tr, y_emb_tr = _run_rs_embed_standard(
                    canonical_id, X_train, embed_dim, y_tr_idx, device,
                    input_scale=mcfg.get("input_scale")
                )
                np.save(train_X_path, X_emb_tr)
                np.save(train_y_path, y_emb_tr)
                log.info(f"Saved {train_X_path.name} {X_emb_tr.shape}")

                if not args.train_only:
                    max_test = args.max_samples // 4 if args.max_samples else None
                    log.info(f"Loading TEST patches (bands={band_indices})...")
                    X_test, y_te_str, _ = load_patches(
                        config.TEST_S2_DIR, config.TEST_CSV, max_test, band_indices
                    )
                    y_te_idx = encode_labels(y_te_str, class_names)
                    X_emb_te, y_emb_te = _run_rs_embed_standard(
                        canonical_id, X_test, embed_dim, y_te_idx, device,
                        input_scale=mcfg.get("input_scale")
                    )
                    np.save(test_X_path, X_emb_te)
                    np.save(test_y_path, y_emb_te)
                    log.info(f"Saved {test_X_path.name} {X_emb_te.shape}")

            # ── Per-model metadata ─────────────────────────────────────────
            elapsed_model = time.time() - t_model
            meta = {
                "model_id":    canonical_id,
                "route":       route,
                "run_id":      RUN_ID,
                "embed_dim":   int(X_emb_tr.shape[1]),
                "n_train":     int(X_emb_tr.shape[0]),
                "n_test":      int(X_emb_te.shape[0]) if not args.train_only else 0,
                "band_indices": band_indices,
                "device":      device,
                "elapsed_s":   round(elapsed_model, 2),
                "ms_per_sample": round(elapsed_model / max(len(X_emb_tr), 1) * 1000, 2),
            }
            with open(emb_dir / f"{canonical_id}_metadata.json", "w") as f:
                json.dump(meta, f, indent=2)

            master_meta["models"][canonical_id] = {
                "status":    "ok",
                "embed_dim": meta["embed_dim"],
                "n_train":   meta["n_train"],
                "n_test":    meta["n_test"],
                "elapsed_s": meta["elapsed_s"],
            }
            log.info(f"✅ {canonical_id.upper()} done in {elapsed_model:.1f}s "
                     f"({meta['ms_per_sample']:.1f} ms/sample)")

        except Exception as e:
            log.error(f"❌ FAILED {canonical_id}: {e}")
            traceback.print_exc()
            master_meta["models"][canonical_id] = {"status": "error", "error": str(e)}

    # ── Master metadata ────────────────────────────────────────────────────────
    master_meta["total_time_s"] = round(time.time() - t_run, 2)
    with open(config.EMBEDDINGS_DIR / "metadata_v5.json", "w") as f:
        json.dump(master_meta, f, indent=2)

    log.info(f"\n{'='*60}")
    log.info(f"Done. Total time: {master_meta['total_time_s']:.1f}s")
    log.info(f"Embeddings: {config.EMBEDDINGS_DIR}")
    log.info(f"Models summary:")
    for m, info in master_meta["models"].items():
        status = info.get("status", "?")
        if status == "ok":
            log.info(f"  ✅ {m:<16} dim={info['embed_dim']}  "
                     f"train={info['n_train']}  test={info['n_test']}  "
                     f"{info['elapsed_s']:.1f}s")
        elif status == "skipped_resume":
            log.info(f"  ⏭️  {m:<16} (skipped — already exists)")
        else:
            log.info(f"  ❌ {m:<16} {info.get('error', '')}")
    log.info("="*60)


if __name__ == "__main__":
    main()
