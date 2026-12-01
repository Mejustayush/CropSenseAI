#!/usr/bin/env python3
"""
01b_generate_precomputed_embeddings.py
--------------------------------------
Fetches precomputed embeddings (AlphaEarth/GSE, Tessera) from the cloud
using rs-embed. Does NOT feed raw pixels — instead reads geospatial bounds
(Lat/Lon) from the local DACIA5 .tif patches via rasterio, then asks
rs-embed to fetch the corresponding precomputed features.

FIXES applied (2026-06-26):
  - BUG 1: Label files were overwritten per-model inside the loop.
           Now saves {model_id}_train_labels_y.npy per model (isolated).
  - BUG 2: Shared class_names.json now built from full union BEFORE the loop.
  - BUG 3: NAS directory existence checked before starting.
  - FEAT : Timestamped log file (RUN_ID) to prevent overwriting.
  - FEAT : Per-model output subdirectory via config.get_model_emb_dir(model_id).

Model IDs:
  "gse"     → AlphaEarth (Google DeepMind), 64-dim annual embeddings
  "tessera" → Tessera (Cambridge), 128-dim temporal S1/S2 embeddings
  Legacy: "gse_annual" still works (alias → "gse" in catalog)

Usage:
    python 01b_generate_precomputed_embeddings.py --models gse tessera
    python 01b_generate_precomputed_embeddings.py --models gse
"""
import os
import sys
import argparse
import time
import logging
import json
from pathlib import Path
from glob import glob
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm
import rasterio
from rasterio.warp import transform_bounds

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

from rs_embed.core.registry import get_embedder_cls
from rs_embed.core.specs import PointBuffer, OutputSpec, TemporalSpec

# ── Run ID & Logging ───────────────────────────────────────────────────────────
RUN_ID   = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = config.LOGS_DIR / f"01b_precomputed_embeddings_{RUN_ID}.log"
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


def extract_patch_coordinates(patches_dir: str, csv_path: str):
    """
    Returns a list of tuples: (lon, lat, label, year) for each valid .tif
    patch listed in the CSV.
    """
    df = pd.read_csv(csv_path)

    labels_map = {}
    for _, row in df.iterrows():
        tif_name    = str(row["filenameS2"]).replace(".mat", ".tif")
        target_code = int(row["target"])
        labels_map[tif_name] = config.CROP_LEGEND.get(target_code, f"Unknown_{target_code}")

    tiff_files = sorted(
        glob(os.path.join(patches_dir, "*.tif")) +
        glob(os.path.join(patches_dir, "*.tiff"))
    )

    coords_labels_years = []
    skipped = 0

    for tf in tqdm(tiff_files, desc=f"Extracting coords from {Path(patches_dir).name}"):
        fname = Path(tf).name
        label = labels_map.get(fname)
        if label is None:
            skipped += 1
            continue

        # Parse year from filename: e.g. S2_patch_20200218_101_1.tif → 2020
        try:
            date_str   = fname.split('_')[2]
            patch_year = int(date_str[:4])
        except Exception:
            patch_year = 2022  # fallback

        try:
            with rasterio.open(tf) as src:
                bounds = src.bounds
                lon_min, lat_min, lon_max, lat_max = transform_bounds(
                    src.crs, "EPSG:4326", *bounds
                )
                lon = (lon_min + lon_max) / 2.0
                lat = (lat_min + lat_max) / 2.0
                coords_labels_years.append((lon, lat, label, patch_year))
        except Exception as e:
            log.warning(f"CRS read failed for {fname}: {e}")
            skipped += 1

    if skipped > 0:
        log.warning(f"Skipped {skipped} files (no label match or CRS error).")

    return coords_labels_years


def fetch_precomputed(model_id: str, coords_labels_years: list, embedder):
    """
    Fetches precomputed embeddings for the list of (lon, lat, label, year).
    Returns (X: np.ndarray [N, D], labels: list[str]).
    """
    embeddings = []
    labels     = []
    failed     = 0
    failed_examples = []

    for lon, lat, label, year in tqdm(coords_labels_years, desc=f"Fetching {model_id}"):
        try:
            # Buffer size: SPATIAL_RES * PATCH_SIZE / 2 = 10 * 32 / 2 = 160 m
            spatial_spec  = PointBuffer(
                lon=lon, lat=lat,
                buffer_m=config.SPATIAL_RES * config.PATCH_SIZE / 2.0
            )
            temporal_spec = TemporalSpec.year(year)

            emb_obj = embedder.get_embedding(
                spatial=spatial_spec,
                temporal=temporal_spec,
                output=OutputSpec.pooled(),
                backend="auto",       # precomputed models need backend='auto'
                sensor=None,
            )
            emb = np.array(emb_obj.data).flatten()
            embeddings.append(emb)
            labels.append(label)
        except Exception as e:
            failed += 1
            if failed <= 10:
                failed_examples.append(f"({lon:.4f}, {lat:.4f}) year={year}: {e}")

    if failed_examples:
        log.warning(f"{model_id} — first {len(failed_examples)} failures:")
        for ex in failed_examples:
            log.warning(f"  {ex}")

    log.info(f"{model_id}: fetched {len(embeddings)} | failed {failed}")

    if not embeddings:
        raise RuntimeError(f"No embeddings fetched for {model_id}! "
                           f"Check GEE authentication and backend connectivity.")

    return np.array(embeddings, dtype=np.float32), labels


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Precomputed Embeddings (AlphaEarth/GSE, Tessera)"
    )
    parser.add_argument(
        "--models", nargs="+", default=["gse", "tessera"],
        help='Precomputed FM IDs to fetch. Use "gse" (canonical) or "gse_annual" (legacy alias).'
    )
    args = parser.parse_args()

    # Resolve legacy aliases (gse_annual → gse)
    resolved_models = []
    for m in args.models:
        canonical = config.resolve_model_id(m)
        if canonical != m:
            log.info(f"Resolving alias: {m} → {canonical}")
        resolved_models.append(canonical)

    config.set_seed()
    t_total = time.time()

    log.info("=" * 60)
    log.info(f"Precomputed Embedding Extraction | Run ID: {RUN_ID}")
    log.info(f"Models: {resolved_models}")
    log.info("=" * 60)

    # ── Step 1: Check NAS/output directory ────────────────────────────────────
    if not config.EMBEDDINGS_DIR.exists():
        log.error(f"Embeddings base dir does not exist: {config.EMBEDDINGS_DIR}")
        log.error("Check that NAS is mounted. Run: ls /home/priyanka/nas/")
        sys.exit(1)
    log.info(f"Output base dir: {config.EMBEDDINGS_DIR}")

    # ── Step 2: Extract coordinates from .tif patches ─────────────────────────
    log.info("Extracting coordinates from TRAIN patches...")
    train_data = extract_patch_coordinates(config.TRAIN_S2_DIR, config.TRAIN_CSV)

    log.info("Extracting coordinates from TEST patches...")
    test_data  = extract_patch_coordinates(config.TEST_S2_DIR,  config.TEST_CSV)

    if not train_data:
        log.error("No train coordinates extracted! Check TRAIN_S2_DIR and TRAIN_CSV paths.")
        sys.exit(1)

    # ── Step 3: Build unified class mapping (union of all labels) ─────────────
    # Build ONCE before the per-model loop so it is consistent across all models.
    all_labels  = ([l for _, _, l, _ in train_data] +
                   [l for _, _, l, _ in test_data])
    class_names = sorted(list(set(all_labels)))
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    log.info(f"Total unique classes: {len(class_names)} → {class_names}")

    # Save shared class_names.json to the base embeddings dir
    class_names_path = config.EMBEDDINGS_DIR / "class_names.json"
    with open(class_names_path, "w") as f:
        json.dump(class_names, f, indent=2)
    log.info(f"Saved: {class_names_path}")

    # ── Step 4: Per-model embedding extraction ─────────────────────────────────
    for model_id in resolved_models:
        log.info(f"\n{'='*55}")
        log.info(f"  Model: {model_id.upper()}")
        log.info(f"{'='*55}")

        # Each model gets its own subdirectory to prevent label file collisions
        emb_dir = config.get_model_emb_dir(model_id)
        log.info(f"  Output dir: {emb_dir}")

        try:
            # Load embedder
            log.info(f"  Initializing {model_id} embedder...")
            embedder_cls = get_embedder_cls(model_id)
            embedder     = embedder_cls()

            # --- TRAIN ---
            X_train, y_train_labels = fetch_precomputed(model_id, train_data, embedder)
            y_train_idx = np.array([label_to_idx[l] for l in y_train_labels], dtype=np.int64)

            train_X_path = emb_dir / f"{model_id}_train_X.npy"
            train_y_path = emb_dir / f"{model_id}_train_labels_y.npy"  # per-model label file!
            np.save(train_X_path, X_train)
            np.save(train_y_path, y_train_idx)
            log.info(f"  Saved train: {train_X_path.name} {X_train.shape}")
            log.info(f"  Saved train labels: {train_y_path.name}")

            # --- TEST ---
            X_test, y_test_labels = fetch_precomputed(model_id, test_data, embedder)
            y_test_idx = np.array([label_to_idx[l] for l in y_test_labels], dtype=np.int64)

            test_X_path = emb_dir / f"{model_id}_test_X.npy"
            test_y_path = emb_dir / f"{model_id}_test_labels_y.npy"   # per-model label file!
            np.save(test_X_path, X_test)
            np.save(test_y_path, y_test_idx)
            log.info(f"  Saved test:  {test_X_path.name} {X_test.shape}")
            log.info(f"  Saved test labels: {test_y_path.name}")

            # Per-model metadata
            meta = {
                "model_id":      model_id,
                "run_id":        RUN_ID,
                "train_shape":   list(X_train.shape),
                "test_shape":    list(X_test.shape),
                "embed_dim":     int(X_train.shape[1]),
                "n_train":       int(X_train.shape[0]),
                "n_test":        int(X_test.shape[0]),
                "n_classes":     len(class_names),
                "class_names":   class_names,
                "route":         "rs_embed_cloud_gee",
            }
            with open(emb_dir / f"{model_id}_metadata.json", "w") as f:
                json.dump(meta, f, indent=2)

        except Exception as e:
            log.error(f"  FAILED {model_id}: {e}")
            import traceback
            traceback.print_exc()
            continue

    elapsed = time.time() - t_total
    log.info(f"\nDone. Total time: {elapsed:.1f}s")
    log.info(f"All embeddings saved to: {config.EMBEDDINGS_DIR}/{{model_id}}/")


if __name__ == "__main__":
    main()
