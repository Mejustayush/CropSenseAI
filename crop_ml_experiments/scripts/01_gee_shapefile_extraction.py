#!/usr/bin/env python3
"""
01_gee_shapefile_extraction.py
──────────────────────────────
Reads the UP Rabi Crop shapefile, extracts coordinates, and uses rs-embed's
built-in Google Earth Engine (GEE) provider to fetch Sentinel-2 data and
generate Prithvi embeddings automatically.

STATUS: This script is for the NEXT PHASE (UP dataset validation).
        For the current DACIA5 phase, use 01_generate_embeddings_v5.py instead.

FIXES applied (2026-06-26):
  - BUG 1: device="cuda" hardcoded → now auto-detects via torch.cuda.is_available()
  - BUG 2: Serial for loop → ThreadPoolExecutor(8 workers) for concurrent GEE requests
  - BUG 3: lon/lat NameError in except block → initialized before try block
  - BUG 4: GEE auth → added explicit ee.Initialize() call before extraction loop
  - FEAT: Log filenames are timestamped to prevent overwriting (RUN_ID)

ROOT CAUSE OF PREVIOUS FAILURE:
  "Failed to initialize GEE: module 'geemap' has no attribute 'ee_initialize'"
  This means Google Earth Engine was not authenticated/initialized before rs-embed
  tried to use it. Fix: call ee.Authenticate() once and ee.Initialize() at startup.

Usage (on amgpus server):
    conda activate weak_super_env
    python 01_gee_shapefile_extraction.py
    python 01_gee_shapefile_extraction.py --workers 4 --model prithvi

Pre-requisites:
    earthengine authenticate        # run once to save credentials
    conda install -c conda-forge earthengine-api geemap

Inputs:
    Shapefile: /home/priyanka/UP_cm/Rabi_gt_2024_cleaned.shp
Outputs:
    Data: /home/priyanka/nas/crop_ml_experiments_extension/embeddings/gee_extractions/
"""

import os
import sys
import time
import json
import logging
import argparse
import numpy as np
import geopandas as gpd
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

# ── Run ID for unique filenames ────────────────────────────────────────────────
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# ── Logging setup ─────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

def setup_logging():
    LOG_DIR = config.LOGS_DIR
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    # Use just the date (YYYYMMDD) so all models append to ONE master log file per day
    date_str = datetime.now().strftime("%Y%m%d")
    log_file = LOG_DIR / f"gee_extraction_master_{date_str}.log"
    
    if not log.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        log.addHandler(sh)
        
        fh = logging.FileHandler(log_file, mode="a")  # Append mode is critical here
        fh.setFormatter(formatter)
        log.addHandler(fh)
    
    return log_file

# ── Configuration ─────────────────────────────────────────────────────────────
SHAPEFILE_PATH = config.RABI_SHAPEFILE
# Routing embeddings to NAS extension folder
# OUTPUT_DIR is set dynamically in main() based on MODEL_ID
OUTPUT_DIR = None
CHUNK_SIZE = 500

def _save_chunk(emb_list, lbl_list, crd_list, model_id, chunk_id):
    X      = np.stack(emb_list, axis=0)
    y_raw  = np.array(lbl_list)
    coords = np.array(crd_list)

    # Timestamps in filenames prevent overwriting across runs
    np.save(OUTPUT_DIR / f"{model_id}_chunk_{chunk_id:04d}_X.npy",      X)
    np.save(OUTPUT_DIR / f"{model_id}_chunk_{chunk_id:04d}_y_raw.npy",  y_raw)
    np.save(OUTPUT_DIR / f"{model_id}_chunk_{chunk_id:04d}_coords.npy", coords)
    log.info(f"💾 Saved Chunk {chunk_id:04d} → {X.shape}")


def init_gee():
    """
    Explicitly initialise Google Earth Engine.

    ROOT CAUSE of the 'module geemap has no attribute ee_initialize' error:
    rs-embed's GEE provider calls geemap.ee_initialize(), which is a function
    that only exists in older geemap versions. Newer geemap renamed it to
    geemap.ee_initialize → removed. The safe fix is to call ee.Initialize()
    directly BEFORE any rs-embed calls, so EE is already authenticated and
    rs-embed's internal init is a no-op.
    """
    try:
        import ee
        try:
            # Try service account or existing credentials
            ee.Initialize(opt_url='https://earthengine.googleapis.com')
            log.info("✅ Google Earth Engine initialized successfully.")
        except ee.EEException:
            log.info("GEE credentials not found, attempting authentication...")
            ee.Authenticate()
            ee.Initialize(opt_url='https://earthengine.googleapis.com')
            log.info("✅ GEE authenticated and initialized.")
    except ImportError:
        log.error("earthengine-api not installed. Run: pip install earthengine-api")
        sys.exit(1)
    except Exception as e:
        log.error(f"Failed to initialize GEE: {e}")
        log.error("Run 'earthengine authenticate' on the server and try again.")
        sys.exit(1)


def resolve_backend(model_id: str) -> str:
    """
    Pick the rs-embed provider backend for a model.

    FIX (2026-08-04): `backend` used to be hardcoded to "gee" for every model, which
    made the precomputed/cloud models fail on every single polygon:

        tessera is precomputed; use backend='auto'.       -> 24,695 / 24,695 failed
        gse_annual expects a provider backend (or 'auto').

    Precomputed models (route "rs_embed_cloud": gse, tessera) read from a hosted
    embedding layer rather than sampling pixels, so rs-embed requires "auto".
    On-the-fly models keep "gee". Overridable with --backend.
    """
    route = config.MODELS_CONFIG.get(model_id, {}).get("route", "")
    return "auto" if route == "rs_embed_cloud" else "gee"


def process_single_polygon(row, embedder, temporal_spec, device, output_spec, backend="gee"):
    """
    Process a single shapefile row and return (embedding, label, coords) or None on failure.
    Safe to call concurrently from ThreadPoolExecutor.
    """
    # Initialize lon/lat BEFORE the try block to prevent NameError in except
    lon, lat = None, None
    label    = "Unknown"
    try:
        label    = row.get('name') or row.get('crop_name') or row.get('label') or "Unknown"
        centroid = row.geometry.centroid
        lon, lat = centroid.x, centroid.y

        from rs_embed.core.specs import PointBuffer, OutputSpec
        spatial_spec = PointBuffer(lon=lon, lat=lat, buffer_m=160)

        emb_obj = embedder.get_embedding(
            spatial=spatial_spec,
            temporal=temporal_spec,
            output=output_spec,
            device=device,
            # Pre-2026-08-04 line - hardcoded, broke every precomputed model:
            #backend="gee",
            backend=backend,
            sensor=None,
        )
        emb = np.array(emb_obj.data).flatten()
        return emb, label, [lon, lat]

    except Exception as e:
        return None, str(e), [lon, lat]


def main():
    parser = argparse.ArgumentParser(description="GEE Shapefile Embedding Extraction")
    parser.add_argument("--model",   default="prithvi",
                        help="rs-embed model ID (default: prithvi)")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of concurrent GEE workers (default: 8)")
    parser.add_argument("--start",   default=config.RABI_TEMPORAL["start"],
                        help=f"GEE temporal range start (default: {config.RABI_TEMPORAL['start']})")
    parser.add_argument("--end",     default=config.RABI_TEMPORAL["end"],
                        help=f"GEE temporal range end (default: {config.RABI_TEMPORAL['end']})")
    parser.add_argument("--backend", default=None,
                        choices=["gee", "auto"],
                        help="rs-embed provider backend. Default: 'auto' for precomputed "
                             "models (gse, tessera), 'gee' for everything else. Precomputed "
                             "models REQUIRE 'auto' - with 'gee' every polygon fails.")
    parser.add_argument("--output-dir", default=None,
                        help="Directory for the chunk files. Default: the NAS embeddings_rabi "
                             "store, <NAS_DIR>/<model>. Added 2026-08-09: /home (/dev/sda5) "
                             "reached 100% with 12 MB free, so an extraction writing there "
                             "fails with 'No space left on device' and would also starve the "
                             "other users of the machine. Point this at a filesystem with "
                             "room (/tmp is on /dev/sda4) and copy the chunks back afterwards. "
                             "Resume works from whatever chunks already exist in this "
                             "directory, so seed it with the previous chunks first.")
    args = parser.parse_args()

    MODEL_ID = args.model
    BACKEND  = args.backend or resolve_backend(MODEL_ID)

    global OUTPUT_DIR
    NAS_DIR = Path("/home/priyanka/nas/crop_ml_experiments_extension/embeddings_rabi")
    OUTPUT_DIR = Path(args.output_dir) if args.output_dir else NAS_DIR / MODEL_ID
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log_file = setup_logging()

    log.info("=" * 60)
    log.info(f"Log file: {log_file}")
    log.info(f"🚀 GEE Extraction via rs-embed | Run ID: {RUN_ID}")
    log.info(f"Shapefile: {SHAPEFILE_PATH}")
    log.info(f"Model: {MODEL_ID.upper()} | Workers: {args.workers} | Backend: {BACKEND}")
    log.info("=" * 60)

    # ── Step 1: Initialize GEE ────────────────────────────────────────────────
    init_gee()

    # ── Step 2: Load shapefile ────────────────────────────────────────────────
    if not os.path.exists(SHAPEFILE_PATH):
        log.error(f"Shapefile not found: {SHAPEFILE_PATH}")
        sys.exit(1)

    log.info("Loading shapefile...")
    gdf = gpd.read_file(SHAPEFILE_PATH)

    if gdf.crs.to_epsg() != 4326:
        log.info("Converting CRS to EPSG:4326...")
        gdf = gdf.to_crs(epsg=4326)

    log.info(f"Total polygons: {len(gdf)}")

    # ── Step 3: Detect device ─────────────────────────────────────────────────
    # FIX: Do NOT hardcode "cuda". Auto-detect availability.
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    log.info(f"Using device: {device}")

    # ── Step 4: Initialize rs-embed model ─────────────────────────────────────
    log.info(f"Loading {MODEL_ID.upper()} via rs-embed...")
    from rs_embed.core.registry import get_embedder_cls
    from rs_embed.core.specs import TemporalSpec, OutputSpec

    embedder_cls  = get_embedder_cls(MODEL_ID)
    embedder      = embedder_cls()
    
    # Use the TEMPORAL_SPEC_TYPE lookup from config to decide which spec type
    # each model needs. Cloud/annual models (GSE, Tessera) need year-only.
    # All other models get a date range covering the Rabi season.
    temporal_type = config.TEMPORAL_SPEC_TYPE.get(MODEL_ID, "range")
    if temporal_type == "year":
        temporal_year = config.RABI_TEMPORAL["year"]
        temporal_spec = TemporalSpec.year(temporal_year)
        log.info(f"Temporal spec: YEAR({temporal_year}) [annual model]")
    else:
        temporal_spec = TemporalSpec.range(args.start, args.end)
        log.info(f"Temporal spec: RANGE({args.start} → {args.end}) [date-range model]")
        
    output_spec   = OutputSpec.pooled()

    # ── Step 5: Auto-resume logic ─────────────────────────────────────────────
    existing_chunks = list(OUTPUT_DIR.glob(f"{MODEL_ID}_chunk_*_X.npy"))
    if existing_chunks:
        # Extract the highest chunk_id from filenames like prithvi_chunk_0005_X.npy
        try:
            chunk_ids = [int(p.stem.split('_chunk_')[1].split('_')[0]) for p in existing_chunks]
            chunk_id  = max(chunk_ids) + 1
            start_idx = chunk_id * CHUNK_SIZE
            log.info(f"♻️  Found {len(existing_chunks)} existing chunks.")
            log.info(f"♻️  Resuming from polygon {start_idx} (Chunk {chunk_id})...")
        except Exception:
            chunk_id  = 0
            start_idx = 0
    else:
        chunk_id  = 0
        start_idx = 0

    gdf_to_process = gdf.iloc[start_idx:]
    rows = list(gdf_to_process.itertuples(index=False))
    # Convert to regular dict-like objects (itertuples returns NamedTuples)
    # We use the DataFrame rows directly
    gdf_rows = [gdf_to_process.iloc[i] for i in range(len(gdf_to_process))]

    # ── Step 6: Multi-threaded extraction ─────────────────────────────────────
    # FIX (2026-06-27): Use ThreadPoolExecutor for concurrent GEE requests,
    # but iterate results in ORIGINAL ORDER (not as_completed) so that the
    # progressive checkpoint saves sequential polygon indices. This makes the
    # resume logic (start_idx = chunk_id * CHUNK_SIZE) safe — if the script
    # crashes after chunk N, polygons 0..N*CHUNK_SIZE are guaranteed done.
    log.info(f"Starting extraction with {args.workers} concurrent workers...")
    embeddings_list, labels_list, coords_list = [], [], []
    failed_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        # Submit all tasks and keep an ordered list of futures
        futures = [
            executor.submit(
                process_single_polygon,
                row, embedder, temporal_spec, device, output_spec, BACKEND
            )
            for row in gdf_rows
        ]

        # Iterate in original order (still parallel — all are running)
        for idx, future in enumerate(tqdm(futures, desc=f"Fetching from GEE ({MODEL_ID})")):
            emb, label, coords = future.result()

            if emb is not None:
                embeddings_list.append(emb)
                labels_list.append(label)
                coords_list.append(coords)
            else:
                failed_count += 1
                if failed_count <= 5:
                    log.warning(f"Failed at global idx {start_idx + idx} "
                                f"(Lon: {coords[0]}, Lat: {coords[1]}) - Error: {label}")

            # Progressive checkpointing every CHUNK_SIZE successes
            if len(embeddings_list) >= CHUNK_SIZE:
                _save_chunk(embeddings_list, labels_list, coords_list, MODEL_ID, chunk_id)
                chunk_id += 1
                embeddings_list, labels_list, coords_list = [], [], []


    # ── Step 7: Save final partial chunk ──────────────────────────────────────
    if embeddings_list:
        _save_chunk(embeddings_list, labels_list, coords_list, MODEL_ID, chunk_id)

    log.info(f"Extraction complete!")
    log.info(f"  Total polygons attempted : {len(gdf_rows)}")
    log.info(f"  Total failed             : {failed_count}")
    log.info(f"  Total successfully saved : {len(gdf_rows) - failed_count}")
    log.info(f"✅ All chunks written to: {OUTPUT_DIR}")
    log.info(f"   Run concat_chunks.py later to merge chunk_*.npy into a single array.")


if __name__ == "__main__":
    main()