#!/usr/bin/env python3
"""
02_alphaearth_extraction.py
──────────────────────────────
Reads the UP Rabi Crop shapefile, extracts coordinates, and uses rs-embed
to fetch precomputed AlphaEarth (GSE) embeddings automatically.

Inputs:
    Shapefile: /home/priyanka/UP_cm/Rabi_gt_2024.shp
Outputs:
    Data: /home/priyanka/crop_ml_experiments/embeddings/
"""

import os
import sys
import json
import logging
import numpy as np
import geopandas as gpd
from pathlib import Path
from tqdm import tqdm

# rs-embed imports
from rs_embed.core.registry import get_embedder_cls
from rs_embed.core.specs import PointBuffer, OutputSpec, TemporalSpec, FetchSpec

# ── Logging setup ─────────────────────────────────────────────────────────────
LOG_DIR = Path("/home/priyanka/crop_ml_experiments/results/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "alphaearth_extraction.log", mode="a")
    ]
)
log = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
SHAPEFILE_PATH = "/home/priyanka/UP_cm/Rabi_gt_2024.shp"
OUTPUT_DIR = Path("/home/priyanka/crop_ml_experiments/embeddings")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# AlphaEarth model ID in rs-embed
MODEL_ID = "gse_annual"

# AlphaEarth uses annual summaries, so we specify the year directly
TEMPORAL_YEAR = 2024

def main():
    log.info("=" * 60)
    log.info(f"🚀 Starting Precomputed Extraction for {MODEL_ID.upper()}")
    log.info(f"Shapefile: {SHAPEFILE_PATH}")
    log.info("=" * 60)

    # 1. Load the Shapefile
    if not os.path.exists(SHAPEFILE_PATH):
        log.error(f"Shapefile not found at {SHAPEFILE_PATH}")
        sys.exit(1)

    log.info("Loading Shapefile...")
    gdf = gpd.read_file(SHAPEFILE_PATH)
    
    # Ensure CRS is WGS84 (Lat/Lon)
    if gdf.crs.to_epsg() != 4326:
        log.info("Converting CRS to EPSG:4326 (WGS84)...")
        gdf = gdf.to_crs(epsg=4326)

    log.info(f"Total polygons found: {len(gdf)}")

    # 2. Initialize the rs-embed Model
    log.info(f"Loading {MODEL_ID.upper()} model...")
    embedder_cls = get_embedder_cls(MODEL_ID)
    embedder = embedder_cls()

    # Define Temporal Spec for AlphaEarth (Yearly)
    temporal_spec = TemporalSpec.year(TEMPORAL_YEAR)

    embeddings_list = []
    labels_list = []
    failed_count = 0

    # 3. Loop through polygons and fetch precomputed data
    # (We can test on the first 50 to be safe before running all)
    #test_limit = 50 
    # gdf_test = gdf.head(test_limit)

    # To run on all, comment out the line above and uncomment the line below:
    gdf_test = gdf

    for idx, row in tqdm(gdf_test.iterrows(), total=len(gdf_test), desc=f"Fetching {MODEL_ID}"):
        try:
            # Extract Label 
            label = row.get('name') or row.get('crop_name') or row.get('label') or "Unknown"
            
            # Get centroid of the polygon
            centroid = row.geometry.centroid
            lon, lat = centroid.x, centroid.y

            # Keep spatial grid buffer consistent
            spatial_spec = PointBuffer(lon=lon, lat=lat, buffer_m=160)

            # Fetch precomputed AlphaEarth Embedding
            # Note: No 'backend' or 'device="cuda"' needed because it's precomputed!
            emb_obj = embedder.get_embedding(
                spatial=spatial_spec,
                temporal=temporal_spec,
               output=OutputSpec.grid(),
                backend="gee",
                sensor=None
                
            )
            
            # Flatten the grid output 
            emb = np.array(emb_obj.data).flatten()
            
            embeddings_list.append(emb)
            labels_list.append(label)

        except Exception as e:
            failed_count += 1
            if failed_count <= 5: # Only log first 5 errors to avoid spam
                log.warning(f"Failed at index {idx} (Lon: {lon}, Lat: {lat}): {e}")

    log.info(f"Extraction complete! Successfully processed: {len(embeddings_list)}")
    log.info(f"Failed: {failed_count}")

    # 4. Save Embeddings
    if len(embeddings_list) > 0:
        X = np.vstack(embeddings_list)
        y_raw = np.array(labels_list)
        
        # --- Encode Labels & Save class_names.json ---
        class_names = sorted(list(set(y_raw)))
        label_to_idx = {name: i for i, name in enumerate(class_names)}
        y_encoded = np.array([label_to_idx[l] for l in y_raw], dtype=np.int64)

        with open(OUTPUT_DIR / "class_names.json", "w") as f:
            json.dump(class_names, f, indent=2)

        # --- Create 80/20 Train-Test Split ---
        from sklearn.model_selection import train_test_split
        # Using stratify=y_encoded ensures rare crops are evenly split!
        
        # If testing with very few samples (e.g. 50), stratify might fail if some classes have < 2 samples.
        # Fall back to unstratified if needed
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )
        except ValueError:
            log.warning("Stratified split failed (likely due to small test limit). Falling back to random split.")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42
            )

        # --- Save all 4 required files for baselines ---
        np.save(OUTPUT_DIR / f"{MODEL_ID}_train_X.npy", X_train)
        np.save(OUTPUT_DIR / f"{MODEL_ID}_test_X.npy", X_test)
        np.save(OUTPUT_DIR / "train_labels_y.npy", y_train)
        np.save(OUTPUT_DIR / "test_labels_y.npy", y_test)

        log.info(f"💾 Saved Train Embeddings: {X_train.shape} | Labels: {y_train.shape}")
        log.info(f"💾 Saved Test Embeddings:  {X_test.shape} | Labels: {y_test.shape}")
        log.info(f"💾 Saved class_names.json with {len(class_names)} classes.")
    else:
        log.error("No embeddings were generated.")

if __name__ == "__main__":
    main()
