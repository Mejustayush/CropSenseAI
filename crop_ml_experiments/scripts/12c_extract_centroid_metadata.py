#!/usr/bin/env python3
"""
12c_extract_centroid_metadata.py
---------------------------------
Extracts TRUE geographic group IDs for DACIA5 patches, from the GeoTIFF bounds.

WHY THIS EXISTS
---------------
`12b_extract_metadata.py` writes `metadata_patch_ids.npy` from `parts[4]` of the
filename and documents it as "patch_id (geographic group)". It is not one.

    S2_patch_20200218_101_1.tif
                      ^^^  ^
                      |    parts[4] - a running index within a (date, crop) group
                      parts[3] - the CROP CODE (101, 108, 131 ... == CROP_LEGEND keys)

Measured on the real data (2026-08-04):
  - 52 distinct patch_ids against 116 distinct GeoTIFF centroids
  - 89 of those 116 centroids appear under MORE THAN ONE patch_id (median 3)
  - simulating GroupKFold(n_splits=5, groups=patch_ids), the share of test rows
    whose centroid is also in the training fold is 76.8 / 83.5 / 92.2 / 85.4 /
    83.5 % - 5,439 of 6,454 rows

So the "spatial" CV in scripts 13-22 was measuring same-field recall, not spatial
generalisation. This script produces the group key those scripts should use.

WHAT IT WRITES
--------------
  metadata_centroid_ids.npy   int32, one group ID per patch, same row order as
                              metadata_years.npy / metadata_patch_ids.npy
  metadata_centroids.npy      float64 (N, 2) the lon/lat centroids themselves
  metadata_centroid_map.json  {group_id: "lon_lat"} for inspection

Row order is IDENTICAL to 12b: train patches then test patches, each `sorted()`
and filtered to the names present in the split's CSV. That ordering is
replicated here deliberately rather than re-derived, so the new arrays drop in
alongside the existing metadata without re-aligning anything.

NOTHING IS OVERWRITTEN. `metadata_patch_ids.npy` is left exactly as it is, so
every script keeps its current behaviour until it is explicitly pointed at the
new file.

Usage:
    cd crop_ml_experiments
    python scripts/12c_extract_centroid_metadata.py
    python scripts/12c_extract_centroid_metadata.py --dp 5   # coarser grouping
"""
import sys
import json
import argparse
from pathlib import Path
from glob import glob

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

# Layout-agnostic import: this file sits in scripts/ in the local checkout but at
# the repo root on amgpus. Try both so the same file runs unmodified in either.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config


def get_centroids(patches_dir, csv_path, dp):
    """Return [(lon, lat, key)] in exactly the file order 12b_extract_metadata.py uses."""
    patches_dir = Path(patches_dir)
    df = pd.read_csv(csv_path)

    csv_names = {str(r["filenameS2"]).replace(".mat", ".tif") for _, r in df.iterrows()}

    tiff_files = sorted(glob(str(patches_dir / "*.tif")) + glob(str(patches_dir / "*.tiff")))
    tiff_files = sorted([f for f in tiff_files if Path(f).name in csv_names])

    out = []
    for tf in tiff_files:
        try:
            with rasterio.open(tf) as src:
                lon_min, lat_min, lon_max, lat_max = transform_bounds(
                    src.crs, "EPSG:4326", *src.bounds
                )
            lon = (lon_min + lon_max) / 2.0
            lat = (lat_min + lat_max) / 2.0
            out.append((lon, lat, f"{lon:.{dp}f}_{lat:.{dp}f}"))
        except Exception as e:
            print(f"WARNING: could not read bounds for {Path(tf).name}: {e}")
            out.append((np.nan, np.nan, "INVALID"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dp", type=int, default=6,
                    help="Decimal places for the centroid group key (default 6, ~11 cm). "
                         "Lower values merge nearby fields into one group.")
    args = ap.parse_args()

    print("Extracting centroids from Train...")
    tr = get_centroids(config.TRAIN_S2_DIR, config.TRAIN_CSV, args.dp)
    print(f"Train: {len(tr)} patches")

    print("Extracting centroids from Test...")
    te = get_centroids(config.TEST_S2_DIR, config.TEST_CSV, args.dp)
    print(f"Test: {len(te)} patches")

    allrows = tr + te
    coords = np.array([[r[0], r[1]] for r in allrows], dtype=np.float64)
    keys = [r[2] for r in allrows]

    # Stable group IDs: sorted key order, so re-running gives the same IDs.
    uniq = sorted(set(k for k in keys if k != "INVALID"))
    key_to_id = {k: i for i, k in enumerate(uniq)}
    ids = np.array([key_to_id.get(k, -1) for k in keys], dtype=np.int32)

    print(f"\nTotal patches      : {len(ids)}")
    print(f"Distinct centroids : {len(uniq)}")
    print(f"Invalid (-1)       : {int((ids == -1).sum())}")

    sizes = np.bincount(ids[ids >= 0])
    print(f"Patches per centroid: min {sizes.min()} median {int(np.median(sizes))} "
          f"max {sizes.max()}")

    # Compare against the existing patch_id grouping so the difference is on record.
    pid_path = config.EMBEDDINGS_DIR / "metadata_patch_ids.npy"
    if pid_path.exists():
        pid = np.load(pid_path)
        if len(pid) == len(ids):
            n_multi = sum(
                1 for c in range(len(uniq))
                if len(np.unique(pid[ids == c])) > 1
            )
            print(f"\nExisting metadata_patch_ids.npy: {len(np.unique(pid))} distinct groups")
            print(f"Centroids spanning >1 patch_id : {n_multi}/{len(uniq)}")
            print("  (any number >0 means GroupKFold on patch_id leaks a location "
                  "between train and test)")
        else:
            print(f"\nNOTE: metadata_patch_ids.npy has {len(pid)} rows, this has {len(ids)}; "
                  "not comparing.")

    out_ids = config.EMBEDDINGS_DIR / "metadata_centroid_ids.npy"
    out_co = config.EMBEDDINGS_DIR / "metadata_centroids.npy"
    out_map = config.EMBEDDINGS_DIR / "metadata_centroid_map.json"

    np.save(out_ids, ids)
    np.save(out_co, coords)
    with open(out_map, "w") as f:
        json.dump({str(v): k for k, v in key_to_id.items()}, f, indent=2)

    print(f"\nSaved:\n  {out_ids}\n  {out_co}\n  {out_map}")
    print("metadata_patch_ids.npy was NOT modified.")


if __name__ == "__main__":
    main()
