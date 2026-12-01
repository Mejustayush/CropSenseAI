#!/usr/bin/env python3
"""
12b_extract_metadata.py
------------------------
Extracts year and patch_id metadata from DACIA5 .tif patch filenames.

The Cross-Validation scripts (13, 14, 15, 16, 17) need to know WHICH YEAR and
WHICH GEOGRAPHIC LOCATION each patch belongs to. This script parses that
information from the .tif filenames and saves it as numpy arrays.

Filename format: S2_patch_20200218_101_1.tif
  - parts[2] = "20200218" -> year = 2020
  - parts[4] = "1"        -> patch_id (geographic group)

Output:
  - embeddings/metadata_years.npy      (all_train + all_test years concatenated)
  - embeddings/metadata_patch_ids.npy  (all_train + all_test patch IDs concatenated)

KNOWN BUG: Line 63 tries to load "labels_y.npy" for verification, but the v5
pipeline saves labels as "train_labels_y.npy" and "test_labels_y.npy". The
verification check will fail, but the actual metadata output is NOT affected.
See docs/bugneedtofix.txt for details.

Usage:
    cd crop_ml_experiments
    python scripts/12b_extract_metadata.py
"""
import sys, os
from pathlib import Path
from glob import glob
import pandas as pd
import numpy as np

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

def get_metadata(patches_dir, csv_path):
    patches_dir = Path(patches_dir)
    df = pd.read_csv(csv_path)
    
    csv_names = set()
    for _, row in df.iterrows():
        mat_name = str(row["filenameS2"])
        tif_name = mat_name.replace(".mat", ".tif")
        csv_names.add(tif_name)
        
    tiff_files = sorted(glob(str(patches_dir / "*.tif")) + glob(str(patches_dir / "*.tiff")))
    tiff_files = sorted([f for f in tiff_files if Path(f).name in csv_names])
    
    years = []
    patch_ids = []
    for tf in tiff_files:
        name = Path(tf).name
        # e.g. S2_patch_20200218_101_1.tif
        parts = name.replace(".tif", "").replace(".tiff", "").split("_")
        
        # parts[0]="S2", parts[1]="patch", parts[2]="20200218", parts[3]="101", parts[4]="1"
        if len(parts) >= 5:
            year = int(parts[2][:4])
            patch_id = parts[4]
            # convert patch_id to int if possible, or hash it to int
            try:
                pid = int(patch_id)
            except:
                pid = hash(patch_id) % 1000000
                
            years.append(year)
            patch_ids.append(pid)
        else:
            print(f"Warning: Unexpected filename format: {name}")
            years.append(-1)
            patch_ids.append(-1)
            
    return years, patch_ids

def main():
    print("Extracting metadata from Train...")
    tr_years, tr_patch_ids = get_metadata(config.TRAIN_S2_DIR, config.TRAIN_CSV)
    print(f"Train: {len(tr_years)} patches")
    
    print("Extracting metadata from Test...")
    te_years, te_patch_ids = get_metadata(config.TEST_S2_DIR, config.TEST_CSV)
    print(f"Test: {len(te_years)} patches")
    
    all_years = np.array(tr_years + te_years, dtype=np.int32)
    all_patch_ids = np.array(tr_patch_ids + te_patch_ids, dtype=np.int32)
    
    # Check if length matches embeddings
    try:
        emb = np.load(config.EMBEDDINGS_DIR / "labels_y.npy")
        print(f"\nLabels length: {len(emb)}")
        print(f"Metadata length: {len(all_years)}")
        if len(emb) != len(all_years):
            print("WARNING: Length mismatch! Some patches might have failed during embedding extraction.")
        else:
            print("SUCCESS: Lengths match perfectly.")
    except Exception as e:
        print(f"Could not load embeddings to verify: {e}")
        
    np.save(config.EMBEDDINGS_DIR / "metadata_years.npy", all_years)
    np.save(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy", all_patch_ids)
    print(f"Saved to {config.EMBEDDINGS_DIR}")
    
    unique_years = np.unique(all_years)
    print(f"Unique Years found: {unique_years}")
    unique_patches = np.unique(all_patch_ids)
    print(f"Unique Patches found: {len(unique_patches)}")

if __name__ == "__main__":
    main()
