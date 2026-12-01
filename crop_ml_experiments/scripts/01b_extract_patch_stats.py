#!/usr/bin/env python3
"""
01b_extract_patch_stats.py
---------------------------
Extracts per-band mean and standard deviation statistics from raw 32x32 satellite
.tif patches. These stats serve as environmental "fingerprints" that capture weather,
haze, cloud cover, and soil moisture conditions for each patch.

The DISC model (10_disc_domain_adapt_cv.py) uses these 24-number fingerprints
(12 means + 12 stds for 12 S2 bands) to dynamically adjust its predictions based
on the environmental conditions of each image.

IMPORTANT: This script follows the EXACT SAME loading order and normalization as
01_generate_embeddings_v5.py to ensure perfect row-by-row alignment between the
stats array and the embeddings array.

Input:
  - DACIA5 .tif patches from config.TRAIN_S2_DIR and config.TEST_S2_DIR
  - CSV files (train.csv, test.csv) for filename-to-label mapping

Output:
  - embeddings/train_patch_stats.npy  shape: (N_train, 24)
  - embeddings/test_patch_stats.npy   shape: (N_test, 24)

Usage:
    cd crop_ml_experiments
    python scripts/01b_extract_patch_stats.py
"""
import sys
import os
from pathlib import Path
from glob import glob
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

def extract_patch_stats(csv_path, patches_dir):
    """
    Given a CSV with patch names, load each TIFF and compute the channel-wise mean and std.
    Returns:
        stats: np.ndarray of shape (N, num_bands * 2) 
               where each row is [mean_b1, std_b1, mean_b2, std_b2, ...]
    """
    df = pd.read_csv(csv_path)
    patches_dir = Path(patches_dir)
    
    # We want to maintain the exact same order as 01_generate_embeddings_v5.py
    # 01_generate_embeddings_v5.py extracts all .tif files that are in the CSV labels map.
    
    labels_map = {}
    for _, row in df.iterrows():
        tif_name = str(row["filenameS2"]).replace(".mat", ".tif")
        target_code = int(row["target"])
        labels_map[tif_name] = config.CROP_LEGEND.get(target_code, f"Unknown_{target_code}")

    tiff_files = sorted(
        glob(str(patches_dir / "*.tif")) + glob(str(patches_dir / "*.tiff"))
    )
    # Filter only those that are in the label map to ensure order matches embeddings
    tiff_files = [f for f in tiff_files if Path(f).name in labels_map]
    
    print(f"Found {len(tiff_files)} valid TIFF files out of {len(df)} CSV rows.")
    
    stats_list = []
    
    for tf in tqdm(tiff_files, desc="Extracting Patch Stats"):
        try:
            with rasterio.open(tf) as src:
                # Shape is (C, H, W)
                patch = src.read().astype(np.float32)
                
            # 1. Normalize exactly like 01_generate_embeddings_v5.py
            patch = np.clip(patch / config.S2_SCALE_FACTOR, 0.0, 1.0)
            
            # 2. Pad exactly like 01_generate_embeddings_v5.py
            c, h, w = patch.shape
            if h != config.PATCH_SIZE or w != config.PATCH_SIZE:
                new = np.zeros((c, config.PATCH_SIZE, config.PATCH_SIZE), dtype=np.float32)
                new[:, :min(h, config.PATCH_SIZE), :min(w, config.PATCH_SIZE)] = patch[:, :min(h, config.PATCH_SIZE), :min(w, config.PATCH_SIZE)]
                patch = new
                
            # Compute mean and std for each channel across the spatial dimensions (H, W)
            c, h, w = patch.shape
            patch_flat = patch.reshape(c, -1)
            
            means = patch_flat.mean(axis=1)
            stds = patch_flat.std(axis=1)
            
            # Interleave means and stds: [mean_c1, std_c1, mean_c2, std_c2, ...]
            # or simply concatenate: [means, stds]
            # Here we concatenate for simplicity: (2 * C)
            patch_stat = np.concatenate([means, stds], axis=0)
            stats_list.append(patch_stat)
            
        except Exception as e:
            print(f"Warning: Failed to process {Path(tf).name}: {e}")
            # If a patch fails, just put zeros or NaN to keep the length aligned
            # Usually 01_generate_embeddings skips them, so we should be extremely careful.
            # But the v5 script actually skips them and truncates the labels list.
            # To be perfectly aligned, we should skip them as well.
            continue
            
    stats_arr = np.stack(stats_list)
    return stats_arr

def main():
    print("Extracting Train S2 Patch Stats...")
    train_stats = extract_patch_stats(config.TRAIN_CSV, config.TRAIN_S2_DIR)
    
    print("Extracting Test S2 Patch Stats...")
    test_stats = extract_patch_stats(config.TEST_CSV, config.TEST_S2_DIR)
    
    # Save the arrays to the embeddings directory
    train_out = config.EMBEDDINGS_DIR / "train_patch_stats.npy"
    test_out = config.EMBEDDINGS_DIR / "test_patch_stats.npy"
    
    np.save(train_out, train_stats)
    np.save(test_out, test_stats)
    
    print(f"\nSaved Train stats shape: {train_stats.shape} to {train_out}")
    print(f"Saved Test stats shape: {test_stats.shape} to {test_out}")
    
    # Let's verify lengths against the labels to ensure perfect alignment
    try:
        train_y = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy")
        test_y = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_test_y.npy")
        print("\nVerification:")
        print(f"Train stats length ({len(train_stats)}) == Train labels length ({len(train_y)}): {len(train_stats) == len(train_y)}")
        print(f"Test stats length ({len(test_stats)}) == Test labels length ({len(test_y)}): {len(test_stats) == len(test_y)}")
    except Exception as e:
        print(f"Could not load labels for verification: {e}")

if __name__ == "__main__":
    main()
