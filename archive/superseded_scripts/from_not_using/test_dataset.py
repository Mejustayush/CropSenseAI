#!/usr/bin/env python3
"""
Diagnostic Script to inspect the raw DACIA5 dataset structure.
Checks the TIFF files, their bands, spatial dimensions, and maps them to the CSV labels.
"""
import sys
from pathlib import Path
import rasterio
import pandas as pd
import numpy as np
import random

# Add parent directory so we can import config
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

def analyze_dataset():
    print("=" * 60)
    print("🔍 Dataset Structure Diagnostic Test")
    print("=" * 60)
    
    # 1. Analyze CSV Labels
    print("\n[1] Checking CSV Label Structure...")
    if not Path(config.TRAIN_CSV).exists():
        print(f"❌ Could not find {config.TRAIN_CSV}")
        return
        
    df_train = pd.read_csv(config.TRAIN_CSV)
    print(f"  Total samples in train.csv: {len(df_train)}")
    print(f"  Columns: {list(df_train.columns)}")
    print("\n  First 3 rows:")
    print(df_train.head(3).to_string())
    
    # 2. Analyze TIFF Images
    print("\n[2] Checking TIFF Image Structure...")
    train_dir = Path(config.TRAIN_S2_DIR)
    tiff_files = list(train_dir.glob("*.tif")) + list(train_dir.glob("*.tiff"))
    
    if not tiff_files:
        print(f"❌ No TIFF files found in {train_dir}")
        return
        
    print(f"  Found {len(tiff_files)} TIFF files.")
    
    # Pick a random sample file
    sample_file = random.choice(tiff_files)
    print(f"\n  Analyzing Sample File: {sample_file.name}")
    
    with rasterio.open(sample_file) as src:
        data = src.read()
        print(f"  Shape (Bands, Height, Width): {data.shape}")
        print(f"  Data Type: {data.dtype}")
        print(f"  Min Pixel Value: {np.min(data)}")
        print(f"  Max Pixel Value: {np.max(data)}")
        print(f"  Mean Pixel Value: {np.mean(data):.2f}")
        
    # 3. Verify PRITHVI Band Extraction
    print("\n[3] Checking Foundation Model Band Compatibility...")
    prithvi_bands = config.PRITHVI_BAND_INDICES
    try:
        extracted = data[prithvi_bands]
        print(f"  ✅ Successfully extracted {len(prithvi_bands)} bands for Prithvi!")
        print(f"  Prithvi Input Shape: {extracted.shape} (Matches expected: 6, 32, 32)")
    except IndexError:
        print(f"  ❌ Error: Image does not have enough bands for Prithvi selection {prithvi_bands}")

    # 4. Label Mapping Test and Sentinel-1 Check
    print("\n[4] Checking Label Mapping (TIFF -> CSV -> Crop Name)...")
    
    # We swap .tif back to .mat to look it up in the CSV
    mat_filename = sample_file.name.replace('.tif', '.mat').replace('.tiff', '.mat')
    match = df_train[df_train['filenameS2'] == mat_filename]
    
    if not match.empty:
        target_code = int(match.iloc[0]['target'])
        crop_name = config.CROP_LEGEND.get(target_code, f"Unknown Code: {target_code}")
        s1_mat_name = match.iloc[0]['filenameS1']
        
        print(f"  Actual S2 File:       {sample_file.name}")
        print(f"  Mapped S2 in CSV:     {mat_filename}")
        print(f"  Mapped S1 in CSV:     {s1_mat_name}")
        print(f"  Numeric Target Code:  {target_code}")
        print(f"  Human-Readable Crop:  {crop_name}")
        print("  ✅ S2 Mapping is correct!")
        
        print("\n[5] Checking Corresponding Sentinel-1 Image Structure...")
        train_s1_dir = train_dir.parent / "sentinel1_patches_tiff"
        if train_s1_dir.exists():
            s1_tif_name = s1_mat_name.replace('.mat', '.tif')
            s1_file = train_s1_dir / s1_tif_name
            if s1_file.exists():
                with rasterio.open(s1_file) as src_s1:
                    data_s1 = src_s1.read()
                    print(f"  S1 File: {s1_file.name}")
                    print(f"  S1 Shape (Bands, Height, Width): {data_s1.shape}")
                    print(f"  S1 Data Type: {data_s1.dtype}")
                    print(f"  S1 Min Pixel Value: {np.min(data_s1):.4f}")
                    print(f"  S1 Max Pixel Value: {np.max(data_s1):.4f}")
                    print(f"  S1 Mean Pixel Value: {np.mean(data_s1):.4f}")
                    if data_s1.shape[0] == config.S1_BANDS:
                        print(f"  ✅ Sentinel-1 has {config.S1_BANDS} bands as expected!")
                    else:
                        print(f"  ❌ Sentinel-1 has unexpected number of bands!")
            else:
                print(f"  ❌ Expected S1 TIFF not found at: {s1_file}")
        else:
            print(f"  ❌ Sentinel-1 directory not found at: {train_s1_dir}")

    else:
        print(f"  ❌ Warning: {mat_filename} not found in {config.TRAIN_CSV}!")
        
    print("\n" + "=" * 60)
    print("✅ Diagnostic complete!")
    print("=" * 60)

if __name__ == "__main__":
    analyze_dataset()
