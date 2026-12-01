# Dataset: AI4AGRI DACIA5

## Source

**Full Name**: AI4AGRI DACIA5 Sentinel-1 and Sentinel-2 data over Brasov area 2020-2024
for crop identification

**Download**: [Zenodo](https://zenodo.org/) — search "AI4AGRI DACIA5"

**Lead Author**: Ivanovici, Mihai (Project leader)

## Overview

| Property | Value |
|----------|-------|
| **Location** | North of Brasov city, Romania |
| **Years** | 2020–2024 |
| **Sensors** | Sentinel-1 SAR (2 bands) + Sentinel-2 MSI (12 bands) |
| **Spatial Resolution** | 10 × 10 meters |
| **Patch Size** | 32 × 32 pixels |
| **Full Image Size** | 800 × 450 pixels |
| **Format** | GeoTIFF + MAT |

## We Use: Problem 1 — Crop Classification

The dataset provides two research problems:

| Problem | Description | Our Usage |
|---------|-------------|-----------|
| **Problem 1** | Standard crop classification: train 2020–2023, test 2024 | ✅ **We use this** |
| Problem 2 | Early crop identification: split by date (May 20) within season | ❌ Not needed |

## Directory Structure (What We Need)

```
AI4AGRI_DACIA5/
└── 32x32_patches/
    └── 32x32_SAR+MSI_patches/
        └── problem1/
            ├── train/
            │   ├── sentinel2_patches_tiff/   ← Our input (training)
            │   ├── sentinel1_patches_tiff/   ← Not used (SAR)
            │   ├── sentinel2_patches_mat/    ← Not used (MAT format)
            │   ├── sentinel1_patches_mat/    ← Not used
            │   └── train.csv                 ← Patch-to-label mapping
            └── test/
                ├── sentinel2_patches_tiff/   ← Our input (testing)
                └── test.csv                  ← Patch-to-label mapping
```

## Sentinel-2 Band Order (12 bands)

| Index | Band | Wavelength | Description |
|-------|------|-----------|-------------|
| 0 | B01 | 443 nm | Coastal aerosol |
| 1 | **B02** | 490 nm | **Blue** ← Selected |
| 2 | **B03** | 560 nm | **Green** ← Selected |
| 3 | **B04** | 665 nm | **Red** ← Selected |
| 4 | B05 | 705 nm | Vegetation Red Edge 1 |
| 5 | B06 | 740 nm | Vegetation Red Edge 2 |
| 6 | B07 | 783 nm | Vegetation Red Edge 3 |
| 7 | B08 | 842 nm | NIR (broad) |
| 8 | **B8A** | 865 nm | **Narrow NIR** ← Selected |
| 9 | B09 | 945 nm | Water vapour |
| 10 | **B11** | 1610 nm | **SWIR 1** ← Selected |
| 11 | **B12** | 2190 nm | **SWIR 2** ← Selected |

**We select indices [1, 2, 3, 8, 10, 11]** to get the 6 bands required by Prithvi:
`[B02, B03, B04, B8A, B11, B12]`

This is configured in `config.py` as `PRITHVI_BAND_INDICES`.

## Crop Classes

The exact crop classes will be determined once the dataset is downloaded and the
CSV label files are inspected. Expected crops for the Brasov area (Romania)
include cereals (wheat, barley, corn), rapeseed, sunflower, and others.

## Why This Dataset?

| Advantage | Explanation |
|-----------|-------------|
| **Pre-extracted patches** | No shapefile/GeoTIFF extraction needed |
| **Multi-year (2020–2024)** | Perfect for continual learning experiments |
| **Predefined splits** | Reproducible benchmarks |
| **SAR + MSI** | SAR fusion available for future work |
| **Open access** | Freely available on Zenodo |
| **Publication-quality** | Used in peer-reviewed research |

## Temporal Alignment ✅

Unlike our previous datasets, DACIA5 has **perfectly aligned** labels and imagery.
The patches are extracted directly from dated Sentinel-2 acquisitions with
ground-truth labels collected for the same year. No temporal mismatch!
