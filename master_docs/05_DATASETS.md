# 05 — Datasets

> **For AI Agents**: This document describes every dataset used or referenced in this project — where they came from, what they contain, what files exist, and how to use them. Updated July 2026.

---

## 1. AI4AGRI DACIA5 (Primary ML Dataset)

### Overview

| Property | Value |
|----------|-------|
| **Full Name** | AI4AGRI DACIA5 Sentinel-1 and Sentinel-2 data over Brasov area 2020-2024 for crop identification |
| **Lead Author** | Ivanovici, Mihai (Project leader) |
| **Source** | [Zenodo](https://zenodo.org/) — search "AI4AGRI DACIA5" |
| **Location** | North of Brasov city, Romania |
| **Years** | 2020–2024 (multi-year, covers Rabi equivalent — Romanian winter/spring season) |
| **Sensors** | Sentinel-1 SAR (2 bands) + Sentinel-2 MSI (12 bands) |
| **Resolution** | 10 × 10 meters |
| **Patch Size** | 32 × 32 pixels |
| **Format** | GeoTIFF + MAT |
| **We Use** | Sentinel-2 MSI only (Problem 1: crop classification) |

### Why We Use This Dataset

1. **Pre-extracted patches** — No shapefile/GeoTIFF extraction pain. Patches are ready to load.
2. **Multi-year (2020–2024)** — Perfect for continual learning (train 2020-2023, test on 2024)
3. **Predefined splits** — Reproducible benchmarks, train and test CSVs provided
4. **Temporal alignment** — Labels and imagery are from the same time period (no mismatch!)
5. **Open access** — Freely available on Zenodo
6. **Publication-quality** — Used in peer-reviewed research

### Why We Switched to DACIA5 (The Pivot)

**The original plan** was to use the UP Rabi Crop 2024 shapefile as the primary ML dataset. However:
- **The NAS drive containing the 14-band Sentinel GeoTIFFs was lost/corrupted** (June 15, 2026 evening)
- Without the TIFFs, we couldn't extract patches from the shapefile
- Supervisor directed: "Use DACIA5 from Zenodo instead — it's pre-extracted, multi-year, and actually better for the paper"

### Folder Structure (on amgpus server)

```
crop_ml_experiments/data/DACIA5/Dataset_DACIA5/
└── 32x32_patches/
    ├── 32x32_SAR+MSI_patches/
    │   └── problem1/                      ← We use this
    │       ├── training_2020-2023/
    │       │   ├── sentinel2_patches_tiff/ ← Input patches (train)
    │       │   ├── sentinel1_patches_tiff/ ← Not used currently
    │       │   └── train.csv              ← filenameS2 → target label
    │       └── test_2024/
    │           ├── sentinel2_patches_tiff/ ← Input patches (test)
    │           └── test.csv               ← filenameS2 → target label
    └── 32x32_RGB_patches/                 ← Pixel-level masks (background removal)
```

### Embeddings Storage (NAS — All 11 FMs extracted)

```
/home/priyanka/nas/crop_ml_experiments_extension/
    embeddings_dacia/
        prithvi/
            prithvi_train_X.npy
            prithvi_train_labels_y.npy
            prithvi_test_X.npy
            prithvi_test_labels_y.npy
            prithvi_metadata.json
        dofa/ ... croma/ ... agrifm/ ...
        satmae/ ... scalemae/ ...
        terramind/ ... terrafm/ ...
        gse/ ... tessera/ ... universat/ ...
        class_names.json          ← shared union of all class names
        metadata_v5.json          ← master run metadata
```

**Status**: ✅ All 11 foundation models have been fully extracted for DACIA5.

> **Note**: On the local Windows machine, the data folder is at `crop_ml_experiments/data/` — but only shapefiles are stored here (DACIA5 TIFFs and embeddings are on the server/NAS).

### Sentinel-2 Band Order in DACIA5 (12 bands)

| Index (0-based) | Band | Wavelength | Role for Prithvi |
|-----------------|------|-----------|-----------------|
| 0 | B01 | 443 nm | Coastal aerosol — skip |
| **1** | **B02** | **490 nm** | **Blue ← Selected** |
| **2** | **B03** | **560 nm** | **Green ← Selected** |
| **3** | **B04** | **665 nm** | **Red ← Selected** |
| 4 | B05 | 705 nm | Vegetation Red Edge 1 — skip |
| 5 | B06 | 740 nm | Vegetation Red Edge 2 — skip |
| 6 | B07 | 783 nm | Vegetation Red Edge 3 — skip |
| 7 | B08 | 842 nm | NIR broad — skip |
| **8** | **B8A** | **865 nm** | **Narrow NIR ← Selected** |
| 9 | B09 | 945 nm | Water vapour — skip |
| **10** | **B11** | **1610 nm** | **SWIR 1 ← Selected** |
| **11** | **B12** | **2190 nm** | **SWIR 2 ← Selected** |

Selected indices: `[1, 2, 3, 8, 10, 11]` → These 6 bands match what Prithvi-100M expects.

### Normalization

All patches are normalized from raw DN to reflectance:
```python
patch = patch.astype(np.float32) / 10000.0  # Sentinel-2 L2A scale factor
patch = np.clip(patch, 0.0, 1.0)
```

### Crop Classes (12 total)

| Code | Class | Notes |
|------|-------|-------|
| 101 | Wheat | Common cereal |
| 108 | Alfalfa | Perennial legume |
| 131 | Barley | Cereal grain |
| 151 | Beans | Legume |
| 202 | Rapeseed | Oilseed |
| 253 | Clover | Forage crop |
| 254 | Grass_mixtures | Mixed grasses |
| 1010 | Corn | Maize |
| 2037 | Sunflower | Oilseed |
| 3017 | Soybean | Legume oilseed |
| 9747 | Fallow | Bare/resting field |
| 9748 | Pasture | Permanent grassland |

### Train/Test Split

| Split | Patches | Description |
|-------|---------|-------------|
| **Train** | 5,431 patches | Years 2020–2023 |
| **Test** | 1,023 patches | Year 2024 only |
| **Total** | 6,454 patches | Problem 1 |

### CRITICAL: Class Mismatch (12 → 8 classes in test)

**The test set (2024) only contains 8 of the 12 classes!** The 4 absent classes:
- Barley (131)
- Grass_mixtures (254)
- Sunflower (2037)
- Fallow (9747)

This artificially deflates Macro-F1 scores because 4 classes always score 0.00 F1 (they're never predicted). The v3 scripts handle this via `MASK_ABSENT_TEST_CLASSES=True` — reports both "raw" (12-class) and "masked" (8-class present) metrics.

---

## 2. UP Rabi Crop 2024 (Supervisor's Shapefile)

### Overview

| Property | Value |
|----------|-------|
| **Source** | Prof. Priyanka / IIT KGP supervisor |
| **Location** | Uttar Pradesh, India |
| **Season** | Rabi 2024 (winter crop season: Nov 2023 → Mar 2024) |
| **Data type** | Shapefile (polygon ground truth, NOT raster images) |
| **Polygons** | 27,921 field polygons |
| **Labels** | 7 crop classes (see below) |
| **CRS** | EPSG:4326 (WGS84 lat/lon) |

### Files Location

On the server: `/home/priyanka/UP_cm/Rabi_gt_2024_cleaned.shp`

### Crop Classes (7 classes)

| # | Class | Notes |
|---|-------|-------|
| 1 | Wheat | Primary Rabi cereal |
| 2 | Mustard | Oilseed |
| 3 | Sugarcane | Cash crop (perennial) |
| 4 | Potato | Tuber/vegetable |
| 5 | Pea | Legume |
| 6 | Pigeon Pea | Pulse (Arhar/Toor) |
| 7 | Chickpea/Lentil | Pulse/legume |

### Temporal Configuration (config_v4.py)

Rabi spans two calendar years:
- **Date-range models** (Prithvi, DOFA, etc.): `2023-11-01` to `2024-03-31`
- **Annual models** (GSE, Tessera): year `2024`
- Peak growth: `2024-01-01` to `2024-03-15`

### Current Status

The 14-band Sentinel-2 GeoTIFFs were lost from NAS. Embeddings are extracted via GEE:
- GEE extraction script: `01_gee_shapefile_extraction.py` with ThreadPoolExecutor (8 workers)
- Output routed to NAS: `/home/priyanka/nas/crop_ml_experiments_extension/embeddings_rabi/`
- `concat_chunks.py` merges 500-patch chunks with proper label encoding
- **Status**: ⏳ Extraction in progress for multiple models

### Shapefile Label Column

The label column name is `name` (checked via code: `row.get('name') or row.get('crop_name') or row.get('label')`).

---

## 3. AgriFieldNet (Supervisor's Second Shapefile)

### Overview

| Property | Value |
|----------|-------|
| **Source** | Prof. Adway Mitra (the other supervisor) — provided to Krishnakant |
| **Type** | Shapefile of agricultural field polygons |
| **Original location** | Was in `backend/agrifieldnet/` (now moved to `data/agrifieldnet/`) |
| **Polygons** | ~5,560 (based on shx file size) |

### Files Location

```
crop_ml_experiments/data/agrifieldnet/
├── fields_polygons.shp    ← Field boundary polygons
├── fields_polygons.dbf    ← Attributes (crop labels)
├── fields_polygons.prj    ← Projection definition
├── fields_polygons.shx    ← Spatial index
└── fields_polygons.cpg    ← Character encoding
```

### What We Did With It

The v1 scripts (`scripts/01_generate_embeddings.py`) were originally written for AgriFieldNet:
- Reads the shapefile
- Finds overlapping local GeoTIFF files on the server
- Extracts 64×64 pixel patches
- Generates rs-embed embeddings

**First successful run**: Generated 4,361 Prithvi embeddings (768-dim) from this shapefile.

**Problem discovered**: KNN was best at ~0.58 accuracy, but rare crops (Bersem, Garlic) had 0.00 F1 — too few samples. This motivated the meta-learning approach.

**Status**: Superseded by DACIA5 as the primary dataset. AgriFieldNet shapefile is kept in case we need to re-run experiments or use for transfer learning.

### AgriFieldNet Label Column

Auto-detected from the DBF. Possible column names checked: `crop_type`, `Crop_Type`, `crop`, `label`, `class`.

---

## 4. AlphaEarth (GSE) — Not a Traditional Dataset

AlphaEarth is not a dataset to download — it's a **precomputed embedding service** provided by Google DeepMind via the `rs-embed` library. 

- Embeddings are stored in Google's cloud and fetched via the `gse_annual` model
- No local download required
- Provides one embedding per location per year (annual summary)
- Coverage: Global
- Temporal: Annual (not daily/monthly like Sentinel-2)

**For our project**: We used it to extract annual 2024 embeddings for the UP Rabi shapefile polygons (69,696-dim each after flattening the grid).

---

## 5. Sentinel-2 via CDSE (Web UI Only)

For the web UI backend, satellite data is fetched on-demand from the **Copernicus Data Space Ecosystem (CDSE)** API:
- Free account at [dataspace.copernicus.eu](https://dataspace.copernicus.eu/)
- Credentials stored in `backend/.env` as `CDSE_CLIENT_ID` and `CDSE_CLIENT_SECRET`
- Returns 6-band GeoTIFF patches (64×64 pixels)
- **Falls back to synthetic data** if credentials not set

---

## 6. Dataset Comparison Table

| Dataset | Type | Location | Classes | Patches | Used For | Status |
|---------|------|---------|---------|---------|----------|--------|
| **DACIA5** | Pre-extracted TIFFs | Romania, Zenodo | 12 | 6,454 | ML Experiments (primary) | ✅ All 11 FMs extracted |
| **UP Rabi 2024** | Shapefile | Uttar Pradesh, India | 7 | 27,921 polygons | Generalization testing (planned) | ⏳ GEE extraction in progress |
| **AgriFieldNet** | Shapefile | Unknown | Various | ~5,560 | Early v1 experiments | ⚠️ Superseded, kept for reference |
| **CDSE** | API | Global | N/A | On-demand | Web UI satellite fetch | 🔑 Needs credentials |

---

## 7. How to Get/Access Each Dataset

### DACIA5

```bash
# On amgpus server:
# 1. Download from Zenodo (search "AI4AGRI DACIA5")
# 2. Extract to:
mkdir -p crop_ml_experiments/data/DACIA5
cd crop_ml_experiments/data/DACIA5
unzip Dataset_DACIA5.zip
# 3. Verify structure:
ls Dataset_DACIA5/32x32_patches/32x32_SAR+MSI_patches/problem1/
# Should show: training_2020-2023/ test_2024/
```

### UP Rabi Shapefile

Already in the repo at `crop_ml_experiments/data/UP_cm/`. On the server, original is at `/home/priyanka/UP_cm/Rabi_gt_2024.shp`.

### AgriFieldNet Shapefile

Already in repo at `crop_ml_experiments/data/agrifieldnet/`.

### AlphaEarth (GSE)

No download needed. Just use `rs-embed` with model_id `"gse_annual"`. Requires internet access and rs-embed to be installed.
