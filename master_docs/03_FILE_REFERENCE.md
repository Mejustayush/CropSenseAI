# 03 — File Reference (Every File, A to Z)

> **For AI Agents**: This is the complete file inventory. Every file in the repository is listed here with its exact role, inputs, outputs, and relationships. Read this when you need to understand what any specific file does.

> **⚠️ Paths changed on 2026-08-07.** The descriptions below are still accurate; the
> locations are not. Translate with this table. Full rationale in
> [`docs/REORGANIZATION_PLAN.md`](../docs/REORGANIZATION_PLAN.md) and
> [`archive/README.md`](../archive/README.md).
>
> | Described as | Now at |
> |---|---|
> | `crop_ml_experiments/<NN>_*.py` (any executable) | `crop_ml_experiments/scripts/<NN>_*.py` |
> | `crop_ml_experiments/config_v4.py` | unchanged — **must** stay at that root, it defines `EXP_ROOT` |
> | `crop_ml_experiments/not_using/*` | `archive/superseded_scripts/from_not_using/*` |
> | `01_generate_embeddings_v3.py`, `_v4.py`, `03_finetune_prithvi_lora.py`, `run_refactor.py` | `archive/superseded_scripts/from_experiment_root/` |
> | `12_fisher_lora.py` | `crop_ml_experiments/scripts/12_lora.py` (renamed) |
> | `rs-embed-main/`, `UniverSat/` | **deleted** - rs-embed is pip-installed, UniverSat loads via `torch.hub` |
> | root-level chat logs (`*.md`) | `archive/chat_transcripts/` |
> | root-level `agu26_abstract.*` | `archive/agu26_july_abstract/` |
>
> **Canonical entry points** are now `scripts/01_generate_embeddings_v5.py`,
> `scripts/02_run_baselines_v4.py`, `scripts/23_peft_comparison_cv.py` and
> `scripts/18_ensemble_fusion_cv.py`. The v2/v3 generators and baseline runners
> described below are superseded and live in `archive/`; two of them
> (`01_generate_embeddings_v3.py`, `03_finetune_prithvi_lora.py`) were already
> broken before the move, as they import `config_v3`.

---

## ROOT DIRECTORY (`c:\Desktop\ui_crop_clf\`)

| File | Size | Role |
|------|------|------|
| `README.md` | 1.4 KB | Project entry point — quick start for backend and frontend |
| `.gitignore` | 344 B | Git ignore rules — excludes node_modules, dist, .env, __pycache__, *.npy, *.pkl |
| `Geospatial Crop Classification Prototype.md` | 59 KB | **Chat log 1** — original AI conversation where the initial prototype was built (Phase 1–5) |
| `Building Geospatial Crop Classifier17062026.md` | 515 KB | **Chat log 2** — AI conversation from June 17, 2026 covering the full ML experiments phase, supervisor instructions, ProtoNet, LoRA fine-tuning, AlphaEarth integration |
| `Reviewing V2 Geospatial Classifier Refactor18062026` | 50 KB | **Chat log 3** — AI conversation from June 18, 2026 reviewing v2/v3 changes, AlphaEarth API debugging, LoRA fine-tuning implementation |
| `desktop.ini` | 57 B | Windows folder configuration (ignore) |

---

## BACKEND (`backend/`)

The FastAPI backend that serves the web UI. This is the **prototype API**, not the final production ML engine.

### `backend/main.py`
- **Role**: FastAPI application entry point, endpoint definitions
- **Endpoints**:
  - `GET /health` → returns `{"status": "ok", "model": "dummy"}`
  - `POST /predict` → accepts GeoJSON polygon, returns crop prediction
- **Request model**: `PredictRequest` — geometry (GeoJSON Polygon) + model_id
- **Response model**: `PredictResponse` — centroid, area, early_stopped flag, land_cover, prediction, probabilities, similarity, ndvi, processing_ms
- **CORS**: Allows localhost:5173 (React dev) + configured origins
- **Error handling**: 422 for invalid polygon/too large, 503 for satellite failure, 500 for unexpected errors

### `backend/config.py`
- **Role**: All configuration loaded from `.env` file
- **Key variables**: `EMBEDDING_MODEL` (dummy/prithvi), `API_HOST`, `API_PORT`, `CDSE_*` (satellite credentials), `EE_*` (Earth Engine), `AOI_MAX_AREA_M2` (1 km²), `ALLOWED_ORIGINS`, 7 `CROP_CLASSES` labels

### `backend/pipeline.py`
- **Role**: Orchestrates the full ML pipeline in sequence
- **Steps**: spatial validation → Dynamic World check → satellite fetch → NDVI → embedding → classify → similarity
- **Key functions**:
  - `run_pipeline(geometry)` → main entry point, called by main.py
  - `_compute_ndvi(patch)` → computes vegetation index from bands
  - `_get_embedding(patch)` → returns 768-dim vector (dummy or Prithvi)
  - `_classify(embedding)` → softmax over 7 classes
  - `_mock_similarity(embedding)` → cosine similarity (placeholder for Qdrant)
- **Early stop logic**: If `dynamic_world.py` returns `should_proceed=False`, returns immediately with `early_stopped=True`

### `backend/dynamic_world.py`
- **Role**: ★ NEW — Google Earth Engine integration for AI-based land cover classification
- **Purpose**: Early stopping mechanism — catches non-crop areas (water, forest, buildings) BEFORE running the GPU pipeline
- **How it works**:
  1. Queries Google Dynamic World dataset via Earth Engine API
  2. Gets dominant 10m-resolution land cover class for the user's polygon
  3. Returns a dict with `dw_class`, `dw_label`, `dw_confidence`, `should_proceed`, `is_warning`
- **9 Classes**: water(0), trees(1), grass(2), flooded_veg(3), **crops(4)**, shrub(5), built_up(6), bare(7), snow(8)
- **Pipeline action**: Only `crops` → proceed. `grass` → warning + proceed. All others → HALT.
- **Mock fallback**: When `EE_ENABLED=false`, uses coordinate heuristics (UP region → crops, ocean coords → water). Safe for local dev without GEE credentials.
- **Configuration**: `EE_ENABLED`, `EE_PROJECT_ID`, `EE_SERVICE_ACCOUNT_EMAIL`, `EE_SERVICE_ACCOUNT_KEY` env vars

### `backend/satellite_fetcher.py`
- **Role**: Fetches Sentinel-2 satellite image patches
- **Two modes**:
  - **Real mode**: Calls Copernicus Data Space Ecosystem (CDSE) API to download 6-band GeoTIFF → numpy array `(6, 64, 64)`
  - **Synthetic mode**: Generates realistic random spectral values (fallback when no CDSE credentials)
- **Output**: numpy array with 6 bands: B02 (Blue), B03 (Green), B04 (Red), B8A (Narrow NIR), B11 (SWIR1), B12 (SWIR2)

### `backend/spatial_utils.py`
- **Role**: All polygon geometry operations using Shapely + PyProj
- **Functions**:
  - `geojson_to_polygon(geometry)` → converts raw GeoJSON dict to Shapely Polygon
  - `validate_and_repair(polygon)` → fixes self-intersections, winding order
  - `check_aoi_area(polygon)` → reprojects to EPSG:6933, calculates area in m², raises ValueError if > 1 km²
  - `get_centroid(polygon)` → returns (lon, lat) as WGS84
  - `get_bbox(polygon, buffer_m)` → returns buffered bounding box for satellite fetch

### `backend/run_phase1.py`
- **Role**: CLI test script — validates the pipeline without the React UI
- **Usage**: `python run_phase1.py --lon 80.946 --lat 26.846`
- **Purpose**: Quick test that the backend pipeline works end-to-end (Phase 1 verification)

### `backend/requirements.txt`
- **Key dependencies**: fastapi, uvicorn, pydantic, shapely, pyproj, rasterio, geopandas, torch, transformers, numpy, requests, earthengine-api

---

## FRONTEND (`frontend/`)

The React web application — the user-facing UI.

### `frontend/index.html`
- **Role**: HTML entry point — loads the Vite-bundled React app
- **Contains**: SEO meta tags, title "CropSense AI", root div, script module reference

### `frontend/vite.config.js`
- **Role**: Vite build configuration
- **Key setting**: Proxy — `/api/*` requests to `http://localhost:8000` (for dev)

### `frontend/package.json`
- **Role**: Node.js project config, dependency list
- **Key dependencies**: react, react-dom, leaflet, react-leaflet, leaflet-draw, @turf/turf, recharts, axios

### `frontend/src/main.jsx`
- **Role**: React entry point — renders `<App/>` into the DOM root

### `frontend/src/index.css`
- **Role**: Global design system
- **Contains**: CSS custom properties (dark theme colors, glassmorphism, gradients), base styles, component classes, crop color variables, animation keyframes, responsive utilities

### `frontend/src/App.jsx`
- **Role**: Root React component — main layout, global state, API call handler
- **State**: `polygonLayer` (drawn polygon), `result` (API response), `isLoading`, `error`
- **Logic**: Calls `predictCrop(geometry)` from api.js, then conditionally renders `EarlyStopCard` or `Results` based on `result.early_stopped`
- **Layout**: Split-screen — map on left, results panel on right

### `frontend/src/MapView.jsx`
- **Role**: Interactive satellite map with polygon drawing
- **Technology**: React-Leaflet + Leaflet-Draw plugin
- **Base map**: ESRI World Imagery (satellite tiles)
- **Features**:
  - Polygon draw/edit controls
  - Turf.js AOI area check (blocks if > 1 km²)
  - Polygon color-coding: confidence-based (green/amber/red) for predictions, land-type color for early-stopped polygons
  - Dashed border for early-stopped polygons
  - Click popup showing prediction summary

### `frontend/src/Results.jsx`
- **Role**: Full prediction dashboard component (shown when NOT early-stopped)
- **Contains**:
  - **Prediction card**: crop badge, confidence percentage bar, NDVI indicator
  - **Probability bar chart**: Recharts horizontal bar chart of 7 crop probabilities
  - **Similarity radar chart**: Recharts radar chart of similar crop embeddings
  - **Pipeline metadata table**: centroid, area, patch shape, bands, embedding dim, processing time

### `frontend/src/EarlyStopCard.jsx`
- **Role**: ★ NEW — Premium rejection UI card (shown when Dynamic World halts the pipeline)
- **Shows**: detected land type with icon + color, confidence bar, Dynamic World source, "Resources Saved" section (GPU operations skipped), helpful drawing tip
- **Design**: Glassmorphism card, land-type specific accent color (blue=water, green=trees, etc.)

### `frontend/src/api.js`
- **Role**: Axios API client
- **Functions**: `predictCrop(geometry)` → POST to `/predict`, handles 120s timeout (for real satellite fetches)

---

## DOCS (`docs/`)

Web UI project documentation (separate from ML experiments docs).

| File | Purpose |
|------|---------|
| `docs/PROJECT_OVERVIEW.md` | What the project does, crop classes, Dynamic World explanation, tech stack, deployment/dev environment, how to run |
| `docs/ARCHITECTURE.md` | System architecture ASCII diagrams, data flow step-by-step, file structure, CRS reference, environment setup |
| `docs/CHANGES.md` | Daily changelog — 2026-06-13 (Phases 1-5), 2026-06-15 (ML experiments) |
| `docs/PHASE_LOG.md` | Phase-by-phase progress tracker (Phase 1-5 complete, Phase 6-10 planned) |
| `docs/API_REFERENCE.md` | Full `/predict` endpoint documentation — request/response schemas, Dynamic World classes table, cURL examples |

---

## ML EXPERIMENTS (`crop_ml_experiments/`)

The core research pipeline — completely separate from the web UI.

### Top-Level Files

| File | Role |
|------|------|
| `config.py` | **Primary config** (DACIA5 paths, 12 crop classes, hyperparameters for all 4 methods) |
| `config_v2.py` | **v2 config** — adds `POOLING_MODE`, `EXPECTED_EMBED_CHANNELS` for masked grid pooling |
| `config_v3.py` | **v3 config** — adds `MASK_ABSENT_TEST_CLASSES=True` for fair 12→8 class evaluation |
| `requirements.txt` | Python dependencies for ML experiments |
| `README.md` | How to run the experiments, folder structure, foundation model table |

### Main Experiment Scripts (Root Level — Latest Versions)

#### `01_generate_embeddings_v2.py`
- **Role**: v2 embedding generator — reads DACIA5 patches, passes through Foundation Models
- **Key improvement over v1**: Robust `to_chw_grid()` function that dynamically detects channel axis instead of blind reshape (this fixed the masked pooling bug)
- **CLI**: `--models prithvi` `--pooling masked_grid|pooled` `--max-samples N`
- **Output**: `embeddings/{model}_X.npy`, `labels_y.npy`, `class_names.json`, `metadata.json`

#### `01_generate_embeddings_v3.py`
- **Role**: v3 embedding generator — adds documentation clarifying the 150,528-dim Prithvi question (14×14 token grid × 768 = 150,528 dimensions, but masked pooling handles this with F.interpolate)
- **Same CLI** as v2

#### `02_run_baselines_v2.py`
- **Role**: v2 baseline runner — trains LogReg / XGBoost / KNN / CropMLP on frozen embeddings
- **Key improvements over v1**:
  - LogReg: warm-start training loop to log epoch-by-epoch convergence
  - XGBoost: custom `TrainingCallback` for per-round Accuracy/F1/Kappa logging
  - KNN: k-sweep diagnostic (k = 1, 3, 5, 10, 20, 30)
  - CropMLP: fixed live metric printing
- **Output**: results JSON, epoch CSVs, classification reports, checkpoints

#### `02_run_baselines_v3.py`
- **Role**: v3 baseline runner — adds `mask_proba()` function for fair evaluation
- **Key improvement**: Suppresses probabilities for 4 absent test classes (Barley, Grass_mixtures, Sunflower, Fallow) before scoring. Reports BOTH "raw" (12-class) and "masked" (8-class) metrics.
- **Bug fix**: Moved `_XGBExtraMetricsCallback` to module level + `clf.set_params(callbacks=None)` before `joblib.dump()` to fix pickle crash

#### `03_finetune_prithvi_lora.py`
- **Role**: LoRA fine-tuning script for Prithvi-100M (NEW approach, June 18)
- **Two methods**:
  - `--method linear`: Freezes 100% of backbone, trains only `nn.Linear(768, num_classes)` head
  - `--method lora`: Injects LoRA adapters (rank r=8) into `qkv` attention layers via HuggingFace `peft`
- **Dataset**: DACIA5 32×32 patches loaded directly (bypasses rs-embed)
- **Architecture**: `PrithviClassifier` — AutoModel backbone + classification head, mean-pooled token output
- **CLI**: `--method lora --epochs 20 --batch_size 32 --lr 1e-4 --lora_r 8`

#### `01_gee_shapefile_extraction.py`
- **Role**: Extracts Prithvi embeddings from UP Rabi Crop shapefile via Google Earth Engine (rs-embed GEE backend)
- **Input**: `/home/priyanka/UP_cm/Rabi_gt_2024.shp` (27,921 polygons)
- **Process**: shapefile polygon → centroid → rs-embed GEE fetch → 768-dim embedding
- **Output**: `embeddings/prithvi_train_X.npy`, `prithvi_test_X.npy`, `train_labels_y.npy`, `test_labels_y.npy`, `class_names.json`
- **Note**: Includes 80/20 train-test split with stratified sampling

#### `02_alphaearth_extraction.py`
- **Role**: Extracts AlphaEarth (GSE = Google Satellite Embeddings) from UP Rabi shapefile
- **Key difference from Prithvi**: Uses `gse_annual` model with `TemporalSpec.year(2024)` (precomputed annual embeddings, not real-time)
- **Output embedding dim**: 69,696 (flattened grid — much larger than Prithvi's 768)
- **Status**: Successfully tested on 50 samples (~5s/sample)
- **API quirks fixed**: Had to use `backend="gee"`, `sensor=None` after multiple API version debugging iterations

### Scripts Directory (`scripts/`) — Original v1 Scripts

| File | Role |
|------|------|
| `scripts/01_generate_embeddings.py` | Original v1 embedding generator (AgriFieldNet shapefile-based, local GeoTIFF) |
| `scripts/02_run_baselines.py` | Original v1 baseline runner (basic, no training curves) |
| `scripts/03_run_protonet.py` | ProtoNet few-shot meta-learning (N-way K-shot, pure PyTorch, no learn2learn) |
| `scripts/04_run_continual.py` | DER++, EWC, Naive FT — class-incremental continual learning |
| `scripts/05_temporal_xai.py` | Captum IntegratedGradients temporal attribution |
| `scripts/06_generate_report.py` | Compiles all results into paper-ready tables and plots |
| `scripts/cdse_fetcher.py` | CDSE API fetcher (deprecated — DACIA5 has pre-extracted patches) |
| `scripts/test_dataset.py` | Unit tests for DACIA5 dataset loading |
| `scripts/test_mask_properties.py` | Unit tests for mask properties |

### Embeddings Directory (`embeddings/`)

Pre-generated embedding files from DACIA5 + GEE runs. These are ready-to-use — no need to re-run `01_generate_embeddings.py`.

| File | Shape | Description |
|------|-------|-------------|
| `prithvi_X.npy` | (6454, 768) | Full dataset Prithvi embeddings (masked_grid pooling) |
| `prithvi_train_X.npy` | (5431, 768) | Prithvi train split |
| `prithvi_test_X.npy` | (1023, 768) | Prithvi test split |
| `dofa_X.npy` | (6454, 768) | Full dataset DOFA embeddings |
| `dofa_train_X.npy` | (5431, 768) | DOFA train split |
| `dofa_test_X.npy` | (1023, 768) | DOFA test split |
| `scalemae_X.npy` | (6454, 1024) | ScaleMAE embeddings (1024-dim) |
| `scalemae_train_X.npy` | (5431, 1024) | ScaleMAE train split |
| `scalemae_test_X.npy` | (1023, 1024) | ScaleMAE test split |
| `gse_annual_train_X.npy` | UP Rabi subset | AlphaEarth train embeddings (from GEE) |
| `gse_annual_test_X.npy` | UP Rabi subset | AlphaEarth test embeddings |
| `labels_y.npy` | (6454,) | Integer labels (0-11) for all patches |
| `train_labels_y.npy` | (5431,) | Train split labels |
| `test_labels_y.npy` | (1023,) | Test split labels |
| `class_names.json` | 4 classes | **NOTE**: This file contains only 4 classes `[Cauliflower, Mustard, Potato, Wheat]` — this appears to be from an earlier GEE/UP Rabi run, NOT from DACIA5 (which has 12 classes). The `metadata.json` file has the correct 12 DACIA5 classes. |
| `metadata.json` | — | Generation metadata: 6454 patches, 12 classes, masked_grid pooling, 181.8s runtime |
| `metadata_masked_mean.json` | — | Alternative metadata for masked_mean embedding mode |

### Data Directory (`data/`)

**Shapefiles only** — actual satellite imagery is on the server, not in this repo.

| Path | Contents |
|------|---------|
| `data/UP_cm/` | UP Rabi Crop 2024 shapefile (7 files: .shp, .dbf, .prj, .shx, .sbn, .sbx, .cpg) — 27,921 polygons |
| `data/agrifieldnet/` | AgriFieldNet shapefile (5 files: .shp, .dbf, .prj, .shx, .cpg) — field polygons |

> **Why shapefiles only?** The actual satellite GeoTIFF images (14-band, multi-GB) live on the `amgpus` server at `/home/priyanka/nas/UpCropMapData/UP/`. They are too large to include in the repo. The shapefiles provide ground truth polygon boundaries and crop labels. By including the shapefiles here, we can always re-run the embedding extraction scripts on the server to get the corresponding satellite data.

> **DACIA5 dataset**: Not in this repo. Must be downloaded from Zenodo and placed at `crop_ml_experiments/data/DACIA5/Dataset_DACIA5/`.

### Results Directory (`results/`)

Contains all experiment output files. Key files:

| File | Contents |
|------|---------|
| `baseline_results.json` | Full baseline experiment results (v1) |
| `baseline_results_FIXED.json` | Corrected baseline results |
| `baseline_results_grid.json` | v3 grid-pooling results with raw+masked metrics |
| `prithvi_LogisticRegression_report.txt` | Classification report: Acc=0.3265, F1=0.1858, Kappa=0.2231 |
| `prithvi_XGBoost_report.txt` | Classification report: Acc=0.3851, F1=0.2043, Kappa=0.2780 |
| `prithvi_KNN_k20_report.txt` | KNN k=20 report |
| `prithvi_CropMLP_report.txt` | CropMLP (PyTorch MLP) report |
| `prithvi_grid_XGBoost_report.txt` | v3 grid: raw Acc=0.259, masked Acc=0.309, masked F1=0.264 |
| `dofa_grid_XGBoost_report.txt` | DOFA: Acc=0.1955, F1=0.1294 |
| `scalemae_grid_XGBoost_report.txt` | ScaleMAE: Acc=0.0508, F1=0.0121 (very poor) |
| `dofa_grid_LogisticRegression_report.txt` | DOFA + LogReg report |
| `protonet_results.json` | ProtoNet: 1-shot=22.3%, 5-shot=29.4%, 10-shot=28.0% |
| `epoch_log_*.csv` | Training curve CSVs (loss/acc/f1 per epoch for each model+classifier) |
| `k_sweep_*.csv` | KNN k-sweep results |
| `learning_curve_*.csv` | Learning curve data |
| `results/logs/` | Per-script log files |
| `results/plots/` | PNG plots (confusion matrices, training curves) |

### Checkpoints Directory (`checkpoints/`)

| Path | Contents |
|------|---------|
| `checkpoints/baseline/` | sklearn `.pkl` model files |
| `checkpoints/protonet/` | PyTorch `.pt` checkpoints for 1/5/10-shot ProtoNet |
| `checkpoints/continual/` | CL model state dicts |

### Experiment Docs (`crop_ml_experiments/docs/`)

| File | Contents |
|------|---------|
| `docs/PIPELINE.md` | Full pipeline architecture, script-by-script explanation, configuration table, dependencies |
| `docs/DATASET.md` | DACIA5 dataset details — location, years, bands, crop classes, folder structure |
| `docs/CHANGES.md` | ML experiment changelog — June 15 morning (initial), afternoon (Planetary Computer abandoned), evening (pivot to DACIA5) |
| `docs/current_standig.txt` | Empty file — was meant to capture current status but not filled in |

---

## MASTER DOCS (`master_docs/`)

This folder — the comprehensive project documentation created on June 18, 2026.

| File | Contents |
|------|---------|
| `00_INDEX.md` | Navigation index, quick context for AI agents |
| `01_PROJECT_OVERVIEW.md` | Project goal, research context, tech stack, crop classes, design principles |
| `02_ARCHITECTURE.md` | System architecture, data flow, deployment, CRS, env config |
| `03_FILE_REFERENCE.md` | **This file** — every file in the repo |
| `04_ML_EXPERIMENTS.md` | Complete ML methodology and implementation details |
| `05_DATASETS.md` | All datasets — where they came from, what they contain, how to use them |
| `06_RESULTS_AND_FINDINGS.md` | All experiment results, tables, analysis, what worked/failed |
| `07_PROBLEMS_AND_DECISIONS.md` | Every problem faced, solutions, pivots, supervisor feedback |
| `08_TIMELINE_AND_CHANGELOG.md` | Day-by-day progress |
| `09_NEXT_STEPS.md` | What to do next |
