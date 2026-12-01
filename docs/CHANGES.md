# CropSense AI — Changes Log

All notable changes to this project will be documented here, organized by date.
This log helps track daily progress and lets any team member or AI assistant
understand exactly where we are in the development timeline.

---

## 2026-06-15 (Evening)

### ML Experiments — Complete Pipeline Rewrite for AI4AGRI DACIA5

**Major Pivot**: UP Rabi Crop 2024 data was lost from the NAS drive. Switched to the
**AI4AGRI DACIA5** dataset from Zenodo (32×32 Sentinel-2 patches, Brasov, Romania, 2020–2024).

**What changed in `crop_ml_experiments/`:**
- **Rewrote** `config.py` — DACIA5 paths, CL config, XAI config
- **Rewrote** `01_generate_embeddings.py` — loads pre-extracted patches (no shapefile extraction)
- **NEW** `04_run_continual.py` — DER++, EWC, Naive FT (Table 3, custom PyTorch)
- **NEW** `05_temporal_xai.py` — Captum IntegratedGradients temporal attribution
- **NEW** `06_generate_report.py` — Tables 2+3+4, BWT plots, confusion matrices
- **NEW** `docs/` — PIPELINE.md, DATASET.md, CHANGES.md
- **Removed** `cdse_fetcher.py`, `pc_fetcher.py`, old `04_generate_report.py`
- Scripts 02 (baselines) and 03 (ProtoNet) unchanged — dataset-agnostic ✅

**Status**: All 6 scripts written. Awaiting DACIA5 dataset download.

See: `crop_ml_experiments/docs/CHANGES.md` for detailed experiment changelog.

---

## 2026-06-15 (Morning)

### ML Experiments Folder — Methods 3.1 & 3.2

**What changed:**
- **NEW** `crop_ml_experiments/` — Completely separate folder for research paper experiments
  - Decoupled from the web UI as per Mam's instruction
  - Self-contained: own config, requirements, README

- **NEW** `scripts/01_generate_embeddings.py`
  - Reads AgriFieldNet shapefile, auto-detects label column
  - Finds overlapping GeoTIFFs, extracts 64×64 patches
  - Generates embeddings via `rs-embed` across 5 foundation models:
    Prithvi, SatMAE, DOFA, ScaleMAE, RemoteCLIP
  - Saves `embeddings/{model}_X.npy` + `labels_y.npy` + `class_names.json`
  - Has `--max-samples` flag for quick testing

- **NEW** `scripts/02_run_baselines.py` (Method 3.1)
  - Loads frozen embeddings, trains LogReg / XGBoost / KNN(k=5) / KNN(k=20)
  - Records: OA, Macro F1, Kappa, Per-class F1, Confusion Matrix, Timing
  - Saves checkpoints (.pkl) and results (JSON)
  - Prints formatted Table 2 for the paper

- **NEW** `scripts/03_run_protonet.py` (Method 3.2)
  - Pure PyTorch ProtoNet with 2-layer MLP projection head
  - Episodic N-way K-shot training/evaluation
  - Tests 1-shot, 5-shot, 10-shot generalization
  - Saves checkpoints (.pt) and results (JSON)
  - Prints Table 4 for the paper

- **NEW** `scripts/04_generate_report.py`
  - Compiles results into CSV tables + PNG plots
  - Bar charts, line plots, confusion matrices
  - Baseline vs ProtoNet comparison with validation verdict

- **NEW** `config.py` — Central config (paths, models, hyperparameters, seeds)
- **NEW** `requirements.txt` — Experiment dependencies
- **NEW** `README.md` — How to run, folder structure

**Why separate folder?**
Mam explicitly said: "Avoid tightly coupling the classifier to the UI."
Heavy ML experiments (checkpoints, .npy arrays, training logs) would clutter the web UI codebase. Once the best model is found, only the final checkpoint gets copied to the FastAPI backend.

---

## 2026-06-13

### Phase 5: Dynamic World Early Stopping ✅

**What changed:**
- **NEW** `backend/dynamic_world.py` — Google Dynamic World integration module
  - Queries Earth Engine for 10m AI-classified land cover type
  - 9 land cover classes: water, trees, grass, flooded vegetation, crops, shrub & scrub, built-up, bare, snow/ice
  - Instantly halts pipeline for non-crop areas (water, trees, buildings, etc.)
  - Mock fallback for local development (coordinate-based heuristic)
  - Configurable via `EE_ENABLED`, `EE_PROJECT_ID`, `EE_SERVICE_ACCOUNT_*` env vars

- **MODIFIED** `backend/pipeline.py` — Injected DW check as Step 2
  - DW check runs between spatial validation and satellite fetch
  - If non-crop: returns `early_stopped: true` with land cover details
  - If crop: proceeds normally through full pipeline
  - Response now always includes `land_cover` dict and `early_stopped` flag

- **MODIFIED** `backend/main.py` — Updated `PredictResponse` schema
  - `early_stopped: bool` — whether DW halted the pipeline
  - `land_cover: dict | None` — DW classification result
  - ML-specific fields (prediction, probabilities, etc.) now Optional

- **MODIFIED** `backend/config.py` — Added Earth Engine configuration
  - `EE_ENABLED`, `EE_PROJECT_ID`, `EE_SERVICE_ACCOUNT_EMAIL`, `EE_SERVICE_ACCOUNT_KEY`

- **MODIFIED** `backend/.env` — Added EE placeholder variables

- **MODIFIED** `backend/requirements.txt` — Added `earthengine-api>=1.1.0`

- **NEW** `frontend/src/EarlyStopCard.jsx` — Premium rejection UI card
  - Shows detected land type with matching icon and color
  - Confidence bar and Dynamic World source indicator
  - "Resources Saved" section showing skipped heavy operations
  - Helpful tip about where to draw for best results

- **MODIFIED** `frontend/src/App.jsx` — Conditional early-stop rendering
  - Imports and renders `EarlyStopCard` when `early_stopped` is true
  - Normal `Results` component renders otherwise
  - Loading text updated to mention Dynamic World check

- **MODIFIED** `frontend/src/MapView.jsx` — Land-type polygon coloring
  - Early stopped: dashed border with DW land type color
  - Normal result: solid border with confidence color (unchanged)
  - Popup shows DW rejection info for early-stopped polygons

**Why Dynamic World instead of NDVI:**
- NDVI only measures "greenness" — forests and crops both have high NDVI
- Dynamic World uses AI to explicitly classify each 10m pixel into 9 land types
- A forest is explicitly labeled "Trees", not confused with "Crops"
- Built-up areas, water, bare ground are all caught instantly

---

### Phases 1–4: Initial Prototype ✅ (Previously Completed)

**What was built:**
- FastAPI backend with `/predict` and `/health` endpoints
- React 18 + Leaflet frontend with polygon drawing
- Dummy embedding generator + synthetic satellite patches
- 7 crop classes: Wheat, Mustard, Sugarcane, Potato, Pea, Pigeon Pea, Chickpea/Lentil
- CDSE API integration (unused in local dev — creds not set)
- Premium dark theme UI with glassmorphism, Recharts dashboard
- Documentation: ARCHITECTURE, PROJECT_OVERVIEW, PHASE_LOG, API_REFERENCE
- Code pushed to Private Git Repository
