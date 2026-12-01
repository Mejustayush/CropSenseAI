# 01 — Project Overview

> **For AI Agents**: This document gives you the complete context to understand what CropSense AI is, why it exists, who is building it, and how the pieces fit together. Read this first.

---

## 1. What Is CropSense AI?

CropSense AI is a **web-based Geographic Information System (GIS)** that classifies **crops** from **satellite imagery** using **Remote Sensing Foundation Models (RSFMs)**. A user draws a polygon on a satellite map, and the system predicts what crop is growing in that field.

### The Two Components

The project has **two decoupled components** (kept in separate folders by explicit supervisor instruction):

| Component | Location | Purpose |
|-----------|----------|---------|
| **Web UI** | `backend/` + `frontend/` | Interactive prototype — user draws polygon → gets crop prediction |
| **ML Experiments** | `crop_ml_experiments/` | Research pipeline for the paper — generates embeddings, trains classifiers, evaluates domain adaptation methods |

The ML experiments folder is where the core ML research happens. Once the best model is identified, its checkpoint is copied to the FastAPI backend to serve live predictions.

---

## 2. Research Context

### Who Is Building This?

| Role | Person | Details |
|------|--------|---------|
| **PhD Intern / Developer** | Krishnakant Sahu | IIT Kharagpur, does all the coding and experiments |
| **Supervisor** | Prof. Adway Mitra | IIT KGP, provides research direction, datasets, and feedback |
| **Supervisor (referred as "Mam")** | Prof. Priyanka (via SSH server) | Provides the compute server, datasets, and hands-on guidance |

### Publication Target

- **Paper**: "Remote Sensing Letter" — a peer-reviewed journal publication
- **Key Claim**: Foundation Models as frozen feature extractors + lightweight adaptation heads (LoRA/DoRA/DISC) can achieve robust crop classification even under severe temporal distribution shifts
- **Goal**: Build a working, publishable, reproducible ML pipeline that validates this claim

### Supervisor's Key Instructions (Verbatim Context)

1. **"Avoid tightly coupling the classifier to the UI"** — Keep ML experiments separate from the web app
2. **"Start with the smallest dataset"** — Get quick results first, then scale
3. **"Proof of Concept today"** — Immediate working results, not over-engineered perfection
4. **"Use rs-embed for 4-5 models"** — Generate embeddings from multiple Foundation Models, run baselines, then try adaptation methods
5. **"Contact Takshashila IT building"** — For deploying the web app publicly

---

## 3. The Core ML Problem

### What We're Solving

> **Problem**: Remote Sensing Foundation Models (RSFMs) extract excellent features from satellite imagery (93% accuracy on in-distribution data), but suffer **catastrophic accuracy drops** when tested on new years due to **Temporal Distribution Shift** — different weather, phenology, and planting dates cause the entire embedding space to undergo a massive uniform translation.

### The Key Discovery

The temporal shift is a **pure affine translation**. The foundation models correctly maintain internal geometric relationships between crop clusters. Only the absolute positions shift. This was proven by the Oracle Centroid Alignment experiment (CROMA: 46% → 85.5%).

### Our Research Architecture (Evolved)

```
Frozen Foundation Encoder (Prithvi/DOFA/CROMA/11 models)
         │
         ▼
  768/1024-dim Embedding
         │
    ┌────┴────────────────────────────────┐
    │                                      │
    ▼                                      ▼
SUPERVISED PATH                    UNSUPERVISED PATH
(requires 20-shot labels)         (zero-shot, no labels)
    │                                      │
    ├── LoRA (12_lora.py)          ├── DISC (10_disc_domain_adapt_cv.py)
    ├── DoRA (17_dora_cv.py) ★BEST       ├── DISC+EDL+nnPU (19_disc_edl_nnpu_cv.py)
    ├── IA3 (15_ia3_cv.py) ✗FAILED       ├── EviPU (20_evipu_cv.py) ⏳
    └── AdaLoRA (16_adalora_cv.py)        ├── Optimal Transport (20_optimal_transport_cv.py) ⏳
                                           ├── OpenMatch SOCR (21_openmatch_socr_cv.py) ⏳
                                           └── ZeroMatch (22_zeromatch_stub_cv.py) ⏳
         │
         ▼
   Crop Prediction
```

### The Research Methods (Paper Structure)

| Method | What It Does | Script | Status |
|--------|-------------|--------|--------|
| **Baseline** | Frozen FM → LogReg/XGBoost/KNN/MLP | `02_run_baselines.py` | ✅ Done |
| **OOD Detection** | MLLS + EDL uncertainty confirmation | `07,08_*.py` | ✅ Done |
| **GTCR/L2,1/nnPU** | Unsupervised structural realignment | `09-11_*.py` | ❌ Failed |
| **Fisher-LoRA** | 20-shot LoRA fine-tuning | `12,13_*.py` | ✅ Done (83.7%) |
| **DoRA** | Weight-decomposed LoRA (best supervised) | `17_dora_cv.py` | ✅ Done (86.2% spatial, 75.3% temporal) |
| **DISC** | Zero-shot FiLM-based domain adaptation | `10_disc_domain_adapt_cv.py` | ✅ Spatial, ❌ Temporal |
| **DISC+EDL+nnPU** | 3-stage mega-pipeline | `19_disc_edl_nnpu_cv.py` | ❌ Failed temporal |
| **EviPU** | Evidential PU learning | `20_evipu_cv.py` | ⏳ To test |
| **Optimal Transport** | Sinkhorn domain alignment | `20_optimal_transport_cv.py` | ⏳ To test |
| **OpenMatch SOCR** | Safe pseudo-labeling + adaptive threshold | `21_openmatch_socr_cv.py` | ⏳ To test |
| **ZeroMatch** | Multi-FM ensemble distillation | `22_zeromatch_stub_cv.py` | ⏳ To test |

---

## 4. Technology Stack

### ML / Research Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Foundation Models** | Prithvi, DOFA, CROMA, AgriFM, SatMAE, ScaleMAE, TerraFM, TerraMind, GSE, Tessera, UniverSat (11 total) | Frozen feature extractors — generate 768/1024-dim embeddings from satellite patches |
| **Embedding Extraction** | `rs-embed` library + custom routes (CROMA direct, UniverSat torch.hub) | One-line access to multiple RSFMs, handles GEE/local data fetching |
| **Classical ML** | scikit-learn (LogReg, KNN), XGBoost | Baseline classifiers on frozen embeddings |
| **Deep Learning** | PyTorch | CropMLP, ProtoNet, DISC, LoRA, DoRA, EviPU, SOCR, all adaptation methods |
| **PEFT** | Custom LoRA, DoRA, IA3, AdaLoRA implementations | Parameter-efficient fine-tuning of projection heads |
| **Domain Adaptation** | DISC (FiLM), nnPU, EDL, Optimal Transport (POT lib) | Unsupervised shift correction |
| **Hyperparameter Tuning** | Optuna (TPE sampler) | Per-fold and global hyperparameter optimization |
| **Representational Analysis** | CKA, SVCCA | Foundation model similarity/redundancy auditing |
| **Geospatial** | `rasterio`, `geopandas`, `shapely`, Google Earth Engine | Reading shapefiles, GeoTIFFs, CRS transformations |
| **Visualization** | `matplotlib`, `seaborn`, `tabulate` | Confusion matrices, training curves, paper-ready plots |

### Web UI Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Frontend** | React 18 + Vite | Single-page application |
| **Map** | Leaflet + ESRI World Imagery | Interactive satellite map with polygon drawing |
| **Charts** | Recharts | Probability bars, similarity radar charts |
| **Spatial Math** | Turf.js | AOI area calculation in the browser |
| **Backend** | FastAPI (Python 3.12) + Uvicorn | REST API for crop prediction |
| **Land Cover** | Google Earth Engine (Dynamic World) | Early stopping — detects non-crop areas before GPU processing |
| **Satellite Data** | CDSE (Copernicus Data Space Ecosystem) | On-demand Sentinel-2 image fetching |

### Infrastructure

| Component | Detail |
|-----------|--------|
| **Dev machine** | Windows 11 (local) — code editing only |
| **Server** | IIT KGP `amgpus` Linux server (`priyanka@10.71.9.x`) via VS Code Remote-SSH |
| **GPU** | NVIDIA A40 (46 GiB VRAM) — for all training and inference |
| **Conda env** | `web_ui` — Python 3.12 |
| **Code path (server)** | `/home/priyanka/crop_ml_experiments/` |
| **Embeddings path (NAS)** | `/home/priyanka/nas/crop_ml_experiments_extension/` |
| **Config** | `config_v4.py` — master configuration with OS-aware path switching |
| **Workflow** | Edit locally on Windows → sync to server → run on server → pull results |

---

## 5. Crop Classes

### DACIA5 Dataset (12 classes — Primary)

Used in the ML experiments pipeline:

| Code | Class | Present in 2024 Test Set? |
|------|-------|--------------------------|
| 101 | Wheat | ✅ Yes |
| 108 | Alfalfa | ✅ Yes |
| 131 | Barley | ❌ No (absent) |
| 151 | Beans | ✅ Yes |
| 202 | Rapeseed | ✅ Yes |
| 253 | Clover | ✅ Yes |
| 254 | Grass_mixtures | ❌ No (absent) |
| 1010 | Corn | ✅ Yes |
| 2037 | Sunflower | ❌ No (absent) |
| 3017 | Soybean | ✅ Yes |
| 9747 | Fallow | ❌ No (absent) |
| 9748 | Pasture | ✅ Yes |

> **Critical Issue**: 4 classes are NOT present in the 2024 test set, which artificially deflates Macro-F1 scores. Scripts handle this via absent class masking.

### UP Rabi Crop Dataset (7 classes — Planned)

| # | Class | Type |
|---|-------|------|
| 1 | Wheat | Primary Rabi cereal |
| 2 | Mustard | Oilseed |
| 3 | Sugarcane | Cash crop (perennial) |
| 4 | Potato | Tuber crop |
| 5 | Pea | Legume |
| 6 | Pigeon Pea | Pulse (Arhar/Toor) |
| 7 | Chickpea/Lentil | Pulse/legume |

---

## 6. Key Design Principles

1. **Decoupled Architecture**: Web UI and ML experiments are separate folders — supervisor's explicit instruction
2. **Foundation Model as Frozen Encoder**: We do NOT fine-tune the full FM. We extract embeddings and train lightweight heads (LoRA/DoRA adapters in the projection MLP, not the FM itself).
3. **LayerNorm + GELU everywhere**: ReLU causes dead neurons, BatchNorm stores stale OOD statistics. All MLPs use LayerNorm + GELU.
4. **Rigorous CV**: All experiments use Leave-One-Year-Out Temporal CV and 5-Fold GroupKFold Spatial CV with spatial leakage prevention.
5. **Reproducibility**: All random seeds fixed (42), all hyperparameters in `config_v4.py`, all results saved as JSON/CSV with timestamped filenames.
6. **Logging & Checkpoints**: Every script logs epoch-wise progress (acc, F1, kappa), saves checkpoints with DD-MM-YYYY timestamps, and routes logs to `LOGS_DIR`.
7. **Open to Any Approach**: We are actively exploring different models, datasets, and techniques to find the best solution for the temporal shift problem.
