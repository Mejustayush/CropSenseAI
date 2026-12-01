# 02 — System Architecture

> **For AI Agents**: This document explains how the system is structured, how data flows through it, and how the deployment works.

---

## 1. High-Level Architecture (Two Systems)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          CropSense AI Project                              │
│                                                                             │
│  ┌─── Web UI (Prototype) ──────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  React Frontend (Vite)     ←→     FastAPI Backend (Python 3.12)     │   │
│  │  • Map + polygon drawing           • POST /predict endpoint         │   │
│  │  • Turf.js AOI validation           • Dynamic World early stopping  │   │
│  │  • Results dashboard                • Satellite data fetching       │   │
│  │  • EarlyStopCard component          • Embedding generation          │   │
│  │                                     • Classification head           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─── ML Experiments (Research) ───────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  01: Embedding generation    →  02: Baselines (LogReg/XGB/KNN)     │   │
│  │  (Prithvi/DOFA/ScaleMAE)         03: ProtoNet (few-shot)           │   │
│  │                                   04: Continual Learning (DER++)    │   │
│  │                                   05: Temporal XAI (Captum)         │   │
│  │  03: LoRA Fine-Tuning             06: Report Generation            │   │
│  │  (Prithvi-100M + peft)                                              │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  Connection: Best model checkpoint from experiments → backend/pipeline.py  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Web UI Data Flow (Step by Step)

```
User draws polygon on satellite map
        │
        ▼
[1] Turf.js: area ≤ 1 km²?  ──NO──► Block with error
        │ YES
        ▼
[2] POST /predict { geometry, model_id }
        │
        ▼
[3] spatial_utils.py
    ├── geojson_to_polygon()  → Shapely Polygon
    ├── validate_and_repair() → fix topology
    ├── check_aoi_area()      → EPSG:6933 projection, area in m²
    ├── get_centroid()        → (lon, lat)
    └── get_bbox()            → buffered bounding box
        │
        ▼
[4] ★ dynamic_world.py (Early Stopping)
    ├── EE enabled?  → query Google Dynamic World dataset
    │   └── Get dominant land cover class at 10m resolution
    └── EE disabled? → mock (coordinate-based heuristic)
        │
        ├── NOT crops (water/trees/built/bare/snow) ──► EARLY EXIT
        │   └── Return: early_stopped=True, land_cover={class, label, color}
        │       Frontend shows EarlyStopCard (no GPU wasted)
        │
        └── crops (or grass with warning) ──► CONTINUE
            │
            ▼
[5] satellite_fetcher.py
    ├── CDSE credentials set? → fetch_sentinel2_patch(bbox)
    │   └── CDSE Processing API → 6-band GeoTIFF → numpy (6, 64, 64)
    └── No credentials?      → _synthetic_patch()
        │
        ▼
[6] pipeline._compute_ndvi(patch) → vegetation indicator
        │
        ▼
[7] pipeline._get_embedding(patch)
    ├── model="dummy"   → deterministic 768-dim from patch stats
    └── model="prithvi" → Prithvi-100M via HuggingFace
        │
        ▼
[8] pipeline._classify(embedding)
    └── Linear projection + softmax → 7 crop classes
        │
        ▼
[9] pipeline._mock_similarity(embedding)
    └── Cosine similarity vs. synthetic stored vectors
        │ (→ will be replaced by Qdrant search)
        │
        ▼
[10] Return JSON to frontend → Dashboard renders results
```

---

## 3. ML Experiments Data Flow (Updated July 2026)

```
Dataset (DACIA5 32×32 patches / UP Rabi shapefile → GEE)
    │
    ▼
┌───────────────────────────────────────────────────────────┐
│  01_generate_embeddings_v5.py (Master Embedding Script)   │
│  Route A: gse, tessera → GEE precomputed cloud fetch     │
│  Route B: universat → torch.hub 14-band fused            │
│  Route C: dofa → wavelength-conditioned direct path      │
│  Route D: prithvi, croma, agrifm, etc. → rs-embed       │
│  Output: NAS/{model_id}/{model_id}_train_X.npy           │
└────────────────────┬──────────────────────────────────────┘
                     │
                     ▼
    NAS: embeddings_dacia/{model}/*.npy  (11 FMs × 768/1024-dim)
                     │
       ┌─────────────┼──────────────────────────────────────┐
       ▼             ▼                                      ▼
   ┌────────┐   ┌──────────────────────┐   ┌──────────────────────────┐
   │ 02:    │   │ OOD Detection        │   │ Domain Adaptation        │
   │Baseline│   │ 07: MLLS Correction  │   │                          │
   │LogReg  │   │ 08: EDL Uncertainty  │   │ SUPERVISED (20-shot):    │
   │XGBoost │   └──────────────────────┘   │ 12: Fisher-LoRA          │
   │KNN     │                              │ 14: ProtoNet CV          │
   │CropMLP │   ┌──────────────────────┐   │ 15: IA3 (failed)        │
   └────────┘   │ Unsupervised v1      │   │ 16: AdaLoRA             │
                │ 09: GTCR (failed)    │   │ 17: DoRA ★ BEST         │
                │ 10: L2,1 (failed)    │   │ 17: Fisher-DoRA         │
                │ 11: nnPU (failed)    │   │                          │
                └──────────────────────┘   │ UNSUPERVISED (zero-shot):│
                                           │ 10: DISC (spatial ✅)    │
                ┌──────────────────────┐   │ 19: DISC+EDL+nnPU ❌     │
                │ Unsupervised v2      │   │ 20: EviPU ⏳             │
                │ (CURRENT WORK)       │   │ 20: Optimal Transport ⏳ │
                │ Scripts 20-22        │   │ 21: OpenMatch SOCR ⏳    │
                └──────────────────────┘   │ 22: ZeroMatch ⏳         │
                                           └──────────────────────────┘
                     │
                     ▼
    16: CKA/SVCCA Audit (FM similarity/redundancy analysis)
    18: Benchmark Speed (inference latency per adapter)
```

---

## 4. Deployment Architecture

```
┌─── Internet ──────────────────────────────────────────────────┐
│                                                                │
│  Users: https://crop-classifier.iitkgp.ac.in                  │
│                     │                                          │
│  ┌── Takshashila IT ┤── public domain + port forwarding ──┐   │
│  │                   ▼                                     │   │
│  │  ┌── amgpus server (10.71.9.x) ─────────────────────┐  │   │
│  │  │                                                    │  │   │
│  │  │  Nginx (reverse proxy)                             │  │   │
│  │  │  ├── :80/:443 → React build (static files)        │  │   │
│  │  │  └── /api/*   → FastAPI (:8000)                    │  │   │
│  │  │                                                    │  │   │
│  │  │  Conda env: web_ui (Python 3.12)                   │  │   │
│  │  │  ├── FastAPI + uvicorn                             │  │   │
│  │  │  ├── PyTorch + Prithvi-100M (A40 GPU)              │  │   │
│  │  │  └── rasterio, shapely, geopandas                  │  │   │
│  │  │                                                    │  │   │
│  │  │  Docker containers:                                │  │   │
│  │  │  ├── Qdrant  (:6333) — vector search               │  │   │
│  │  │  └── PostGIS (:5432) — spatial database             │  │   │
│  │  │                                                    │  │   │
│  │  │  Local data:                                       │  │   │
│  │  │  ├── /home/priyanka/nas/UpCropMapData/             │  │   │
│  │  │  │   ├── Rabi_gt_2024.shp                          │  │   │
│  │  │  │   └── UP/*.tif (14-band Sentinel)               │  │   │
│  │  │  └── /home/priyanka/UP_cm/ (shapefiles)            │  │   │
│  │  └────────────────────────────────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────┘
```

### Key Deployment Facts

| Aspect | Detail |
|--------|--------|
| **Dev + Deploy = Same Machine** | Code is developed AND deployed on the same `amgpus` server |
| **Dev workflow** | Edit locally on Windows → sync/push to server → run experiments on server → pull results |
| **Code path** | `/home/priyanka/crop_ml_experiments/` |
| **Embeddings path** | `/home/priyanka/nas/crop_ml_experiments_extension/` (NAS, due to low local storage) |
| **Python env** | Conda `web_ui` (Python 3.12) — runs directly (not Docker) for GPU access |
| **Config** | `config_v4.py` — OS-aware path switching (Windows vs Linux, local vs NAS) |
| **Databases** | Qdrant + PostGIS planned (Docker containers on server) |

---

## 5. Coordinate Reference Systems

| Context | CRS | Notes |
|---------|-----|-------|
| Frontend GeoJSON | EPSG:4326 | WGS 84 (lon, lat) |
| Area calculation | EPSG:6933 | World Cylindrical Equal Area |
| CDSE API | EPSG:4326 | Same as input |
| Local TIFFs | Varies | Reprojected via rasterio on-the-fly |
| Shapefiles | EPSG:4326 | Converted if needed via geopandas |

---

## 6. Environment Configuration

### Backend `.env` Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `EMBEDDING_MODEL` | `dummy` | `dummy` for synthetic, `prithvi` for real GPU inference |
| `API_HOST` | `0.0.0.0` | FastAPI bind address |
| `API_PORT` | `8000` | FastAPI port |
| `CDSE_CLIENT_ID` | (empty) | Copernicus Data Space credentials |
| `CDSE_CLIENT_SECRET` | (empty) | Copernicus Data Space credentials |
| `EE_ENABLED` | `false` | Enable Google Earth Engine for Dynamic World |
| `EE_PROJECT_ID` | (empty) | GCP project ID for Earth Engine |
| `EE_SERVICE_ACCOUNT_EMAIL` | (empty) | GCP service account email |
| `EE_SERVICE_ACCOUNT_KEY` | (empty) | Path to GCP service account key file |
