# CropSense AI — System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    REACT FRONTEND (Vite)                        │
│                                                                 │ 
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────┐  │
│  │  MapView     │  │ AOI Check    │  │ Results Dashboard     │  │
│  │  (Leaflet +  │  │ (Turf.js     │  │ (Recharts: bars,      │  │
│  │   Draw)      │  │  area calc)  │  │  radar, metadata)     │  │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬────────────┘  │
│         │   GeoJSON        │ area check          ▲              │
│         └────────┬─────────┘                     │              │
│                  ▼                               │              │
│          POST /predict                    JSON response         │
│                                          ┌──────┴──────┐        │
│                                          │ early_stopped│        │
│                                          │ ? EarlyStop  │        │
│                                          │ : Results    │        │
│                                          └─────────────┘        │
└──────────────────┬───────────────────────────────┬──────────────┘
                   │           HTTP                │
┌──────────────────▼───────────────────────────────┴──────────────┐
│                   FASTAPI BACKEND (:8000)                       │
│                                                                 │
│  main.py                                                        │
│  ├── POST /predict  ← receives GeoJSON geometry                 │
│  ├── GET  /health   ← liveness check                            │
│  │                                                              │
│  pipeline.py  (orchestrates everything)                         │
│  ├── spatial_utils.py      → validate, centroid, bbox           │
│  ├── dynamic_world.py      → ** DW land cover check (NEW) **   │
│  │   ├── Earth Engine API  → real 10m land cover classification │
│  │   └── mock fallback     → coordinate heuristic for local dev │
│  │                                                              │
│  │   ┌── if NOT crops ──── early_stopped=True (skip below) ──┐  │
│  │   └── if crops ──────── proceed with full pipeline ───────┘  │
│  │                                                              │
│  ├── satellite_fetcher.py  → CDSE API or synthetic patch        │
│  ├── _get_embedding()      → dummy or Prithvi-100M              │
│  ├── _classify()           → softmax over 7 crop labels         │
│  └── _mock_similarity()    → cosine similarity (→ Qdrant later) │
│                                                                 │
│  config.py  ← .env file (CDSE, EE, model, ports)                │
└─────────────────────────────────────────────────────────────────┘
```

## Deployment Architecture (IIT KGP amgpus Server)

```
┌─── Internet ───────────────────────────────────────────────┐
│                                                             │
│  Users access:  https://crop-classifier.iitkgp.ac.in       │
│                        │                                    │
│  ┌─── Takshashila IT ─┤── public domain + firewall ───┐    │
│  │                     ▼                               │    │
│  │  ┌─── amgpus server (10.71.9.x) ────────────────┐  │    │
│  │  │                                               │  │    │
│  │  │  Nginx (reverse proxy)                        │  │    │
│  │  │  ├── :80/:443 → React build (static files)    │  │    │
│  │  │  └── /api/*   → FastAPI (:8000)               │  │    │
│  │  │                                               │  │    │
│  │  │  Conda env: web_ui_poc (Python 3.12)          │  │    │
│  │  │  ├── FastAPI + uvicorn                        │  │    │
│  │  │  ├── PyTorch + Prithvi-100M (A40 GPU)         │  │    │
│  │  │  └── rasterio, shapely, geopandas             │  │    │
│  │  │                                               │  │    │
│  │  │  Docker containers:                           │  │    │
│  │  │  ├── Qdrant  (:6333) — vector search          │  │    │
│  │  │  └── PostGIS (:5432) — spatial database       │  │    │
│  │  │                                               │  │    │
│  │  │  Local data:                                  │  │    │
│  │  │  └── /home/priyanka/nas/UpCropMapData/        │  │    │
│  │  │      ├── Rabi_gt_2024.shp                     │  │    │
│  │  │      └── UP/*.tif (14-band Sentinel)          │  │    │
│  │  └───────────────────────────────────────────────┘  │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow (Step by Step)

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
[4] ★ dynamic_world.py (NEW — Early Stopping)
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
        │   └── Realistic random spectral values
        │
        ▼
[6] pipeline._compute_ndvi(patch)
    └── Still useful as a field-level vegetation indicator
        │
        ▼
[7] pipeline._get_embedding(patch)
    ├── model="dummy"   → deterministic 768-dim from patch stats
    └── model="prithvi" → Prithvi-100M via HuggingFace
        │
        ▼
[8] pipeline._classify(embedding)
    └── Linear projection + softmax → 7 classes:
        Wheat, Mustard, Sugarcane, Potato, Pea, Pigeon Pea, Chickpea/Lentil
        │
        ▼
[9] pipeline._mock_similarity(embedding)
    └── Cosine similarity vs. synthetic stored vectors
        │ (→ will be replaced by Qdrant search)
        │
        ▼
[10] Return JSON response to frontend
     ├── early_stopped: false
     ├── land_cover: {dw_class, dw_label, dw_confidence, ...}
     ├── prediction, probabilities
     ├── similarity scores
     ├── NDVI, centroid, area, patch shape
     └── processing time
        │
        ▼
[11] Frontend renders:
     ├── early_stopped? → EarlyStopCard (rejection + land type info)
     └── normal?        → Results dashboard:
         ├── Prediction card (crop badge + confidence bar)
         ├── Probability bar chart (Recharts)
         ├── Similarity radar chart
         ├── Pipeline metadata table
         └── Polygon colored by confidence (green/amber/red)
```

## File Structure

```
ui_crop_clf/                          ← your Windows workspace
├── backend/                          ← copy to amgpus server
│   ├── main.py                       # FastAPI app + endpoints
│   ├── config.py                     # All settings from .env
│   ├── pipeline.py                   # ML pipeline orchestrator
│   ├── dynamic_world.py              # ★ Dynamic World early stopping (NEW)
│   ├── spatial_utils.py              # Polygon math (shapely, pyproj)
│   ├── satellite_fetcher.py          # CDSE API + synthetic fallback
│   ├── run_phase1.py                 # CLI test script
│   ├── requirements.txt              # Python dependencies
│   └── .env                          # Environment variables
│
├── frontend/                         ← copy to amgpus server
│   ├── index.html                    # HTML entry point
│   ├── vite.config.js                # Vite configuration
│   ├── package.json                  # Node dependencies
│   ├── .env                          # VITE_API_URL
│   └── src/
│       ├── main.jsx                  # React entry point
│       ├── index.css                 # Design system (dark theme)
│       ├── App.jsx                   # Main layout + state
│       ├── MapView.jsx               # Leaflet map + draw controls
│       ├── Results.jsx               # Dashboard cards + charts
│       ├── EarlyStopCard.jsx         # ★ DW rejection card (NEW)
│       └── api.js                    # Axios API client
│
├── docs/                             ← project documentation
│   ├── PROJECT_OVERVIEW.md
│   ├── ARCHITECTURE.md               # This file
│   ├── PHASE_LOG.md
│   ├── API_REFERENCE.md
│   └── CHANGES.md                    # ★ Daily changelog (NEW)
│
└── test_local_extraction.py          # Original POC script
```

> **Note on structure vs. implementation plan:** The plan proposed a deeper directory structure (`app/models/`, `app/services/`, `app/routers/`). For the prototype, we simplified to flat files in `backend/` for faster iteration. When the project grows (Qdrant, PostGIS, auth), we'll refactor into the deeper structure.

## Coordinate Reference Systems

| Context           | CRS        | Notes                              |
|-------------------|------------|-------------------------------------|
| Frontend GeoJSON  | EPSG:4326  | WGS 84 (lon, lat)                  |
| Area calculation  | EPSG:6933  | World Cylindrical Equal Area        |
| CDSE API          | EPSG:4326  | Same as input                       |
| Local TIFFs       | Varies     | Reprojected via rasterio on-the-fly |

## Environment Setup

| Component | How to run | Where |
|-----------|-----------|-------|
| Python/FastAPI | Directly in Conda `web_ui_poc` | amgpus server |
| React/Vite | `npm run dev` or `npm run build` | amgpus server |
| Earth Engine | `pip install earthengine-api` + service account key | amgpus server |
| Qdrant | `docker run -p 6333:6333 qdrant/qdrant` | amgpus server (Docker) |
| PostGIS | `docker run -p 5432:5432 postgis/postgis` | amgpus server (Docker) |
| Nginx | System service (reverse proxy) | amgpus server |

## Security Notes (Prototype)

- **No authentication** — open access for prototype (researchers/reviewers can test freely)
- CDSE credentials stored in `.env` (not committed to git)
- CORS allows localhost only (will add public domain when deployed)
- AOI hard limit (1 km²) prevents accidental DoS
