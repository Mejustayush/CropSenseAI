# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
python main.py                          # starts uvicorn on :8000 with --reload
# or: uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# CLI test (no UI needed)
python run_phase1.py --lon 80.946 --lat 26.846
```

### Frontend (React/Vite)
```bash
cd frontend
npm install
npm run dev      # :5173
npm run build    # production build
```

### ML Experiments (amgpus server only, GPU required)

All executables live in `crop_ml_experiments/scripts/`. `config_v4.py` stays at
`crop_ml_experiments/` root - it defines `EXP_ROOT = Path(__file__).parent`, from
which every output directory is derived, so moving it silently relocates
`results/`, `embeddings/` and `checkpoints/`.

```bash
cd crop_ml_experiments
pip install -r requirements.txt
python scripts/01_generate_embeddings_v5.py   # DACIA5 patches → {model}_X.npy, all backbones
python scripts/02_run_baselines_v4.py         # Table 2 — LogReg/XGB/KNN/CropMLP
python scripts/23_peft_comparison_cv.py       # PEFT comparison (9 methods)
python scripts/18_ensemble_fusion_cv.py       # ensemble fusion
```

**Two layouts, one codebase.** Locally the tree has a `scripts/` subdirectory;
on amgpus everything is flat in `/home/priyanka/weak_super`, with no `scripts/`
level (see `reports/appendix/C_reproduction.tex`). Scripts therefore locate
`config_v4.py` by walking upwards rather than by a hardcoded depth:

```python
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config
```

Use this block in any new script. A hardcoded `Path(__file__).parent.parent` runs
locally but fails on the server.

## Architecture

Two independent systems share this repo:

### 1. Web UI Prototype (`backend/` + `frontend/`)

**Data flow**: User draws polygon on Leaflet map → Turf.js validates area ≤ 1 km² client-side → `POST /predict {geometry, model_id}` → `pipeline.run_pipeline()` returns prediction JSON → React dashboard renders results.

**Backend modules**:
- `config.py` - single source of truth; all other modules import from here; `.env` overrides
- `pipeline.py` - the only file that orchestrates the full ML flow (spatial → Dynamic World → satellite → NDVI → embedding → classify → similarity)
- `dynamic_world.py` - **early stopping**: if GEE (or its mock) says the polygon isn't cropland, pipeline exits before any GPU work
- `satellite_fetcher.py` - CDSE Processing API for real Sentinel-2 patches; falls back to synthetic numpy when no credentials
- `spatial_utils.py` - Shapely/pyproj: polygon repair, area (EPSG:6933), centroid, bbox

**Two embedding modes** controlled by `EMBEDDING_MODEL` env var (mutable at request time via `config.EMBEDDING_MODEL = req.model_id`):
- `dummy` - deterministic 768-dim from patch statistics, no GPU needed
- `prithvi` - loads `ibm-nasa-geospatial/Prithvi-100M` from HuggingFace (~400 MB, cached after first call)

**Frontend** (`frontend/src/`): `App.jsx` holds state; `MapView.jsx` handles Leaflet + polygon drawing; `Results.jsx` renders the prediction dashboard; `EarlyStopCard.jsx` shown when `early_stopped=true`; `api.js` wraps axios calls.

### 2. ML Experiments Research Pipeline (`crop_ml_experiments/`)

Produces tables/figures for a *Remote Sensing Letter* paper. Runs on the `amgpus` server (NVIDIA A40).

**Layout**:
- `crop_ml_experiments/config_v4.py` - single source of truth, stays at the root
- `crop_ml_experiments/scripts/` - every executable
- `crop_ml_experiments/scripts/future/` - written but never run
- `archive/superseded_scripts/` - older versions, kept for reference, not runnable paths

**Script sequence** (canonical per `reports/appendix/A_script_inventory.tex`):
1. `scripts/01_generate_embeddings_v5.py` - loads DACIA5 32×32 GeoTIFF patches via rasterio, passes through frozen foundation models via `rs-embed`, saves `{model}_X.npy` + `labels_y.npy`
2. `scripts/02_run_baselines_v4.py` - trains LogReg/XGB/KNN/CropMLP on saved embeddings; produces Table 2
3. `scripts/23_peft_comparison_cv.py` - the corrected PEFT harness; 9 methods via `scripts/peft_methods.py`
4. `scripts/18_ensemble_fusion_cv.py` - Top-K / Weighted / SVE / Stacking fusion, both protocols, both datasets

**Shared modules inside `scripts/`** - these are imported by sibling scripts and
must stay co-located with them:
- `12_lora.py` - LoRA layers and data loading. Loaded by **11 scripts** through
  `importlib.util.spec_from_file_location("fisher_lora", Path(__file__).parent / "12_lora.py")`.
  Renamed from `12_fisher_lora.py` on 2026-08-07 because its EWC penalty
  evaluated to exactly 0.0, making it plain LoRA. The `sys.modules["fisher_lora"]`
  alias was deliberately left unchanged so existing consumers keep working.
  Note `"fisher_lora"` is *also* a genuine method name in `peft_methods.py`'s
  `METHOD_SPECS` - that is a different thing and appears in results JSON.
- `peft_methods.py`, `rabi_data.py`, `torch_probe.py` - plain sibling imports
- `use_croma.py` - imported by `01_generate_embeddings_v5.py`,
  `01d_generate_rabi_pixel_embeddings.py` and `18_benchmark_speed.py`

**Foundation models** (via `rs-embed` library):
- Prithvi-100M: requires exactly 6 Sentinel-2 bands at indices `[1,2,3,8,10,11]` from the 12-band DACIA5 patches
- DOFA, ScaleMAE, GSE/AlphaEarth: accessed via `get_embedder_cls(model_id)()` from rs-embed

**rs-embed API** (fixed working form after debugging):
```python
emb_obj = embedder.get_embedding(
    spatial=PointBuffer(lon=lon, lat=lat, buffer_m=160),
    temporal=TemporalSpec.year(2024),   # GSE; use TemporalSpec.range() for Prithvi
    output=OutputSpec.grid(),           # no scale_m, no FetchSpec
    backend="gee",
    sensor=None
)
```

**Embedding pooling**: `OutputSpec.grid()` returns a spatial token grid (e.g. 14×14×768 for Prithvi on 32×32 input = 150,528-dim raw). Two pooling strategies: `masked_grid` (mask-weighted mean over crop tokens) and `pooled` (global average) → both reduce to 768-dim.

## Key Environment Variables (`backend/.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `EMBEDDING_MODEL` | `dummy` | `dummy` or `prithvi` |
| `CDSE_CLIENT_ID/SECRET` | (empty) | Copernicus satellite data; falls back to synthetic if unset |
| `EE_ENABLED` | `false` | Enable real Google Earth Engine for Dynamic World; mock used otherwise |
| `EE_PROJECT_ID`, `EE_SERVICE_ACCOUNT_EMAIL`, `EE_SERVICE_ACCOUNT_KEY` | (empty) | GCP service account for EE |

## amgpus Server

```bash
ssh priyanka@10.71.9.15          # password in local memory

# Monitor
nvidia-smi                        # GPU utilization
htop                              # CPU/RAM
tail -f execution_log.txt         # live log output

# Screen sessions (GPU jobs run detached)
screen -ls                        # list sessions
screen -S <name>                  # new session
screen -r <name>                  # reattach
# Ctrl+A D to detach without killing
```

**Working directory**: `/home/priyanka/crop_ml_experiments`

Scripts live **flat** in that directory, not under `scripts/`. `07_mlls_correction.py`
is at the root, so `python scripts/07_...` fails on the server. Some older notes
refer to `/home/priyanka/weak_super`; that path no longer exists.

**Conda env**: `web_ui` - this is the only env to use for experiment runs.

```bash
# `conda` is not on PATH under a non-interactive ssh session, and
# `conda run -n <env>` fails on this box (libmambapy entry-point error).
# Call the env's interpreter directly:
/home/priyanka/anaconda3/envs/web_ui/bin/python -u 07_mlls_correction.py

# detached, which is how every real run should go
screen -dmS <name> bash -c '/home/priyanka/anaconda3/envs/web_ui/bin/python -u \
    <script>.py <args> > log_<name>.txt 2>&1'
```

`weak_super_env` **does not exist** - it was in these notes for months and every
reference to it was wrong. Other envs on the box (`crop_classification`,
`geo_env`) do have torch and sklearn and will appear to work, but they carry
different scikit-learn versions and **change published numbers**: the same
`07_mlls_correction.py` run under `crop_classification` (sklearn 1.6.1) moved
AgriFM's raw 2024 accuracy by 0.69 points versus `web_ui`, and flipped the sign
of DOFA's MLLS delta. Never mix envs across runs that share a table.

**Embeddings live on the NAS path**, not under the repo:
`/home/priyanka/nas/crop_ml_experiments_extension/embeddings_{dacia,rabi}/`.
Note `nas` is a plain directory on the same 100%-full `/dev/sda5` as `/home`, not
a separate mount - only `/` (`/dev/sda4`) has free space.

**DACIA5 dataset**: https://zenodo.org/records/14915950 - download and extract into `crop_ml_experiments/data/AI4AGRI_DACIA5/`

## Deployment

Dev and prod run on the same `amgpus` server (10.71.9.15). Nginx reverse-proxies `:80/:443` to React static build and `/api/*` to FastAPI on `:8000`. Qdrant and PostGIS run in Docker containers on the same machine. Python runs in a Conda env (`web_ui`, Python 3.12) - not Docker - for direct GPU and local TIFF access.

Dev workflow: edit locally → push to GitHub → pull on amgpus → restart uvicorn.
