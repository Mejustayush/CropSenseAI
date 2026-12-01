# CropSense AI — Project Overview

## What is this?

A web-based geographic information system (GIS) that classifies **Rabi crops** from satellite imagery using **Remote Sensing Foundation Models (RSFMs)**. Users draw a polygon on a satellite map, and the system predicts the crop type with confidence and uncertainty scores.

## Crop Classes (7)

| # | Class | Description |
|---|-------|-------------|
| 1 | Wheat | Primary Rabi cereal crop |
| 2 | Mustard | Oilseed crop |
| 3 | Sugarcane | Cash crop (perennial) |
| 4 | Potato | Vegetable/tuber crop |
| 5 | Pea | Legume crop |
| 6 | Pigeon Pea | Pulse crop (Arhar/Toor) |
| 7 | Chickpea/Lentil | Pulse/legume crop |

> **Note:** "Mango Orchard" and "Vegetable" were in the original dataset but excluded due to insufficient sample sizes. "Fallow" is not a class.

## How does it work?

1. **User draws a polygon** on a satellite map to mark a field
2. **Dynamic World pre-check** queries Google Earth Engine for land cover type
   - If NOT cropland (water, forest, buildings, etc.) → pipeline halts instantly
   - If cropland → proceed to step 3
3. **Backend fetches a Sentinel-2 image patch** for that location (from CDSE or local TIFF)
4. **Foundation model generates an embedding** (768-dim vector capturing spectral/spatial features)
5. **Vector database performs similarity search** to find matching crop types
6. **Classification head predicts the crop** with confidence score and uncertainty

## Dynamic World Early Stopping

Before running the heavy GPU-based ML pipeline, we use **Google Dynamic World** —
a 10-meter resolution, AI-classified land cover dataset — to instantly detect
non-crop areas. This prevents wasting GPU time on oceans, buildings, and forests.

| Dynamic World Class | Action | Why |
|---------------------|--------|-----|
| **Crops** | ✅ Proceed | Send to Prithvi + classifier |
| **Trees** | ⛔ Halt | NDVI can't distinguish trees from crops, but DW can |
| **Water** | ⛔ Halt | Oceans, rivers, lakes |
| **Built-Up** | ⛔ Halt | Cities, roads, buildings |
| **Bare Ground** | ⛔ Halt | Desert, rock |
| **Grass** | ⚠️ Warning | Could be young crop or pasture — proceed with caution |
| **Snow/Ice** | ⛔ Halt | Not applicable |

> **Why Dynamic World > NDVI?** NDVI only measures "greenness" — a dense forest
> and a dense wheat field both have NDVI > 0.6. Dynamic World uses AI to
> explicitly classify each pixel into 9 land types, giving definitive answers.

## Key Design Principles

- **Global coverage**: Works anywhere on Earth (not limited to Uttar Pradesh)
- **Dual data source**: Local GeoTIFFs for pre-downloaded areas, CDSE API for on-demand global access
- **Prototype-first**: Runs fully with synthetic data (no GPU, no API keys needed)
- **Open access**: No authentication for the prototype — anyone with the URL can use it
- **Swap-ready**: Replace `EMBEDDING_MODEL=dummy` with `prithvi` to switch to real ML inference

## Technology Stack

| Layer       | Technology                              |
|-------------|----------------------------------------|
| Frontend    | React 18 + Vite, Leaflet, Turf.js, Recharts |
| Backend     | FastAPI (Python 3.12), uvicorn         |
| ML Engine   | PyTorch, HuggingFace Transformers      |
| Foundation  | Prithvi-100M (IBM-NASA) or dummy mock  |
| Geospatial  | Shapely, PyProj, Rasterio, GeoPandas   |
| Satellite   | Copernicus Data Space Ecosystem (CDSE)  |
| Land Cover  | Google Dynamic World (Earth Engine)     |
| Vector DB   | Qdrant (Docker — planned Phase 6)      |
| Spatial DB  | PostGIS (Docker — planned Phase 9)     |

## Development & Deployment Environment

| Aspect | Detail |
|--------|--------|
| **Dev machine** | Windows 11 (local) — code editing only |
| **Dev/deploy server** | IIT KGP `amgpus` Linux server (`priyanka@10.71.9.x`) via VS Code Remote-SSH |
| **Conda env** | `web_ui_poc` (Python 3.12) |
| **GPU** | NVIDIA A40 (46 GiB VRAM) — for Prithvi inference |
| **Data location** | `/home/priyanka/nas/UpCropMapData/UP/` (local to server) |
| **Shapefile** | `/home/priyanka/nas/UpCropMapData/Rabi_gt_2024.shp` |
| **Docker usage** | Only for databases (Qdrant, PostGIS) — Python code runs directly in Conda |
| **Public access** | Via IIT KGP Takshashila IT building (domain mapping + firewall/port-forwarding) |

### Workflow

1. **Edit code locally** on Windows (`c:\Desktop\ui_crop_clf`)
2. **Copy/push to** the `amgpus` server (via git or scp)
3. **Run and test** on the server via VS Code Remote-SSH
4. **Contact Takshashila IT** to get a public domain (e.g., `crop-classifier.iitkgp.ac.in`) pointing to the server's internal IP

## Running the Prototype

```bash
# Backend (on the amgpus server)
cd backend
pip install -r requirements.txt
python main.py
# → API at http://localhost:8000, Swagger at /docs

# Frontend (separate terminal)
cd frontend
npm install
npm run dev
# → UI at http://localhost:5173
```

Open `http://localhost:5173` → draw a polygon → click "Predict Crop".
