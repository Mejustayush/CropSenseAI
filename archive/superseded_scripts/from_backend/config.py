"""
config.py  –  single source of truth for all settings.
Every other module imports from here. Never hardcode values elsewhere.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# ── CDSE / Sentinel Hub ───────────────────────────────────────────────────────
CDSE_CLIENT_ID     = os.getenv("CDSE_CLIENT_ID", "")
CDSE_CLIENT_SECRET = os.getenv("CDSE_CLIENT_SECRET", "")

# ── Paths ─────────────────────────────────────────────────────────────────────
# Point this at your actual shapefile on the SSH server
SHAPEFILE_PATH = Path(os.getenv("SHAPEFILE_PATH", BASE_DIR / "data" / "Rabi_gt_2024.shp"))
OUTPUT_DIR     = Path(os.getenv("OUTPUT_DIR", BASE_DIR / "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Patch / AOI ───────────────────────────────────────────────────────────────
PATCH_SIZE_PX   = 64            # pixels
RESOLUTION_M    = 10            # metres per pixel (Sentinel-2 10m bands)
MAX_AOI_AREA_M2 = 1_000_000     # 1 km² hard limit

# ── Sentinel-2 bands fetched from CDSE ───────────────────────────────────────
# Prithvi expects 6 bands: Blue, Green, Red, Narrow-NIR, SWIR1, SWIR2
S2_BANDS   = ["B02", "B03", "B04", "B8A", "B11", "B12"]
DATE_START = os.getenv("DATE_START", "2023-11-01")   # Rabi season start
DATE_END   = os.getenv("DATE_END",   "2024-03-31")   # Rabi season end
MAX_CLOUD_PCT = int(os.getenv("MAX_CLOUD_PCT", "20"))

# ── Embedding model ───────────────────────────────────────────────────────────
# "prithvi"  →  uses HuggingFace ibm-nasa-geospatial/Prithvi-100M
# "dummy"    →  returns a random vector (useful when CDSE creds not set yet)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "dummy")

# ── FastAPI ───────────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# ── CORS: React dev server + production domain ────────────────────────────────
ALLOWED_ORIGINS = [
    "http://localhost:5173",   # Vite dev server
    "http://localhost:3000",   # CRA dev server (if used)
    os.getenv("FRONTEND_ORIGIN", "http://localhost:5173"),
]

# ── Google Earth Engine / Dynamic World ───────────────────────────────────────
# Set EE_ENABLED=true + provide service account credentials to use real
# Dynamic World land cover checks. Otherwise falls back to mock mode.
EE_ENABLED              = os.getenv("EE_ENABLED", "false").lower() in ("true", "1", "yes")
EE_PROJECT_ID           = os.getenv("EE_PROJECT_ID", "")
EE_SERVICE_ACCOUNT_EMAIL = os.getenv("EE_SERVICE_ACCOUNT_EMAIL", "")
EE_SERVICE_ACCOUNT_KEY   = os.getenv("EE_SERVICE_ACCOUNT_KEY", "")   # path to .json key file