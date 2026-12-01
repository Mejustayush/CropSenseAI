"""
cdse_fetcher.py
───────────────
Standalone CDSE API fetcher for the ML Experiments pipeline.
Fetches a multi-band Sentinel-2 patch from CDSE for any bounding box.
"""
from __future__ import annotations
import os
import numpy as np
import requests
from io import BytesIO
from rasterio.io import MemoryFile

# CDSE Credentials - Set these in your environment or replace them here
CDSE_CLIENT_ID = os.getenv("CDSE_CLIENT_ID", "")
CDSE_CLIENT_SECRET = os.getenv("CDSE_CLIENT_SECRET", "")

CDSE_TOKEN_URL   = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

# Query parameters
DATE_START = "2024-02-01"
DATE_END   = "2024-02-28"
MAX_CLOUD_PCT = 20
S2_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]
PATCH_SIZE_PX = 64


def _get_token() -> str:
    resp = requests.post(
        CDSE_TOKEN_URL,
        data={
            "grant_type":    "client_credentials",
            "client_id":     CDSE_CLIENT_ID,
            "client_secret": CDSE_CLIENT_SECRET,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def _evalscript(bands: list[str]) -> str:
    inputs  = ", ".join(f'"{b}"' for b in bands)
    outputs = ", ".join(f"sample.{b} / 10000.0" for b in bands)
    return f"""//VERSION=3
function setup() {{
  return {{input:[{{bands:[{inputs}],units:"DN"}}],output:{{bands:{len(bands)},sampleType:"FLOAT32"}}}};
}}
function evaluatePixel(sample) {{return [{outputs}];}}"""


def fetch_sentinel2_patch(bbox: tuple) -> np.ndarray:
    """
    Fetch a (C, H, W) float32 patch from CDSE for a given bounding box.
    Returns synthetic patch if no credentials are provided.
    """
    if not CDSE_CLIENT_ID or CDSE_CLIENT_ID == "your_client_id_here":
        print("    ⚠ CDSE credentials not set — returning synthetic patch for testing.")
        return _synthetic_patch()

    token   = _get_token()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    body    = {
        "input": {
            "bounds": {
                "bbox":       list(bbox),
                "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
            },
            "data": [{
                "type":       "sentinel-2-l2a",
                "dataFilter": {
                    "timeRange":      {"from": f"{DATE_START}T00:00:00Z",
                                       "to":   f"{DATE_END}T23:59:59Z"},
                    "maxCloudCoverage": MAX_CLOUD_PCT,
                    "mosaickingOrder":  "leastCC",
                },
            }],
        },
        "output": {
            "width":     PATCH_SIZE_PX,
            "height":    PATCH_SIZE_PX,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": _evalscript(S2_BANDS),
    }

    resp = requests.post(CDSE_PROCESS_URL, headers=headers, json=body, timeout=120)
    if resp.status_code == 204:
        raise RuntimeError("CDSE returned no data for this date range.")
    resp.raise_for_status()

    with MemoryFile(resp.content) as mf:
        with mf.open() as ds:
            patch = ds.read().astype(np.float32)

    return np.clip(patch, 0.0, 1.0)


def _synthetic_patch() -> np.ndarray:
    """Fallback synthetic data if CDSE fails or is not configured."""
    C = len(S2_BANDS)
    H = W = PATCH_SIZE_PX
    rng = np.random.default_rng(42)
    means = [0.05, 0.08, 0.06, 0.35, 0.18, 0.10][:C]
    patch = np.stack([
        np.clip(rng.normal(m, 0.02, (H, W)), 0, 1).astype(np.float32)
        for m in means
    ])
    return patch
