"""
satellite_fetcher.py
────────────────────
Fetches a multi-band Sentinel-2 patch from CDSE for any location on Earth.
Falls back gracefully to a synthetic patch when CDSE credentials are not set,
so the rest of the pipeline (embedding → UI) can be tested immediately.
"""
from __future__ import annotations
import numpy as np
import requests
from io import BytesIO
from rasterio.io import MemoryFile
import config

CDSE_TOKEN_URL   = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"


def _get_token() -> str:
    resp = requests.post(
        CDSE_TOKEN_URL,
        data={
            "grant_type":    "client_credentials",
            "client_id":     config.CDSE_CLIENT_ID,
            "client_secret": config.CDSE_CLIENT_SECRET,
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
    Fetch a (C, H, W) float32 patch from CDSE.
    If credentials are missing, returns a synthetic patch for UI testing.
    """
    if not config.CDSE_CLIENT_ID or config.CDSE_CLIENT_ID == "your_client_id_here":
        print("⚠  CDSE credentials not set — returning synthetic patch for testing.")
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
                    "timeRange":      {"from": f"{config.DATE_START}T00:00:00Z",
                                       "to":   f"{config.DATE_END}T23:59:59Z"},
                    "maxCloudCoverage": config.MAX_CLOUD_PCT,
                    "mosaickingOrder":  "leastCC",
                },
            }],
        },
        "output": {
            "width":     config.PATCH_SIZE_PX,
            "height":    config.PATCH_SIZE_PX,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": _evalscript(config.S2_BANDS),
    }

    resp = requests.post(CDSE_PROCESS_URL, headers=headers, json=body, timeout=120)
    if resp.status_code == 204:
        raise RuntimeError("CDSE returned no data — try widening the date range or increasing MAX_CLOUD_PCT.")
    resp.raise_for_status()

    with MemoryFile(resp.content) as mf:
        with mf.open() as ds:
            patch = ds.read().astype(np.float32)

    return np.clip(patch, 0.0, 1.0)


def _synthetic_patch() -> np.ndarray:
    """
    Returns a plausible-looking synthetic Sentinel-2 patch.
    Simulates wheat-like spectral values so downstream code has something real to work with.
    Values are in [0, 1] reflectance range.
    """
    C = len(config.S2_BANDS)
    H = W = config.PATCH_SIZE_PX
    rng = np.random.default_rng(42)
    # Band-specific typical reflectance for healthy wheat (Rabi season):
    # B02(Blue)~0.05, B03(Green)~0.08, B04(Red)~0.06, B8A(NIR)~0.35, B11~0.18, B12~0.10
    means = [0.05, 0.08, 0.06, 0.35, 0.18, 0.10][:C]
    patch = np.stack([
        np.clip(rng.normal(m, 0.02, (H, W)), 0, 1).astype(np.float32)
        for m in means
    ])
    return patch


def fetch_from_local_tiff(tiff_path: str, bbox: tuple) -> np.ndarray:
    """
    Crop a patch from a local Sentinel GeoTIFF.
    Use this during development when you have your tiles on the SSH server
    and don't want to hit the CDSE API every run.
    """
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds as window_from_bounds
    from rasterio.enums import Resampling
    from rasterio.crs import CRS

    with rasterio.open(tiff_path) as src:
        if str(src.crs) != "EPSG:4326":
            bbox_native = transform_bounds(CRS.from_epsg(4326), src.crs, *bbox)
        else:
            bbox_native = bbox

        window = window_from_bounds(*bbox_native, transform=src.transform)
        indexes = list(range(1, src.count + 1))
        patch = src.read(
            indexes   = indexes,
            window    = window,
            out_shape = (len(indexes), config.PATCH_SIZE_PX, config.PATCH_SIZE_PX),
            resampling= Resampling.bilinear,
        ).astype(np.float32)

    if patch.max() > 2.0:
        patch = patch / 10_000.0
    return np.clip(patch, 0.0, 1.0)
