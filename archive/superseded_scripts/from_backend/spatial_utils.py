"""
spatial_utils.py
────────────────
Polygon validation, area check, centroid, and bounding-box calculation.
Works with any polygon anywhere on Earth (not just UP).
"""
from __future__ import annotations
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.validation import make_valid
from pyproj import Transformer
import config


def geojson_to_polygon(geojson_geometry: dict) -> Polygon:
    """Convert a GeoJSON geometry dict (from the frontend) to a Shapely Polygon."""
    return shape(geojson_geometry)


def validate_and_repair(polygon: Polygon) -> Polygon:
    """Fix self-intersections and other topology errors."""
    if not polygon.is_valid:
        polygon = make_valid(polygon)
    return polygon


def check_aoi_area(polygon: Polygon) -> float:
    """
    Calculate polygon area in m² using an equal-area projection.
    Raises ValueError if area exceeds MAX_AOI_AREA_M2.
    Returns area_m2 if valid.
    """
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    projected   = Polygon([
        transformer.transform(x, y)
        for x, y in polygon.exterior.coords
    ])
    area_m2 = projected.area

    if area_m2 > config.MAX_AOI_AREA_M2:
        raise ValueError(
            f"AOI is {area_m2/1e6:.3f} km² — exceeds the {config.MAX_AOI_AREA_M2/1e6:.1f} km² limit. "
            "Please draw a smaller polygon."
        )
    return area_m2


def get_centroid(polygon: Polygon) -> tuple[float, float]:
    """Return (lon, lat) of the polygon centroid in EPSG:4326."""
    c = polygon.centroid
    return float(c.x), float(c.y)


def get_bbox(polygon: Polygon) -> tuple[float, float, float, float]:
    """
    Return (minx, miny, maxx, maxy) with a buffer sized so that
    a PATCH_SIZE_PX × PATCH_SIZE_PX patch at RESOLUTION_M m/px
    is centred on the polygon centroid.
    """
    lat         = polygon.centroid.y
    half_m      = (config.PATCH_SIZE_PX * config.RESOLUTION_M) / 2  # e.g. 320 m
    buf_lat_deg = half_m / 111_320
    buf_lon_deg = half_m / (111_320 * np.cos(np.radians(lat)))

    minx, miny, maxx, maxy = polygon.bounds
    return (
        minx - buf_lon_deg,
        miny - buf_lat_deg,
        maxx + buf_lon_deg,
        maxy + buf_lat_deg,
    )