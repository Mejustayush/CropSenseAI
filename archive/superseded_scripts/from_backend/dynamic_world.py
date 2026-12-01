"""
dynamic_world.py
────────────────
Google Dynamic World — Early Stopping Mechanism.

Uses Google Earth Engine to query the Dynamic World 10m land cover dataset
BEFORE running the heavy Prithvi embedding pipeline. This instantly catches
non-crop areas (ocean, buildings, forests, etc.) without wasting GPU time.

Dynamic World classifies every 10×10m pixel on Earth into 9 classes:
  0: water          → HALT
  1: trees           → HALT  (forests/jungles — not our crop classes)
  2: grass           → WARN  (could be pasture or young crop)
  3: flooded_vegetation → HALT
  4: crops           → PROCEED ✓
  5: shrub_and_scrub → HALT
  6: built           → HALT  (cities/buildings)
  7: bare            → HALT  (bare ground/desert)
  8: snow_and_ice    → HALT

Developed by Google + World Resources Institute. Runs on Earth Engine.
Ref: https://dynamicworld.app

Why Dynamic World > NDVI:
  NDVI only tells us "greenness" — a dense forest and a dense wheat field both
  have NDVI > 0.6. Dynamic World uses AI to explicitly separate trees from crops
  at the pixel level, giving us certainty that NDVI can never provide.

Usage:
  from dynamic_world import check_land_cover
  result = check_land_cover(polygon_geojson, date_start, date_end)
  if not result["should_proceed"]:
      # Early exit — return rejection to frontend
"""
from __future__ import annotations
import logging

import config

logger = logging.getLogger(__name__)

# ── Dynamic World class mapping ──────────────────────────────────────────────
DW_CLASSES = {
    0: "water",
    1: "trees",
    2: "grass",
    3: "flooded_vegetation",
    4: "crops",
    5: "shrub_and_scrub",
    6: "built",
    7: "bare",
    8: "snow_and_ice",
}

# Human-readable labels for the UI
DW_LABELS = {
    "water":              "Water (Ocean / River / Lake)",
    "trees":              "Trees (Forest / Jungle)",
    "grass":              "Grassland / Pasture",
    "flooded_vegetation": "Flooded Vegetation (Wetland)",
    "crops":              "Cropland",
    "shrub_and_scrub":    "Shrub & Scrub",
    "built":              "Built-Up Area (Urban / Buildings)",
    "bare":               "Bare Ground (Desert / Rock)",
    "snow_and_ice":       "Snow & Ice",
}

# Which classes allow the pipeline to proceed?
#   crops  → always proceed
#   grass  → proceed with warning (could be young crop or pasture)
#   others → HALT
PROCEED_CLASSES  = {"crops"}
WARN_CLASSES     = {"grass"}
# Everything else → HALT

# UI color mapping per land type (for polygon coloring on the frontend)
DW_COLORS = {
    "water":              "#3b82f6",  # blue
    "trees":              "#16a34a",  # dark green
    "grass":              "#84cc16",  # lime
    "flooded_vegetation": "#06b6d4",  # cyan
    "crops":              "#34d399",  # emerald (proceed)
    "shrub_and_scrub":    "#a3a3a3",  # gray
    "built":              "#f97316",  # orange
    "bare":               "#d4a574",  # tan
    "snow_and_ice":       "#e2e8f0",  # light gray
}


def check_land_cover(
    geojson_geometry: dict,
    date_start: str | None = None,
    date_end: str | None = None,
) -> dict:
    """
    Query Google Dynamic World for the dominant land cover type of a polygon.

    Parameters
    ----------
    geojson_geometry : GeoJSON geometry dict (Polygon)
    date_start : str (YYYY-MM-DD) — start of date range (defaults to config)
    date_end   : str (YYYY-MM-DD) — end of date range (defaults to config)

    Returns
    -------
    dict with keys:
        dw_class       : str  — Dynamic World class name (e.g. "crops", "water")
        dw_label       : str  — Human-readable label (e.g. "Water (Ocean / River / Lake)")
        dw_confidence  : float — Confidence of the dominant class (0–1)
        dw_color       : str  — Hex color for frontend polygon coloring
        should_proceed : bool  — True if pipeline should continue to embedding
        is_warning     : bool  — True if class is ambiguous (e.g. grass)
        message        : str  — Human-readable message for the UI
        source         : str  — "earth_engine" or "mock" (for debugging)
    """
    date_start = date_start or config.DATE_START
    date_end   = date_end or config.DATE_END

    # ── Try real Earth Engine first ──────────────────────────────────────────
    if config.EE_ENABLED:
        try:
            return _query_earth_engine(geojson_geometry, date_start, date_end)
        except Exception as e:
            logger.warning(f"Earth Engine query failed, falling back to mock: {e}")

    # ── Fallback: mock using NDVI heuristic for local dev ────────────────────
    logger.info("⚠  Earth Engine not configured — using mock land cover check")
    return _mock_land_cover(geojson_geometry)


def _query_earth_engine(
    geojson_geometry: dict,
    date_start: str,
    date_end: str,
) -> dict:
    """
    Real Earth Engine query against the Dynamic World dataset.
    Requires: pip install earthengine-api + authenticated service account.
    """
    import ee

    # Initialise Earth Engine (uses service account from config)
    if not ee.data._credentials:
        if config.EE_SERVICE_ACCOUNT_KEY:
            credentials = ee.ServiceAccountCredentials(
                config.EE_SERVICE_ACCOUNT_EMAIL,
                key_file=config.EE_SERVICE_ACCOUNT_KEY,
            )
            ee.Initialize(credentials=credentials, project=config.EE_PROJECT_ID)
        else:
            # Try default credentials (works in GCP environments)
            ee.Authenticate(auth_mode="notebook")
            ee.Initialize(project=config.EE_PROJECT_ID)

    # ── Build the Earth Engine geometry ──────────────────────────────────────
    coords = geojson_geometry["coordinates"]
    ee_polygon = ee.Geometry.Polygon(coords)

    # ── Query Dynamic World ──────────────────────────────────────────────────
    dw_collection = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(ee_polygon)
        .filterDate(date_start, date_end)
    )

    # Get the mode (most frequent) land cover class over the time range
    # Dynamic World provides per-pixel probabilities for each class
    band_names = list(DW_CLASSES.values())
    dw_composite = dw_collection.select(band_names).mean()

    # Reduce to the polygon region — get mean probability per class
    stats = dw_composite.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=ee_polygon,
        scale=10,
        maxPixels=1e6,
    ).getInfo()

    if not stats or all(v is None for v in stats.values()):
        logger.warning("Dynamic World returned empty data for this region")
        # If DW has no data, let the pipeline proceed with a warning
        return _build_result(
            dw_class="crops",
            confidence=0.0,
            source="earth_engine",
            message="Dynamic World has no coverage for this area — proceeding with caution.",
            is_warning=True,
        )

    # Find the class with the highest mean probability
    best_class = max(
        ((cls, stats.get(cls, 0.0) or 0.0) for cls in band_names),
        key=lambda x: x[1],
    )
    dominant_class = best_class[0]
    confidence = best_class[1]

    # Normalize confidence (DW probabilities are 0–1)
    confidence = min(1.0, max(0.0, confidence))

    return _build_result(
        dw_class=dominant_class,
        confidence=confidence,
        source="earth_engine",
    )


def _mock_land_cover(geojson_geometry: dict) -> dict:
    """
    Mock land cover check for local development.
    Uses a simple coordinate-based heuristic to simulate Dynamic World.

    Logic:
      - Ocean areas (far from known cropland) → water
      - Known crop belt coordinates (UP, India) → crops
      - Everything else → crops (to not block local testing)
    """
    coords = geojson_geometry.get("coordinates", [[]])
    if not coords or not coords[0]:
        return _build_result("crops", 0.5, "mock",
                             message="Could not parse polygon coordinates — proceeding.")

    # Get centroid from polygon coordinates
    ring = coords[0]
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    avg_lon = sum(lons) / len(lons)
    avg_lat = sum(lats) / len(lats)

    # ── Simple heuristic rules ───────────────────────────────────────────────

    # Deep ocean check: if latitude is extreme or we're obviously on water
    # (very rough — just to make testing more realistic)
    if avg_lat > 70 or avg_lat < -60:
        return _build_result("snow_and_ice", 0.85, "mock")

    # Check if coordinates are clearly on ocean (very simplified)
    # Atlantic/Pacific mid-ocean: lon far from land masses
    if (avg_lon < -30 and avg_lon > -80 and avg_lat > 0 and avg_lat < 30):
        return _build_result("water", 0.9, "mock")

    # Indian subcontinent crop belt (UP, Bihar, MP, etc.)
    if 24 <= avg_lat <= 31 and 76 <= avg_lon <= 87:
        return _build_result("crops", 0.82, "mock")

    # Default: return crops for local testing convenience
    return _build_result("crops", 0.6, "mock",
                         message="Mock mode — defaulting to crops. Configure Earth Engine for real classification.")


def _build_result(
    dw_class: str,
    confidence: float,
    source: str,
    message: str | None = None,
    is_warning: bool | None = None,
) -> dict:
    """Build a standardized result dict from a Dynamic World classification."""

    should_proceed = dw_class in PROCEED_CLASSES
    _is_warning    = dw_class in WARN_CLASSES if is_warning is None else is_warning

    # If it's a warn class (grass), let it proceed but flag it
    if _is_warning and not should_proceed:
        should_proceed = True

    # Default messages
    if message is None:
        if should_proceed and not _is_warning:
            message = f"Area classified as {DW_LABELS.get(dw_class, dw_class)}. Proceeding with crop classification."
        elif _is_warning:
            message = (
                f"Area classified as {DW_LABELS.get(dw_class, dw_class)} "
                f"(confidence: {confidence:.0%}). This may not be cropland — proceeding with caution."
            )
        else:
            message = (
                f"Prediction Halted: The selected area is classified as "
                f"\"{DW_LABELS.get(dw_class, dw_class)}\" by Dynamic World "
                f"(confidence: {confidence:.0%}). Please select an agricultural crop field."
            )

    return {
        "dw_class":       dw_class,
        "dw_label":       DW_LABELS.get(dw_class, dw_class),
        "dw_confidence":  round(confidence, 4),
        "dw_color":       DW_COLORS.get(dw_class, "#94a3b8"),
        "should_proceed": should_proceed,
        "is_warning":     _is_warning,
        "message":        message,
        "source":         source,
    }
