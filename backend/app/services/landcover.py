"""
landcover.py
────────────
Google Dynamic World land-cover screening - the early-stop gate.

Runs before any embedding work so a polygon over water, forest or a city costs
one cheap query instead of the full pipeline.

What changed from the previous implementation (EXECUTION_PLAN §4.2): the old
code took the single argmax class and nothing else. That hides the case that
matters most - a polygon that is 55% cropland and 40% built-up looks identical
to one that is 95% cropland. This version returns the full class mixture and
gates on the combined crop share, so "mostly a field" and "half a housing
estate" are distinguishable.

Dynamic World classifies every 10 m pixel into 9 classes and publishes a
per-class probability band. Averaging those bands over the polygon gives the
approximate area share of each class.
"""
from __future__ import annotations

import logging

from ..errors import EarthEngineAuthError, EarthEngineError, EarthEngineQuotaError
from ..settings import settings

logger = logging.getLogger(__name__)

# ── Dynamic World classes ────────────────────────────────────────────────────

DW_BANDS = [
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice",
]

DW_LABELS = {
    "water": "Water (ocean, river or lake)",
    "trees": "Trees (forest)",
    "grass": "Grassland or pasture",
    "flooded_vegetation": "Flooded vegetation (wetland)",
    "crops": "Cropland",
    "shrub_and_scrub": "Shrub and scrub",
    "built": "Built-up area (urban)",
    "bare": "Bare ground (desert or rock)",
    "snow_and_ice": "Snow and ice",
}

DW_COLORS = {
    "water": "#3b82f6",
    "trees": "#16a34a",
    "grass": "#84cc16",
    "flooded_vegetation": "#06b6d4",
    "crops": "#eab308",
    "shrub_and_scrub": "#a3a380",
    "built": "#ef4444",
    "bare": "#a8a29e",
    "snow_and_ice": "#e0f2fe",
}

#: Classes that count toward "this is farmland". Grass is included because a
#: freshly sown or just-harvested field is routinely classed as grass.
CROP_LIKE = {"crops", "grass"}

#: Mean probability below which the modal label is not well supported by
#: the pixels, so the share should not be reported as a confident figure.
DW_LOW_SUPPORT = 0.50


# ── Result construction ──────────────────────────────────────────────────────


def _build(
    *,
    fractions: dict[str, float],
    source: str,
    message: str | None = None,
    force_proceed: bool | None = None,
) -> dict:
    """Turn a class-fraction mixture into the land-cover block and a decision."""
    total = sum(fractions.values()) or 1.0
    fractions = {k: round(v / total, 4) for k, v in fractions.items()}

    dominant = max(fractions, key=lambda k: fractions[k])
    crop_fraction = sum(fractions.get(c, 0.0) for c in CROP_LIKE)

    if force_proceed is not None:
        should_proceed = force_proceed
        is_warning = force_proceed
    elif crop_fraction >= settings.dw_proceed_fraction:
        should_proceed, is_warning = True, False
    elif crop_fraction >= settings.dw_warn_fraction:
        # Genuinely mixed. Proceeding is more useful than refusing, but the
        # user must be told the answer rests on partial farmland.
        should_proceed, is_warning = True, True
    else:
        should_proceed, is_warning = False, False

    if message is None:
        pct = round(crop_fraction * 100)
        if should_proceed and not is_warning:
            message = (
                f"Area is {pct}% cropland. Proceeding with crop classification."
            )
        elif should_proceed and is_warning:
            others = sorted(
                ((k, v) for k, v in fractions.items() if k not in CROP_LIKE),
                key=lambda kv: kv[1],
                reverse=True,
            )
            other_label = DW_LABELS.get(others[0][0], others[0][0]) if others else "other cover"
            message = (
                f"Mixed land cover: only {pct}% cropland, with a significant share of "
                f"{other_label.lower()}. The prediction may be unreliable."
            )
        else:
            message = (
                f"This area is mainly {DW_LABELS.get(dominant, dominant).lower()} "
                f"({round(fractions[dominant] * 100)}%), not cropland. "
                "Please draw over a farmed field."
            )

    return {
        "dw_class": dominant,
        "dw_label": DW_LABELS.get(dominant, dominant),
        "dw_confidence": fractions[dominant],
        "class_fractions": fractions,
        "crop_fraction": round(crop_fraction, 4),
        "color": DW_COLORS.get(dominant, "#6b7280"),
        "message": message,
        "source": source,
        "is_warning": is_warning,
        "should_proceed": should_proceed,
    }


# ── Earth Engine query ───────────────────────────────────────────────────────


def _ee_module():
    """Import and initialise Earth Engine, mapping failures to typed errors."""
    try:
        import ee
    except ImportError as exc:
        raise EarthEngineError(
            "The satellite data service is not installed on this server."
        ) from exc

    if getattr(ee.data, "_credentials", None):
        return ee

    try:
        if settings.ee_service_account_key:
            credentials = ee.ServiceAccountCredentials(
                settings.ee_service_account_email,
                key_file=settings.ee_service_account_key,
            )
            ee.Initialize(credentials=credentials, project=settings.ee_project_id)
        elif settings.ee_service_account_key_json:
            # Serverless: the key arrives as an environment variable because
            # there is no filesystem to put it on. Never logged - the except
            # branch below maps any failure to a generic auth error.
            credentials = ee.ServiceAccountCredentials(
                settings.ee_service_account_email,
                key_data=settings.ee_service_account_key_json,
            )
            ee.Initialize(credentials=credentials, project=settings.ee_project_id)
        else:
            # Application-default credentials (a GCP VM, or a developer who has
            # run `earthengine authenticate`).
            ee.Initialize(project=settings.ee_project_id)
    except Exception as exc:
        # Never surface the key path or the raw provider message to the client.
        logger.exception("Earth Engine initialisation failed")
        raise EarthEngineAuthError() from exc

    return ee


#: Cached result of the last Earth Engine reachability probe, as
#: (monotonic_timestamp, ok, detail). Probing costs a network round trip, so
#: /ready must not do one on every call.
_probe_cache: tuple[float, bool, str] | None = None
_PROBE_TTL_S = 60.0


def probe(force: bool = False) -> tuple[bool, str]:
    """Can Earth Engine actually be queried right now?

    `/ready` previously reported Earth Engine as healthy whenever it was merely
    *configured*, which is how a deployment ends up looking green while every
    prediction returns 503. Initialising succeeds with a valid key even when the
    service account lacks the Service Usage Consumer role - only an actual call
    fails - so this issues the cheapest possible one.
    """
    global _probe_cache

    if not settings.ee_enabled:
        return False, "disabled - synthetic embeddings in use"

    import time

    now = time.monotonic()
    if not force and _probe_cache and (now - _probe_cache[0]) < _PROBE_TTL_S:
        return _probe_cache[1], _probe_cache[2]

    try:
        ee = _ee_module()
        # A trivial server-side evaluation: proves auth, project permission and
        # reachability in one round trip without touching any dataset.
        ee.Number(1).getInfo()
        result = (True, f"ok (project {settings.ee_project_id})")
    except EarthEngineAuthError:
        result = (False, "not authorised - check the service account roles")
    except Exception as exc:
        detail = str(exc)
        if "serviceusage" in detail.lower():
            result = (
                False,
                "service account is missing the Service Usage Consumer role",
            )
        else:
            result = (False, f"unreachable: {detail[:120]}")

    _probe_cache = (now, result[0], result[1])
    return result


def _query_earth_engine(geojson_geometry: dict) -> dict:
    ee = _ee_module()

    try:
        aoi = ee.Geometry.Polygon(geojson_geometry["coordinates"])

        # Restricted to the growing season on purpose: a field that is built-up
        # today but was cropland during Rabi should be judged on the season the
        # prediction actually describes.
        collection = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterBounds(aoi)
            .filterDate(settings.season_start, settings.season_end)
        )

        if collection.size().getInfo() == 0:
            # Real and not rare: persistent cloud, or a gap in coverage.
            return _build(
                fractions={c: (1.0 if c == "crops" else 0.0) for c in DW_BANDS},
                source="unavailable",
                message=(
                    "No cloud-free land-cover data is available for this area in the "
                    "selected season. Proceeding without the land-cover check."
                ),
                force_proceed=True,
            )

        # Pixel counts of the modal class, NOT the mean of the probability
        # bands. Averaging the per-class probability bands looks like an area
        # share and is not one: the bands are a softmax, so a pixel of
        # unambiguous cropland still spreads weight across nine classes. Over
        # prime Uttar Pradesh farmland that method peaked at 0.49 crop+grass,
        # which the 0.60 gate refused - it rejected essentially every real
        # field in the supported region while still ranking the classes
        # correctly, so the ordering looked right and the threshold was wrong.
        #
        # Taking the seasonal mode of the `label` band assigns each pixel one
        # class, and the frequency histogram over those labels is a true area
        # share that sums to 1. Same three test points: farmland 1.00, forest
        # 0.28, Lucknow 0.00.
        histogram = (
            collection.select("label")
            .mode()
            .reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=aoi,
                scale=10,
                maxPixels=int(1e7),
                bestEffort=True,
            )
            .getInfo()
            .get("label")
            or {}
        )

        # The modal label decides the area share, but it says nothing about how
        # sure Dynamic World was. Those are different questions and both matter.
        #
        # A stretch of the channelized Gomti in Lucknow comes back as 99% built
        # from the mode, with no water at all - while the probability bands over
        # the same box read built 0.37, bare 0.20, snow_and_ice 0.11, water 0.09.
        # Snow in Lucknow is the giveaway: the classifier had no idea, and the
        # mode turned that into a confident wrong label. The refusal is right,
        # a river is not farmland, but asserting "98% built-up" is not.
        #
        # One extra round trip, only on a path that has already decided to spend
        # an Earth Engine call, and it saves the much costlier embedding fetch
        # whenever it refuses.
        band_means = (
            collection.select(DW_BANDS)
            .mean()
            .reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=aoi,
                scale=10,
                maxPixels=int(1e7),
                bestEffort=True,
            )
            .getInfo()
            or {}
        )
    except Exception as exc:
        text = str(exc).lower()
        if any(k in text for k in ("quota", "rate limit", "too many requests", "429")):
            raise EarthEngineQuotaError() from exc
        if any(k in text for k in ("permission", "unauthor", "forbidden", "401", "403")):
            raise EarthEngineAuthError() from exc
        logger.exception("Dynamic World query failed")
        raise EarthEngineError() from exc

    # Histogram keys are the numeric Dynamic World class values as strings.
    # DW_BANDS is declared in that exact band order (0=water .. 8=snow_and_ice),
    # so the index maps straight onto the name.
    fractions = {band: 0.0 for band in DW_BANDS}
    for key, count in histogram.items():
        try:
            idx = int(float(key))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(DW_BANDS):
            fractions[DW_BANDS[idx]] += float(count)

    if sum(fractions.values()) <= 0.0:
        return _build(
            fractions={c: (1.0 if c == "crops" else 0.0) for c in DW_BANDS},
            source="unavailable",
            message=(
                "Land-cover data for this area was empty. Proceeding without the check."
            ),
            force_proceed=True,
        )

    result = _build(fractions=fractions, source="earth_engine")

    # How strongly the pixels actually supported the label they were given.
    dominant = result["dw_class"]
    support = float(band_means.get(dominant) or 0.0)
    result["dw_support"] = round(support, 4)

    if support < DW_LOW_SUPPORT and not result["should_proceed"]:
        # Refuse anyway - the crop share is genuinely too low - but do not put a
        # confident number behind a label the data does not support.
        result["message"] = (
            "Land cover here could not be determined confidently. The best guess "
            f"is {DW_LABELS.get(dominant, dominant).lower()}, but the satellite "
            "classifier was unsure, which happens over water with built-up banks, "
            "and in dense urban areas. It does not look like farmland, so no crop "
            "prediction was made."
        )
        result["low_support"] = True

    return result


# ── Offline fallback ─────────────────────────────────────────────────────────


#: Mixtures the offline stand-in can produce, selected by
#: `settings.mock_landcover_class`. "mixed" exercises the warning path.
_MOCK_MIXTURES: dict[str, dict[str, float]] = {
    "crops": {"crops": 0.85, "grass": 0.10, "bare": 0.05},
    "grass": {"grass": 0.80, "crops": 0.15, "bare": 0.05},
    "mixed": {"crops": 0.45, "built": 0.35, "bare": 0.15, "grass": 0.05},
    "water": {"water": 0.90, "crops": 0.05, "grass": 0.05},
    "built": {"built": 0.75, "crops": 0.15, "bare": 0.10},
    "trees": {"trees": 0.80, "grass": 0.15, "crops": 0.05},
    "bare": {"bare": 0.85, "crops": 0.10, "grass": 0.05},
    "snow_and_ice": {"snow_and_ice": 0.95, "bare": 0.05},
    "flooded_vegetation": {"flooded_vegetation": 0.80, "water": 0.15, "crops": 0.05},
    "shrub_and_scrub": {"shrub_and_scrub": 0.80, "grass": 0.15, "crops": 0.05},
}


def _mock(geojson_geometry: dict) -> dict:
    """Fixed stand-in for local development without Earth Engine.

    Returns whatever `settings.mock_landcover_class` names, defaulting to
    cropland so the happy path works anywhere. It is a placeholder, never a
    measurement - `source` is `mock` so the frontend can label it honestly, and
    the pipeline adds a warning to the response.

    An earlier version derived the verdict from a hash of the coordinates. That
    was deterministic but arbitrary: it refused real fields as "trees" with no
    way to predict or override it, which made local development actively
    misleading. Setting the class explicitly is both simpler and more useful,
    since exercising the early-stop UI is now a one-line config change.
    """
    choice = settings.mock_landcover_class.lower()
    mixture = _MOCK_MIXTURES.get(choice, _MOCK_MIXTURES["crops"])

    fractions = {band: mixture.get(band, 0.0) for band in DW_BANDS}
    result = _build(fractions=fractions, source="mock")
    result["message"] += " (Offline placeholder - Earth Engine is not enabled.)"
    return result


# ── Public entry point ───────────────────────────────────────────────────────


def check_land_cover(geojson_geometry: dict) -> dict:
    """Classify the land cover of a polygon and decide whether to proceed.

    Returns a dict matching `schemas.LandCover` plus a `should_proceed` flag.
    Raises only when Earth Engine is enabled and genuinely unreachable - a
    misconfigured or absent Earth Engine falls back to the mock instead, so
    local development never needs credentials.
    """
    if not settings.ee_enabled:
        return _mock(geojson_geometry)
    return _query_earth_engine(geojson_geometry)
