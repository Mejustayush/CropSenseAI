"""
pipeline.py
───────────
Orchestration. The only module that knows the order of the steps.

    validate → route to a model → land cover → embed → classify
             → subdivide → similarity → persist

Ordering puts the cheapest rejection first, so no Earth Engine call is ever spent
on a request that was always going to be refused:

  * geometry validation is local and free
  * model routing is a bounding-box test, still free
  * land cover is one Earth Engine call and gates the expensive path
  * embedding is the expensive path

Similarity and persistence come last and are non-fatal by design: a Qdrant or
PostGIS outage degrades the response, it never costs the user their prediction.
"""
from __future__ import annotations

import logging
import time
import uuid

import numpy as np

from ..errors import CropSenseError
from ..schemas import PredictRequest
from ..settings import settings
from . import classifier, embedding, landcover, persistence, registry, similarity, spatial

logger = logging.getLogger(__name__)


def run(request: PredictRequest) -> dict:
    """Execute the full pipeline and return a dict matching `PredictResponse`."""
    started = time.monotonic()
    request_id = str(uuid.uuid4())
    warnings: list[str] = []

    # ── 1. Geometry. Raises 4xx with a user-facing message. ──────────────────
    aoi = spatial.validate(request.geometry)
    warnings.extend(aoi.notes)

    base = {
        "request_id": request_id,
        "centroid": {"lon": aoi.centroid_lon, "lat": aoi.centroid_lat},
        "area_m2": round(aoi.area_m2, 2),
        "season": settings.season_dict(),
        "warnings": warnings,
    }

    def finish(payload: dict) -> dict:
        payload["processing_ms"] = int((time.monotonic() - started) * 1000)
        return payload

    def stopped(reason: str, land_cover: dict | None = None) -> dict:
        return finish(
            {
                **base,
                "early_stopped": True,
                "stop_reason": reason,
                "land_cover": land_cover,
                "model": None,
                "prediction": None,
                "probabilities": None,
                "uncertainty": None,
                "cells": None,
                "similarity": None,
            }
        )

    # ── 2. Route to a model ──────────────────────────────────────────────────
    # The region guard is now the registry: a point is supported exactly when
    # some loaded bundle was trained on a region containing it. Extending
    # coverage is a matter of deploying another bundle, not editing this code.
    bundle = registry.resolve(aoi.centroid_lon, aoi.centroid_lat, request.model_id)

    if bundle is None:
        return stopped("out_of_region", _out_of_region_block())

    if bundle.is_placeholder:
        warnings.append(
            f"'{bundle.model_id}' is a placeholder model - this prediction carries "
            "no real information."
        )

    if request.model_id and request.model_id != bundle.model_id:
        # Distinguish the two reasons. Telling a user that a model they never
        # deployed "does not cover this location" implies it exists and is
        # merely regional, which sends them looking for the wrong problem.
        if registry.get(request.model_id) is None:
            reason = "is not a deployed model"
        else:
            reason = "does not cover this location"
        warnings.append(
            f"'{request.model_id}' {reason}; used "
            f"'{bundle.model_id}' ({bundle.region_name}) instead."
        )

    # A bundle may describe a different season from the server default.
    if bundle.season:
        base["season"] = bundle.season

    # ── 3. Land cover gate ───────────────────────────────────────────────────
    land_cover = landcover.check_land_cover(request.geometry)
    should_proceed = land_cover.pop("should_proceed", False)

    if not should_proceed:
        return stopped("non_cropland", land_cover)

    if land_cover.get("is_warning"):
        warnings.append(land_cover["message"])
    if land_cover.get("source") == "mock":
        warnings.append(
            "Land cover is a local placeholder - Earth Engine is not enabled on "
            "this server."
        )

    # ── 4. Embedding ─────────────────────────────────────────────────────────
    vector = embedding.get_embedding(aoi.centroid_lon, aoi.centroid_lat)

    if np.isnan(vector).any():
        return stopped("no_data", land_cover)

    if not embedding.backbone_info()["live"]:
        warnings.append(
            "Embeddings are synthetic - Earth Engine is not enabled on this "
            "server, so this prediction is a placeholder."
        )

    # ── 5. Classify ──────────────────────────────────────────────────────────
    outcome = classifier.classify(bundle, vector)

    # An elevated novelty score is the model saying "this does not look like
    # anything I was trained on". Left as a bare number in a metrics panel it
    # gets read past, which is how a reservoir came back as Wheat at 87.5%
    # while the novelty reading sat at 5.00 in plain view. Stated in words it
    # is actionable.
    _ood = (outcome.get("uncertainty") or {}).get("ood_distance")
    if _ood is not None and _ood > classifier.OOD_ELEVATED:
        warnings.append(
            f"This area looks unlike the fields this model was trained on "
            f"(novelty {_ood:.1f}). The crop name may be an extrapolation - "
            f"check the land-cover screening below, which describes "
            f"{settings.season_label}, not today's satellite view."
        )

    # ── 6. Subdivision for mixed fields ──────────────────────────────────────
    cells = None
    if request.subdivide and settings.subdivision_enabled:
        try:
            cells = _subdivide(bundle, aoi.polygon)
        except CropSenseError as exc:
            # A partial answer beats none: the whole-field prediction stands.
            warnings.append(f"Per-cell breakdown unavailable: {exc.public_message}")
        except Exception:
            logger.exception("Subdivision failed")
            warnings.append("Per-cell breakdown unavailable.")

    # ── 6b. What the other models covering this point would say ──────────────
    # Nearly free: the embedding was fetched once above, and each extra head is
    # a matrix multiply on 64 numbers. No extra Earth Engine call.
    #
    # Deliberately not an ensemble. This project's own two-dataset study found
    # every fusion strategy lost to the best single model, so each answer is
    # kept separate and shown as a second opinion. It also makes an overlap
    # visible that used to be invisible: at Barabanki both the Uttar Pradesh and
    # the AgriFieldNet heads cover the field, and a reviewer looking for the
    # AgriFieldNet "Green pea" class had no way to tell it was even available.
    alternatives = []
    for other in registry.all_bundles():
        if other.model_id == bundle.model_id or other.is_placeholder:
            continue
        if not other.covers(aoi.centroid_lon, aoi.centroid_lat):
            continue
        # A head trained on a different backbone reads these numbers as
        # something else entirely, so only compatible ones are scored.
        if other.embed_dim != bundle.embed_dim or other.backbone != bundle.backbone:
            continue
        try:
            alt = classifier.classify(other, vector)
        except CropSenseError:
            logger.warning("Alternative model %s failed to classify", other.model_id)
            continue
        alternatives.append(
            {
                "model_id": other.model_id,
                "region_name": other.region_name,
                "class": alt["prediction"]["class"],
                "confidence": alt["prediction"]["confidence"],
            }
        )

    # ── 7. Similarity - non-critical ─────────────────────────────────────────
    neighbours = None
    try:
        neighbours = similarity.search(bundle, vector)
    except Exception:
        logger.exception("Similarity search failed")
        warnings.append("Similar-field search is unavailable.")

    payload = finish(
        {
            **base,
            "early_stopped": False,
            "stop_reason": None,
            "land_cover": land_cover,
            "model": bundle.info(),
            "prediction": outcome["prediction"],
            "probabilities": outcome["probabilities"],
            "uncertainty": outcome["uncertainty"],
            "cells": cells,
            "similarity": neighbours,
            "alternatives": alternatives or None,
            "warnings": warnings,
        }
    )

    # ── 8. Persist - non-critical, and last so a DB fault cannot lose the
    # answer that has already been computed. ─────────────────────────────────
    try:
        persistence.save_prediction(aoi, payload, request.geometry)
    except Exception:
        logger.exception("Persisting the prediction failed")

    return payload


def _out_of_region_block() -> dict:
    """The land-cover-shaped block returned when no model covers the point."""
    regions = registry.supported_regions()

    if not regions:
        message = (
            "No crop classification model is installed on this server yet, so no "
            "area can be analysed."
        )
    else:
        named = ", ".join(r["name"] for r in regions[:3])
        more = f" and {len(regions) - 3} more" if len(regions) > 3 else ""
        message = (
            f"No model covers this location. Currently supported: {named}{more}. "
            "Predictions elsewhere would not be meaningful, so none is offered. "
            "Draw inside a highlighted area."
        )

    return {
        "dw_class": "out_of_region",
        "dw_label": "Outside every supported region",
        "dw_confidence": 1.0,
        "class_fractions": {},
        "crop_fraction": 0.0,
        "color": "#6b7280",
        "message": message,
        "source": "unavailable",
        "is_warning": False,
    }


def _subdivide(bundle, polygon) -> list[dict] | None:
    """Per-cell predictions for a field that may hold more than one crop.

    Returns None when the polygon is too small to tile, in which case the single
    whole-field prediction is the complete answer.
    """
    cell_polys = spatial.subdivide(polygon)
    if not cell_polys:
        return None

    centroids = [spatial.centroid_of(c) for c in cell_polys]
    vectors = embedding.get_embeddings(centroids)
    outcomes = classifier.classify_cells(bundle, vectors)

    cells = []
    for poly, outcome in zip(cell_polys, outcomes):
        if outcome is None:  # no satellite data for this cell
            continue
        cells.append({"geometry": spatial.to_geojson(poly), **outcome})

    return cells or None
