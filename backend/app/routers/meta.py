"""
routers/meta.py
───────────────
Metadata the frontend needs before the user draws anything: which regions are
covered, which classes each model knows, and which season it describes.

`/regions` matters most. Coverage is defined by the loaded bundles, so the map
shades exactly the areas that will actually answer - rather than letting someone
draw in an unsupported country and only then be refused.
"""
from __future__ import annotations

from fastapi import APIRouter, Query

from ..errors import ModelNotLoadedError
from ..schemas import ClassesResponse, ModelsResponse, RegionResponse, RegionsResponse
from ..services import embedding, persistence, registry, similarity
from ..settings import settings

router = APIRouter(prefix="/api/v1", tags=["metadata"])


@router.get("/regions", response_model=RegionsResponse, summary="All supported regions")
def regions() -> dict:
    """Every region a deployed model covers, as GeoJSON.

    Coverage grows by deploying another bundle, not by changing code - so this
    endpoint is the authoritative answer to "where does this work?" at any
    moment.
    """
    supported = registry.supported_regions()
    return {
        "count": len(supported),
        "covers_globe": any(r["global"] for r in supported),
        "regions": supported,
    }


@router.get("/region", response_model=RegionResponse, summary="Primary region")
def region() -> dict:
    """The default model's region. Kept for the single-region case."""
    bundle = registry.default_bundle()
    if bundle is None:
        return {
            "enabled": False,
            "name": "No model installed",
            "bbox": list(settings.region_bbox),
            "geometry": {"type": "Polygon", "coordinates": []},
        }
    return {
        "enabled": not bundle.is_global,
        "name": bundle.region_name,
        "bbox": list(bundle.region_bbox),
        "geometry": bundle.region_geojson(),
    }


@router.get("/classes", response_model=ClassesResponse, summary="Crop classes")
def classes(
    model_id: str | None = Query(None, description="Defaults to the active model"),
) -> dict:
    """Ordered class names, with training counts where the bundle records them.

    Counts are worth surfacing: the UP head is heavily Wheat-dominated, and a UI
    that shows the imbalance is more honest than one presenting ten classes as
    equals.
    """
    bundle = registry.get(model_id) if model_id else registry.default_bundle()
    if bundle is None:
        raise ModelNotLoadedError(
            f"No model '{model_id}' is installed." if model_id else
            "No crop classification model is installed on this server."
        )
    counts = bundle.train_counts or [None] * bundle.n_classes
    return {
        "model_id": bundle.model_id,
        "classes": [
            {"index": i, "name": name, "train_count": count}
            for i, (name, count) in enumerate(zip(bundle.classes, counts))
        ],
    }


@router.get("/models", response_model=ModelsResponse, summary="Deployed models")
def models() -> dict:
    """Every loaded bundle, with the region and classes each one covers."""
    bundles = registry.all_bundles()
    default = registry.default_bundle()
    return {
        "active": default.model_id if default else settings.active_model_id,
        "available": [b.info() for b in bundles],
        "supported_years": [settings.season_year],
        "detail": [
            {
                "id": b.model_id,
                "backbone": b.backbone,
                "embed_dim": b.embed_dim,
                "n_classes": b.n_classes,
                "region_name": b.region_name,
                "region_bbox": list(b.region_bbox),
                "global": b.is_global,
                "placeholder": b.is_placeholder,
                "cv_scores": b.manifest.get("cv_scores"),
            }
            for b in bundles
        ],
        "load_errors": registry.load_errors(),
    }


@router.get("/season", summary="Season the predictions describe")
def season() -> dict:
    """AlphaEarth embeddings are annual, so a prediction is never 'today'.

    The frontend shows this as a banner rather than fine print.
    """
    return settings.season_dict()


@router.get("/limits", summary="Client-side validation limits")
def limits() -> dict:
    """So the frontend enforces exactly the same numbers as the backend.

    Duplicating these as JS constants is how the two drift apart and a user gets
    blocked by a server rule the UI never warned them about.
    """
    return {
        "max_area_m2": settings.max_aoi_area_m2,
        "min_area_m2": settings.min_aoi_area_m2,
        "max_vertices": settings.max_polygon_vertices,
    }


@router.get("/backbone", summary="Embedding backbone status")
def backbone() -> dict:
    return {**embedding.backbone_info(), "cache": embedding.cache_stats()}


@router.get("/history", summary="Recent predictions")
def history(limit: int = Query(20, ge=1, le=100)) -> dict:
    """Recent stored predictions. Empty when PostGIS is not configured."""
    return {
        "available": persistence.is_available(),
        "predictions": persistence.recent_predictions(limit),
    }


@router.get("/services", summary="Optional service status")
def services() -> dict:
    """Which optional services are wired up.

    Both degrade rather than fail: a prediction is returned either way.
    """
    return {
        "postgis": persistence.status(),
        "qdrant": similarity.status(),
    }
