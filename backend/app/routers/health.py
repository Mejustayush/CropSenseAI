"""
routers/health.py
─────────────────
Two endpoints with deliberately different jobs:

  /health  liveness - "the process is running". No dependency checks, so a
           restart loop caused by a slow database is impossible.
  /ready   readiness - "this process can actually answer a prediction". Checks
           the model bundle and Earth Engine configuration.

Separating them matters under a process supervisor: liveness failures restart
the service, readiness failures should only take it out of rotation.
"""
from __future__ import annotations

from fastapi import APIRouter, Response

from ..schemas import HealthResponse, ReadyResponse
from ..services import embedding, landcover, persistence, registry, similarity
from ..settings import settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness")
def health() -> dict:
    return {"status": "ok", "version": settings.api_version}


@router.get("/ready", response_model=ReadyResponse, summary="Readiness")
def ready(response: Response) -> dict:
    checks: dict[str, str] = {}

    # Model bundles - the only hard requirement for serving a prediction.
    bundles = registry.all_bundles()
    model_ok = bool(bundles)
    if model_ok:
        checks["models"] = ", ".join(
            f"{b.model_id}({b.region_name if not b.is_global else 'global'})"
            for b in bundles
        )
        placeholders = [b.model_id for b in bundles if b.is_placeholder]
        if placeholders:
            checks["models"] += f"  [placeholder: {', '.join(placeholders)}]"
    else:
        checks["models"] = "none loaded"

    errors = registry.load_errors()
    if errors:
        checks["model_errors"] = "; ".join(f"{k}: {v}" for k, v in errors.items())

    # Earth Engine. Actually probed, not merely reported as configured - a
    # service account can authenticate and still be refused at query time, and
    # reporting that as healthy is how a broken deployment looks green.
    ee_ok, ee_detail = landcover.probe()
    checks["earth_engine"] = ee_detail

    info = embedding.backbone_info()
    checks["backbone"] = f"{info['backbone']} ({info['embed_dim']}d)"

    # Neither is required to answer; both are reported so a silent degradation
    # is visible rather than only showing up as a missing panel in the UI.
    checks["postgis"] = persistence.status()
    checks["qdrant"] = similarity.status()

    if not model_ok:
        status = "unhealthy"
        response.status_code = 503
    elif not ee_ok or any(b.is_placeholder for b in bundles):
        # Degraded, not unhealthy: polygon validation, the region guard and the
        # land-cover screen all still work, and the failure is reported per
        # request as a 503 rather than a wrong answer.
        status = "degraded"
    else:
        status = "ready"

    return {"status": status, "checks": checks}
