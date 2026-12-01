"""
routers/predict.py
──────────────────
The main endpoint. Thin by design: it validates the envelope, delegates to the
pipeline service, and lets the exception handlers in main.py map failures to
status codes. No business logic lives here.
"""
from __future__ import annotations

from fastapi import APIRouter

from ..schemas import PredictRequest, PredictResponse
from ..services import pipeline

router = APIRouter(prefix="/api/v1", tags=["prediction"])


@router.post(
    "/predict",
    response_model=PredictResponse,
    response_model_exclude_none=False,
    summary="Classify the crop growing in a drawn polygon",
)
def predict(request: PredictRequest) -> dict:
    """Classify a drawn field.

    A request can end in three ways, all of them normal:

    * **200, `early_stopped=false`** - a prediction, with probabilities and an
      uncertainty block.
    * **200, `early_stopped=true`** - the area was refused before any model ran,
      because it lies outside the supported region, is not cropland, or has no
      satellite coverage. `stop_reason` says which, and `land_cover.message`
      is safe to render directly.
    * **422** - the polygon itself is unusable (too large, too small, malformed).
      `error.message` is written for the user.
    """
    return pipeline.run(request)
