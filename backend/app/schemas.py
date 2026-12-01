"""
schemas.py
──────────
Every request and response model for the public API, in one place.

The response shape is deliberately flat-ish and always fully populated: fields
that do not apply are `null` rather than absent, so the frontend never has to
test for key existence.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# ── Requests ─────────────────────────────────────────────────────────────────


class PredictRequest(BaseModel):
    """A drawn polygon, as GeoJSON geometry (not a Feature)."""

    geometry: dict[str, Any] = Field(
        ...,
        description='GeoJSON geometry, e.g. {"type":"Polygon","coordinates":[[[lon,lat],...]]}',
    )
    model_id: str | None = Field(
        default=None,
        description=(
            "Which deployed bundle to use. Leave unset - the default - to route "
            "automatically to the model trained on the region containing the "
            "polygon. Naming one that does not cover the location falls back to "
            "the one that does, and says so in `warnings`."
        ),
    )
    subdivide: bool = Field(
        default=True,
        description=(
            "Split the polygon into cells and classify each, for fields that "
            "contain more than one crop. Ignored when the polygon is too small."
        ),
    )

    @field_validator("geometry")
    @classmethod
    def _shallow_shape_check(cls, v: dict) -> dict:
        # Deep validation lives in services/spatial.py so that every rule and
        # its error message sit together. This only catches the obvious.
        if not isinstance(v, dict):
            raise ValueError("geometry must be a GeoJSON geometry object")
        if "type" not in v or "coordinates" not in v:
            raise ValueError("geometry must have 'type' and 'coordinates'")
        return v


# ── Response components ──────────────────────────────────────────────────────


class Centroid(BaseModel):
    lon: float
    lat: float


class Season(BaseModel):
    """Which growing season the prediction describes.

    AlphaEarth embeddings are annual, so a prediction is never "today". This
    block is surfaced prominently in the UI rather than as fine print.
    """

    label: str
    year: int
    start: str
    end: str


class LandCover(BaseModel):
    dw_class: str
    dw_label: str
    dw_confidence: float
    #: Area share per Dynamic World class. Argmax alone hides a 55/40 mixture.
    class_fractions: dict[str, float] = Field(default_factory=dict)
    #: Combined crops + grass share, the value the proceed gate tests.
    crop_fraction: float = 0.0
    color: str = "#6b7280"
    message: str = ""
    source: Literal["earth_engine", "mock", "unavailable"] = "mock"
    is_warning: bool = False
    #: Mean probability the pixels gave the modal class. The share above says
    #: how much of the area carries a label; this says how sure the classifier
    #: was of it. A high share with low support is a confident wrong answer,
    #: which is what a channelized urban river produces.
    dw_support: float | None = None
    #: True when that support is too low to quote the share as a figure.
    low_support: bool = False


class ModelInfo(BaseModel):
    id: str
    backbone: str
    embed_dim: int
    trained_on: str | None = None
    version: str | None = None


class Prediction(BaseModel):
    cls: str = Field(..., alias="class")
    confidence: float
    #: True when uncertainty exceeded the abstain threshold. The UI must then
    #: say "uncertain" rather than showing `cls` as if it were an answer.
    abstained: bool = False

    model_config = {"populate_by_name": True}


class Uncertainty(BaseModel):
    #: Shannon entropy of the class distribution, normalised to [0, 1].
    entropy: float
    #: Gap between the top two class probabilities.
    margin: float
    #: Mahalanobis distance to the training distribution; None when unavailable.
    ood_distance: float | None = None
    trust: Literal["high", "medium", "low"] = "medium"


class Cell(BaseModel):
    """One subdivision cell of a heterogeneous field."""

    geometry: dict[str, Any]
    cls: str = Field(..., alias="class")
    confidence: float
    entropy: float

    model_config = {"populate_by_name": True}


class Alternative(BaseModel):
    """What another model covering the same point would have answered.

    Not an ensemble. Each model keeps its own answer and they are shown side by
    side, because this project's own two-dataset study found every fusion
    strategy lost to the best single model. Agreement between independently
    trained heads is evidence; a merged number hides which model said what.
    """

    model_id: str
    region_name: str
    cls: str = Field(..., alias="class")
    confidence: float

    model_config = {"populate_by_name": True}


class SimilarField(BaseModel):
    cls: str = Field(..., alias="class")
    score: float
    lon: float | None = None
    lat: float | None = None

    model_config = {"populate_by_name": True}


# ── Main response ────────────────────────────────────────────────────────────

StopReason = Literal["non_cropland", "out_of_region", "no_data"]


class PredictResponse(BaseModel):
    request_id: str
    centroid: Centroid
    area_m2: float
    season: Season

    early_stopped: bool = False
    stop_reason: StopReason | None = None

    land_cover: LandCover | None = None
    model: ModelInfo | None = None

    prediction: Prediction | None = None
    probabilities: dict[str, float] | None = None
    uncertainty: Uncertainty | None = None
    cells: list[Cell] | None = None
    similarity: list[SimilarField] | None = None
    #: Other deployed models whose region also contains this field. Null when
    #: only one model covers the point, which is the usual case.
    alternatives: list[Alternative] | None = None

    #: Non-fatal problems worth telling the user about, e.g. a degraded
    #: similarity service or a mixed land-cover warning.
    warnings: list[str] = Field(default_factory=list)
    processing_ms: int


# ── Metadata endpoints ───────────────────────────────────────────────────────


class ClassInfo(BaseModel):
    index: int
    name: str
    train_count: int | None = None


class ClassesResponse(BaseModel):
    model_id: str
    classes: list[ClassInfo]


class ModelsResponse(BaseModel):
    active: str
    available: list[ModelInfo]
    supported_years: list[int]
    #: Per-bundle detail: region, class count, CV scores. Drives the model
    #: picker and the coverage overlay.
    detail: list[dict[str, Any]] = Field(default_factory=list)
    #: Bundles found on disk that failed to load, keyed by directory name.
    load_errors: dict[str, str] = Field(default_factory=dict)


class RegionResponse(BaseModel):
    """The area the deployed model is trained for.

    The frontend draws this so a user does not waste a click outside it.
    """

    enabled: bool
    name: str
    bbox: list[float]  # [min_lon, min_lat, max_lon, max_lat]
    geometry: dict[str, Any]


class SupportedRegion(BaseModel):
    model_id: str
    name: str
    bbox: list[float]
    geometry: dict[str, Any]
    classes: int
    #: True when the bundle declares no bounded region and answers anywhere.
    global_: bool = Field(default=False, alias="global")
    placeholder: bool = False

    model_config = {"populate_by_name": True}


class RegionsResponse(BaseModel):
    """Every region a deployed model covers.

    Coverage is a function of which bundles are installed, so this is the
    authoritative answer to "where does this work?" at any moment.
    """

    count: int
    covers_globe: bool
    regions: list[SupportedRegion]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


class ReadyResponse(BaseModel):
    status: Literal["ready", "degraded", "unhealthy"]
    checks: dict[str, str]
