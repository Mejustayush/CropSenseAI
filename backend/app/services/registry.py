"""
registry.py
───────────
Owns the set of deployed model bundles and decides which one answers a request.

Why a registry rather than one global model
───────────────────────────────────────────
AlphaEarth is **already worldwide** - Google publishes annual embeddings for the
whole planet. So the embedding half of the pipeline needs nothing at all to go
global. What is regional is the *head*: it is trained on Uttar Pradesh crop
labels and knows ten Indian Rabi classes.

Covering more of the world is therefore a matter of **adding trained heads**, not
of changing the pipeline. Each bundle declares the box it was trained on, and
this module routes an incoming point to the bundle that covers it.

Why not ensemble several models per request
───────────────────────────────────────────
Because the project's own two-dataset study says it does not work. Every fusion
strategy lost to the best single model on all five DACIA folds (Top-K −5.21,
SVD-fusion −15.82 points), and on Rabi the apparent +0.67% accuracy gain came
with a **kappa drop** of 0.301 → 0.262 - accuracy bought by shifting predictions
toward Wheat. The finding was that ensemble benefit tracks the competence
handicap, not representational diversity.

So: many models, one per region, chosen by geography - not many models averaged
per prediction. If a future roster ever has several comparably-strong heads over
the same region, fusion becomes worth revisiting; the manifests carry the CV
scores needed to compute the handicap and decide.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..errors import ConfigurationError
from ..settings import settings

logger = logging.getLogger(__name__)

#: A bundle claiming this box covers everything; used by a genuinely global head.
WORLD_BBOX = (-180.0, -90.0, 180.0, 90.0)


@dataclass
class Bundle:
    """One deployed model, its metadata, and the region it is valid for."""

    model_id: str
    backbone: str
    embed_dim: int
    classes: list[str]
    train_counts: list[int] | None
    head: object
    scaler: object
    manifest: dict
    path: Path

    #: Geographic validity, as (min_lon, min_lat, max_lon, max_lat).
    region_bbox: tuple[float, float, float, float] = WORLD_BBOX
    region_name: str = "Unspecified region"
    #: Higher wins where two bundles overlap. A regional head should outrank a
    #: global fallback, since it was trained on the crops actually grown there.
    priority: int = 0

    #: Training mean and inverse covariance for the novelty score. Optional.
    ood_mean: np.ndarray | None = None
    ood_inv_cov: np.ndarray | None = None

    #: Which season the head describes, if it differs from the server default.
    season: dict | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def is_placeholder(self) -> bool:
        return bool(self.manifest.get("placeholder", False))

    @property
    def is_global(self) -> bool:
        return tuple(self.region_bbox) == WORLD_BBOX

    def covers(self, lon: float, lat: float) -> bool:
        min_lon, min_lat, max_lon, max_lat = self.region_bbox
        return min_lon <= lon <= max_lon and min_lat <= lat <= max_lat

    def region_geojson(self) -> dict:
        min_lon, min_lat, max_lon, max_lat = self.region_bbox
        return {
            "type": "Polygon",
            "coordinates": [
                [
                    [min_lon, min_lat],
                    [max_lon, min_lat],
                    [max_lon, max_lat],
                    [min_lon, max_lat],
                    [min_lon, min_lat],
                ]
            ],
        }

    def info(self) -> dict:
        return {
            "id": self.model_id,
            "backbone": self.backbone,
            "embed_dim": self.embed_dim,
            "trained_on": self.manifest.get("trained_on"),
            "version": self.manifest.get("version"),
        }


# ── Module state ─────────────────────────────────────────────────────────────

_bundles: dict[str, Bundle] = {}
_load_errors: dict[str, str] = {}


# ── Loading ──────────────────────────────────────────────────────────────────


class _LinearScaler:
    """StandardScaler as two vectors. Same contract as sklearn's `transform`."""

    __slots__ = ("mean_", "scale_")

    def __init__(self, mean, scale):
        self.mean_, self.scale_ = mean, scale

    def transform(self, x):
        return (x - self.mean_) / self.scale_


class _LinearHead:
    """Multinomial logistic regression as weights. Same `predict_proba`."""

    __slots__ = ("coef_", "intercept_", "classes_")

    def __init__(self, coef, intercept):
        self.coef_, self.intercept_ = coef, intercept
        self.classes_ = np.arange(coef.shape[0])

    def predict_proba(self, x):
        z = x @ self.coef_.T + self.intercept_
        # Subtract the row max before exponentiating. Without it a confident
        # margin overflows to inf and the row comes back as NaN.
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def _load_one(path: Path) -> Bundle:
    """Load a single bundle directory. Raises ConfigurationError on any defect."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    classes_doc = json.loads((path / "classes.json").read_text(encoding="utf-8"))

    classes = [c["name"] for c in classes_doc["classes"]]
    counts = [c.get("train_count") for c in classes_doc["classes"]]
    train_counts = None if any(c is None for c in counts) else counts

    # Prefer the exported weights. A logistic head is a matrix multiply and a
    # softmax; going through joblib to do that arithmetic pulls in scikit-learn
    # and scipy, 173 MB against a 250 MB serverless limit the rest of the stack
    # already fills most of. tools/export_linear_head.py writes this file only
    # after verifying it reproduces sklearn's predict_proba exactly, so the two
    # paths are numerically identical, not merely close.
    linear_path = path / "linear_head.npz"
    if linear_path.exists():
        w = np.load(linear_path)
        head = _LinearHead(w["coef"], w["intercept"])
        scaler = _LinearScaler(w["mean"], w["scale"])
    else:
        import joblib  # noqa: PLC0415 - only needed on the fallback path

        head = joblib.load(path / "head.joblib")

        scaler_path = path / "scaler.joblib"
        if not scaler_path.exists():
            # Refuse rather than guess. A head trained on standardised features
            # and served raw ones does not raise - it returns confident nonsense
            # forever.
            raise ConfigurationError(
                f"Bundle {path.name} has no scaler.joblib. A bundle must ship "
                "the scaler its head was trained with."
            )
        scaler = joblib.load(scaler_path)

    ood_mean = ood_inv_cov = None
    ood_path = path / "ood_stats.npz"
    if ood_path.exists():
        stats = np.load(ood_path)
        ood_mean, ood_inv_cov = stats["mean"], stats["inv_cov"]

    bbox = manifest.get("region_bbox")
    region_bbox = tuple(float(v) for v in bbox) if bbox and len(bbox) == 4 else WORLD_BBOX

    warnings: list[str] = []
    if manifest.get("placeholder"):
        warnings.append(
            f"'{manifest.get('model_id', path.name)}' is a placeholder bundle; its "
            "predictions carry no information."
        )
    if not bbox:
        warnings.append(
            f"'{manifest.get('model_id', path.name)}' declares no region_bbox and is "
            "being treated as global. Predictions outside its training area will be "
            "unreliable."
        )

    bundle = Bundle(
        model_id=manifest.get("model_id", path.name),
        backbone=manifest.get("backbone", "unknown"),
        embed_dim=int(manifest["embed_dim"]),
        classes=classes,
        train_counts=train_counts,
        head=head,
        scaler=scaler,
        manifest=manifest,
        path=path,
        region_bbox=region_bbox,  # type: ignore[arg-type]
        region_name=manifest.get("region_name", settings.region_name),
        priority=int(manifest.get("priority", 0)),
        ood_mean=ood_mean,
        ood_inv_cov=ood_inv_cov,
        season=manifest.get("season"),
        warnings=warnings,
    )

    # The head's own class count must match classes.json. A mismatch means the
    # two files came from different runs and every label would be shifted.
    head_n = getattr(bundle.head, "n_classes_", None)
    if head_n is None and hasattr(bundle.head, "classes_"):
        head_n = len(bundle.head.classes_)
    if head_n is not None and int(head_n) != bundle.n_classes:
        raise ConfigurationError(
            f"Bundle {path.name} is inconsistent: the head predicts {head_n} classes "
            f"but classes.json lists {bundle.n_classes}."
        )

    return bundle


def load_all() -> dict[str, Bundle]:
    """Discover and load every bundle under `settings.model_dir`.

    Called once at startup so a broken bundle appears in the boot log and in
    /ready, rather than being discovered by the first user it affects. One bad
    bundle is skipped with its error recorded; it never prevents the others from
    serving.
    """
    global _bundles, _load_errors
    _bundles, _load_errors = {}, {}

    root = settings.model_dir
    if not root.exists():
        logger.warning("Model directory %s does not exist", root)
        return _bundles

    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (path / "manifest.json").exists():
            continue
        try:
            bundle = _load_one(path)
        except Exception as exc:
            _load_errors[path.name] = str(exc)
            logger.error("Bundle %s failed to load: %s", path.name, exc)
            continue

        _bundles[bundle.model_id] = bundle
        logger.info(
            "Loaded %s: %d classes, %dd, %s, region %s%s",
            bundle.model_id,
            bundle.n_classes,
            bundle.embed_dim,
            bundle.backbone,
            "global" if bundle.is_global else bundle.region_name,
            "  [PLACEHOLDER]" if bundle.is_placeholder else "",
        )
        for w in bundle.warnings:
            logger.warning("  %s", w)

    if not _bundles:
        msg = "No usable model bundles found"
        logger.warning("%s in %s", msg, root)
        if not settings.allow_missing_model:
            raise ConfigurationError(f"{msg} in {root}")

    return _bundles


# ── Resolution ───────────────────────────────────────────────────────────────


def resolve(lon: float, lat: float, model_id: str | None = None) -> Bundle | None:
    """Pick the bundle that should answer for this location.

    An explicit `model_id` wins if it exists and covers the point - that is the
    UI's model-comparison dropdown. Otherwise the highest-priority bundle whose
    region contains the point is used, with a regional head preferred over a
    global fallback of equal priority.

    Returns None when nothing covers the point, which the pipeline turns into an
    `out_of_region` early stop rather than a confident wrong answer.
    """
    if model_id and model_id in _bundles:
        chosen = _bundles[model_id]
        if chosen.covers(lon, lat):
            return chosen
        # An explicit request for a model that does not cover the point is a
        # real mismatch; fall through rather than silently answering with it.

    candidates = [b for b in _bundles.values() if b.covers(lon, lat)]
    if not candidates:
        return None

    # A real head always outranks a placeholder, whatever the priorities say.
    # Priority expresses "which of these trained models fits best here", and a
    # placeholder is not a trained model - it answers from random vectors. When
    # a real bundle was added covering Uttar Pradesh, the placeholder's higher
    # configured priority kept winning and the API went on returning noise for
    # a region it could now actually serve.
    #
    # Then highest priority; among equals prefer the regional head over a
    # global one, since it was trained on the crops actually grown there.
    candidates.sort(
        key=lambda b: (not b.is_placeholder, b.priority, not b.is_global),
        reverse=True,
    )
    return candidates[0]


def get(model_id: str) -> Bundle | None:
    return _bundles.get(model_id)


def all_bundles() -> list[Bundle]:
    return list(_bundles.values())


def is_loaded() -> bool:
    return bool(_bundles)


def load_errors() -> dict[str, str]:
    return dict(_load_errors)


def default_bundle() -> Bundle | None:
    """The configured active bundle, else the highest-priority one loaded.

    Used by metadata endpoints that need *a* model to describe when the caller
    has not named a location.
    """
    if settings.active_model_id in _bundles:
        return _bundles[settings.active_model_id]
    if not _bundles:
        return None
    return sorted(_bundles.values(), key=lambda b: b.priority, reverse=True)[0]


def supported_regions() -> list[dict]:
    """Every covered region, for the map overlay and the out-of-region message."""
    return [
        {
            "model_id": b.model_id,
            "name": b.region_name,
            "bbox": list(b.region_bbox),
            "geometry": b.region_geojson(),
            "classes": b.n_classes,
            "global": b.is_global,
            "placeholder": b.is_placeholder,
        }
        for b in sorted(_bundles.values(), key=lambda b: b.priority, reverse=True)
    ]


def covers_anywhere(lon: float, lat: float) -> bool:
    return any(b.covers(lon, lat) for b in _bundles.values())
