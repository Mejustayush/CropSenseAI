"""
classifier.py
─────────────
Turns an embedding into a prediction with an honest uncertainty estimate.

Loading and routing now live in `registry.py` - this module is pure inference and
takes the bundle it should use as an argument. That split is what lets one server
carry several regional heads (see registry.py for why regional rather than
ensembled).

Two failure modes this module exists to make impossible:

  1. **Serving unscaled embeddings to a head trained on scaled ones.** It does
     not raise; it returns plausible, wrong answers indefinitely. The scaler
     ships inside the bundle and is applied unconditionally.
  2. **Class order drift.** Names come from the bundle's `classes.json`, never
     from a list typed into the backend.
"""
from __future__ import annotations

import logging

import numpy as np

from ..errors import ConfigurationError, ModelNotLoadedError
from .registry import Bundle

logger = logging.getLogger(__name__)

#: Below this top-1 probability the result is reported as an abstention rather
#: than a crop name. With ten classes and a Wheat-dominated head, anything under
#: ~0.35 is close to a coin flip among the leading few.
ABSTAIN_CONFIDENCE = 0.35
#: Normalised entropy above which trust is downgraded regardless of top-1.
HIGH_ENTROPY = 0.75
#: Mahalanobis distance above which a prediction is an extrapolation and cannot
#: be called trustworthy at all.
OOD_UNTRUSTWORTHY = 6.0
#: Distance above which it can no longer be called "high", whatever the softmax
#: says. Without this band the two signals contradicted each other: a water body
#: drawn over a season when Dynamic World saw cropland returned novelty 5.00 -
#: which the UI already coloured as a warning - alongside "HIGH CONFIDENCE",
#: because 5.00 fell under the 6.0 cutoff and nothing else looked at it. A
#: softmax is confident about inputs it has never seen; that is precisely what
#: the Mahalanobis distance exists to catch, so it must be able to veto.
OOD_ELEVATED = 4.0


# ── Uncertainty ──────────────────────────────────────────────────────────────


def _normalised_entropy(probs: np.ndarray) -> float:
    """Shannon entropy scaled to [0, 1]; 1 means a uniform distribution."""
    n = probs.shape[-1]
    if n <= 1:
        return 0.0
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum() / np.log(n))


def _margin(probs: np.ndarray) -> float:
    """Gap between the top two probabilities. Small means a near-tie."""
    if probs.shape[-1] < 2:
        return 1.0
    top2 = np.sort(probs)[-2:]
    return float(top2[1] - top2[0])


def _ood_distance(bundle: Bundle, x: np.ndarray) -> float | None:
    """Mahalanobis distance from the training distribution.

    Answers a question accuracy cannot: is this field even the kind of thing the
    model was trained on? A large value means the prediction is an extrapolation
    however confident the softmax looks - which matters most for a global
    deployment, where a user can easily land on a crop no head has ever seen.
    """
    if bundle.ood_mean is None or bundle.ood_inv_cov is None:
        return None
    delta = x - bundle.ood_mean
    d2 = float(delta @ bundle.ood_inv_cov @ delta.T)
    return float(np.sqrt(max(d2, 0.0)))


def _trust(confidence: float, entropy: float, ood: float | None) -> str:
    """Combine the three signals. Novelty can veto, confidence cannot override it.

    Order matters. Distance from the training distribution is checked first and
    caps the result, because a confident softmax over an input the model has
    never seen is exactly the failure this is meant to surface, not evidence
    against it.
    """
    if ood is not None and ood > OOD_UNTRUSTWORTHY:
        return "low"

    confident = confidence >= 0.60 and entropy <= 0.55
    if confident:
        # Elevated novelty forbids "high" but does not by itself make the answer
        # bad, so it lands on medium rather than low.
        return "medium" if (ood is not None and ood > OOD_ELEVATED) else "high"

    if confidence < ABSTAIN_CONFIDENCE or entropy >= HIGH_ENTROPY:
        return "low"
    return "medium"


# ── Prediction ───────────────────────────────────────────────────────────────


def predict_proba(bundle: Bundle, embeddings: np.ndarray) -> np.ndarray:
    """Scale then classify. Returns (n, n_classes) probabilities.

    Rows containing NaN - points Earth Engine could not sample - come back as
    NaN rather than being imputed, so the caller decides what to do instead of
    silently receiving a fabricated prediction.
    """
    x = np.atleast_2d(np.asarray(embeddings, dtype=np.float64))

    if x.shape[1] != bundle.embed_dim:
        # Reaching the head with the wrong width means the serving backbone and
        # the training backbone disagree. Fail loudly.
        raise ConfigurationError(
            f"Embedding width {x.shape[1]} does not match the {bundle.model_id} "
            f"bundle, which expects {bundle.embed_dim}."
        )

    valid = ~np.isnan(x).any(axis=1)
    out = np.full((x.shape[0], bundle.n_classes), np.nan, dtype=np.float64)
    if not valid.any():
        return out

    # Unconditional. See the module docstring.
    scaled = bundle.scaler.transform(x[valid])
    out[valid] = bundle.head.predict_proba(scaled)
    return out


def classify(bundle: Bundle, embedding: np.ndarray) -> dict:
    """Classify one embedding into the full prediction block."""
    probs = predict_proba(bundle, embedding.reshape(1, -1))[0]

    if np.isnan(probs).any():
        raise ModelNotLoadedError(
            "No satellite data is available for this location, so no prediction "
            "could be made."
        )

    top = int(np.argmax(probs))
    confidence = float(probs[top])
    entropy = _normalised_entropy(probs)
    margin = _margin(probs)
    ood = _ood_distance(bundle, np.asarray(embedding, dtype=np.float64))

    return {
        "prediction": {
            "class": bundle.classes[top],
            "confidence": round(confidence, 4),
            "abstained": confidence < ABSTAIN_CONFIDENCE,
        },
        "probabilities": {
            name: round(float(p), 4) for name, p in zip(bundle.classes, probs)
        },
        "uncertainty": {
            "entropy": round(entropy, 4),
            "margin": round(margin, 4),
            "ood_distance": round(ood, 3) if ood is not None else None,
            "trust": _trust(confidence, entropy, ood),
        },
    }


def classify_cells(bundle: Bundle, embeddings: np.ndarray) -> list[dict | None]:
    """Classify subdivision cells. `None` where no data was available."""
    probs = predict_proba(bundle, embeddings)

    results: list[dict | None] = []
    for row in probs:
        if np.isnan(row).any():
            results.append(None)
            continue
        top = int(np.argmax(row))
        results.append(
            {
                "class": bundle.classes[top],
                "confidence": round(float(row[top]), 4),
                "entropy": round(_normalised_entropy(row), 4),
            }
        )
    return results
