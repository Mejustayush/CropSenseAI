"""
similarity.py
─────────────
Nearest-neighbour search over the labelled embedding corpus, via Qdrant.

What this buys beyond a prettier UI: the head gives one opinion, and the
retrieved neighbours give a second, independent one drawn straight from ground
truth. When a 62%-accurate head says "Wheat" and the five nearest labelled
fields are also Wheat, that agreement is real evidence. When they disagree, the
user learns something the confidence score alone would not have told them.

One collection per bundle, because embeddings from different backbones live in
different spaces and a cosine distance between them is meaningless. The
collection name defaults to the bundle's own `model_id`.

Like persistence, this is **non-critical**: every failure returns an empty list
rather than raising, so a Qdrant outage costs the similarity panel and nothing
else.
"""
from __future__ import annotations

import logging

from pathlib import Path

import numpy as np

from ..settings import settings
from .registry import Bundle

logger = logging.getLogger(__name__)

_client = None
_available = False
_init_error: str | None = None


def init() -> bool:
    """Connect to Qdrant. Safe to call when unconfigured."""
    global _client, _available, _init_error

    if not settings.qdrant_url and not settings.qdrant_path:
        _init_error = "QDRANT_URL not set"
        return False

    try:
        from qdrant_client import QdrantClient
    except ImportError:
        _init_error = "qdrant-client is not installed (pip install qdrant-client)"
        logger.warning("Qdrant configured but %s", _init_error)
        return False

    try:
        if settings.qdrant_url:
            _client = QdrantClient(url=settings.qdrant_url, timeout=5.0)
            where = settings.qdrant_url
        else:
            # Embedded on-disk store. Single-process only - Qdrant takes an
            # exclusive lock on the directory, so a second uvicorn worker will
            # fail to start rather than silently sharing it.
            Path(settings.qdrant_path).mkdir(parents=True, exist_ok=True)
            _client = QdrantClient(path=settings.qdrant_path)
            where = f"embedded at {settings.qdrant_path}"
        collections = {c.name for c in _client.get_collections().collections}
        _available = True
        _init_error = None
        logger.info(
            "Qdrant connected (%s), %d collection(s): %s",
            where,
            len(collections),
            ", ".join(sorted(collections)) or "none",
        )
    except Exception as exc:
        _init_error = str(exc)
        _available = False
        logger.warning("Qdrant unavailable: %s", exc)

    return _available


def is_available() -> bool:
    return _available


def status() -> str:
    if not settings.qdrant_url and not settings.qdrant_path:
        return "not configured"
    if not _available:
        return f"unavailable: {_init_error}"
    return "ok (embedded)" if settings.qdrant_path and not settings.qdrant_url else "ok"


def collection_for(bundle: Bundle) -> str:
    """One collection per bundle: cross-backbone distances are meaningless."""
    return settings.qdrant_collection or bundle.model_id


def search(bundle: Bundle, embedding: np.ndarray, top_k: int = 5) -> list[dict] | None:
    """Top-K labelled neighbours. None when the service is not configured.

    None and [] mean different things and the UI renders them differently:
    None is "this feature is switched off", [] is "searched, found nothing".
    """
    if not _available or _client is None:
        return None

    collection = collection_for(bundle)

    try:
        hits = _client.query_points(
            collection_name=collection,
            query=np.asarray(embedding, dtype=np.float32).tolist(),
            limit=top_k,
            with_payload=True,
        ).points
    except Exception as exc:
        # A missing collection is a deployment state, not an error worth a
        # stack trace: the bundle is installed but its corpus has not been
        # populated yet.
        if "not found" in str(exc).lower() or "doesn't exist" in str(exc).lower():
            logger.info("Qdrant collection '%s' does not exist yet", collection)
            return None
        logger.exception("Qdrant query failed")
        return None

    results = []
    for hit in hits:
        payload = hit.payload or {}
        results.append(
            {
                "class": payload.get("class", "unknown"),
                "score": round(float(hit.score), 4),
                "lon": payload.get("lon"),
                "lat": payload.get("lat"),
            }
        )
    return results


def agreement(prediction_class: str, neighbours: list[dict] | None) -> dict | None:
    """How far the retrieved ground truth backs the head's answer.

    A second opinion the confidence score cannot give: the head's softmax is a
    statement about its own decision boundary, while this counts actual labelled
    fields that look alike.
    """
    if not neighbours:
        return None
    agreeing = sum(1 for n in neighbours if n.get("class") == prediction_class)
    fraction = agreeing / len(neighbours)
    return {
        "neighbours": len(neighbours),
        "agreeing": agreeing,
        "fraction": round(fraction, 3),
        "verdict": "supports" if fraction >= 0.6 else "mixed" if fraction >= 0.3 else "contradicts",
    }


def close() -> None:
    global _client, _available
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
    _client, _available = None, False
