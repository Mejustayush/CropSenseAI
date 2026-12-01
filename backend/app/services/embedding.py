"""
embedding.py
────────────
Turns a location into a feature vector.

The v1 route is AlphaEarth (Google DeepMind's Satellite Embedding V1), fetched
from Earth Engine by coordinate. It needs no imagery download, no GPU, and the
same Earth Engine credential Dynamic World already uses. See EXECUTION_PLAN §1
for why this backbone rather than Prithvi or CROMA.

Two properties of AlphaEarth shape this module:

  * It is **annual**. One vector per location per year. Two requests for the
    same field in the same season are asking for the identical number, which is
    what makes the cache below correct rather than merely convenient.
  * It is **64-dimensional**, which the classifier bundle asserts on load.

`get_embeddings` takes a list of points and returns a matrix, because
subdivision needs one vector per cell and batching them is the difference
between one Earth Engine round trip and sixty.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict

import numpy as np

from ..errors import (
    EarthEngineAuthError,
    EarthEngineError,
    EarthEngineQuotaError,
)
from ..settings import settings

logger = logging.getLogger(__name__)

#: Google DeepMind AlphaEarth annual satellite embeddings.
ALPHAEARTH_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
ALPHAEARTH_DIM = 64
#: AlphaEarth is a 10 m product; sampling at native scale avoids resampling.
ALPHAEARTH_SCALE_M = 10


# ── Cache (EXECUTION_PLAN §4.5) ──────────────────────────────────────────────


class _CoordCache:
    """Bounded LRU keyed on rounded coordinates.

    At the default 4 decimal places the key granularity is ~11 m, which is one
    AlphaEarth pixel - so rounding discards no information the product carries.

    In-process only. A second uvicorn worker keeps its own copy, which is
    acceptable while the backing data is immutable; Redis replaces this when
    there is more than one worker.
    """

    def __init__(self, max_entries: int):
        self._data: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._max = max_entries
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(lon: float, lat: float, year: int) -> tuple:
        p = settings.cache_coord_precision
        return (round(lon, p), round(lat, p), year)

    def get(self, key: tuple) -> np.ndarray | None:
        with self._lock:
            value = self._data.get(key)
            if value is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: tuple, value: np.ndarray) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            return {"size": len(self._data), "hits": self.hits, "misses": self.misses}


_cache = _CoordCache(settings.cache_max_entries)


def cache_stats() -> dict:
    return _cache.stats()


# ── Earth Engine ─────────────────────────────────────────────────────────────


def _ee_module():
    """Shared with landcover so a single initialisation serves both layers."""
    from .landcover import _ee_module as init  # noqa: PLC0415

    return init()


def _fetch_alphaearth(points: list[tuple[float, float]], year: int) -> np.ndarray:
    """Sample AlphaEarth at each (lon, lat). Returns (n_points, 64) float32.

    One `getRegion`-style sample call for the whole batch rather than one per
    point: Earth Engine round trips dominate the latency here.
    """
    ee = _ee_module()

    try:
        features = [
            ee.Feature(ee.Geometry.Point([lon, lat]), {"idx": i})
            for i, (lon, lat) in enumerate(points)
        ]
        fc = ee.FeatureCollection(features)

        # filterBounds is not optional. The annual collection is ~97,000 global
        # tiles; without it `.first()` returns an arbitrary tile that almost
        # never contains the requested points, and sampleRegions then returns
        # zero rows - which reads exactly like "outside coverage" for a location
        # that is fully covered.
        #
        # mosaic() rather than first() because a polygon near a tile edge spans
        # two tiles, and first() would silently drop every point on the far side.
        collection = (
            ee.ImageCollection(ALPHAEARTH_COLLECTION)
            .filterBounds(fc.geometry())
            .filterDate(f"{year}-01-01", f"{year}-12-31")
        )
        if collection.size().getInfo() == 0:
            raise EarthEngineError(
                f"No satellite embedding data is published for {year} at this "
                "location."
            )

        sampled = collection.mosaic().sampleRegions(
            collection=fc,
            scale=ALPHAEARTH_SCALE_M,
            geometries=False,
        ).getInfo()
    except EarthEngineError:
        raise
    except Exception as exc:
        text = str(exc).lower()
        if any(k in text for k in ("quota", "rate limit", "too many requests", "429")):
            raise EarthEngineQuotaError() from exc
        if any(k in text for k in ("permission", "unauthor", "forbidden", "401", "403")):
            raise EarthEngineAuthError() from exc
        logger.exception("AlphaEarth sampling failed")
        raise EarthEngineError() from exc

    rows = sampled.get("features", []) if sampled else []
    if not rows:
        raise EarthEngineError(
            "No satellite embedding is available for this location. It may be "
            "outside the published coverage."
        )

    # Band names are A00..A63. Sort so column order is stable across calls - # a shuffled feature order here would silently permute the head's inputs.
    band_names = sorted(
        k for k in rows[0].get("properties", {}) if k.startswith("A")
    )
    if len(band_names) != ALPHAEARTH_DIM:
        raise EarthEngineError(
            f"Expected {ALPHAEARTH_DIM} embedding bands, received {len(band_names)}."
        )

    out = np.full((len(points), ALPHAEARTH_DIM), np.nan, dtype=np.float32)
    for row in rows:
        props = row.get("properties", {})
        idx = int(props.get("idx", -1))
        if 0 <= idx < len(points):
            out[idx] = [float(props[b]) for b in band_names]

    return out


def _synthetic(points: list[tuple[float, float]], year: int) -> np.ndarray:
    """Deterministic stand-in when Earth Engine is off.

    Seeded by coordinate so a given field always produces the same vector and
    nearby fields produce similar ones. That makes the UI, the cache and the
    similarity panel all exercisable offline. It carries no real signal.
    """
    out = np.zeros((len(points), ALPHAEARTH_DIM), dtype=np.float32)
    for i, (lon, lat) in enumerate(points):
        seed = int((round(lon, 4) + 180) * 1e4) * 100_000 + int(
            (round(lat, 4) + 90) * 1e4
        )
        rng = np.random.default_rng((seed + year) % (2**32))
        vec = rng.standard_normal(ALPHAEARTH_DIM).astype(np.float32)
        # Nudge by position so neighbouring points are genuinely close, which
        # is what makes an offline similarity demo behave plausibly.
        vec[0] += (lon - 80.0) * 2.0
        vec[1] += (lat - 26.0) * 2.0
        out[i] = vec / (np.linalg.norm(vec) + 1e-9)
    return out


# ── Public entry point ───────────────────────────────────────────────────────


def get_embeddings(
    points: list[tuple[float, float]], year: int | None = None
) -> np.ndarray:
    """Embed each (lon, lat). Returns (n_points, 64) float32.

    Cached per point, so a subdivided polygon that overlaps a previous request
    only pays for the cells it has not already seen.

    Rows that Earth Engine could not sample come back as NaN; callers must treat
    a NaN row as "no data here" rather than feeding it to the classifier.
    """
    if not points:
        return np.zeros((0, ALPHAEARTH_DIM), dtype=np.float32)

    year = year or settings.season_year
    out = np.full((len(points), ALPHAEARTH_DIM), np.nan, dtype=np.float32)

    missing_idx: list[int] = []
    missing_pts: list[tuple[float, float]] = []

    if settings.cache_enabled:
        for i, (lon, lat) in enumerate(points):
            cached = _cache.get(_CoordCache.key(lon, lat, year))
            if cached is not None:
                out[i] = cached
            else:
                missing_idx.append(i)
                missing_pts.append((lon, lat))
    else:
        missing_idx = list(range(len(points)))
        missing_pts = list(points)

    if not missing_pts:
        return out

    fetched = (
        _fetch_alphaearth(missing_pts, year)
        if settings.ee_enabled
        else _synthetic(missing_pts, year)
    )

    for slot, i in enumerate(missing_idx):
        vec = fetched[slot]
        out[i] = vec
        if settings.cache_enabled and not np.isnan(vec).any():
            _cache.put(_CoordCache.key(*points[i], year), vec)

    return out


def get_embedding(lon: float, lat: float, year: int | None = None) -> np.ndarray:
    """Single-point convenience wrapper. Returns (64,) float32."""
    return get_embeddings([(lon, lat)], year=year)[0]


def backbone_info() -> dict:
    return {
        "backbone": "alphaearth" if settings.ee_enabled else "alphaearth-synthetic",
        "embed_dim": ALPHAEARTH_DIM,
        "collection": ALPHAEARTH_COLLECTION,
        "live": settings.ee_enabled,
    }
