"""
persistence.py
──────────────
Stores every drawn polygon and every prediction in PostGIS.

Design rule: **persistence must never cost the user a prediction.** By the time
this module is called the answer already exists; a database outage is a logging
problem, not a user-facing one. Every public function therefore swallows its own
failures and reports success as a boolean.

Schema (created by `init_schema()`, idempotent):

    aoi         id, geom(Polygon,4326), area_m2, centroid(Point,4326),
                created_at, session_id            + GIST index on geom
    prediction  id, aoi_id, model_id, predicted_class, confidence, entropy,
                trust, abstained, probabilities JSONB, land_cover JSONB,
                early_stopped, stop_reason, processing_ms, created_at
    cell        id, prediction_id, geom(Polygon,4326), class, confidence, entropy

Why store the cells: they are the per-field crop map. Once a season's worth
accumulates they become a dataset in their own right - and the thing the
"my past queries" panel and any future map layer are built from.

Disabled entirely when POSTGIS_DSN is empty, which is the default.
"""
from __future__ import annotations

import json
import logging

from ..settings import settings

logger = logging.getLogger(__name__)

_pool = None
_available = False
_init_error: str | None = None


SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS aoi (
    id          BIGSERIAL PRIMARY KEY,
    geom        geometry(Polygon, 4326) NOT NULL,
    centroid    geometry(Point, 4326)   NOT NULL,
    area_m2     DOUBLE PRECISION        NOT NULL,
    session_id  TEXT,
    created_at  TIMESTAMPTZ             NOT NULL DEFAULT now()
);
-- Polygons are queried by "what did anyone draw near here", which is a spatial
-- predicate; a B-tree cannot answer it.
CREATE INDEX IF NOT EXISTS aoi_geom_idx ON aoi USING GIST (geom);
CREATE INDEX IF NOT EXISTS aoi_created_idx ON aoi (created_at DESC);

CREATE TABLE IF NOT EXISTS prediction (
    id              BIGSERIAL PRIMARY KEY,
    request_id      UUID        NOT NULL,
    aoi_id          BIGINT      NOT NULL REFERENCES aoi(id) ON DELETE CASCADE,
    model_id        TEXT,
    predicted_class TEXT,
    confidence      REAL,
    entropy         REAL,
    trust           TEXT,
    abstained       BOOLEAN     NOT NULL DEFAULT FALSE,
    probabilities   JSONB,
    land_cover      JSONB,
    early_stopped   BOOLEAN     NOT NULL DEFAULT FALSE,
    stop_reason     TEXT,
    season_label    TEXT,
    processing_ms   INTEGER,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS prediction_aoi_idx ON prediction (aoi_id);
CREATE INDEX IF NOT EXISTS prediction_request_idx ON prediction (request_id);
CREATE INDEX IF NOT EXISTS prediction_created_idx ON prediction (created_at DESC);

CREATE TABLE IF NOT EXISTS cell (
    id            BIGSERIAL PRIMARY KEY,
    prediction_id BIGINT NOT NULL REFERENCES prediction(id) ON DELETE CASCADE,
    geom          geometry(Polygon, 4326) NOT NULL,
    class         TEXT,
    confidence    REAL,
    entropy       REAL
);
CREATE INDEX IF NOT EXISTS cell_prediction_idx ON cell (prediction_id);
CREATE INDEX IF NOT EXISTS cell_geom_idx ON cell USING GIST (geom);
"""


def init() -> bool:
    """Connect and ensure the schema exists. Safe to call when unconfigured."""
    global _pool, _available, _init_error

    if not settings.postgis_dsn:
        _init_error = "POSTGIS_DSN not set"
        return False

    try:
        from psycopg_pool import ConnectionPool
    except ImportError:
        _init_error = "psycopg is not installed (pip install 'psycopg[binary]' psycopg-pool)"
        logger.warning("PostGIS configured but %s", _init_error)
        return False

    try:
        # Bounded on both axes. Without these the pool waits psycopg's default
        # 30 s to hand out a connection, so a Postgres that is unreachable or
        # still running initdb blocks application startup for half a minute -
        # for a service that is optional by design and whose absence is
        # supposed to cost nothing. 5 s matches the Qdrant client.
        # `open=False` then an explicit `open(wait=True)`, not `open=True`.
        # The constructor's open=True returns immediately and fills the pool on
        # a background worker, so the first `.connection()` races that worker
        # and reports "couldn't get a connection after N sec" - a timeout
        # message that hides the actual cause, whatever it was. Waiting here
        # makes startup deterministic and surfaces the real connection error.
        #
        # Bounded on both axes: without a timeout psycopg waits its 30 s default,
        # so a Postgres that is unreachable or still running initdb blocks
        # startup for half a minute - for a service that is optional by design.
        # 5 s matches the Qdrant client.
        _pool = ConnectionPool(
            settings.postgis_dsn,
            min_size=1,
            max_size=4,
            timeout=5.0,
            kwargs={"connect_timeout": 5},
            open=False,
        )
        _pool.open(wait=True, timeout=10.0)
        with _pool.connection() as conn:
            conn.execute(SCHEMA_SQL)
        _available = True
        _init_error = None
        logger.info("PostGIS connected and schema ensured")
    except Exception as exc:
        _init_error = str(exc)
        _available = False
        logger.warning("PostGIS unavailable: %s", exc)

    return _available


def is_available() -> bool:
    return _available


def status() -> str:
    if not settings.postgis_dsn:
        return "not configured"
    return "ok" if _available else f"unavailable: {_init_error}"


def save_prediction(aoi, payload: dict, geometry: dict) -> bool:
    """Persist one AOI and its prediction. Returns False on any failure.

    Deliberately swallows errors: the prediction in `payload` has already been
    computed and is about to be returned. Losing the write is acceptable;
    losing the answer is not.
    """
    if not _available or _pool is None:
        return False

    try:
        geom_json = json.dumps(geometry)
        pred = payload.get("prediction") or {}
        unc = payload.get("uncertainty") or {}

        with _pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO aoi (geom, centroid, area_m2)
                VALUES (
                    ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326),
                    ST_SetSRID(ST_MakePoint(%s, %s), 4326),
                    %s
                )
                RETURNING id
                """,
                (
                    geom_json,
                    payload["centroid"]["lon"],
                    payload["centroid"]["lat"],
                    payload["area_m2"],
                ),
            )
            aoi_id = cur.fetchone()[0]

            cur.execute(
                """
                INSERT INTO prediction (
                    request_id, aoi_id, model_id, predicted_class, confidence,
                    entropy, trust, abstained, probabilities, land_cover,
                    early_stopped, stop_reason, season_label, processing_ms
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                RETURNING id
                """,
                (
                    payload["request_id"],
                    aoi_id,
                    (payload.get("model") or {}).get("id"),
                    pred.get("class"),
                    pred.get("confidence"),
                    unc.get("entropy"),
                    unc.get("trust"),
                    pred.get("abstained", False),
                    json.dumps(payload.get("probabilities")),
                    json.dumps(payload.get("land_cover")),
                    payload.get("early_stopped", False),
                    payload.get("stop_reason"),
                    (payload.get("season") or {}).get("label"),
                    payload.get("processing_ms"),
                ),
            )
            prediction_id = cur.fetchone()[0]

            cells = payload.get("cells") or []
            if cells:
                cur.executemany(
                    """
                    INSERT INTO cell (prediction_id, geom, class, confidence, entropy)
                    VALUES (%s, ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326), %s, %s, %s)
                    """,
                    [
                        (
                            prediction_id,
                            json.dumps(c["geometry"]),
                            c["class"],
                            c["confidence"],
                            c["entropy"],
                        )
                        for c in cells
                    ],
                )
        return True
    except Exception:
        logger.exception("Failed to persist prediction")
        return False


def recent_predictions(limit: int = 20) -> list[dict]:
    """Recent predictions, newest first. Empty when unavailable."""
    if not _available or _pool is None:
        return []
    try:
        with _pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT p.request_id, p.predicted_class, p.confidence, p.trust,
                       p.early_stopped, p.stop_reason, p.created_at,
                       a.area_m2, ST_X(a.centroid), ST_Y(a.centroid)
                FROM prediction p
                JOIN aoi a ON a.id = p.aoi_id
                ORDER BY p.created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            return [
                {
                    "request_id": str(r[0]),
                    "class": r[1],
                    "confidence": r[2],
                    "trust": r[3],
                    "early_stopped": r[4],
                    "stop_reason": r[5],
                    "created_at": r[6].isoformat(),
                    "area_m2": r[7],
                    "centroid": {"lon": r[8], "lat": r[9]},
                }
                for r in cur.fetchall()
            ]
    except Exception:
        logger.exception("Failed to read recent predictions")
        return []


def close() -> None:
    global _pool, _available
    if _pool is not None:
        try:
            _pool.close()
        except Exception:
            pass
    _pool, _available = None, False
