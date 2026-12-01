"""
main.py
───────
FastAPI application factory: middleware, exception handlers, routers, startup.

The exception handlers are the important part. Every deliberate failure in this
codebase raises a `CropSenseError` subclass carrying its own status code and a
message written for a human. Handlers translate those; anything else becomes a
generic 500 with the detail logged server-side and never returned.

Run:
    cd backend && uvicorn app.main:app --reload
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .errors import CropSenseError, UpstreamError
from .routers import health, meta, predict
from .services import persistence, registry, similarity
from .settings import settings

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("cropsense")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model bundle once, at startup.

    Deliberately not lazy: a broken or missing bundle should be visible in the
    boot log and in /ready, not discovered by the first user who draws a field.
    """
    logger.info("Starting %s (%s)", settings.app_name, settings.api_version)

    # Load every bundle under models/. Coverage of the globe is a function of
    # which bundles are installed, so this is also what decides where the API
    # will answer at all.
    bundles = registry.load_all()
    if bundles:
        logger.info("%d model bundle(s) loaded", len(bundles))
    else:
        logger.warning("No model bundles loaded - predictions will be unavailable")

    # Optional services. Both degrade rather than fail: a prediction is returned
    # whether or not either is reachable.
    persistence.init()
    similarity.init()

    if not settings.ee_enabled:
        logger.warning(
            "Earth Engine is disabled - land cover and embeddings are synthetic. "
            "Set EE_ENABLED=true with service-account credentials for real data."
        )
    yield

    logger.info("Shutting down")
    persistence.close()
    similarity.close()


app = FastAPI(
    title=settings.app_name,
    description=(
        "Draw a field, get a crop prediction.\n\n"
        "Polygon → land-cover screening → AlphaEarth embedding → classification, "
        "with uncertainty and a per-cell breakdown for mixed fields."
    ),
    version=settings.api_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id and timing to every response.

    The id is what ties a user's report of "it failed" to the server log line
    that says why.
    """
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    started = time.monotonic()
    response = await call_next(request)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-ms"] = str(elapsed_ms)
    if request.url.path.startswith("/api/"):
        logger.info(
            "%s %s → %s in %dms [%s]",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
    return response


# ── Exception handlers ───────────────────────────────────────────────────────


@app.exception_handler(CropSenseError)
async def handle_cropsense_error(request: Request, exc: CropSenseError):
    """Our own errors already know their status code and public message."""
    headers = {}
    if isinstance(exc, UpstreamError) and exc.retry_after:
        headers["Retry-After"] = str(exc.retry_after)

    if exc.status_code >= 500:
        logger.error("%s on %s: %s", exc.code, request.url.path, exc, exc_info=True)
    else:
        logger.info("%s on %s: %s", exc.code, request.url.path, exc.public_message)

    return JSONResponse(
        status_code=exc.status_code, content=exc.to_payload(), headers=headers
    )


@app.exception_handler(RequestValidationError)
async def handle_request_validation(request: Request, exc: RequestValidationError):
    """Pydantic envelope failures, reshaped to match our own error format."""
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    message = first.get("msg", "The request could not be read.")
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "invalid_request",
                "message": f"{field}: {message}" if field else message,
            }
        },
    )


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception):
    """Anything unanticipated. Logged in full, returned without detail."""
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": "Something went wrong on the server. Please try again.",
            }
        },
    )


# ── Routers ──────────────────────────────────────────────────────────────────

app.include_router(health.router)
app.include_router(meta.router)
app.include_router(predict.router)


@app.get("/", include_in_schema=False)
def root():
    return {
        "name": settings.app_name,
        "version": settings.api_version,
        "docs": "/docs",
        "health": "/health",
        "ready": "/ready",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
