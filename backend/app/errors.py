"""
errors.py
─────────
Typed exceptions with a fixed HTTP mapping, so a failure deep in a service
surfaces with the right status code without every router re-deciding.

Two rules this file exists to enforce:

  1. A client mistake (bad polygon, too large, outside the region) is a 4xx and
     must carry a message the UI can show verbatim. It is never a 500.
  2. An upstream problem (Earth Engine down, quota exhausted) is a 503 with a
     retry hint, and must never leak a credential path or a stack trace.
"""
from __future__ import annotations


class CropSenseError(Exception):
    """Base for every error this application raises deliberately."""

    status_code: int = 500
    code: str = "internal_error"
    #: Safe to show to the end user as-is.
    public_message: str = "Something went wrong. Please try again."

    def __init__(self, message: str | None = None, **details):
        self.public_message = message or self.public_message
        self.details = details
        super().__init__(self.public_message)

    def to_payload(self) -> dict:
        payload = {"error": {"code": self.code, "message": self.public_message}}
        if self.details:
            payload["error"]["details"] = self.details
        return payload


# ── 422: the request itself is wrong ─────────────────────────────────────────


class ValidationError(CropSenseError):
    status_code = 422
    code = "validation_error"
    public_message = "The submitted area is not valid."


class GeometryError(ValidationError):
    code = "invalid_geometry"
    public_message = "The drawn shape is not a valid polygon."


class AreaTooLargeError(ValidationError):
    code = "area_too_large"
    public_message = "The drawn area is too large."


class AreaTooSmallError(ValidationError):
    code = "area_too_small"
    public_message = "The drawn area is too small to analyse."


class TooManyVerticesError(ValidationError):
    code = "too_many_vertices"
    public_message = "The drawn shape has too many points."


# ── 503: an upstream dependency is unavailable ───────────────────────────────


class UpstreamError(CropSenseError):
    status_code = 503
    code = "upstream_unavailable"
    public_message = "A required service is temporarily unavailable."
    #: Seconds; rendered as a Retry-After header when set.
    retry_after: int | None = None


class EarthEngineError(UpstreamError):
    code = "earth_engine_unavailable"
    public_message = (
        "The satellite data service is temporarily unavailable. Please try again."
    )


class EarthEngineAuthError(UpstreamError):
    code = "earth_engine_unauthenticated"
    # Deliberately vague: never reveal which credential or which path.
    public_message = "The satellite data service is not correctly configured."


class EarthEngineQuotaError(UpstreamError):
    code = "earth_engine_quota"
    public_message = "The satellite data service is busy. Please retry shortly."
    retry_after = 30


# ── 503: the service is up but not ready to answer ───────────────────────────


class ModelNotLoadedError(UpstreamError):
    code = "model_not_loaded"
    public_message = (
        "The crop classification model is not available on this server yet."
    )


# ── 500: a real bug, surfaced without detail ─────────────────────────────────


class ConfigurationError(CropSenseError):
    status_code = 500
    code = "configuration_error"
    public_message = "The server is misconfigured."
