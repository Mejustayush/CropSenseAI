"""
Tests for app/settings.py.

These exist because of a real crash: with a `.env` present, a comma-separated
ALLOWED_ORIGINS made the app fail at *import* time with a JSONDecodeError.
pydantic-settings JSON-decodes complex types (list, dict) inside the settings
source, before any field validator runs — so the `mode="before"` validator that
was supposed to split the string never got the chance. The fix is `NoDecode`.

It went unnoticed until the first `.env` existed, which is exactly the moment a
real deployment starts.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.settings import BACKEND_DIR, Settings


def test_comma_separated_origins_parse_from_env(monkeypatch, tmp_path):
    """The .env form. This is the case that used to crash at import."""
    monkeypatch.setenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,https://crops.example.org"
    )
    s = Settings(_env_file=None)
    assert s.allowed_origins == [
        "http://localhost:5173",
        "https://crops.example.org",
    ]


def test_single_origin_parses():
    import os

    os.environ["ALLOWED_ORIGINS"] = "http://localhost:5173"
    try:
        assert Settings(_env_file=None).allowed_origins == ["http://localhost:5173"]
    finally:
        del os.environ["ALLOWED_ORIGINS"]


def test_origins_whitespace_is_trimmed(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", " http://a.test , http://b.test ")
    assert Settings(_env_file=None).allowed_origins == [
        "http://a.test",
        "http://b.test",
    ]


def test_default_origins_when_unset(monkeypatch):
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    assert "http://localhost:5173" in Settings(_env_file=None).allowed_origins


# ── coherence checks fail at boot, not mid-request ───────────────────────────


def test_ee_enabled_without_project_is_rejected(monkeypatch):
    """A half-configured Earth Engine fails deep inside a request otherwise."""
    monkeypatch.setenv("EE_ENABLED", "true")
    monkeypatch.setenv("EE_PROJECT_ID", "")
    with pytest.raises(ValueError, match="ee_project_id"):
        Settings(_env_file=None)


def test_inverted_area_limits_are_rejected(monkeypatch):
    monkeypatch.setenv("MIN_AOI_AREA_M2", "2000000")
    with pytest.raises(ValueError, match="min_aoi_area_m2"):
        Settings(_env_file=None)


def test_inverted_region_bbox_is_rejected(monkeypatch):
    monkeypatch.setenv("REGION_MIN_LON", "99.0")
    with pytest.raises(ValueError, match="region_min_lon"):
        Settings(_env_file=None)


def test_dw_thresholds_must_be_ordered(monkeypatch):
    monkeypatch.setenv("DW_WARN_FRACTION", "0.9")
    monkeypatch.setenv("DW_PROCEED_FRACTION", "0.5")
    with pytest.raises(ValueError, match="dw_warn_fraction"):
        Settings(_env_file=None)


# ── Embedded Qdrant (development without a server) ───────────────────────────


def test_relative_qdrant_path_anchors_on_backend(monkeypatch):
    """A relative store path must not follow the working directory.

    Same failure as the Earth Engine key: `qdrant_store` would resolve one way
    under `cd backend && uvicorn ...` and another under a supervisor starting
    from /, silently creating a second empty store.
    """
    monkeypatch.setenv("QDRANT_PATH", "qdrant_store")
    s = Settings(_env_file=None)
    assert Path(s.qdrant_path).is_absolute()
    assert Path(s.qdrant_path).parent == BACKEND_DIR


def test_absolute_qdrant_path_is_left_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "store"))
    s = Settings(_env_file=None)
    assert Path(s.qdrant_path) == tmp_path / "store"


def test_qdrant_unset_stays_empty(monkeypatch):
    """Empty must stay empty, or `not settings.qdrant_path` stops being false."""
    monkeypatch.setenv("QDRANT_PATH", "")
    assert Settings(_env_file=None).qdrant_path == ""
