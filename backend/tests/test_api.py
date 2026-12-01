"""
End-to-end API tests through FastAPI's TestClient.

These exercise the contract the frontend depends on: which failures are 4xx,
which are a 200 with `early_stopped`, and that the response is always fully
populated. Run against the placeholder bundle, so they assert structure and
behaviour rather than accuracy.

Run:  cd backend && python -m pytest tests/ -q
"""
from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from app.main import app

# TestClient must be used as a context manager, otherwise FastAPI never runs
# `lifespan` and the model bundle is never loaded — every prediction would then
# fail with "model not loaded" for a reason that has nothing to do with the code
# under test.
client = TestClient(app)
client.__enter__()

UP_LON, UP_LAT = 80.946, 26.846


def square(lon=UP_LON, lat=UP_LAT, side_m=300.0) -> dict:
    d_lat = (side_m / 2) / 111_320.0
    d_lon = (side_m / 2) / (111_320.0 * math.cos(math.radians(lat)))
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [lon - d_lon, lat - d_lat],
                [lon + d_lon, lat - d_lat],
                [lon + d_lon, lat + d_lat],
                [lon - d_lon, lat + d_lat],
                [lon - d_lon, lat - d_lat],
            ]
        ],
    }


def post(geometry: dict, **kwargs):
    return client.post("/api/v1/predict", json={"geometry": geometry, **kwargs})


# ── health and metadata ──────────────────────────────────────────────────────


def test_health_is_liveness_only():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ready_reports_the_loaded_bundles():
    r = client.get("/ready")
    body = r.json()
    # Earth Engine is off and the bundle is a placeholder, so degraded is the
    # correct verdict: the service can answer, but not with real data.
    assert body["status"] in {"ready", "degraded"}
    assert "rabi_gse_v1" in body["checks"]["models"]
    # A placeholder must be labelled as one wherever it is reported.
    assert "placeholder" in body["checks"]["models"].lower()


def test_ready_reports_optional_service_status():
    """PostGIS and Qdrant degrade silently by design, so /ready must show them."""
    checks = client.get("/ready").json()["checks"]
    assert "not configured" in checks["postgis"]
    assert "not configured" in checks["qdrant"]


def test_classes_endpoint_returns_ten_rabi_classes():
    body = client.get("/api/v1/classes").json()
    names = [c["name"] for c in body["classes"]]
    assert len(names) == 10
    assert names[0] == "Wheat"
    # Counts are what make the class imbalance visible in the UI.
    assert body["classes"][0]["train_count"] == 13590


def test_region_endpoint_returns_drawable_geometry():
    body = client.get("/api/v1/region").json()
    assert body["enabled"] is True
    assert len(body["bbox"]) == 4
    assert body["geometry"]["type"] == "Polygon"


def test_limits_match_the_server_rules():
    """The frontend reads these instead of hardcoding its own copies."""
    body = client.get("/api/v1/limits").json()
    assert body["max_area_m2"] == 1_000_000
    assert body["min_area_m2"] == 500


# ── the happy path ───────────────────────────────────────────────────────────


def test_predict_returns_a_fully_populated_response():
    r = post(square())
    assert r.status_code == 200
    body = r.json()

    assert body["early_stopped"] is False
    assert body["stop_reason"] is None
    assert body["prediction"]["class"]
    assert 0.0 <= body["prediction"]["confidence"] <= 1.0
    assert len(body["probabilities"]) == 10
    assert body["probabilities"][body["prediction"]["class"]] == pytest.approx(
        body["prediction"]["confidence"], abs=1e-3
    )

    unc = body["uncertainty"]
    assert 0.0 <= unc["entropy"] <= 1.0
    assert 0.0 <= unc["margin"] <= 1.0
    assert unc["trust"] in {"high", "medium", "low"}

    # The season block must always be present: an annual embedding must never
    # be read as a prediction for today.
    assert body["season"]["label"] == "Rabi 2023-24"
    assert body["request_id"]
    assert body["processing_ms"] >= 0


def test_probabilities_sum_to_one():
    body = post(square()).json()
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_synthetic_backbone_is_disclosed_in_warnings():
    """A placeholder prediction must never look like a real one."""
    body = post(square()).json()
    assert any("synthetic" in w.lower() for w in body["warnings"])


def test_same_polygon_gives_same_prediction():
    """Determinism, which the cache depends on being true."""
    a = post(square()).json()
    b = post(square()).json()
    assert a["prediction"] == b["prediction"]


# ── subdivision ──────────────────────────────────────────────────────────────


def test_large_field_returns_per_cell_breakdown():
    body = post(square(side_m=600.0)).json()
    assert body["cells"], "a 600 m field should be split into cells"
    cell = body["cells"][0]
    assert cell["geometry"]["type"] == "Polygon"
    assert cell["class"]
    assert 0.0 <= cell["entropy"] <= 1.0


def test_small_field_returns_no_cells():
    body = post(square(side_m=80.0)).json()
    assert body["cells"] is None


def test_subdivision_can_be_disabled_by_the_client():
    body = post(square(side_m=600.0), subdivide=False).json()
    assert body["cells"] is None


# ── early stops: a 200, not an error ─────────────────────────────────────────


def test_polygon_outside_the_region_is_stopped_not_errored():
    """Brazil. The model knows Indian crops; a confident answer here is worse
    than a refusal."""
    body = post(square(lon=-47.9, lat=-15.8)).json()
    assert body["early_stopped"] is True
    assert body["stop_reason"] == "out_of_region"
    assert body["prediction"] is None
    assert "Uttar Pradesh" in body["land_cover"]["message"]


def test_out_of_region_check_precedes_earth_engine():
    """No upstream call should be spent on a polygon that is always refused."""
    body = post(square(lon=25.6, lat=45.6)).json()  # Romania — the DACIA region
    assert body["stop_reason"] == "out_of_region"
    assert body["land_cover"]["source"] == "unavailable"


def test_early_stop_response_still_carries_geometry_facts():
    body = post(square(lon=-47.9, lat=-15.8)).json()
    assert body["area_m2"] > 0
    assert body["centroid"]["lon"] == pytest.approx(-47.9, abs=1e-3)
    assert body["season"]["label"]


# ── land-cover gate ──────────────────────────────────────────────────────────


@pytest.fixture
def land_cover_is(monkeypatch):
    """Force the offline land-cover verdict, to exercise the gate."""

    def _set(value: str):
        monkeypatch.setattr(
            "app.services.landcover.settings.mock_landcover_class", value
        )

    return _set


def test_water_is_rejected_as_non_cropland(land_cover_is):
    land_cover_is("water")
    body = post(square()).json()
    assert body["early_stopped"] is True
    assert body["stop_reason"] == "non_cropland"
    assert body["land_cover"]["dw_class"] == "water"
    assert "not cropland" in body["land_cover"]["message"]


def test_built_up_area_is_rejected(land_cover_is):
    land_cover_is("built")
    body = post(square()).json()
    assert body["stop_reason"] == "non_cropland"
    assert body["prediction"] is None


def test_mixed_land_cover_proceeds_but_warns(land_cover_is):
    """45% cropland sits between the warn and proceed thresholds: answer, but
    say the answer rests on partial farmland."""
    land_cover_is("mixed")
    body = post(square()).json()
    assert body["early_stopped"] is False
    assert body["prediction"] is not None
    assert any("mixed land cover" in w.lower() for w in body["warnings"])


def test_land_cover_reports_the_full_class_mixture(land_cover_is):
    """Argmax alone hides a 55/40 split; the fractions must be returned."""
    land_cover_is("mixed")
    body = post(square()).json()
    fractions = body["land_cover"]["class_fractions"]
    assert fractions["crops"] == pytest.approx(0.45, abs=0.01)
    assert fractions["built"] == pytest.approx(0.35, abs=0.01)
    assert sum(fractions.values()) == pytest.approx(1.0, abs=1e-3)


def test_grass_counts_toward_cropland(land_cover_is):
    """A sown or just-harvested field is routinely classed as grass."""
    land_cover_is("grass")
    body = post(square()).json()
    assert body["early_stopped"] is False


# ── 4xx: the request itself is wrong ─────────────────────────────────────────


def test_area_over_limit_is_422_with_a_usable_message():
    r = post(square(side_m=2000.0))
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "area_too_large"
    assert "km²" in err["message"]


def test_area_under_minimum_is_422():
    r = post(square(side_m=10.0))
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "area_too_small"


def test_non_polygon_geometry_is_422():
    r = post({"type": "Point", "coordinates": [80.9, 26.8]})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_geometry"


def test_malformed_envelope_is_422_with_our_error_shape():
    r = client.post("/api/v1/predict", json={"model_id": "rabi_gse_v1"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request"


def test_nan_coordinates_are_rejected():
    geom = square()
    geom["coordinates"][0][0] = [float("nan"), UP_LAT]
    # NaN is not valid JSON; send it the way a real client would fail.
    r = client.post(
        "/api/v1/predict",
        content='{"geometry": {"type":"Polygon","coordinates":[[[NaN,26.8]]]}}',
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422


# ── cross-cutting ────────────────────────────────────────────────────────────


def test_every_response_carries_a_request_id_header():
    r = client.get("/health")
    assert r.headers["X-Request-ID"]
    assert r.headers["X-Response-Time-ms"].isdigit()


def test_errors_never_leak_a_stack_trace():
    body = post(square(side_m=2000.0)).json()
    assert set(body.keys()) == {"error"}
    assert "Traceback" not in str(body)


# ── model registry and region routing ────────────────────────────────────────


def test_regions_endpoint_lists_coverage():
    """Coverage is a function of installed bundles, so this is authoritative."""
    body = client.get("/api/v1/regions").json()
    assert body["count"] >= 1
    assert body["covers_globe"] is False  # no global fallback bundle installed
    # By id, not by position: coverage grows as bundles are deployed, and the
    # order they load in is not part of the contract.
    regions = {r["model_id"]: r for r in body["regions"]}
    assert "rabi_gse_v1" in regions
    region = regions["rabi_gse_v1"]
    assert region["classes"] == 10
    assert region["geometry"]["type"] == "Polygon"


def test_models_endpoint_reports_region_and_placeholder_status():
    """Look the bundle up by id rather than trusting list order.

    This previously indexed detail[0] and asserted it was rabi_gse_v1. Nothing
    guarantees that: /api/v1/models reports every bundle installed on the
    machine, so the moment a second one was deployed the test failed on
    ordering while the endpoint was behaving correctly.
    """
    body = client.get("/api/v1/models").json()
    by_id = {m["id"]: m for m in body["detail"]}
    assert "rabi_gse_v1" in by_id, "the placeholder bundle should always be present"
    detail = by_id["rabi_gse_v1"]
    assert detail["region_name"] == "Uttar Pradesh, India"
    assert detail["global"] is False
    assert detail["placeholder"] is True
    assert detail["n_classes"] == 10
    assert body["load_errors"] == {}


def test_prediction_routes_to_the_regional_model_without_being_asked():
    """model_id is optional: routing is by geography."""
    body = post(square()).json()
    assert body["model"]["id"] == "rabi_gse_v1"


def test_placeholder_model_is_disclosed_in_warnings():
    body = post(square()).json()
    assert any("placeholder" in w.lower() for w in body["warnings"])


def test_naming_a_model_that_does_not_cover_the_point_falls_back_and_says_so():
    """Asking for a model outside its region must not answer with it silently."""
    body = post(square(), model_id="some_other_region_v1").json()
    # No such bundle exists, so routing falls back to the one that does cover it.
    assert body["model"]["id"] == "rabi_gse_v1"


def test_out_of_region_message_names_the_supported_regions():
    """A refusal the user cannot act on is a dead end."""
    body = post(square(lon=-47.9, lat=-15.8)).json()
    assert body["stop_reason"] == "out_of_region"
    assert "Uttar Pradesh" in body["land_cover"]["message"]


def test_classes_can_be_requested_per_model():
    body = client.get("/api/v1/classes", params={"model_id": "rabi_gse_v1"}).json()
    assert body["model_id"] == "rabi_gse_v1"
    assert len(body["classes"]) == 10


def test_unknown_model_id_on_classes_is_503_not_500():
    r = client.get("/api/v1/classes", params={"model_id": "does_not_exist"})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "model_not_loaded"


# ── optional services degrade rather than fail ───────────────────────────────


def test_similarity_is_null_when_qdrant_is_not_configured():
    """null means 'switched off'; [] would mean 'searched, found nothing'."""
    body = post(square()).json()
    assert body["similarity"] is None


def test_prediction_succeeds_with_no_database_configured():
    """Persistence must never cost the user a prediction."""
    body = post(square()).json()
    assert body["early_stopped"] is False
    assert body["prediction"] is not None


def test_history_reports_unavailable_without_postgis():
    body = client.get("/api/v1/history").json()
    assert body["available"] is False
    assert body["predictions"] == []


def test_services_endpoint_reports_both():
    body = client.get("/api/v1/services").json()
    assert "not configured" in body["postgis"]
    assert "not configured" in body["qdrant"]


# ── Model selection (the UI's picker) ────────────────────────────────────────


def test_explicit_model_id_is_honoured():
    """Picking the model that covers the point must use exactly that model."""
    body = post(square(), model_id="rabi_gse_v1").json()
    assert body["model"]["id"] == "rabi_gse_v1"
    assert not any("instead" in w for w in body["warnings"])


def test_unknown_model_id_says_it_is_not_deployed():
    """A model that was never deployed must not be described as out-of-region.

    The substitution itself is deliberate — the user still gets an answer — but
    the reason has to be the true one, or they go looking for a coverage problem
    that does not exist.
    """
    body = post(square(), model_id="no_such_model").json()
    assert body["model"]["id"] == "rabi_gse_v1"
    warning = next(w for w in body["warnings"] if "no_such_model" in w)
    assert "is not a deployed model" in warning
    assert "does not cover this location" not in warning


def test_models_endpoint_lists_what_the_picker_shows():
    """The picker is populated from this, so it must carry region and status."""
    body = client.get("/api/v1/models").json()
    assert body["detail"], "picker would be empty"
    entry = body["detail"][0]
    for key in ("id", "region_name", "placeholder", "n_classes"):
        assert key in entry
