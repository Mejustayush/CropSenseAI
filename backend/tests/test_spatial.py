"""
Tests for app/services/spatial.py — every validation rule in EXECUTION_PLAN §4.1
and the subdivision behaviour from Phase 3.

Run:  cd backend && python -m pytest tests/ -q
"""
from __future__ import annotations

import math

import pytest
from shapely.geometry import Polygon, box

from app.errors import (
    AreaTooLargeError,
    AreaTooSmallError,
    GeometryError,
    TooManyVerticesError,
)
from app.services import spatial
from app.settings import settings


# ── helpers ──────────────────────────────────────────────────────────────────

# A point in Uttar Pradesh, inside the supported region.
UP_LON, UP_LAT = 80.946, 26.846


def square_geojson(lon=UP_LON, lat=UP_LAT, side_m=300.0) -> dict:
    """A square of roughly `side_m` on a side, centred on (lon, lat)."""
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


# ── happy path ───────────────────────────────────────────────────────────────


def test_valid_square_passes_and_measures_correctly():
    aoi = spatial.validate(square_geojson(side_m=300.0))
    # 300 m square ≈ 90,000 m². Equal-area projection introduces a little
    # distortion at this latitude, so allow a few percent.
    assert aoi.area_m2 == pytest.approx(90_000, rel=0.05)
    assert aoi.centroid_lon == pytest.approx(UP_LON, abs=1e-6)
    assert aoi.centroid_lat == pytest.approx(UP_LAT, abs=1e-6)
    assert aoi.notes == ()


def test_polygon_with_hole_subtracts_hole_area():
    outer = box(80.94, 26.84, 80.95, 26.85)
    inner = box(80.943, 26.843, 80.945, 26.845)
    donut = Polygon(outer.exterior.coords, [inner.exterior.coords])

    solid_area = spatial.area_m2(outer)
    donut_area = spatial.area_m2(donut)
    assert donut_area < solid_area


# ── structural rejections ────────────────────────────────────────────────────


def test_rejects_non_polygon_type():
    with pytest.raises(GeometryError, match="single polygon"):
        spatial.parse_geometry({"type": "Point", "coordinates": [80.9, 26.8]})


def test_rejects_multipolygon():
    with pytest.raises(GeometryError):
        spatial.parse_geometry(
            {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 0]]]]}
        )


def test_rejects_foreign_crs_member():
    geom = square_geojson()
    geom["crs"] = {"type": "name", "properties": {"name": "EPSG:32644"}}
    with pytest.raises(GeometryError, match="WGS 84"):
        spatial.parse_geometry(geom)


def test_accepts_crs84_member():
    geom = square_geojson()
    geom["crs"] = {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC::CRS84"}}
    assert spatial.parse_geometry(geom) is not None


def test_rejects_nan_coordinates():
    geom = square_geojson()
    geom["coordinates"][0][0] = [float("nan"), UP_LAT]
    with pytest.raises(GeometryError, match="invalid numbers"):
        spatial.parse_geometry(geom)


def test_rejects_out_of_range_longitude():
    geom = square_geojson()
    geom["coordinates"][0][0] = [999.0, UP_LAT]
    with pytest.raises(GeometryError, match="Longitude"):
        spatial.parse_geometry(geom)


def test_rejects_out_of_range_latitude():
    geom = square_geojson()
    geom["coordinates"][0][0] = [UP_LON, 91.0]
    with pytest.raises(GeometryError, match="Latitude"):
        spatial.parse_geometry(geom)


def test_rejects_empty_coordinates():
    with pytest.raises(GeometryError, match="no coordinates"):
        spatial.parse_geometry({"type": "Polygon", "coordinates": []})


# ── size limits ──────────────────────────────────────────────────────────────


def test_rejects_area_over_limit():
    # 2 km on a side = 4 km², well over the 1 km² cap.
    with pytest.raises(AreaTooLargeError) as exc:
        spatial.validate(square_geojson(side_m=2000.0))
    assert "km²" in exc.value.public_message
    assert exc.value.status_code == 422


def test_rejects_area_under_minimum():
    # 10 m square = 100 m², under the 500 m² floor.
    with pytest.raises(AreaTooSmallError) as exc:
        spatial.validate(square_geojson(side_m=10.0))
    assert "10 m" in exc.value.public_message  # explains the pixel size


def test_accepts_area_just_inside_limits():
    spatial.validate(square_geojson(side_m=990.0))  # ≈0.98 km²
    spatial.validate(square_geojson(side_m=30.0))  # ≈900 m²


def test_rejects_too_many_vertices():
    n = settings.max_polygon_vertices + 10
    ring = [
        [
            UP_LON + 0.01 * math.cos(2 * math.pi * i / n),
            UP_LAT + 0.01 * math.sin(2 * math.pi * i / n),
        ]
        for i in range(n)
    ]
    ring.append(ring[0])
    with pytest.raises(TooManyVerticesError):
        spatial.validate({"type": "Polygon", "coordinates": [ring]})


# ── repair ───────────────────────────────────────────────────────────────────


def test_repairs_self_intersecting_bowtie_and_reports_it():
    bowtie = {
        "type": "Polygon",
        "coordinates": [
            [
                [80.940, 26.840],
                [80.950, 26.850],
                [80.950, 26.840],
                [80.940, 26.850],
                [80.940, 26.840],
            ]
        ],
    }
    aoi = spatial.validate(bowtie)
    assert aoi.area_m2 > 0
    assert any("crossed itself" in n for n in aoi.notes)


def test_antimeridian_crossing_is_refused():
    geom = {
        "type": "Polygon",
        "coordinates": [
            [[179.0, 10.0], [-179.0, 10.0], [-179.0, 11.0], [179.0, 11.0], [179.0, 10.0]]
        ],
    }
    with pytest.raises(GeometryError, match="180"):
        spatial.validate(geom)


# ── region guard ─────────────────────────────────────────────────────────────


def test_up_centroid_is_inside_supported_region():
    assert spatial.in_supported_region(UP_LON, UP_LAT) is True


def test_brazil_centroid_is_outside_supported_region():
    # The failure this guard exists to prevent: a confident softmax over Indian
    # crops for a field in South America.
    assert spatial.in_supported_region(-47.9, -15.8) is False


def test_romania_centroid_is_outside_supported_region():
    # DACIA5 territory — the other dataset, deliberately not served here.
    assert spatial.in_supported_region(25.6, 45.6) is False


def test_region_polygon_matches_configured_bbox():
    assert spatial.region_polygon().bounds == pytest.approx(settings.region_bbox)


# ── subdivision ──────────────────────────────────────────────────────────────


def test_subdivision_splits_a_large_field():
    aoi = spatial.validate(square_geojson(side_m=600.0))
    cells = spatial.subdivide(aoi.polygon, cell_m=100.0)
    # 600 m / 100 m = 6×6 grid.
    assert 25 <= len(cells) <= 40


def test_subdivision_cells_cover_the_polygon():
    aoi = spatial.validate(square_geojson(side_m=400.0))
    cells = spatial.subdivide(aoi.polygon, cell_m=100.0)
    total = sum(spatial.area_m2(c) for c in cells)
    # Slivers under a quarter cell are dropped, so allow a small shortfall.
    assert total == pytest.approx(aoi.area_m2, rel=0.10)


def test_subdivision_returns_empty_for_small_field():
    """Too small to split → caller falls back to a single centroid prediction."""
    aoi = spatial.validate(square_geojson(side_m=80.0))
    assert spatial.subdivide(aoi.polygon, cell_m=100.0) == []


def test_subdivision_respects_the_cell_cap():
    """The cap bounds Earth Engine calls per request; it must never be exceeded."""
    aoi = spatial.validate(square_geojson(side_m=990.0))
    cells = spatial.subdivide(aoi.polygon, cell_m=10.0, max_cells=16)
    assert len(cells) <= 16


def test_subdivision_of_concave_polygon_stays_inside():
    """An L-shape must not produce cells in the missing corner."""
    l_shape = Polygon(
        [
            (80.940, 26.840),
            (80.946, 26.840),
            (80.946, 26.843),
            (80.943, 26.843),
            (80.943, 26.846),
            (80.940, 26.846),
            (80.940, 26.840),
        ]
    )
    cells = spatial.subdivide(l_shape, cell_m=100.0)
    assert cells
    for cell in cells:
        # Buffer absorbs floating-point edge effects from the round trip
        # through the projected CRS.
        assert cell.representative_point().within(l_shape.buffer(1e-9))
