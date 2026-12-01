"""
spatial.py
──────────
Polygon validation, measurement, and subdivision.

Every rule in EXECUTION_PLAN §4.1 and §4.3 is enforced here, in one pass, with
the message the user will actually see attached to the failure. Nothing
downstream re-checks geometry.

Validation order matters and is deliberate: cheap structural checks run before
anything that costs a projection, and the region guard runs before land cover so
we never spend an Earth Engine call on a polygon we were always going to refuse.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, box, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.validation import make_valid

from ..errors import (
    AreaTooLargeError,
    AreaTooSmallError,
    GeometryError,
    TooManyVerticesError,
)
from ..settings import settings

# EPSG:6933 - World Cylindrical Equal Area. Areas are correct; distances are not.
# Built once: Transformer construction is not cheap and this is on the hot path.
_TO_EQUAL_AREA = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
_FROM_EQUAL_AREA = Transformer.from_crs("EPSG:6933", "EPSG:4326", always_xy=True)


@dataclass(frozen=True)
class ValidatedAoi:
    """A polygon that has passed every check, with its measurements."""

    polygon: Polygon
    area_m2: float
    centroid_lon: float
    centroid_lat: float
    bounds: tuple[float, float, float, float]
    #: Repairs applied silently, worth reporting in `warnings`.
    notes: tuple[str, ...] = ()


# ── Step 1: structure ────────────────────────────────────────────────────────


def parse_geometry(geojson_geometry: dict) -> Polygon:
    """GeoJSON geometry dict → Shapely Polygon, or raise with a clear reason."""
    gtype = geojson_geometry.get("type")

    if gtype != "Polygon":
        raise GeometryError(
            f"Only a single polygon is supported; received '{gtype}'. "
            "Please draw one continuous area."
        )

    # A `crs` member is forbidden by RFC 7946 - GeoJSON is always WGS 84
    # lon/lat. If a client sends one naming something else, coordinates would be
    # silently misread as degrees, so refuse rather than guess.
    crs_member = geojson_geometry.get("crs")
    if crs_member:
        name = str(crs_member).upper()
        if not any(tag in name for tag in ("CRS84", "4326")):
            raise GeometryError(
                "Coordinates must be in WGS 84 (EPSG:4326) longitude/latitude."
            )

    coords = geojson_geometry.get("coordinates")
    if not coords or not isinstance(coords, list) or not coords[0]:
        raise GeometryError("The drawn shape has no coordinates.")

    _assert_finite_and_in_range(coords)

    try:
        geom = shape(geojson_geometry)
    except Exception as exc:  # malformed nesting, wrong arity, etc.
        raise GeometryError(f"The drawn shape could not be read: {exc}") from None

    if not isinstance(geom, Polygon):
        raise GeometryError("The drawn shape is not a polygon.")
    return geom


def _assert_finite_and_in_range(coords) -> None:
    """Reject NaN/Inf and out-of-range lon/lat before Shapely sees them.

    Shapely will happily build a polygon from NaN and fail much later in a way
    that is hard to trace back to the input.
    """
    for ring in coords:
        for point in ring:
            if len(point) < 2:
                raise GeometryError("Each coordinate needs a longitude and a latitude.")
            lon, lat = float(point[0]), float(point[1])
            if not (math.isfinite(lon) and math.isfinite(lat)):
                raise GeometryError("Coordinates contain invalid numbers.")
            if not -180.0 <= lon <= 180.0:
                raise GeometryError(f"Longitude {lon} is outside the valid range.")
            if not -90.0 <= lat <= 90.0:
                raise GeometryError(f"Latitude {lat} is outside the valid range.")


def count_vertices(polygon: Polygon) -> int:
    n = len(polygon.exterior.coords)
    for ring in polygon.interiors:
        n += len(ring.coords)
    return n


# ── Step 2: repair ───────────────────────────────────────────────────────────


def repair(polygon: Polygon) -> tuple[Polygon, list[str]]:
    """Fix self-intersections and winding order.

    `make_valid` on a bow-tie returns a MultiPolygon. Rather than fail, we keep
    the largest part - that is what the user visibly drew - and say so.
    """
    notes: list[str] = []

    if not polygon.is_valid:
        repaired: BaseGeometry = make_valid(polygon)

        if isinstance(repaired, MultiPolygon):
            parts = sorted(repaired.geoms, key=lambda g: g.area, reverse=True)
            parts = [p for p in parts if isinstance(p, Polygon) and not p.is_empty]
            if not parts:
                raise GeometryError(
                    "The drawn shape crosses itself and could not be repaired."
                )
            polygon = parts[0]
            if len(parts) > 1:
                notes.append(
                    "The shape crossed itself; the largest enclosed area was used."
                )
            else:
                notes.append("The shape crossed itself and was repaired.")
        elif isinstance(repaired, Polygon) and not repaired.is_empty:
            polygon = repaired
            notes.append("The shape crossed itself and was repaired.")
        else:
            raise GeometryError(
                "The drawn shape is not a valid area. Please redraw it."
            )

    if polygon.is_empty:
        raise GeometryError("The drawn shape encloses no area.")

    # RFC 7946 wants exterior rings counter-clockwise. Shapely's orient gives a
    # deterministic winding so downstream consumers see a consistent shape.
    from shapely.geometry.polygon import orient

    oriented = orient(polygon, sign=1.0)
    return oriented, notes


# ── Step 3: measurement ──────────────────────────────────────────────────────


def area_m2(polygon: Polygon) -> float:
    """Area in square metres via an equal-area projection, net of any holes."""
    exterior = [_TO_EQUAL_AREA.transform(x, y) for x, y in polygon.exterior.coords]
    interiors = [
        [_TO_EQUAL_AREA.transform(x, y) for x, y in ring.coords]
        for ring in polygon.interiors
    ]
    return Polygon(exterior, interiors).area


def crosses_antimeridian(polygon: Polygon) -> bool:
    """True when the polygon spans the ±180° seam.

    Such a polygon has a bounding box spanning almost the whole globe, which
    makes every area and centroid calculation nonsense. Cheaper to refuse.
    """
    min_lon, _, max_lon, _ = polygon.bounds
    return (max_lon - min_lon) > 180.0


# ── Step 4: the region guard (EXECUTION_PLAN §4.3) ───────────────────────────


def region_polygon() -> Polygon:
    return box(*settings.region_bbox)


def in_supported_region(lon: float, lat: float) -> bool:
    """Is this centroid inside the area the deployed model was trained on?

    The head knows Uttar Pradesh Rabi crops. Asked about a field in Brazil it
    still returns a confident softmax over Indian crops, which is worse than an
    error. Refuse instead.
    """
    if not settings.region_enabled:
        return True
    min_lon, min_lat, max_lon, max_lat = settings.region_bbox
    return (min_lon <= lon <= max_lon) and (min_lat <= lat <= max_lat)


# ── The single entry point ───────────────────────────────────────────────────


def validate(geojson_geometry: dict) -> ValidatedAoi:
    """Run every geometry check in order and return the measured AOI.

    Raises a `ValidationError` subclass whose `public_message` is safe to show
    to the user verbatim. The region check is intentionally NOT here: it is not
    a malformed request, so it produces an `early_stopped` response rather than
    a 4xx.
    """
    polygon = parse_geometry(geojson_geometry)

    n_vertices = count_vertices(polygon)
    if n_vertices > settings.max_polygon_vertices:
        raise TooManyVerticesError(
            f"The shape has {n_vertices:,} points, more than the "
            f"{settings.max_polygon_vertices:,} allowed. Please draw a simpler area.",
            vertices=n_vertices,
        )

    if crosses_antimeridian(polygon):
        raise GeometryError(
            "The drawn area crosses the 180° meridian, which is not supported."
        )

    polygon, notes = repair(polygon)

    area = area_m2(polygon)

    if area > settings.max_aoi_area_m2:
        raise AreaTooLargeError(
            f"The drawn area is {area / 1e6:.3f} km², over the "
            f"{settings.max_aoi_area_m2 / 1e6:.1f} km² limit. Please draw a smaller area.",
            area_m2=round(area, 2),
            limit_m2=settings.max_aoi_area_m2,
        )

    if area < settings.min_aoi_area_m2:
        raise AreaTooSmallError(
            f"The drawn area is {area:.0f} m², under the "
            f"{settings.min_aoi_area_m2:.0f} m² minimum. Satellite pixels are 10 m "
            "across, so a smaller area cannot be analysed reliably.",
            area_m2=round(area, 2),
            limit_m2=settings.min_aoi_area_m2,
        )

    centroid = polygon.centroid
    return ValidatedAoi(
        polygon=polygon,
        area_m2=area,
        centroid_lon=float(centroid.x),
        centroid_lat=float(centroid.y),
        bounds=tuple(float(b) for b in polygon.bounds),  # type: ignore[arg-type]
        notes=tuple(notes),
    )


# ── Subdivision for heterogeneous fields (EXECUTION_PLAN §4 Phase 3) ─────────


def subdivide(polygon: Polygon, cell_m: float | None = None,
              max_cells: int | None = None) -> list[Polygon]:
    """Tile the polygon into roughly `cell_m`-square cells.

    A polygon covering both wheat and mustard yields one blended embedding at the
    centroid and therefore one meaningless prediction. Tiling gives a prediction
    per cell instead.

    Tiling happens in the equal-area projection so cells are equal-area
    everywhere, then converts back to lon/lat. Cells are clipped to the polygon
    and any fragment smaller than a quarter cell is dropped - those are slivers
    along the boundary whose embedding is mostly the neighbouring field.

    Returns [] when the polygon is too small to be worth splitting, which the
    caller treats as "use the single centroid prediction".
    """
    cell_m = cell_m or settings.subdivision_cell_m
    max_cells = max_cells or settings.subdivision_max_cells

    projected = Polygon(
        [_TO_EQUAL_AREA.transform(x, y) for x, y in polygon.exterior.coords],
        [
            [_TO_EQUAL_AREA.transform(x, y) for x, y in ring.coords]
            for ring in polygon.interiors
        ],
    )

    min_x, min_y, max_x, max_y = projected.bounds
    n_x = max(1, int(math.ceil((max_x - min_x) / cell_m)))
    n_y = max(1, int(math.ceil((max_y - min_y) / cell_m)))

    # A single cell means the polygon is no bigger than one cell: nothing to split.
    if n_x * n_y <= 1:
        return []

    # Coarsen rather than truncate, so the whole polygon stays covered.
    if n_x * n_y > max_cells:
        scale = math.sqrt((n_x * n_y) / max_cells)
        cell_m *= scale
        n_x = max(1, int(math.ceil((max_x - min_x) / cell_m)))
        n_y = max(1, int(math.ceil((max_y - min_y) / cell_m)))
        if n_x * n_y <= 1:
            return []

    min_useful_area = (cell_m * cell_m) * 0.25
    cells: list[Polygon] = []

    for i in range(n_x):
        for j in range(n_y):
            cell = box(
                min_x + i * cell_m,
                min_y + j * cell_m,
                min(min_x + (i + 1) * cell_m, max_x),
                min(min_y + (j + 1) * cell_m, max_y),
            )
            clipped = cell.intersection(projected)
            if clipped.is_empty or clipped.area < min_useful_area:
                continue
            # Clipping a concave polygon can split a cell into pieces.
            parts = (
                list(clipped.geoms) if isinstance(clipped, MultiPolygon) else [clipped]
            )
            for part in parts:
                if not isinstance(part, Polygon) or part.area < min_useful_area:
                    continue
                cells.append(
                    Polygon(
                        [_FROM_EQUAL_AREA.transform(x, y) for x, y in part.exterior.coords]
                    )
                )

    return cells[:max_cells]


def centroid_of(polygon: Polygon) -> tuple[float, float]:
    c = polygon.centroid
    return float(c.x), float(c.y)


def to_geojson(polygon: Polygon) -> dict:
    return mapping(polygon)
