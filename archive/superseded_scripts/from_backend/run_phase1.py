"""
run_phase1.py
─────────────
Run the pipeline locally without starting a web server.
Use this to verify every step works before touching the frontend.

Usage:
    python run_phase1.py                      # uses first field in shapefile
    python run_phase1.py --field 5            # specific field by index
    python run_phase1.py --lon 80.946 --lat 26.846   # Lucknow test point
    python run_phase1.py --model prithvi      # switch to real Prithvi embeddings
"""
from __future__ import annotations
import argparse, sys, json
import numpy as np
from shapely.geometry import mapping

import config
from spatial_utils import validate_and_repair, check_aoi_area, get_centroid, get_bbox
from satellite_fetcher import fetch_sentinel2_patch
from pipeline import run_pipeline, _dummy_embedding, _compute_ndvi


def load_one_field(idx: int):
    """Load a single polygon from the shapefile."""
    import geopandas as gpd
    if not config.SHAPEFILE_PATH.exists():
        print(f"  ⚠  Shapefile not found at {config.SHAPEFILE_PATH}")
        print("     Using hardcoded Lucknow test point instead.")
        return None, None
    gdf = gpd.read_file(config.SHAPEFILE_PATH)
    if str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")
    row     = gdf.iloc[idx]
    polygon = row.geometry
    label   = row.get("Crop", row.get("crop", row.get("class", "Unknown")))
    return polygon, label


def make_test_polygon(lon: float, lat: float, size_m: float = 400) -> object:
    """Create a small square polygon around a lat/lon point."""
    from shapely.geometry import Polygon
    import numpy as np
    half_lat = (size_m / 2) / 111_320
    half_lon = (size_m / 2) / (111_320 * np.cos(np.radians(lat)))
    return Polygon([
        (lon - half_lon, lat - half_lat),
        (lon + half_lon, lat - half_lat),
        (lon + half_lon, lat + half_lat),
        (lon - half_lon, lat + half_lat),
        (lon - half_lon, lat - half_lat),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=int, default=0)
    parser.add_argument("--lon",   type=float, default=None)
    parser.add_argument("--lat",   type=float, default=None)
    parser.add_argument("--model", type=str,   default=config.EMBEDDING_MODEL)
    args = parser.parse_args()

    config.EMBEDDING_MODEL = args.model

    print("\n" + "=" * 55)
    print("  CROP CLASSIFIER — Phase 1 local test")
    print("=" * 55)

    # ── 1. Get polygon ────────────────────────────────────────────────────────
    if args.lon and args.lat:
        polygon = make_test_polygon(args.lon, args.lat)
        gt_label = "Test point"
        print(f"  Mode: manual point  lon={args.lon}  lat={args.lat}")
    else:
        polygon, gt_label = load_one_field(args.field)
        if polygon is None:
            polygon  = make_test_polygon(80.946, 26.846)
            gt_label = "Test point (Lucknow)"
        else:
            print(f"  Mode: shapefile  field #{args.field}  GT label: {gt_label}")

    # ── 2. Validate ───────────────────────────────────────────────────────────
    polygon = validate_and_repair(polygon)
    print(f"  Polygon valid: {polygon.is_valid}")

    # ── 3. AOI check ──────────────────────────────────────────────────────────
    try:
        area_m2 = check_aoi_area(polygon)
        print(f"  Area: {area_m2:,.0f} m²  ({area_m2/1e6:.4f} km²)  ✓")
    except ValueError as e:
        print(f"  ✗ {e}")
        sys.exit(1)

    # ── 4. Centroid + bbox ────────────────────────────────────────────────────
    lon, lat = get_centroid(polygon)
    bbox     = get_bbox(polygon)
    print(f"  Centroid: lon={lon:.5f}  lat={lat:.5f}")
    print(f"  BBox: {tuple(round(v,5) for v in bbox)}")

    # ── 5. Fetch patch ────────────────────────────────────────────────────────
    print(f"\n  Fetching patch from CDSE (model={args.model}) …")
    patch = fetch_sentinel2_patch(bbox)
    print(f"  Patch shape : {patch.shape}   dtype: {patch.dtype}")
    print(f"  Value range : [{patch.min():.4f}, {patch.max():.4f}]")
    print(f"  Band means  : { {b: round(float(patch[i].mean()),4) for i,b in enumerate(config.S2_BANDS)} }")

    # ── 6. NDVI ───────────────────────────────────────────────────────────────
    band_idx = {b: i for i, b in enumerate(config.S2_BANDS)}
    ndvi = _compute_ndvi(patch, band_idx)
    print(f"  Mean NDVI   : {ndvi:.4f}  {'(vegetation present ✓)' if ndvi > 0.2 else '(low NDVI — check data)'}")

    # ── 7. Embedding ──────────────────────────────────────────────────────────
    embedding = _dummy_embedding(patch) if args.model == "dummy" else None
    if embedding is None:
        from pipeline import _prithvi_embedding
        embedding = _prithvi_embedding(patch)
    print(f"  Embedding dim: {len(embedding)}   L2-norm: {np.linalg.norm(embedding):.4f}")

    # ── 8. Run full pipeline via main function ────────────────────────────────
    print("\n  Running full pipeline …")
    geojson_geom = mapping(polygon)
    result = run_pipeline(geojson_geom)

    print("\n" + "─" * 55)
    print("  RESULT:")
    print(f"  Prediction : {result['prediction']['class']}  "
          f"({result['prediction']['confidence']*100:.1f}% confidence)")
    print(f"  Ground truth label: {gt_label}")
    print(f"  NDVI       : {result['ndvi']}")
    print(f"  Processing : {result['processing_ms']} ms")
    print("\n  Probabilities:")
    for cls, prob in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 40)
        print(f"    {cls:<12} {bar:<40} {prob*100:.1f}%")

    print("\n  Top-3 similar fields:")
    for item in result["similarity"][:3]:
        print(f"    {item['label']:<12}  score: {item['score']:.4f}")

    print("─" * 55)
    print("  ✓ Phase 1 complete. Next: python main.py  (start the API server)")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()