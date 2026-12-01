"""
make_placeholder_corpus.py
──────────────────────────
Generate a structurally valid but MEANINGLESS labelled corpus, so the Qdrant
similarity path can be exercised end to end without the real embeddings.

Same purpose as `make_placeholder_bundle.py`: prove the plumbing, never the
science. Every vector here is random. The classes and dimensionality are read
from an actual bundle so the shapes line up with what the API will query with,
and the coordinates are scattered inside the bundle's own region box so the
map has something plausible to draw.

Replace with a real corpus (exported alongside the serving bundle) before any
similarity result is shown to a user as evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=str(BACKEND_DIR / "models" / "rabi_gse_v1"))
    ap.add_argument("--out", default=str(BACKEND_DIR / "models" / "placeholder_corpus.npz"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    bundle = Path(args.bundle)
    classes_file = bundle / "classes.json"
    manifest_file = bundle / "manifest.json"
    if not classes_file.exists():
        print(f"No classes.json in {bundle}. Run tools/make_placeholder_bundle.py first.")
        return 1

    classes_raw = json.loads(classes_file.read_text(encoding="utf-8"))
    classes = classes_raw["classes"] if isinstance(classes_raw, dict) else classes_raw
    # classes.json holds objects ({"index", "name", "train_count"}), not bare
    # strings. str() on those yields a stringified dict, which then travels all
    # the way into the Qdrant payload and surfaces in the UI as the crop name.
    classes = [c["name"] if isinstance(c, dict) else str(c) for c in classes]

    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    dim = int(manifest.get("embed_dim", 64))
    bbox = manifest.get("region_bbox") or [77.0, 23.8, 84.7, 30.5]
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)

    rng = np.random.default_rng(args.seed)
    n = args.n

    # Give each class its own centroid so nearest-neighbour search returns
    # something structured rather than uniform noise - otherwise the endpoint
    # "works" but every result looks identical and nothing is really tested.
    centroids = rng.normal(size=(len(classes), dim)).astype(np.float32)
    y = rng.integers(0, len(classes), size=n)
    X = (centroids[y] + 0.45 * rng.normal(size=(n, dim))).astype(np.float32)

    coords = np.column_stack([
        rng.uniform(min_lon, max_lon, size=n),
        rng.uniform(min_lat, max_lat, size=n),
    ]).astype(float)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, coords=coords, classes=np.array(classes, dtype=object),
                        placeholder=True)
    print(f"Placeholder corpus written to {out}")
    print(f"  {n:,} vectors, {dim} dims, {len(classes)} classes")
    print(f"  coords scattered in bbox {min_lon},{min_lat} .. {max_lon},{max_lat}")
    print("  RANDOM VECTORS - proves the search path, carries no information")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
