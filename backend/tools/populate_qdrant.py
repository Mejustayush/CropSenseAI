"""
populate_qdrant.py
──────────────────
Loads a labelled embedding corpus into Qdrant so the API can answer "which real
fields look like this one?".

What this buys beyond a nicer panel: the head gives one opinion; the retrieved
neighbours give a second, independent one drawn straight from ground truth. When
a 62%-accurate head says "Wheat" and the five nearest labelled fields are also
Wheat, that agreement is evidence. When they disagree, the user learns something
the confidence number alone would not have said.

One collection per model bundle, because embeddings from different backbones
occupy different spaces and a cosine distance between them means nothing.

Input is an .npz written by the export script on amgpus, or any file with:
    X       (n, d) float32   embeddings
    y       (n,)   int       class indices
    coords  (n, 2) float     lon, lat
    classes (k,)   str       ordered class names

Usage:
    # on amgpus, next to the exported bundle
    python tools/populate_qdrant.py --corpus rabi_gse_v1_corpus.npz \\
        --collection rabi_gse_v1 --qdrant-url http://localhost:6333
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

BATCH = 512


def main() -> int:
    ap = argparse.ArgumentParser(description="Load a labelled corpus into Qdrant")
    ap.add_argument("--corpus", required=True, help=".npz with X, y, coords, classes")
    ap.add_argument("--collection", required=True, help="usually the bundle's model_id")
    ap.add_argument("--qdrant-url", default="http://localhost:6333")
    ap.add_argument(
        "--qdrant-path",
        default="",
        help="embedded on-disk store instead of a server (no Docker needed)",
    )
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument(
        "--recreate",
        action="store_true",
        help="drop and rebuild the collection (otherwise refuses to overwrite)",
    )
    args = ap.parse_args()

    try:
        from qdrant_client import QdrantClient, models
    except ImportError:
        print("qdrant-client is not installed:  pip install qdrant-client")
        return 1

    data = np.load(args.corpus, allow_pickle=True)
    X = np.asarray(data["X"], dtype=np.float32)
    y = np.asarray(data["y"]).astype(int)
    coords = np.asarray(data["coords"], dtype=float)
    classes = [str(c) for c in data["classes"]]

    if not (len(X) == len(y) == len(coords)):
        print(
            f"Row counts disagree: X={len(X)} y={len(y)} coords={len(coords)}. "
            "A misaligned corpus would attach the wrong label to every vector."
        )
        return 1

    n, dim = X.shape
    print(f"Corpus: {n:,} vectors, {dim} dims, {len(classes)} classes")

    if args.qdrant_path:
        from pathlib import Path as _P
        _P(args.qdrant_path).mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=args.qdrant_path)
    else:
        client = QdrantClient(url=args.qdrant_url, timeout=30.0)

    exists = any(c.name == args.collection for c in client.get_collections().collections)
    if exists and not args.recreate:
        print(
            f"Collection '{args.collection}' already exists. Pass --recreate to "
            "replace it."
        )
        return 1

    if exists:
        client.delete_collection(args.collection)
        print(f"Dropped existing collection '{args.collection}'")

    # Cosine, because the head's decision boundary is direction-based and the
    # embeddings are not normalised to a fixed magnitude.
    client.create_collection(
        collection_name=args.collection,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
    )
    print(f"Created collection '{args.collection}' ({dim}d, cosine)")

    for start in range(0, n, BATCH):
        stop = min(start + BATCH, n)
        client.upsert(
            collection_name=args.collection,
            points=[
                models.PointStruct(
                    id=int(i),
                    vector=X[i].tolist(),
                    payload={
                        "class": classes[int(y[i])],
                        "class_index": int(y[i]),
                        "lon": float(coords[i][0]),
                        "lat": float(coords[i][1]),
                        "year": args.year,
                        "source": Path(args.corpus).stem,
                    },
                )
                for i in range(start, stop)
            ],
        )
        print(f"  upserted {stop:,}/{n:,}", end="\r")

    print(f"\nDone. {n:,} vectors in '{args.collection}'.")

    # An index on class makes "show me similar Wheat fields only" cheap, which
    # is the natural next filter for the UI.
    client.create_payload_index(
        collection_name=args.collection,
        field_name="class",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    print("Payload index on 'class' created.")

    if args.qdrant_path:
        print(f"\nSet in backend/.env:\n    QDRANT_PATH={args.qdrant_path}")
    else:
        print(f"\nSet in backend/.env:\n    QDRANT_URL={args.qdrant_url}")
    print(f"    QDRANT_COLLECTION={args.collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
