"""
make_placeholder_bundle.py
──────────────────────────
Builds a structurally valid but MEANINGLESS model bundle so the API and the
frontend can be developed without the real trained head.

The head is fitted on random vectors. Its predictions carry no information. The
point is that the *shape* is real: the same 10 Rabi classes in the same order,
a real StandardScaler, a real manifest, and real OOD statistics — so when the
trained bundle from amgpus replaces it, nothing downstream changes.

`manifest.json` carries `"placeholder": true`, which /ready and the UI surface,
so nobody mistakes these numbers for results.

Usage:
    cd backend && python tools/make_placeholder_bundle.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

EMBED_DIM = 64  # AlphaEarth

# The ten classes that survive the >=100-sample filter on UP Rabi, in the order
# recorded at crop_ml_experiments/config_v4.py:386-388, with their true counts.
RABI_CLASSES = [
    ("Wheat", 13590),
    ("Mustard", 5381),
    ("Sugarcane", 2326),
    ("Potato", 1151),
    ("Pea", 480),
    ("Pigeon pea", 381),
    ("Chickpea/Lentil", 231),
    ("Vegetable", 137),
    ("Mango Orchard", 129),
    ("Fallow", 104),
]


def main() -> int:
    # --out lets the test suite build this bundle into an isolated directory
    # instead of backend/models/, so the suite is not affected by whichever
    # real bundles happen to be deployed on the machine.
    ap = argparse.ArgumentParser(description="Write a structurally valid placeholder bundle")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else BACKEND_DIR / "models" / "rabi_gse_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n_per_class = 40

    # Give each class its own centre so the head is at least self-consistent —
    # the same input always yields the same output, which the UI needs.
    centres = rng.standard_normal((len(RABI_CLASSES), EMBED_DIM)) * 2.0
    X = np.vstack(
        [
            centres[i] + rng.standard_normal((n_per_class, EMBED_DIM)) * 1.5
            for i in range(len(RABI_CLASSES))
        ]
    )
    y = np.repeat(np.arange(len(RABI_CLASSES)), n_per_class)

    scaler = StandardScaler().fit(X)
    # multinomial is the default from scikit-learn 1.5 and the `multi_class`
    # argument was removed in 1.7, so it is not passed here.
    head = LogisticRegression(max_iter=2000).fit(scaler.transform(X), y)

    joblib.dump(head, out_dir / "head.joblib")
    joblib.dump(scaler, out_dir / "scaler.joblib")

    # OOD statistics on the scaled training set, so the Mahalanobis distance in
    # classifier.py is computed in the same space the head sees.
    Xs = scaler.transform(X)
    mean = Xs.mean(axis=0)
    cov = np.cov(Xs, rowvar=False) + np.eye(EMBED_DIM) * 1e-3  # ridge for stability
    np.savez(out_dir / "ood_stats.npz", mean=mean, inv_cov=np.linalg.inv(cov))

    (out_dir / "classes.json").write_text(
        json.dumps(
            {
                "classes": [
                    {"index": i, "name": name, "train_count": count}
                    for i, (name, count) in enumerate(RABI_CLASSES)
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model_id": "rabi_gse_v1",
                "backbone": "alphaearth",
                "embed_dim": EMBED_DIM,
                "n_classes": len(RABI_CLASSES),
                "version": "0.0.0-placeholder",
                "placeholder": True,
                "trained_on": "RANDOM VECTORS — carries no information",
                "protocol": None,
                "cv_scores": None,
                # The registry routes a request to the bundle whose region
                # contains it. Without a bbox a bundle is treated as global and
                # would answer for the whole planet, which this head cannot do.
                "region_name": "Uttar Pradesh, India",
                "region_bbox": [77.0, 23.8, 84.7, 30.5],
                # Higher wins where regions overlap; a regional head should
                # outrank any future global fallback.
                "priority": 10,
                "notes": (
                    "Structural placeholder so the API and UI can be built before "
                    "the real head is trained. Replace with the bundle exported by "
                    "crop_ml_experiments/scripts/25_export_serving_bundle.py."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Placeholder bundle written to {out_dir}")
    print(f"  {len(RABI_CLASSES)} classes, {EMBED_DIM} dims")
    print("  manifest.placeholder = true — predictions are meaningless by design")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
