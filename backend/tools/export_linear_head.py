"""
export_linear_head.py
─────────────────────
Convert a bundle's joblib head + scaler into a plain .npz of weights.

Why: a logistic-regression head is a matrix multiply and a softmax. Loading it
through joblib drags in scikit-learn, which drags in scipy — 46 MB and 127 MB
respectively, against a 250 MB serverless limit that the rest of the stack
already fills most of. The arithmetic does not need either library.

The joblib files stay in the bundle. They are the artefact the training run
produced and the thing to re-derive from; this writes an additional file that
serving prefers when present. A bundle without it still loads exactly as before.

Verified equivalent before writing: the exported weights must reproduce
scikit-learn's own predict_proba to within 1e-10 on random inputs, or the
export is rejected. A silent numerical divergence here would move predictions
without moving any test.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
TOLERANCE = 1e-10


def export(bundle_dir: Path) -> bool:
    import joblib

    head_path = bundle_dir / "head.joblib"
    scaler_path = bundle_dir / "scaler.joblib"
    if not head_path.exists() or not scaler_path.exists():
        print(f"  {bundle_dir.name}: missing head or scaler, skipped")
        return False

    head = joblib.load(head_path)
    scaler = joblib.load(scaler_path)

    if not hasattr(head, "coef_") or not hasattr(head, "intercept_"):
        print(f"  {bundle_dir.name}: head is {type(head).__name__}, not linear - skipped")
        return False

    coef = np.asarray(head.coef_, dtype=np.float64)
    intercept = np.asarray(head.intercept_, dtype=np.float64)
    mean = np.asarray(scaler.mean_, dtype=np.float64)
    # A zero-variance feature would divide by zero. sklearn already guards this
    # by setting such a scale to 1.0; carry that through rather than recomputing.
    scale = np.asarray(scaler.scale_, dtype=np.float64)

    # Binary logistic regression stores a single row and needs the complementary
    # class rebuilt, or the softmax below would produce one column.
    if coef.shape[0] == 1:
        coef = np.vstack([-coef[0], coef[0]])
        intercept = np.array([-intercept[0], intercept[0]])

    rng = np.random.default_rng(0)
    probe = rng.normal(size=(64, coef.shape[1]))
    expected = head.predict_proba(scaler.transform(probe))

    z = ((probe - mean) / scale) @ coef.T + intercept
    z -= z.max(axis=1, keepdims=True)           # overflow-safe softmax
    e = np.exp(z)
    got = e / e.sum(axis=1, keepdims=True)

    delta = float(np.abs(expected - got).max())
    if delta > TOLERANCE:
        print(f"  {bundle_dir.name}: REJECTED, max deviation {delta:.2e} > {TOLERANCE:.0e}")
        return False

    np.savez(
        bundle_dir / "linear_head.npz",
        coef=coef, intercept=intercept, mean=mean, scale=scale,
    )
    print(f"  {bundle_dir.name}: exported, matches sklearn to {delta:.2e}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", default=str(BACKEND_DIR / "models"))
    args = ap.parse_args()

    root = Path(args.models_dir)
    dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if not dirs:
        print(f"No bundles in {root}")
        return 1
    ok = sum(export(d) for d in dirs)
    print(f"\n{ok}/{len(dirs)} bundle(s) exported")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
