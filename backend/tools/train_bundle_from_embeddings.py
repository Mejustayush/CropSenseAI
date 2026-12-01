"""
train_bundle_from_embeddings.py
───────────────────────────────
Train a real serving bundle from saved AlphaEarth embeddings.

The embeddings shipped in the delivery corpus are 64-dimensional GSE/AlphaEarth
vectors — the *same* backbone the serving pipeline queries at request time — so
a head trained on them can be dropped straight into backend/models/ and served
with no GPU, no Earth Engine calls and no server. That is what makes this worth
doing locally: the expensive half (embedding extraction) is already done.

Expects a site directory containing:
    gse_X.npy            (n, 64)  float embeddings
    gse_labels_y.npy     (n,)     integer class indices
    coords_lonlat.npy    (n, 2)   lon, lat — used for the region bbox AND for
                                  spatial cross-validation grouping
    class_names.json              list of class names, index-aligned to y

Validation uses spatial GroupKFold on a coarse lat/lon grid, not a random
split. Neighbouring pixels from one field land in the same cell and therefore
the same fold. A random split lets a pixel's own neighbours sit in train and
test at once, which inflates accuracy by a wide margin and measures memorisation
rather than generalisation — the failure mode this project already documented on
DACIA's spatial protocol.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

BACKEND_DIR = Path(__file__).resolve().parent.parent
#: Grouping cell size in degrees for spatial CV. ~0.1 deg is roughly 11 km,
#: comfortably larger than a field, so a field cannot straddle train and test.
GROUP_CELL_DEG = 0.1
#: Classes with fewer rows than this cannot be validated meaningfully and would
#: contribute a near-random column to the softmax.
MIN_CLASS_ROWS = 40


def load_site(site: Path):
    X = np.load(site / "gse_X.npy").astype(np.float32)
    y_raw = np.load(site / "gse_labels_y.npy", allow_pickle=True)
    coords = np.load(site / "coords_lonlat.npy").astype(float)

    names_file = site / "class_names.json"
    raw = json.loads(names_file.read_text(encoding="utf-8"))
    names = raw["classes"] if isinstance(raw, dict) else raw
    names = [c["name"] if isinstance(c, dict) else str(c) for c in names]

    # Labels arrive either as integer indices into class_names.json or as the
    # class strings themselves, depending on which extraction wrote them.
    # Mapping strings through the declared name order rather than through
    # np.unique matters: np.unique sorts alphabetically, which would silently
    # renumber every class and attach the wrong name to every prediction.
    if y_raw.dtype.kind in "USO":
        index_of = {n: i for i, n in enumerate(names)}
        unknown = sorted({str(v) for v in y_raw} - set(index_of))
        for extra in unknown:
            index_of[extra] = len(index_of)
            names.append(extra)
        if unknown:
            print(f"  {len(unknown)} label(s) absent from class_names.json, appended")
        y = np.array([index_of[str(v)] for v in y_raw], dtype=int)
    else:
        y = y_raw.astype(int)

    mask_file = site / "gse_valid_mask.npy"
    if mask_file.exists():
        valid = np.load(mask_file).astype(bool)
        if len(valid) == len(X):
            X, y, coords = X[valid], y[valid], coords[valid]
        else:
            # Applying a mask of the wrong length would either raise or, worse,
            # broadcast into a silent misalignment of labels against vectors.
            print(f"  valid mask has {len(valid)} entries for {len(X)} rows - "
                  "not row-aligned, ignoring it")

    finite = np.isfinite(X).all(axis=1) & np.isfinite(coords).all(axis=1)
    return X[finite], y[finite], coords[finite], names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True, help="directory holding gse_X.npy etc")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--region-name", required=True)
    ap.add_argument("--priority", type=int, default=10)
    ap.add_argument("--out", default=None, help="defaults to backend/models/<model-id>")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    site = Path(args.site)
    if not (site / "gse_X.npy").exists():
        print(f"No gse_X.npy in {site}")
        return 1

    X, y, coords, names = load_site(site)
    print(f"Loaded {len(X):,} rows, {X.shape[1]} dims, {len(names)} declared classes")

    # Drop classes too rare to validate, then reindex so the head's output
    # columns stay contiguous and classes.json matches them exactly.
    counts = np.bincount(y, minlength=len(names))
    keep = np.where(counts >= MIN_CLASS_ROWS)[0]
    dropped = [(names[i], int(counts[i])) for i in range(len(names))
               if counts[i] > 0 and i not in set(keep)]
    if dropped:
        print(f"Dropping {len(dropped)} class(es) under {MIN_CLASS_ROWS} rows: "
              + ", ".join(f"{n}({c})" for n, c in dropped[:8]))
    row_mask = np.isin(y, keep)
    X, y, coords = X[row_mask], y[row_mask], coords[row_mask]
    remap = {old: new for new, old in enumerate(keep)}
    y = np.array([remap[v] for v in y])
    kept_names = [names[i] for i in keep]
    print(f"Training on {len(X):,} rows across {len(kept_names)} classes")

    # ── spatial CV ──────────────────────────────────────────────────────────
    cells = np.floor(coords / GROUP_CELL_DEG).astype(int)
    groups = np.array([f"{a}_{b}" for a, b in cells])
    n_groups = len(set(groups))
    folds = min(args.folds, n_groups)
    print(f"Spatial CV: {n_groups} groups at {GROUP_CELL_DEG} deg, {folds} folds")

    accs, kappas, f1s = [], [], []
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=3000).fit(sc.transform(X[tr]), y[tr])
        pred = clf.predict(sc.transform(X[te]))
        accs.append(accuracy_score(y[te], pred))
        kappas.append(cohen_kappa_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
    print(f"  accuracy  {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}")
    print(f"  kappa     {np.mean(kappas):.3f}")
    print(f"  macro-F1  {np.mean(f1s)*100:.2f}%")

    # ── refit on everything for serving ─────────────────────────────────────
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    head = LogisticRegression(max_iter=3000).fit(Xs, y)

    out = Path(args.out) if args.out else BACKEND_DIR / "models" / args.model_id
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(head, out / "head.joblib")
    joblib.dump(scaler, out / "scaler.joblib")

    mean = Xs.mean(axis=0)
    cov = np.cov(Xs, rowvar=False) + np.eye(Xs.shape[1]) * 1e-3
    np.savez(out / "ood_stats.npz", mean=mean, inv_cov=np.linalg.inv(cov))

    final_counts = np.bincount(y, minlength=len(kept_names))
    (out / "classes.json").write_text(json.dumps({
        "classes": [{"index": i, "name": n, "train_count": int(final_counts[i])}
                    for i, n in enumerate(kept_names)]
    }, indent=2), encoding="utf-8")

    # Measured from the data, not guessed. A small margin absorbs the difference
    # between sample points and the fields they sit in.
    pad = 0.05
    bbox = [float(coords[:, 0].min() - pad), float(coords[:, 1].min() - pad),
            float(coords[:, 0].max() + pad), float(coords[:, 1].max() + pad)]

    (out / "manifest.json").write_text(json.dumps({
        "model_id": args.model_id,
        "backbone": "alphaearth",
        "embed_dim": int(X.shape[1]),
        "n_classes": len(kept_names),
        "version": "1.0.0",
        "placeholder": False,
        "trained_on": f"{len(X)} AlphaEarth embeddings from {site.name}",
        "protocol": f"spatial GroupKFold, {folds} folds, {GROUP_CELL_DEG} deg cells",
        "cv_scores": {
            "accuracy": round(float(np.mean(accs)), 4),
            "accuracy_std": round(float(np.std(accs)), 4),
            "kappa": round(float(np.mean(kappas)), 4),
            "macro_f1": round(float(np.mean(f1s)), 4),
        },
        "region_name": args.region_name,
        "region_bbox": bbox,
        "priority": args.priority,
    }, indent=2), encoding="utf-8")

    print(f"\nBundle written to {out}")
    print(f"  region_bbox {['%.2f' % v for v in bbox]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
