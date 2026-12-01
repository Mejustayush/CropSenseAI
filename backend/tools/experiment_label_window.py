"""
experiment_label_window.py
--------------------------
How much does the head lose by training on rows whose label belongs to a
different season or year?

Both delivered embedding sets repeat each field once per temporal window and give
every copy the same crop name (`sites_*.csv`, columns `window_id`,
`window_labelled`, `label_carried_over`):

  agrifieldnet  5,551 fields x 2 windows. The source GeoJSON is Kharif 2022 only,
                so the Rabi 2021 rows carry a label the pipeline itself marks as
                not ground truth (`labelled: False` in config_embed.INDIA_WINDOWS).
                The deployed agrifieldnet_gse_v1 bundle trained on both.
  us_counties   6,320 fields x 7 annual windows, 2017 to 2023, with crop_name
                constant across all seven. The delivery notes this and flags it:
                plausible for Fresno's orchards, not for corn and soy counties,
                where it is more likely one year's CDL label propagated.

So part of every training set pairs an embedding with a label for a season the
field may not have carried. Two questions:

  1. Does dropping the unlabelled window help? Scored only on labelled rows, so
     the two training sets are compared on identical test rows.
  2. For us_counties, is one year markedly easier than the rest? If the labels
     came from a single CDL year, a model trained on all seven should do best on
     that year, which would identify it.

Same spatial GroupKFold protocol as the bundle manifests, so numbers are
comparable to them.

Usage:
    python tools/experiment_label_window.py --site <dir> --sites-csv <sites_*.csv>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

GROUP_CELL_DEG = 0.1
MIN_CLASS_ROWS = 40
FOLDS = 5


def load(site: Path, sites_csv: Path):
    X = np.load(site / "gse_X.npy").astype(np.float64)
    y_raw = np.load(site / "gse_labels_y.npy", allow_pickle=True)
    coords = np.load(site / "coords_lonlat.npy").astype(float)
    names = json.loads((site / "class_names.json").read_text(encoding="utf-8"))
    names = names["classes"] if isinstance(names, dict) else names
    names = [c["name"] if isinstance(c, dict) else str(c) for c in names]

    if y_raw.dtype.kind in "USO":
        index_of = {n: i for i, n in enumerate(names)}
        y = np.array([index_of[str(v)] for v in y_raw])
    else:
        y = y_raw.astype(int)

    roster = pd.read_csv(sites_csv)
    if len(roster) != len(X):
        raise SystemExit(f"{sites_csv.name} has {len(roster)} rows, embeddings have {len(X)}")
    window = roster["window_id"].to_numpy()
    # A row is ground truth only where the delivered label describes that window.
    labelled = (roster["window_labelled"].to_numpy().astype(bool)
                & ~roster["label_carried_over"].to_numpy().astype(bool))

    keep = np.ones(len(X), dtype=bool)
    mask_file = site / "gse_valid_mask.npy"
    if mask_file.exists():
        keep &= np.load(mask_file).astype(bool)
    keep &= np.isfinite(X).all(axis=1) & np.isfinite(coords).all(axis=1)

    counts = np.bincount(y[keep], minlength=len(names))
    keep &= np.isin(y, np.where(counts >= MIN_CLASS_ROWS)[0])

    X, y, coords, window, labelled = X[keep], y[keep], coords[keep], window[keep], labelled[keep]
    groups = np.array([f"{a}_{b}" for a, b in np.floor(coords / GROUP_CELL_DEG).astype(int)])
    return X, y, groups, window, labelled, names


def evaluate(X, y, groups, train_mask, test_mask) -> dict | None:
    """Train on train_mask rows of each training fold, score on test_mask rows of
    the held-out fold. Folds are cut on all rows, so a field never crosses one."""
    acc, kappa, macro, sizes = [], [], [], []
    for tr, te in GroupKFold(n_splits=FOLDS).split(X, y, groups):
        tr = tr[train_mask[tr]]
        te = te[test_mask[te]]
        if len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=3000).fit(scaler.transform(X[tr]), y[tr])
        pred = clf.predict(scaler.transform(X[te]))
        acc.append(accuracy_score(y[te], pred))
        kappa.append(cohen_kappa_score(y[te], pred))
        macro.append(f1_score(y[te], pred, average="macro", zero_division=0))
        sizes.append(len(tr))
    if not acc:
        return None
    return {"accuracy": float(np.mean(acc)), "kappa": float(np.mean(kappa)),
            "macro_f1": float(np.mean(macro)), "train_rows": int(np.mean(sizes))}


def show(label: str, r: dict | None) -> None:
    if r is None:
        print(f"  {label:44s} (no usable fold)")
        return
    print(f"  {label:44s} {r['train_rows']:>7,} train   acc {r['accuracy']*100:5.2f}%   "
          f"kappa {r['kappa']:.3f}   macro-F1 {r['macro_f1']*100:5.2f}%")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True)
    ap.add_argument("--sites-csv", required=True)
    args = ap.parse_args()

    X, y, groups, window, labelled, _ = load(Path(args.site), Path(args.sites_csv))
    windows = sorted(set(window.tolist()))
    print(f"{len(X):,} rows, {len(np.unique(y))} classes, windows: "
          + ", ".join(f"{w} ({(window == w).sum():,}, "
                      f"{'labelled' if labelled[window == w].any() else 'carried over'})"
                      for w in windows))
    print()

    everything = np.ones(len(X), dtype=bool)

    if labelled.any() and not labelled.all():
        # One window is ground truth: compare training sets on identical test rows.
        print("Scored on the labelled window only:")
        show("train on every window (as deployed)", evaluate(X, y, groups, everything, labelled))
        show("train on the labelled window only", evaluate(X, y, groups, labelled, labelled))
        print()

    if len(windows) > 1:
        # Which window does one pooled model do best on? If the labels came from a
        # single year, that year should stand out.
        print("One model trained on every window, scored per window:")
        for w in windows:
            show(f"test {w}", evaluate(X, y, groups, everything, window == w))
        print()
        print("Trained and scored inside one window:")
        for w in windows:
            show(f"{w} only", evaluate(X, y, groups, window == w, window == w))

    if len(windows) > 2:
        # Training on one year is only the better deal if it still transfers. The
        # app embeds 2024, so every deployed head is already predicting a year it
        # never trained on.
        print()
        print("Trained on the other windows, scored on the held-out one:")
        for w in windows:
            show(f"all but {w}, test {w}", evaluate(X, y, groups, window != w, window == w))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
