"""
experiment_label_space.py
-------------------------
Where the Uttar Pradesh head actually loses per class performance, and whether
the label space is the cause.

The deployed head scores 63.01% accuracy with kappa 0.334 but macro-F1 of only
0.2918. That gap is the whole problem: accuracy is carried by Wheat, which is
11,566 of 20,567 rows, while the rarest kept class has 41. A 282x imbalance.

Two hypotheses are tested here, both under the same spatial GroupKFold protocol
the serving bundles are validated with, so the numbers are comparable to the
manifests.

  1. The head just needs rebalancing.  REJECTED.
     class_weight="balanced" moved accuracy 63.01 -> 35.05 and macro-F1
     29.18 -> 21.76. It damages every metric, including the one it was meant to
     help. With 282x imbalance and 41 samples in the smallest class, upweighting
     rare classes by that factor makes the model chase noise rather than signal,
     and the rare crops are evidently not separable enough at 10 m annual
     embeddings for the trade to pay off.

  2. The label space is too fine for the representation.  NOT SHOWN.
     A head trained on 8 agronomic families scores macro-F1 39.15 against 29.18
     for the 13 crops. That comparison was first read as the embeddings
     separating families better. It is a scoring effect: the unchanged 13-class
     head, with its predictions mapped up to the same families, scores 39.68,
     and 40.13 when crop probabilities are summed per family (2026-09-16). The
     family head learns nothing the crop head did not already know; macro-F1
     rises because it averages over fewer, larger classes.

tools/experiment_agrovoc_head.py follows this up with AGROVOC's hierarchy in
place of the hand written one below. On this site 98.8% of the head's errors
already cross families, so a crop taxonomy acts on a mistake it barely makes.
The US head, whose errors stay inside a family 40% of the time, is the one place
where an ontology prior helped at all, by 0.71 macro-F1.

Usage:
    python tools/experiment_label_space.py --site <dir with gse_X.npy etc>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

#: Matches train_bundle_from_embeddings.py so results are comparable.
GROUP_CELL_DEG = 0.1
MIN_CLASS_ROWS = 40
FOLDS = 5

#: Coarse agronomic families for the Uttar Pradesh Rabi classes. A stand in for
#: what AGROVOC would provide from its concept graph.
FAMILY = {
    "Wheat": "cereal",
    "Mustard": "oilseed",
    "Chickpea/Lentil": "pulse",
    "Pea": "pulse",
    "Pigeon pea": "pulse",
    "Cauliflower": "vegetable",
    "Potato": "vegetable",
    "Vegetable": "vegetable",
    "Barseem_Fodder": "fodder",
    "Sugarcane": "sugar",
    "Mango Orchard": "orchard",
    "Fallow": "non-crop",
    "Scrub": "non-crop",
}


def load(site: Path):
    X = np.load(site / "gse_X.npy").astype(np.float32)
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

    ok = np.isfinite(X).all(axis=1) & np.isfinite(coords).all(axis=1)
    return X[ok], y[ok], coords[ok], names


def evaluate(X, target, groups, **kw):
    acc, kappa, macro = [], [], []
    for train, test in GroupKFold(n_splits=FOLDS).split(X, target, groups):
        scaler = StandardScaler().fit(X[train])
        clf = LogisticRegression(max_iter=3000, **kw).fit(
            scaler.transform(X[train]), target[train]
        )
        pred = clf.predict(scaler.transform(X[test]))
        acc.append(accuracy_score(target[test], pred))
        kappa.append(cohen_kappa_score(target[test], pred))
        macro.append(f1_score(target[test], pred, average="macro", zero_division=0))
    return np.mean(acc), np.mean(kappa), np.mean(macro)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True, help="directory holding gse_X.npy etc")
    args = ap.parse_args()

    site = Path(args.site)
    X, y, coords, names = load(site)

    counts = np.bincount(y, minlength=len(names))
    keep = np.where(counts >= MIN_CLASS_ROWS)[0]
    mask = np.isin(y, keep)
    X, y, coords = X[mask], y[mask], coords[mask]
    kept = [names[i] for i in keep]
    remap = {old: new for new, old in enumerate(keep)}
    y = np.array([remap[v] for v in y])

    groups = np.array(
        [f"{a}_{b}" for a, b in np.floor(coords / GROUP_CELL_DEG).astype(int)]
    )

    kept_counts = counts[keep]
    print(f"{len(X):,} rows, {len(kept)} classes, spatial GroupKFold on {GROUP_CELL_DEG} deg cells")
    print(
        f"imbalance: largest {kept_counts.max():,}, smallest {kept_counts.min():,}, "
        f"ratio {kept_counts.max() / kept_counts.min():.0f}x"
    )
    print()

    rows = [
        ("fine grained (as deployed)", len(kept), evaluate(X, y, groups)),
        ("fine grained, class_weight=balanced", len(kept),
         evaluate(X, y, groups, class_weight="balanced")),
    ]

    missing = [n for n in kept if n not in FAMILY]
    if missing:
        print(f"No family mapping for: {missing}. Skipping the grouped run.")
    else:
        fam_names = sorted({FAMILY[n] for n in kept})
        fam_index = {g: i for i, g in enumerate(fam_names)}
        y_fam = np.array([fam_index[FAMILY[kept[v]]] for v in y])
        rows.append(("grouped by crop family", len(fam_names), evaluate(X, y_fam, groups)))

    for label, n, (acc, kappa, macro) in rows:
        print(
            f"  {label:36s} {n:2d} classes   acc {acc * 100:5.2f}%   "
            f"kappa {kappa:.3f}   macro-F1 {macro * 100:5.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
