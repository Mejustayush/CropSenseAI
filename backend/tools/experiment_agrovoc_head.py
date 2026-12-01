"""
experiment_agrovoc_head.py
--------------------------
Does an AGROVOC crop hierarchy improve the serving head?

Ways of using the hierarchy are compared against the head as deployed, all under
the spatial GroupKFold protocol the serving bundles are validated with, so every
number is directly comparable to a bundle manifest:

  baseline      multinomial logistic regression on the fine crop classes: the
                deployed head exactly
  soft-target   the same model trained on ontology smoothed targets. Each label
                keeps weight 1 - alpha and spreads alpha over the other classes in
                proportion to their AGROVOC similarity. This is Role 1 of
                docs/AGROVOC_Integration_Plan.md, the semantic consistency prior,
                done as label smoothing because the head is numpy, not torch.
  hierarchical  a family classifier times a within-family crop classifier,
                P(crop) = P(family) * P(crop | family)
  family only   a flat classifier over families, for reference

Reported for each: fine accuracy, kappa and macro-F1; family accuracy and
macro-F1, with predictions mapped up to their AGROVOC family; and error severity,
the mean AGROVOC distance between the true and predicted crop over the errors
only. Severity is what the ontology argument actually predicts should move. A
hierarchy cannot make an inseparable crop separable, but it can make the errors
that remain less wrong: wheat for another cereal rather than wheat for sugarcane.

A numpy logistic regression with alpha = 0 runs as a control. It must track the
scikit-learn baseline; if it does not, the soft-target rows are not comparable.

Usage:
    python tools/experiment_agrovoc_head.py --site <dir with gse_X.npy etc>
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GRAPH = BACKEND_DIR / "ontology" / "agrovoc_graph.json"
RESULTS_DIR = BACKEND_DIR.parent / "crop_ml_experiments" / "results" / "results_json"

#: Identical to train_bundle_from_embeddings.py, so results match the manifests.
GROUP_CELL_DEG = 0.1
MIN_CLASS_ROWS = 40
FOLDS = 5
ALPHAS = (0.1, 0.2, 0.3)


# ── data ────────────────────────────────────────────────────────────────────


def load_site(site: Path):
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

    mask_file = site / "gse_valid_mask.npy"
    if mask_file.exists():
        valid = np.load(mask_file).astype(bool)
        if len(valid) == len(X):
            X, y, coords = X[valid], y[valid], coords[valid]

    ok = np.isfinite(X).all(axis=1) & np.isfinite(coords).all(axis=1)
    X, y, coords = X[ok], y[ok], coords[ok]

    counts = np.bincount(y, minlength=len(names))
    keep = np.where(counts >= MIN_CLASS_ROWS)[0]
    m = np.isin(y, keep)
    X, y, coords = X[m], y[m], coords[m]
    remap = {old: new for new, old in enumerate(keep)}
    y = np.array([remap[v] for v in y])
    groups = np.array([f"{a}_{b}" for a, b in np.floor(coords / GROUP_CELL_DEG).astype(int)])
    return X, y, groups, [names[i] for i in keep]


# ── ontology ────────────────────────────────────────────────────────────────


class Ontology:
    def __init__(self, graph_path: Path, classes: list[str]):
        g = json.loads(graph_path.read_text(encoding="utf-8"))
        missing = [c for c in classes if c not in g["class_concepts"]]
        if missing:
            raise SystemExit(f"No AGROVOC concept for classes: {missing}. "
                             "Add them to tools/build_agrovoc_graph.py and rebuild.")
        self.labels = g["nodes"]
        self.parents = defaultdict(list)
        for child, parent in g["edges"]:
            self.parents[child].append(parent)
        self.classes = classes
        self.crop_type = [g["class_concepts"][c]["crop_type"] for c in classes]
        self.crop_type_label = [g["class_concepts"][c]["crop_type_label"] for c in classes]
        self._anc = [self._ancestors(u) for u in self.crop_type]

    def _ancestors(self, uri: str) -> dict[str, int]:
        dist, q = {uri: 0}, deque([uri])
        while q:
            u = q.popleft()
            for p in self.parents.get(u, []):
                if p not in dist:
                    dist[p] = dist[u] + 1
                    q.append(p)
        return dist

    def distance(self, i: int, j: int) -> float:
        """Path length between two classes in AGROVOC's crop branch. Infinite if
        they share no ancestor, as crops and land resources such as fallow do.

        Each class hangs one edge below its crop type, so two crops of the same
        type are 2 apart, wheat and maize for instance, and a cereal and a pulse
        are 2 plus the distance between cereal crops and grain legumes.
        """
        if i == j:
            return 0.0
        a, b = self._anc[i], self._anc[j]
        common = a.keys() & b.keys()
        return 2.0 + min(a[x] + b[x] for x in common) if common else float("inf")

    def similarity_matrix(self) -> np.ndarray:
        k = len(self.classes)
        S = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                d = self.distance(i, j)
                S[i, j] = 0.0 if np.isinf(d) else 1.0 / (1.0 + d)
        return S

    def families(self) -> tuple[np.ndarray, list[str]]:
        """A class's family is its AGROVOC crop type."""
        names = self.crop_type_label
        fam_names = sorted(set(names))
        return np.array([fam_names.index(n) for n in names]), fam_names


# ── models ──────────────────────────────────────────────────────────────────


def softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def fit_soft(X: np.ndarray, Q: np.ndarray, C: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial logistic regression on soft targets.

    Minimises sum_i CE(q_i, p_i) + ||W||^2 / (2C), intercept unpenalised: the same
    objective scikit-learn's default L2 logistic regression minimises, so with
    one-hot targets the two should agree.
    """
    n, d = X.shape
    k = Q.shape[1]

    def objective(theta):
        W = theta[: k * d].reshape(k, d)
        b = theta[k * d:]
        Z = X @ W.T + b
        Z = Z - Z.max(axis=1, keepdims=True)
        logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        P = np.exp(logP)
        loss = -(Q * logP).sum() + 0.5 / C * (W * W).sum()
        G = P - Q
        grad = np.concatenate([(G.T @ X + W / C).ravel(), G.sum(axis=0)])
        return loss, grad

    res = minimize(objective, np.zeros(k * d + k), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000})
    return res.x[: k * d].reshape(k, d), res.x[k * d:]


def aligned_proba(clf: LogisticRegression, X: np.ndarray, k: int) -> np.ndarray:
    """predict_proba with columns for every class, including ones absent in training."""
    P = np.zeros((len(X), k))
    P[:, clf.classes_] = clf.predict_proba(X)
    return P


# ── evaluation ──────────────────────────────────────────────────────────────


def score(y, pred, fam, S, P) -> dict:
    """Family is scored two ways: the family of the argmax crop, and the argmax of
    crop probabilities summed within each family. The second is what a UI showing
    "grain legumes 70%" above "Pea 30%" would report."""
    wrong = y != pred
    fam_sum = (P @ np.eye(fam.max() + 1)[fam]).argmax(1)
    return {
        "accuracy": accuracy_score(y, pred),
        "kappa": cohen_kappa_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "family_accuracy": accuracy_score(fam[y], fam[pred]),
        "family_macro_f1": f1_score(fam[y], fam[pred], average="macro", zero_division=0),
        "family_accuracy_summed": accuracy_score(fam[y], fam_sum),
        "family_macro_f1_summed": f1_score(fam[y], fam_sum, average="macro", zero_division=0),
        "cross_family_error_share": float((fam[y[wrong]] != fam[pred[wrong]]).mean()) if wrong.any() else 0.0,
        "error_severity": float((1.0 - S[y[wrong], pred[wrong]]).mean()) if wrong.any() else 0.0,
    }


def run(X, y, groups, onto: Ontology) -> dict:
    k = len(onto.classes)
    S = onto.similarity_matrix()
    fam, fam_names = onto.families()
    n_fam = len(fam_names)

    off = S.copy()
    np.fill_diagonal(off, 0.0)
    row = off.sum(axis=1, keepdims=True)
    spread = np.divide(off, row, out=np.zeros_like(off), where=row > 0)

    methods = ["baseline", "numpy_control"] + [f"soft_a{a}" for a in ALPHAS] + ["hierarchical"]
    per = {m: [] for m in methods}
    family_only = []

    for fold, (tr, te) in enumerate(GroupKFold(n_splits=FOLDS).split(X, y, groups), 1):
        t0 = time.time()
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]
        onehot = np.eye(k)[ytr]

        base = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
        P = aligned_proba(base, Xte, k)
        per["baseline"].append(score(yte, P.argmax(1), fam, S, P))

        W, b = fit_soft(Xtr, onehot)
        P = softmax(Xte @ W.T + b)
        per["numpy_control"].append(score(yte, P.argmax(1), fam, S, P))

        for a in ALPHAS:
            # Rows whose class has no ontology neighbours keep a one-hot target.
            has = row[ytr, 0] > 0
            Q = onehot.copy()
            Q[has] = (1 - a) * onehot[has] + a * spread[ytr[has]]
            W, b = fit_soft(Xtr, Q)
            P = softmax(Xte @ W.T + b)
            per[f"soft_a{a}"].append(score(yte, P.argmax(1), fam, S, P))

        fam_clf = LogisticRegression(max_iter=3000).fit(Xtr, fam[ytr])
        Pf = aligned_proba(fam_clf, Xte, n_fam)
        P = np.zeros((len(Xte), k))
        for f in range(n_fam):
            members = np.where(fam == f)[0]
            present = [c for c in members if (ytr == c).any()]
            if len(present) <= 1:
                for c in members:
                    P[:, c] = Pf[:, f] if c in present else 0.0
                continue
            rows_f = np.isin(ytr, present)
            within = LogisticRegression(max_iter=3000).fit(Xtr[rows_f], ytr[rows_f])
            Pc = aligned_proba(within, Xte, k)
            for c in members:
                P[:, c] = Pf[:, f] * Pc[:, c]
        per["hierarchical"].append(score(yte, P.argmax(1), fam, S, P))

        fp = fam_clf.predict(Xte)
        family_only.append({
            "family_accuracy": accuracy_score(fam[yte], fp),
            "family_macro_f1": f1_score(fam[yte], fp, average="macro", zero_division=0),
        })
        print(f"  fold {fold}/{FOLDS} done in {time.time() - t0:.1f}s")

    mean = lambda rows: {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    return {
        "classes": onto.classes,
        "families": {onto.classes[i]: fam_names[fam[i]] for i in range(k)},
        "methods": {m: mean(v) for m, v in per.items()},
        "family_only": mean(family_only),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True)
    ap.add_argument("--graph", default=str(DEFAULT_GRAPH))
    ap.add_argument("--name", default=None, help="label for the results file")
    args = ap.parse_args()

    site = Path(args.site)
    X, y, groups, classes = load_site(site)
    onto = Ontology(Path(args.graph), classes)
    name = args.name or site.name

    imb = np.bincount(y)
    print(f"{name}: {len(X):,} rows, {len(classes)} classes, imbalance {imb.max() / imb.min():.0f}x")
    fam, fam_names = onto.families()
    for f, fname in enumerate(fam_names):
        print(f"  family {fname:16s} <- {', '.join(c for c, fi in zip(classes, fam) if fi == f)}")
    print()

    out = run(X, y, groups, onto)

    print(f"\n{'method':16s} {'acc':>7s} {'kappa':>6s} {'mF1':>7s} | {'fam acc':>7s} {'fam mF1':>7s} "
          f"{'sum acc':>7s} {'sum mF1':>7s} | {'x-fam':>6s} {'sever.':>6s}")
    for m, r in out["methods"].items():
        print(f"{m:16s} {r['accuracy']*100:6.2f}% {r['kappa']:6.3f} {r['macro_f1']*100:6.2f}% | "
              f"{r['family_accuracy']*100:6.2f}% {r['family_macro_f1']*100:6.2f}% "
              f"{r['family_accuracy_summed']*100:6.2f}% {r['family_macro_f1_summed']*100:6.2f}% | "
              f"{r['cross_family_error_share']*100:5.1f}% {r['error_severity']:6.3f}")
    fo = out["family_only"]
    print(f"{'family_only':16s} {'':>7s} {'':>6s} {'':>7s} | {fo['family_accuracy']*100:6.2f}% "
          f"{fo['family_macro_f1']*100:6.2f}%")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"agrovoc_head_{name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"site": name, "protocol": f"spatial GroupKFold {FOLDS} folds, "
                                f"{GROUP_CELL_DEG} deg", **out}, indent=1), encoding="utf-8")
    print(f"\nsaved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
