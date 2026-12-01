#!/usr/bin/env python3
"""
02c_probe_sweep.py
------------------
Systematic search for the best classification head on frozen Rabi embeddings.

WHY THIS EXISTS
  Rabi's best baseline sits at ~60% against a 56.84% majority-class floor. Before
  concluding that is the ceiling, the probe itself has to be ruled out. Up to now
  only four heads had been tried, ad hoc and untuned: sklearn MLP, balanced LogReg,
  a class-weighted torch MLP, and XGBoost. That is not a search.

  This script evaluates every candidate head against every model under the IDENTICAL
  5-fold blocked spatial CV, so the comparison is like-for-like, plus two feature
  transforms and one targeted early fusion that the CKA audit specifically motivates.

WHAT IS SWEPT
  Heads:
    logreg            linear, no class weighting
    logreg_bal        linear, class_weight="balanced"
    knn               k=20, distance-weighted (config.BASELINES["KNN_k20"])
    rf                RandomForest, class_weight="balanced_subsample"
    xgb               XGBoost with balanced sample weights
    mlp               sklearn MLPClassifier (the current headline head)
    torchmlp          class-weighted LayerNorm+GELU MLP (torch_probe.py)
  Feature transforms (applied before the head):
    standard          StandardScaler (the current default)
    l2norm            L2-normalise each embedding, then StandardScaler. Embedding
                      norms differ by orders of magnitude across these models, and
                      an unnormalised norm can dominate the distance/gradient scale.
    pca_whiten        PCA to 128 dims with whitening - decorrelates and equalises
                      variance, which often helps linear heads on ViT features.

  Targeted early fusion (--fusion):
    Concatenate GSE (64-dim, TEMPORAL) with one pixel model (768-dim, single-frame).
    The CKA audit measured these as the most orthogonal pairs in the whole roster
    (agrifm-gse 0.013, universat-gse 0.033, croma-gse 0.039), so this is the one
    concatenation the complementarity evidence actually supports - unlike the
    5-model 5,760-dim SVE, which loses every fold on both datasets.

Input:  aligned Rabi embeddings via rabi_data.py (ACTIVE_DATASET=rabi)
Output: results/results_json/probe_sweep_{exp}_{RUN_ID}.json
        results_tables/probe_sweep_{exp}_{RUN_ID}.md
        results/logs/02c_probe_sweep_{exp}_{RUN_ID}.log

Usage:
    cd crop_ml_experiments
    ACTIVE_DATASET=rabi python 02c_probe_sweep.py \
        --models agrifm gse prithvi --heads logreg logreg_bal knn rf xgb mlp torchmlp \
        --transforms standard l2norm pca_whiten --exp-name rabi_sweep

    # add the GSE + pixel-model concatenation
    ACTIVE_DATASET=rabi python 02c_probe_sweep.py --models agrifm --fusion gse --heads mlp xgb

Prerequisites: numpy, scikit-learn, xgboost (optional), torch (optional).
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config_v4 as config
import rabi_data

RUN_ID = time.strftime("%Y%m%d_%H%M%S")
N_FOLDS = 5
log = logging.getLogger(__name__)


def setup_logging(exp):
    """Console + timestamped file handler (checklist #4/#5)."""
    for h in log.handlers[:]:
        log.removeHandler(h)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(); sh.setFormatter(fmt); log.addHandler(sh)
    p = config.LOGS_DIR / f"02c_probe_sweep_{exp}_{RUN_ID}.log"
    fh = logging.FileHandler(p, mode="w", encoding="utf-8"); fh.setFormatter(fmt); log.addHandler(fh)
    log.info(f"Run ID: {RUN_ID} | Log: {p}")


def make_head(name, seed, n_classes):
    """Instantiate a classification head by name. Returns None if unavailable."""
    if name == "logreg":
        return LogisticRegression(max_iter=1000, random_state=seed)
    if name == "logreg_bal":
        return LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=20, weights="distance", n_jobs=-1)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed,
                                      class_weight="balanced_subsample")
    if name == "xgb":
        if not HAS_XGB:
            return None
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             tree_method="hist", random_state=seed, verbosity=0, n_jobs=-1)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, early_stopping=True,
                             n_iter_no_change=10, random_state=seed)
    if name == "torchmlp":
        import torch_probe
        return torch_probe.WeightedMLPProbe(n_classes=n_classes, random_state=seed,
                                            epochs=60, patience=10)
    raise ValueError(f"unknown head '{name}'")


def transform_fit_apply(name, X_tr, X_te, seed):
    """
    Fit a feature transform on TRAIN ONLY and apply to both splits.

    Fitting on train only is not a detail: fitting a scaler or PCA on the full array
    would leak test-fold statistics into training and inflate every score here.
    """
    if name == "l2norm":
        # Row-normalise first so no model's raw magnitude dominates, then standardise.
        X_tr, X_te = normalize(X_tr), normalize(X_te)
        sc = StandardScaler().fit(X_tr)
        return sc.transform(X_tr), sc.transform(X_te)
    if name == "pca_whiten":
        sc = StandardScaler().fit(X_tr)
        X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
        k = int(min(128, X_tr.shape[1] - 1, X_tr.shape[0] - 1))
        p = PCA(n_components=k, whiten=True, random_state=seed).fit(X_tr)
        return p.transform(X_tr), p.transform(X_te)
    sc = StandardScaler().fit(X_tr)          # "standard", the current default
    return sc.transform(X_tr), sc.transform(X_te)


def evaluate_combo(X, y, groups, head_name, transform_name, seed, n_classes):
    """Blocked GroupKFold evaluation of one (transform, head) pair, pooled over folds."""
    gkf = GroupKFold(n_splits=N_FOLDS)
    yt, yp = [], []
    for tr, te in gkf.split(X, y, groups=groups):
        Xtr, Xte = transform_fit_apply(transform_name, X[tr], X[te], seed)
        clf = make_head(head_name, seed, n_classes)
        if clf is None:
            return None
        if head_name == "xgb":
            # XGBoost has no class_weight; balanced sample weights are the equivalent,
            # and this matches what DACIA's own baseline does for XGBoost.
            clf.fit(Xtr, y[tr], sample_weight=compute_sample_weight("balanced", y=y[tr]))
        else:
            clf.fit(Xtr, y[tr])
        yp.append(clf.predict(Xte))
        yt.append(y[te])
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(yt, yp)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--heads", nargs="+",
                    default=["logreg", "logreg_bal", "knn", "rf", "xgb", "mlp", "torchmlp"])
    ap.add_argument("--transforms", nargs="+", default=["standard"],
                    choices=["standard", "l2norm", "pca_whiten"])
    ap.add_argument("--fusion", default=None,
                    help="Concatenate this model's embeddings onto each --models entry. "
                         "Intended use is --fusion gse: GSE is temporal and the pixel models "
                         "are single-frame, and CKA measures them as the most orthogonal "
                         "pairs in the roster.")
    ap.add_argument("--n-spatial-blocks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=getattr(config, "RANDOM_SEED", 42))
    ap.add_argument("--exp-name", default="rabi_probe_sweep")
    args = ap.parse_args()

    setup_logging(args.exp_name)
    if config.ACTIVE_DATASET != "rabi":
        log.error("Run with ACTIVE_DATASET=rabi.")
        sys.exit(1)

    # GSE carries 3,708 non-finite rows, so any run involving it must use the
    # all-clean index or loading will (correctly) raise.
    needs_clean = args.fusion == "gse" or "gse" in args.models
    restrict = None
    if needs_clean:
        restrict = np.load(Path(config.EMBEDDINGS_DIR) / config.RABI_META_CLEAN_IDX)
        log.info(f"Using all-clean index ({len(restrict)} rows) - gse is in the run.")

    coords = rabi_data.load_rabi_coords(config, restrict_idx=restrict)
    groups = rabi_data.spatial_blocks(coords, args.n_spatial_blocks, args.seed,
                                      cache_dir=config.EMBEDDINGS_DIR,
                                      cache_tag="clean" if needs_clean else "core")

    X_fuse = None
    if args.fusion:
        X_fuse, _, _ = rabi_data.load_rabi_embeddings(args.fusion, config, restrict_idx=restrict)
        log.info(f"Fusion partner '{args.fusion}': {X_fuse.shape}")

    log.info(f"Heads: {args.heads} | transforms: {args.transforms} | models: {args.models}")
    results, rows = {}, []

    for m in args.models:
        try:
            X, y, class_names = rabi_data.load_rabi_embeddings(m, config, restrict_idx=restrict)
        except Exception as e:
            log.error(f"{m}: load failed: {e}")
            continue
        n_classes = len(class_names)
        tag = m
        if X_fuse is not None:
            X = np.concatenate([X, X_fuse], axis=1)
            tag = f"{m}+{args.fusion}"
            log.info(f"{tag}: concatenated -> {X.shape}")

        results[tag] = {}
        for tname in args.transforms:
            for hname in args.heads:
                t0 = time.time()
                try:
                    r = evaluate_combo(X, y, groups, hname, tname, args.seed, n_classes)
                except Exception as e:
                    log.error(f"  {tag} | {tname:<10} | {hname:<10} FAILED: {e}")
                    continue
                if r is None:
                    log.warning(f"  {tag} | {tname:<10} | {hname:<10} unavailable (missing dep)")
                    continue
                r["seconds"] = round(time.time() - t0, 1)
                results[tag][f"{tname}|{hname}"] = r
                rows.append((tag, tname, hname, r))
                log.info(f"  {tag:<16} | {tname:<10} | {hname:<10} | acc {r['accuracy']:.4f} "
                         f"| bal {r['balanced_accuracy']:.4f} | macroF1 {r['f1_macro']:.4f} "
                         f"| kappa {r['kappa']:.3f} | {r['seconds']:.0f}s")

    if not rows:
        log.error("No combination completed.")
        sys.exit(1)

    # ── Leaderboards (checklist #18) ──
    log.info("\n" + "=" * 100)
    log.info("TOP 15 BY ACCURACY   (majority-class floor = 56.84%)")
    log.info("=" * 100)
    for tag, tname, hname, r in sorted(rows, key=lambda x: -x[3]["accuracy"])[:15]:
        log.info(f"  {r['accuracy']:.4f}  acc | kappa {r['kappa']:.3f} | "
                 f"{tag:<16} {tname:<10} {hname}")
    log.info("\nTOP 15 BY KAPPA   (majority-class floor = 0.000)")
    log.info("=" * 100)
    for tag, tname, hname, r in sorted(rows, key=lambda x: -x[3]["kappa"])[:15]:
        log.info(f"  kappa {r['kappa']:.3f} | acc {r['accuracy']:.4f} | "
                 f"{tag:<16} {tname:<10} {hname}")

    out = config.RESULTS_JSON_DIR / f"probe_sweep_{args.exp_name}_{RUN_ID}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"run_id": RUN_ID, "n_folds": N_FOLDS, "results": results}, f, indent=2)
    log.info(f"\nSaved to {out}")

    tables = config.EXP_ROOT / "results_tables"
    tables.mkdir(parents=True, exist_ok=True)
    lines = [f"# Probe Sweep ({args.exp_name})", "",
             f"{N_FOLDS}-fold blocked spatial CV, {args.n_spatial_blocks} KMeans blocks. "
             "Majority-class floor: **56.84% accuracy, 0.000 kappa**.", "",
             "| Model | Transform | Head | Accuracy | Balanced acc | Macro F1 | Kappa |",
             "|---|---|---|---:|---:|---:|---:|"]
    for tag, tname, hname, r in sorted(rows, key=lambda x: -x[3]["accuracy"]):
        lines.append(f"| {tag} | {tname} | {hname} | {r['accuracy']:.2%} "
                     f"| {r['balanced_accuracy']:.2%} | {r['f1_macro']:.2%} | {r['kappa']:.3f} |")
    lines.append("")
    md = tables / f"probe_sweep_{args.exp_name}_{RUN_ID}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"Saved markdown to {md}")


if __name__ == "__main__":
    main()
