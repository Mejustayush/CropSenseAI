#!/usr/bin/env python3
"""
02b_embedding_sanity_checks.py
-------------------------------
Is the pipeline actually learning anything, or is it dressing up a majority-class
guess? Runs the checks that decide whether a reported accuracy is genuine.

WHY THIS EXISTS
  Rabi's best single model scores 60.04% while Wheat alone is 56.8% of the data.
  That is +3.2 points over predicting "Wheat" for every field. An accuracy that
  barely clears the majority baseline can come from several very different causes,
  and they need separating before any number goes in a paper:
    - genuinely weak embeddings
    - a genuinely hard protocol (blocked spatial CV across distant regions)
    - a probe that collapses to the majority class under 56:1 imbalance
    - degenerate embeddings (duplicate or constant rows) - the exact failure that
      produced GSE's fake 0.000 kappa and Tessera's fake 99.35% on DACIA
    - leakage, which would show as an implausibly HIGH score

CHECKS PERFORMED
  1. Majority-class and stratified-random baselines vs the real probe. This is the
     headline: "accuracy" means nothing until compared against always-guess-Wheat.
  2. Balanced accuracy and macro F1, which the majority baseline cannot fake.
  3. Duplicate-row fraction per model. A coordinate-keyed model that returns the same
     vector for many fields cannot separate them; on DACIA `gse` had 6.1% distinct
     rows and this was misdiagnosed twice as the model being incapable.
  4. Degenerate feature fraction (constant / near-zero variance) and non-finite rows.
  5. LABEL PERMUTATION TEST - the decisive one. Shuffle the labels and re-fit. A sound
     pipeline collapses to the majority baseline. Anything meaningfully above that
     means information is leaking through the fold structure rather than the features.
  6. class_weight="balanced" comparison, to separate "the embeddings are weak" from
     "the probe ignores minority classes".

Input:  aligned Rabi embeddings via rabi_data.py (ACTIVE_DATASET=rabi)
Output: results/results_json/sanity_checks_{exp}_{RUN_ID}.json
        results_tables/sanity_checks_{exp}_{RUN_ID}.md
        results/logs/02b_embedding_sanity_{exp}_{RUN_ID}.log

Usage:
    cd crop_ml_experiments
    ACTIVE_DATASET=rabi python 02b_embedding_sanity_checks.py \
        --models agrifm dofa prithvi terrafm terramind --exp-name rabi_sanity

Prerequisites: numpy, scikit-learn. No GPU, no GEE.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config_v4 as config
import rabi_data

RUN_ID = time.strftime("%Y%m%d_%H%M%S")
N_FOLDS = 5
MLP_HIDDEN = (256,)
MLP_MAX_ITER = 300
PROBE_MAX_ITER = 1000

log = logging.getLogger(__name__)


def setup_logging(exp):
    """Console + timestamped file handler (checklist #4/#5)."""
    for h in log.handlers[:]:
        log.removeHandler(h)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    p = config.LOGS_DIR / f"02b_embedding_sanity_{exp}_{RUN_ID}.log"
    fh = logging.FileHandler(p, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    log.info(f"Run ID: {RUN_ID} | Log: {p}")


def structural_checks(model_id, X):
    """
    Degeneracy checks that need no labels: duplicate rows, constant features,
    non-finite values, and the dynamic range of the features.

    `distinct_frac` is the one that matters most. If a model returns the same vector
    for many different fields, no classifier can separate them, and the resulting
    score says nothing about the model's representational quality.
    """
    n, d = X.shape
    # np.unique over rows is the honest way to count distinct vectors; it is O(n log n)
    # on a 24k x 1024 array, which is a few seconds - acceptable for a one-off audit.
    n_distinct = len(np.unique(X, axis=0))
    var = X.var(axis=0)
    return {
        "n_rows": int(n),
        "n_dims": int(d),
        "n_distinct_rows": int(n_distinct),
        "distinct_frac": float(n_distinct / n),
        "n_constant_dims": int((var == 0).sum()),
        "n_near_zero_var_dims": int((var < 1e-10).sum()),
        "n_nonfinite_rows": int((~np.isfinite(X)).any(axis=1).sum()),
        "feature_mean_abs": float(np.abs(X[np.isfinite(X).all(axis=1)]).mean()),
        "feature_std": float(X[np.isfinite(X).all(axis=1)].std()),
    }


def make_probe(kind, seed, balanced=False):
    """The probe under test. `balanced` reweights classes inversely to frequency."""
    if kind == "mlp":
        # MLPClassifier has no class_weight, so "balanced" is only meaningful for logreg.
        return MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, max_iter=MLP_MAX_ITER,
                             early_stopping=True, n_iter_no_change=10, random_state=seed)
    return LogisticRegression(max_iter=PROBE_MAX_ITER, random_state=seed,
                              class_weight="balanced" if balanced else None)


def evaluate(y_true, y_pred):
    """Metric bundle. balanced_accuracy and macro F1 are the ones a majority guess cannot fake."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def cv_score(X, y, groups, probe_kind, seed, balanced=False, permute=False):
    """
    Blocked GroupKFold evaluation, pooled over folds.

    `permute=True` shuffles the TRAINING labels within each fold (test labels are left
    intact). A sound pipeline then scores at the majority baseline: with the
    features carrying no information about the shuffled targets, the probe can only
    learn the marginal class distribution. Anything clearly above that indicates the
    fold structure itself is leaking.
    """
    rng = np.random.RandomState(seed)
    gkf = GroupKFold(n_splits=N_FOLDS)
    yt_all, yp_all = [], []
    for tr, te in gkf.split(X, y, groups=groups):
        y_tr = y[tr].copy()
        if permute:
            rng.shuffle(y_tr)
        sc = StandardScaler().fit(X[tr])
        clf = make_probe(probe_kind, seed, balanced)
        clf.fit(sc.transform(X[tr]), y_tr)
        yp_all.append(clf.predict(sc.transform(X[te])))
        yt_all.append(y[te])
    return evaluate(np.concatenate(yt_all), np.concatenate(yp_all))


def baseline_scores(X, y, groups, seed):
    """Majority-class and stratified-random baselines under the same blocked CV."""
    gkf = GroupKFold(n_splits=N_FOLDS)
    out = {}
    for strategy in ["most_frequent", "stratified"]:
        yt_all, yp_all = [], []
        for tr, te in gkf.split(X, y, groups=groups):
            d = DummyClassifier(strategy=strategy, random_state=seed).fit(X[tr], y[tr])
            yp_all.append(d.predict(X[te]))
            yt_all.append(y[te])
        out[strategy] = evaluate(np.concatenate(yt_all), np.concatenate(yp_all))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--probe", default="mlp", choices=["mlp", "logreg"])
    ap.add_argument("--n-spatial-blocks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=getattr(config, "RANDOM_SEED", 42))
    ap.add_argument("--exp-name", default="rabi_sanity")
    ap.add_argument("--rabi-top-classes", type=int, default=None)
    ap.add_argument("--skip-permutation", action="store_true",
                    help="Skip the label-permutation test (it doubles runtime).")
    args = ap.parse_args()

    setup_logging(args.exp_name)
    if config.ACTIVE_DATASET != "rabi":
        log.error("This audit currently targets Rabi. Run with ACTIVE_DATASET=rabi.")
        sys.exit(1)

    rabi_data.TOP_N_CLASSES = args.rabi_top_classes
    log.info(f"Models: {args.models} | probe: {args.probe} | blocks: {args.n_spatial_blocks}")

    coords = rabi_data.load_rabi_coords(config)
    groups = rabi_data.spatial_blocks(coords, args.n_spatial_blocks, args.seed,
                                      cache_dir=config.EMBEDDINGS_DIR, cache_tag="core")

    results = {"run_id": RUN_ID, "probe": args.probe, "models": {}}

    # ── Class distribution and the baseline every accuracy must be read against ──
    _, y_ref, class_names = rabi_data.load_rabi_embeddings(args.models[0], config)
    counts = np.bincount(y_ref, minlength=len(class_names))
    maj_frac = float(counts.max() / counts.sum())
    log.info(f"Samples: {len(y_ref)} | classes: {len(class_names)}")
    log.info(f"Class distribution: { {c: int(n) for c, n in zip(class_names, counts)} }")
    log.info(f"MAJORITY CLASS '{class_names[int(counts.argmax())]}' = {maj_frac:.2%} of data. "
             "Any accuracy must be read against this number.")

    dummy = baseline_scores(np.zeros((len(y_ref), 1)), y_ref, groups, args.seed)
    log.info(f"[Baseline] always-majority : acc {dummy['most_frequent']['accuracy']:.4f} | "
             f"bal.acc {dummy['most_frequent']['balanced_accuracy']:.4f} | "
             f"macroF1 {dummy['most_frequent']['f1_macro']:.4f}")
    log.info(f"[Baseline] stratified-random: acc {dummy['stratified']['accuracy']:.4f} | "
             f"bal.acc {dummy['stratified']['balanced_accuracy']:.4f}")
    results["class_names"] = class_names
    results["class_counts"] = counts.tolist()
    results["majority_fraction"] = maj_frac
    results["dummy_baselines"] = dummy

    for m in args.models:
        log.info(f"\n{'='*70}\n{m}\n{'='*70}")
        try:
            X, y, _ = rabi_data.load_rabi_embeddings(m, config)
        except Exception as e:
            log.error(f"  load failed: {e}")
            continue

        struct = structural_checks(m, X)
        log.info(f"  [Structure] {struct['n_rows']}x{struct['n_dims']} | "
                 f"distinct rows {struct['n_distinct_rows']} ({struct['distinct_frac']:.1%}) | "
                 f"constant dims {struct['n_constant_dims']} | "
                 f"non-finite rows {struct['n_nonfinite_rows']}")
        if struct["distinct_frac"] < 0.5:
            log.warning(f"  [Structure] {m} has only {struct['distinct_frac']:.1%} distinct rows - "
                        "duplicate-row degeneracy. Any score for this model is unreliable "
                        "(this is what produced GSE's fake 0.000 kappa on DACIA).")

        real = cv_score(X, y, groups, args.probe, args.seed)
        log.info(f"  [Real]        acc {real['accuracy']:.4f} | bal.acc {real['balanced_accuracy']:.4f} "
                 f"| macroF1 {real['f1_macro']:.4f} | kappa {real['kappa']:.4f}")
        lift = real["accuracy"] - dummy["most_frequent"]["accuracy"]
        log.info(f"  [Lift over majority] {lift:+.4f} accuracy points")

        entry = {"structure": struct, "real": real, "lift_over_majority": float(lift)}

        # class_weight only exists for logreg; run it to separate "weak embeddings"
        # from "probe collapsed onto the majority class".
        bal = cv_score(X, y, groups, "logreg", args.seed, balanced=True)
        entry["logreg_balanced"] = bal
        log.info(f"  [LogReg balanced] acc {bal['accuracy']:.4f} | "
                 f"bal.acc {bal['balanced_accuracy']:.4f} | macroF1 {bal['f1_macro']:.4f}")

        if not args.skip_permutation:
            perm = cv_score(X, y, groups, args.probe, args.seed, permute=True)
            entry["permuted"] = perm
            gap = perm["accuracy"] - dummy["most_frequent"]["accuracy"]
            log.info(f"  [Permuted labels] acc {perm['accuracy']:.4f} "
                     f"(majority baseline {dummy['most_frequent']['accuracy']:.4f}, "
                     f"excess {gap:+.4f})")
            if gap > 0.02:
                log.warning(f"  [LEAKAGE?] {m} scores {gap:+.2%} ABOVE the majority baseline on "
                            "SHUFFLED labels. Features cannot predict random targets, so this "
                            "points at the fold structure, not the embeddings. Investigate.")
            else:
                log.info(f"  [Permutation OK] collapses to the majority baseline as it should - "
                         "no evidence of leakage through the fold structure.")

        results["models"][m] = entry

    # ── Summary table (checklist #18) ──
    log.info("\n" + "=" * 108)
    log.info("SANITY SUMMARY  (majority baseline = %.2f%%)" % (dummy["most_frequent"]["accuracy"] * 100))
    log.info("=" * 108)
    log.info("| Model      | Distinct | Acc     | Lift vs maj | Bal.Acc | MacroF1 | Kappa  | Permuted | Verdict |")
    log.info("|------------|----------|---------|-------------|---------|---------|--------|----------|---------|")
    for m, e in results["models"].items():
        r = e["real"]
        perm = e.get("permuted", {}).get("accuracy")
        # A model is only "REAL" if it beats the majority guess AND separates minority
        # classes (kappa well above 0) AND is not duplicate-degenerate.
        ok = (e["lift_over_majority"] > 0.01 and r["kappa"] > 0.05
              and e["structure"]["distinct_frac"] > 0.5)
        log.info(f"| {m:<10} | {e['structure']['distinct_frac']:7.1%} | {r['accuracy']:6.2%} "
                 f"| {e['lift_over_majority']:+10.2%} | {r['balanced_accuracy']:6.2%} "
                 f"| {r['f1_macro']:6.2%} | {r['kappa']:6.3f} | "
                 + (f"{perm:7.2%}" if perm is not None else "    n/a") + " | "
                 + ("REAL   " if ok else "WEAK   ") + " |")
    log.info("=" * 108)

    out_json = config.RESULTS_JSON_DIR / f"sanity_checks_{args.exp_name}_{RUN_ID}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info(f"Saved to {out_json}")

    # ── Markdown table ──
    tables = config.EXP_ROOT / "results_tables"
    tables.mkdir(parents=True, exist_ok=True)
    lines = [f"# Embedding Sanity Checks ({args.exp_name})", "",
             f"Samples {len(y_ref)} | classes {len(class_names)} | probe `{args.probe}` | "
             f"{N_FOLDS}-fold blocked spatial CV", "",
             f"**Majority class `{class_names[int(counts.argmax())]}` = {maj_frac:.2%} of the data.** "
             "Every accuracy below must be read against this, not against zero.", "",
             "| Model | Distinct rows | Accuracy | Lift vs majority | Balanced acc | Macro F1 | Kappa | Permuted-label acc |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, e in results["models"].items():
        r = e["real"]
        perm = e.get("permuted", {}).get("accuracy")
        lines.append(
            f"| **{m}** | {e['structure']['distinct_frac']:.1%} | {r['accuracy']:.2%} "
            f"| {e['lift_over_majority']:+.2f} pt | {r['balanced_accuracy']:.2%} "
            f"| {r['f1_macro']:.2%} | {r['kappa']:.3f} | "
            + (f"{perm:.2%} |" if perm is not None else "n/a |"))
    lines += ["",
              f"Baselines under the same folds: always-majority "
              f"{dummy['most_frequent']['accuracy']:.2%}, stratified-random "
              f"{dummy['stratified']['accuracy']:.2%}.", "",
              "**How to read this.** `Lift vs majority` is the only honest measure of whether a "
              "model learned anything from the imagery. `Kappa` and `Balanced acc` cannot be "
              "faked by guessing the majority class. `Permuted-label acc` should sit at the "
              "majority baseline - if it is meaningfully higher, the fold structure is leaking "
              "and every other number is suspect. `Distinct rows` below ~50% means the "
              "embedding is duplicate-degenerate and its score is meaningless.", ""]
    md = tables / f"sanity_checks_{args.exp_name}_{RUN_ID}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"Saved markdown to {md}")


if __name__ == "__main__":
    main()
