#!/usr/bin/env python3
"""
07_mlls_correction.py
----------------------
Post-hoc Diagnosis Step 1: Maximum Likelihood Label Shift (MLLS / BBSE) correction.

Hypothesis: The 2024 test accuracy drop (Prithvi 93% internal -> 42% on 2024) is partly
explained by P(Y) shift - different crop planting mix in 2024 vs 2020-2023.
The P(X|Y) relationship (spectral signature per crop type) may still hold.

Algorithm (BBSE, Lipton et al. 2018 "Detecting and Correcting for Label Shift"):
  1. Cross-validate LogReg on source (2020-2023) data to get unbiased confusion
     matrix C where C[predicted, true] = P_source(h(x)=predicted | y=true)
  2. On unlabeled 2024 test patches, compute mean softmax: mu_target
  3. Solve C @ w = mu_target (NNLS) for importance weights w
     where w[j] = P_target(Y=j) / P_source(Y=j)
  4. Apply prior correction: p_corrected(y|x) = softmax(log p(y|x) + log w[y])
  5. Evaluate corrected accuracy vs raw accuracy on 2024 test labels

VERDICT LOGIC:
  Corrected acc >= 70%: pure label prior shift (P(Y) changed, P(X|Y) stable)
    -> This is a clean finding for the paper: temporal crop rotation drove the gap
  Corrected acc still < 50%: P(X|Y) shift (spectral phenology is OOD)
    -> Proceed to EDL uncertainty diagnosis (08_edl_uncertainty.py)
  Mixed (50-70%): both P(Y) and P(X|Y) contribute; report partial correction

Usage:
    cd crop_ml_experiments
    python scripts/07_mlls_correction.py
    python scripts/07_mlls_correction.py --models prithvi dofa
    python scripts/07_mlls_correction.py --cv-folds 10 --verbose
"""
from __future__ import annotations

import sys
import os
import json
import time
import logging
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, cohen_kappa_score,
    confusion_matrix, classification_report,
)

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

import logging
log = logging.getLogger(__name__)

def setup_logging(exp_name):
    log.setLevel(logging.INFO)
    if not log.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        log.addHandler(ch)
        
        log_file = config.LOGS_DIR / f"{exp_name}_{config.RUN_ID}.log"
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        log.addHandler(fh)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "07_mlls_correction.log", mode="w"),
    ],
)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_embeddings_filtered(model_id: str):
    """Load train/test embeddings with 8-class filter applied."""
    emb = config.EMBEDDINGS_DIR
    d = config.get_model_emb_dir(model_id)
    X_tr_raw = np.load(d / f"{model_id}_train_X.npy")
    X_te_raw = np.load(d / f"{model_id}_test_X.npy")

    # Labels: v4.2 (2026-08-03) moved these into the per-model directory as
    # {model}_train_labels_y.npy. This function still read a single shared
    # `train_labels_y.npy` at the store root, which does not exist on the NAS -
    # so it could only ever have run against the older FLAT local copy. That copy
    # holds a different croma extraction (the source of the unexplained 17-point
    # croma gap), which means any number produced here before 2026-08-10 came from
    # an unverified store. Read the per-model files, and keep the flat layout as a
    # fallback only.
    if (d / f"{model_id}_train_labels_y.npy").exists():
        y_tr_raw = np.load(d / f"{model_id}_train_labels_y.npy")
        y_te_raw = np.load(d / f"{model_id}_test_labels_y.npy")
    else:
        log.warning(f"{model_id}: no per-model label files, falling back to the flat "
                    f"layout at {emb}")
        y_tr_raw = np.load(emb / "train_labels_y.npy")
        y_te_raw = np.load(emb / "test_labels_y.npy")
    with open(emb / "class_names.json") as f:
        class_names_all = json.load(f)

    X_tr_raw = X_tr_raw[:len(y_tr_raw)]
    X_te_raw = X_te_raw[:len(y_te_raw)]

    if config.FILTER_TO_PRESENT_CLASSES:
        present = np.array(sorted(config.PRESENT_CLASS_INDICES))
        old2new = {int(o): n for n, o in enumerate(present)}

        tr_mask = np.isin(y_tr_raw, present)
        X_tr = X_tr_raw[tr_mask]
        y_tr = np.array([old2new[l] for l in y_tr_raw[tr_mask]])

        te_mask = np.isin(y_te_raw, present)
        X_te = X_te_raw[te_mask]
        y_te = np.array([old2new[l] for l in y_te_raw[te_mask]])

        class_names = [class_names_all[i] for i in present]
    else:
        X_tr, y_tr, X_te, y_te = X_tr_raw, y_tr_raw, X_te_raw, y_te_raw
        class_names = class_names_all

    return X_tr, y_tr, X_te, y_te, class_names


# ── BBSE / MLLS core ──────────────────────────────────────────────────────────

def compute_source_confusion_matrix(
    clf, X_source: np.ndarray, y_source: np.ndarray,
    n_classes: int, cv_folds: int = 5,
) -> np.ndarray:
    """
    Estimate C where C[predicted, true] = P_source(h(x)=predicted | y=true).
    Uses cross-validation to avoid overfitting bias (trained model predicting
    its own training data would give an inflated diagonal).

    Returns C of shape (n_classes, n_classes), each column sums to 1.
    """
    log.info(f"  Estimating confusion matrix via {cv_folds}-fold CV on source data...")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_SEED)
    y_pred_cv = cross_val_predict(clf, X_source, y_source, cv=cv, method="predict")

    cm = confusion_matrix(y_source, y_pred_cv, labels=np.arange(n_classes))
    # sklearn CM[true, predicted] -> transpose to [predicted, true]
    C = cm.T.astype(float)
    col_sums = C.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1.0
    C = C / col_sums

    cv_acc = accuracy_score(y_source, y_pred_cv)
    log.info(f"  CV source accuracy: {cv_acc:.4f}")
    return C


def estimate_label_shift_weights(
    C: np.ndarray, mu_target: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    Solve C @ w = mu_target for importance weights w >= 0 using NNLS.

    w[j] = P_target(Y=j) / P_source(Y=j)
    Weights > 1 mean the class is MORE common in 2024 than in training.
    Weights < 1 mean the class is LESS common in 2024 than in training.

    Returns (w, residual_norm).
    """
    w, residual = nnls(C, mu_target)
    return w, float(residual)


def apply_prior_correction(
    proba: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """
    Post-hoc prior correction via importance weighting.

    p_corrected(y|x) = p_source(y|x) * w[y] / Z
    In log space: log_p_corrected = log_p_source + log(w), then softmax.

    More numerically stable than direct multiplication because we handle
    near-zero probabilities and normalization in one shot.
    """
    log_proba = np.log(np.clip(proba, 1e-12, 1.0))
    log_w = np.log(np.clip(w, 1e-12, None))
    corrected = log_proba + log_w[np.newaxis, :]
    # Normalize to probability simplex
    corrected -= corrected.max(axis=1, keepdims=True)
    exp_c = np.exp(corrected)
    return exp_c / exp_c.sum(axis=1, keepdims=True)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_label_shift(
    w: np.ndarray,
    p_source: np.ndarray,
    p_target_est: np.ndarray,
    class_names: list[str],
    model_id: str,
):
    """Bar chart showing source vs estimated target class distribution."""
    n = len(class_names)
    x = np.arange(n)
    width = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(x - width/2, p_source, width, label="2020-2023 train", color="steelblue", alpha=0.8)
    ax1.bar(x + width/2, p_target_est, width, label="2024 test (MLLS est.)", color="coral", alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Class proportion")
    ax1.set_title(f"[{model_id.upper()}] Estimated label distribution shift")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, w, color="forestgreen", alpha=0.8)
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1, label="w=1 (no shift)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("Importance weight w[j] = P_target / P_source")
    ax2.set_title(f"[{model_id.upper()}] Class importance weights")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = config.PLOTS_DIR / f"mlls_label_shift_{model_id}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"  Plot saved: {out}")


def plot_accuracy_comparison(results: dict, out_path: Path):
    """Grouped bar chart: raw vs MLLS-corrected accuracy per model."""
    models = list(results.keys())
    raw = [results[m]["raw"]["accuracy"] for m in models]
    corrected = [results[m]["corrected"]["accuracy"] for m in models]
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.5), 5))
    bars1 = ax.bar(x - width/2, raw,       width, label="Raw (before MLLS)", color="steelblue", alpha=0.8)
    bars2 = ax.bar(x + width/2, corrected, width, label="MLLS corrected",    color="coral",     alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in models])
    ax.set_ylabel("2024 Test Accuracy")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.7, color="green", linestyle="--", linewidth=1, label="70% verdict threshold")
    ax.set_title("MLLS Prior Correction: Before vs After (2024 Test Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info(f"Comparison plot saved: {out_path}")


# ── Per-model MLLS pipeline ────────────────────────────────────────────────────

def run_mlls_for_model(
    model_id: str, cv_folds: int, verbose: bool
) -> dict:
    log.info(f"\n{'='*60}")
    log.info(f"MLLS Correction -- {model_id.upper()}")
    log.info(f"{'='*60}")

    X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
    n_classes = len(class_names)

    log.info(f"  Train: {X_tr.shape}, {len(y_tr)} labels")
    log.info(f"  Test:  {X_te.shape}, {len(y_te)} labels")
    log.info(f"  Classes ({n_classes}): {class_names}")

    # ── Scale ────────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    # ── Classifier: LogReg (best calibrated for MLLS) ─────────────────────
    # LogReg with balanced class weights to handle training distribution bias.
    # We use the same params as config.BASELINES["LogisticRegression"].
    clf_params = config.BASELINES["LogisticRegression"]["params"].copy()
    clf = LogisticRegression(**clf_params)

    # ── Step 1: Fit on full training data ─────────────────────────────────
    log.info("  Fitting LogReg on full training data...")
    t0 = time.time()
    clf.fit(X_tr_sc, y_tr)
    log.info(f"  Fit done in {time.time()-t0:.1f}s")

    # ── Step 2: Raw 2024 test accuracy (baseline) ─────────────────────────
    proba_test = clf.predict_proba(X_te_sc)
    y_pred_raw = proba_test.argmax(axis=1)
    raw_metrics = {
        "accuracy": round(accuracy_score(y_te, y_pred_raw), 4),
        "f1_macro": round(f1_score(y_te, y_pred_raw, average="macro", zero_division=0), 4),
        "kappa":    round(cohen_kappa_score(y_te, y_pred_raw), 4),
    }
    log.info(f"  Raw 2024 accuracy:  {raw_metrics['accuracy']:.4f}  F1={raw_metrics['f1_macro']:.4f}")

    # ── Step 3: Estimate confusion matrix C via cross-validation ──────────
    C = compute_source_confusion_matrix(clf, X_tr_sc, y_tr, n_classes, cv_folds)

    # ── Step 4: Compute target mean softmax mu_target ─────────────────────
    mu_target = proba_test.mean(axis=0)
    log.info(f"  mu_target (mean test softmax): {np.round(mu_target, 3)}")

    # ── Step 5: Estimate importance weights ───────────────────────────────
    w, residual = estimate_label_shift_weights(C, mu_target)
    log.info(f"  NNLS residual: {residual:.6f}")
    log.info(f"  Importance weights w (clipped to 4 dec):")
    for i, (name, wi) in enumerate(zip(class_names, w)):
        shift_str = "UP" if wi > 1.2 else ("DOWN" if wi < 0.8 else "~same")
        log.info(f"    {name:20s}: w={wi:.4f}  [{shift_str}]")

    # ── Step 6: Source and estimated target class distributions ───────────
    p_source = np.bincount(y_tr, minlength=n_classes).astype(float)
    p_source /= p_source.sum()

    # Estimated target prior: p_target[j] = w[j] * p_source[j], normalized
    p_target_est = w * p_source
    if p_target_est.sum() > 0:
        p_target_est /= p_target_est.sum()

    log.info("  Source vs estimated target distribution:")
    for i, name in enumerate(class_names):
        log.info(f"    {name:20s}: source={p_source[i]:.3f}  target_est={p_target_est[i]:.3f}  w={w[i]:.3f}")

    # ── Step 7: Apply prior correction ───────────────────────────────────
    proba_corrected = apply_prior_correction(proba_test, w)
    y_pred_corrected = proba_corrected.argmax(axis=1)

    corrected_metrics = {
        "accuracy": round(accuracy_score(y_te, y_pred_corrected), 4),
        "f1_macro": round(f1_score(y_te, y_pred_corrected, average="macro", zero_division=0), 4),
        "kappa":    round(cohen_kappa_score(y_te, y_pred_corrected), 4),
    }
    log.info(f"  MLLS-corrected acc: {corrected_metrics['accuracy']:.4f}  F1={corrected_metrics['f1_macro']:.4f}")

    delta_acc = corrected_metrics["accuracy"] - raw_metrics["accuracy"]
    log.info(f"  Delta accuracy:     {delta_acc:+.4f}")

    # ── Step 8: Per-class breakdown ───────────────────────────────────────
    if verbose:
        log.info("\n  Per-class (MLLS corrected):")
        report = classification_report(y_te, y_pred_corrected, target_names=class_names,
                                       output_dict=True, zero_division=0)
        for cls in class_names:
            r = report.get(cls, {})
            log.info(f"    {cls:20s}: P={r.get('precision',0):.3f} R={r.get('recall',0):.3f} "
                     f"F1={r.get('f1-score',0):.3f} (n={int(r.get('support',0))})")

    # ── Step 9: VERDICT ──────────────────────────────────────────────────
    corrected_acc = corrected_metrics["accuracy"]
    if corrected_acc >= 0.70:
        verdict = "PURE_LABEL_SHIFT"
        verdict_msg = (f"VERDICT: Pure P(Y) shift. MLLS correction recovers {corrected_acc:.1%} accuracy. "
                       f"Crop planting mix changed in 2024, but spectral signatures are stable. "
                       f"Document this as a key finding: label shift explains the 2024 accuracy gap.")
    elif corrected_acc >= 0.50:
        verdict = "PARTIAL_SHIFT"
        verdict_msg = (f"VERDICT: Mixed shift. MLLS correction improves from {raw_metrics['accuracy']:.1%} "
                       f"to {corrected_acc:.1%}. Both P(Y) and P(X|Y) contribute. "
                       f"Proceed to EDL uncertainty head to quantify P(X|Y) shift component.")
    else:
        verdict = "COVARIATE_SHIFT"
        verdict_msg = (f"VERDICT: P(X|Y) failure. MLLS barely helps ({corrected_acc:.1%}). "
                       f"2024 spectral phenology is OOD. "
                       f"Proceed to EDL uncertainty head to characterize the OOD regions, "
                       f"then use Fisher-LoRA adaptation.")

    log.info(f"\n  {'*'*55}")
    log.info(f"  {verdict_msg}")
    log.info(f"  {'*'*55}")

    # ── Step 10: Plot label shift ─────────────────────────────────────────
    plot_label_shift(w, p_source, p_target_est, class_names, model_id)

    return {
        "model_id":       model_id,
        "n_train":        int(len(y_tr)),
        "n_test":         int(len(y_te)),
        "n_classes":      n_classes,
        "class_names":    class_names,
        "cv_folds":       cv_folds,
        "raw":            raw_metrics,
        "corrected":      corrected_metrics,
        "delta_accuracy": round(delta_acc, 4),
        "importance_weights": {name: round(float(wi), 4) for name, wi in zip(class_names, w)},
        "source_priors":  {name: round(float(p), 4) for name, p in zip(class_names, p_source)},
        "target_priors_estimated": {name: round(float(p), 4) for name, p in zip(class_names, p_target_est)},
        "nnls_residual":  round(residual, 6),
        "verdict":        verdict,
        "verdict_msg":    verdict_msg,
    }


# ── Summary ────────────────────────────────────────────────────────────────────

def print_summary(all_results: dict) -> None:
    print(f"\n{'='*75}")
    print("MLLS CORRECTION SUMMARY -- 2024 Test Set")
    print(f"{'='*75}")
    header = f"{'Model':<12} {'Raw Acc':>9} {'MLLS Acc':>10} {'Delta':>8} {'F1 Raw':>8} {'F1 MLLS':>9} {'Verdict'}"
    print(header)
    print("-" * 75)
    for model_id, r in all_results.items():
        delta = r["corrected"]["accuracy"] - r["raw"]["accuracy"]
        print(
            f"{model_id:<12} "
            f"{r['raw']['accuracy']:>9.4f} "
            f"{r['corrected']['accuracy']:>10.4f} "
            f"{delta:>+8.4f} "
            f"{r['raw']['f1_macro']:>8.4f} "
            f"{r['corrected']['f1_macro']:>9.4f} "
            f"{r['verdict']}"
        )
    print("-" * 75)
    print("\nVERDICT KEY:")
    print("  PURE_LABEL_SHIFT  : corrected >= 70% -> crop mix changed, spectral stable")
    print("  PARTIAL_SHIFT     : 50-70% -> both P(Y) and P(X|Y) contribute")
    print("  COVARIATE_SHIFT   : < 50% -> 2024 spectral phenology is OOD")
    print(f"{'='*75}\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MLLS label shift correction for 2024 test diagnosis"
    )
    parser.add_argument("--models", nargs="+", default=None,
                        help="FM IDs to evaluate (auto-detects from embeddings/)")
    parser.add_argument("--cv-folds", type=int, default=5,
                        help="Cross-validation folds for confusion matrix estimation (default 5)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-class breakdown after correction")
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()

    log.info("=" * 60)
    log.info("Step 7: Post-hoc Diagnosis - MLLS Label Shift Correction")
    log.info("  Method: BBSE (Lipton et al. 2018)")
    log.info("  Question: Is the 2024 accuracy drop explained by P(Y) shift?")
    log.info("=" * 60)

    if args.models:
        models = args.models
    else:
        models = []
        for f in config.EMBEDDINGS_DIR.rglob("*_train_X.npy"):
            models.append(f.stem.replace("_train_X", ""))
        if not models:
            log.error("No embeddings found. Run scripts/01_generate_embeddings_v5.py first.")
            sys.exit(1)
        log.info(f"Auto-detected models: {models}")

    all_results = {}
    for model_id in models:
        try:
            all_results[model_id] = run_mlls_for_model(model_id, args.cv_folds, args.verbose)
        except FileNotFoundError as e:
            log.warning(f"Skipping {model_id}: {e}")
        except Exception as e:
            log.error(f"Failed {model_id}: {e}", exc_info=True)

    if not all_results:
        log.error("No models processed.")
        sys.exit(1)

    # ── Save results ──────────────────────────────────────────────────────
    out_path = config.RESULTS_JSON_DIR / "mlls_correction_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {"experiment": "MLLS_LabelShiftCorrection", "results": all_results},
            f, indent=2,
        )
    log.info(f"\nResults saved: {out_path}")

    # ── Comparison plot ───────────────────────────────────────────────────
    plot_accuracy_comparison(
        all_results,
        config.PLOTS_DIR / "mlls_accuracy_comparison.png",
    )

    print_summary(all_results)
    log.info(f"Total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    setup_logging("07_mlls_correction")
    main()
