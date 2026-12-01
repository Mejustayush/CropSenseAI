#!/usr/bin/env python3
"""
18_ensemble_fusion_cv.py
-------------------------
Ensembles multiple Foundation Models (FMs) using Late Fusion (Top-K, Weighted)
and Early Fusion (Singular Value Ensemble - SVE).

Evaluates, for both Temporal CV (leave-one-year-out) and Spatial CV (GroupKFold):
  1. Each individual model's own frozen-embedding baseline (LogReg probe)
  2. Best Single Model    (the model with the best HONEST source-side score;
                            selection uses TRAIN data only -- never test data)
  3. Oracle Single Model  (the model with the best TEST score -- CHEATING, reported
                            only to quantify how much accuracy the honest selection
                            rule leaves on the table)
  4. Top-K Ensemble       (mean predicted probability of the K best-source-scoring models)
  5. Weighted Ensemble    (softmax-sharpened, source-score-weighted mean probability)
  6. SVE                  (concatenate raw embeddings -> StandardScaler -> TruncatedSVD
                            -> LogReg on the fused low-rank features)

V2 METHODS (--enable-v2, added 2026-08-05)
  Motivated by the v1 finding that no fixed combination rule beats the single best
  model when one backbone leads the roster by 13+ accuracy points. All four are
  additive: without the flag the run reproduces earlier results exactly.

  7. ConfGated       Route to the honest best single model when its max probability
                     clears a threshold, and only consult the Top-K mean on the
                     uncertain tail, so easy samples are never diluted. Pass
                     --conf-auto to tune the threshold per fold on the TRAIN
                     out-of-fold probabilities (free, and test-blind); the fixed
                     default is a guess against an uncalibrated softmax.
  8. CalibratedTopK  Calibrate each top-K model before averaging, so the numbers
                     being averaged are on a common scale. `ensemble=False` so the
                     result measures calibration and not the bagging that
                     CalibratedClassifierCV's default would smuggle in; isotonic only
                     when every class clears ISOTONIC_MIN_PER_CLASS, else Platt.
  9. Stacking_L1     L1 meta-learner. L2 stacking spreads weight near-uniformly; L1
                     drives weak models' coefficients to exactly zero.
 10. LDA_SVE         Supervised early fusion: LDA on the SVD output (NOT on the raw
                     concatenation, where p >> n makes the scatter matrix singular
                     and the decomposition cost minutes per fold).

METHODOLOGY NOTES
  - Model selection for Top-K and the weights for Weighted are computed from an INNER
    stratified K-fold CV run on the TRAIN split only (`get_source_scores`). No test
    label ever influences selection, weighting, scaling, or SVD fitting.
  - Weighted fusion uses softmax(score / T) rather than score/sum(score). Raw
    accuracy-proportional weights are near-uniform (e.g. 0.60 vs 0.65 -> 0.48/0.52),
    which silently collapses "Weighted" into a plain unweighted mean. `--weight-temp`
    controls the sharpening; lower = more weight on the best model.

BUG FIXES (2026-08-03)
  - CRITICAL: `np.argmax(predict_proba)` returned a POSITIONAL column index, not a
    class label. When a rare class is missing from a fold's train split,
    `clf.classes_` is shorter than n_classes and every ensemble prediction was
    silently mislabelled. All probabilities are now expanded to the full
    n_classes-column space via `_full_proba()` before any argmax or averaging,
    so column j always means class j for every model and every fold.
  - CRITICAL: metadata (years / patch_ids) was silently left UNFILTERED when its
    length did not match the present-class mask, producing a boolean mask of the
    wrong length against filtered embeddings. Now raises a clear RuntimeError.
  - CRITICAL: models whose row count differs from the reference model were compared
    with np.array_equal and dropped with an opaque message. The row-count mismatch
    is now detected and reported explicitly (embeddings must be row-aligned for
    late/early fusion).
  - HIGH: `TruncatedSVD(n_components=X.shape[1])` is invalid (sklearn requires
    n_components < n_features). Clamped to n_features - 1.
  - HIGH: Best_Single metrics came from `clf.predict` while Best_Single pooled
    predictions came from `argmax(proba)`. Both now derive from the same expanded
    probability array, so the master table and the confusion matrix agree.
  - MEDIUM: inner-CV KFold fallback could request more folds than samples.
  - MEDIUM: `--top-k` larger than the number of usable models was silently truncated.

STATISTICS
  Per-fold deltas (ensemble minus honest best-single) are retained, and the summary
  reports mean +/- std, win/loss/tie counts, and a paired t-test p-value. With only
  ~5 folds per CV type these tests are underpowered by construction -- the win/loss
  count and the effect size are the honest headline, not the p-value.

DATASETS (2026-08-04)
  Selected by config's ACTIVE_DATASET, which reads the environment:

    python 18_ensemble_fusion_cv.py --models ...                 # DACIA5 (default)
    ACTIVE_DATASET=rabi python 18_ensemble_fusion_cv.py --models ...   # UP India Rabi

  The DACIA path is untouched and reproduces every earlier result bit-for-bit.
  The Rabi path differs in three ways, all forced by the dataset:
    - ONE aligned split of 24,501 rows, not train+test files, loaded via rabi_data.py
    - NO temporal CV. Rabi is a single season (Nov 2023 - Mar 2024) so there is no
      second year to hold out; the temporal block is skipped and reported as such.
    - Spatial folds group by KMeans blocks over the lon/lat centroids
      (--n-spatial-blocks, default 20), since Rabi has no patch id and the shapefile
      carries no district field. Blocking by region rather than by fine grid avoids
      the near-neighbour leakage that was found in DACIA's spatial protocol.

Input:
  DACIA: precomputed embeddings via `load_embeddings_filtered` from 12_lora.py
  (dynamically imported), plus config.EMBEDDINGS_DIR/metadata_years.npy and
  metadata_patch_ids.npy.
  Rabi:  the aligned arrays written by build_aligned_index.py, read through
  rabi_data.py (embeddings, shared labels, shared lon/lat centroids).

Output:
  results/results_json/ensemble_results_{exp_name}_{RUN_ID}.json   -- full numeric results
  results/logs/18_ensemble_fusion_{exp_name}_{RUN_ID}.log          -- console + file log
  results/plots/cm_{method}_{cv_type}_{RUN_ID}.png                 -- pooled confusion matrix
  results_tables/ensemble_table_{exp_name}_{RUN_ID}.md             -- paste-ready markdown

Usage:
    cd crop_ml_experiments
    python scripts/18_ensemble_fusion_cv.py --models prithvi croma dofa universat
    python scripts/18_ensemble_fusion_cv.py --models prithvi croma dofa universat agrifm terramind terrafm --top-k 3
    ACTIVE_DATASET=rabi python 18_ensemble_fusion_cv.py \
        --models prithvi dofa agrifm satmae scalemae terrafm terramind \
        --top-k 3 --n-spatial-blocks 20 --exp-name rabi_all7

Prerequisites:
    scikit-learn, scipy, numpy, matplotlib, seaborn.
    Must be run from a location where config_v4.py and 12_lora.py are
    importable (see sys.path handling below).
"""
import argparse
import importlib.util
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)  # suppress sklearn deprecation noise
import matplotlib
matplotlib.use("Agg")  # headless server-safe backend (checklist #28)
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats

import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:                                   # optional dependency
    HAS_XGB = False

# config_v4.py sits in the repo root locally (scripts/ subfolder layout) but in the
# SAME directory as this file on the amgpus server, where everything is kept flat.
# Add both so the import does not depend on Python happening to put the script's own
# directory on sys.path first.
_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _preparse_dataset():
    """
    Resolve `--dataset` BEFORE config_v4 is imported, and return it.

    config_v4 reads ACTIVE_DATASET from the environment AT IMPORT TIME and derives
    EMBEDDINGS_DIR from it on the spot, so a value argparse produces later would arrive
    after every path is already fixed. Translating the flag into the environment
    variable here keeps config_v4 the single source of truth for path logic. argparse
    still declares `--dataset` so it is validated and documented.

    Absent the flag, ACTIVE_DATASET in the environment behaves exactly as before.
    Kept byte-identical to the copy in 23_peft_comparison_cv.py: two scripts resolving
    the same flag differently is precisely the kind of drift that made four separate
    PEFT scripts disagree about their protocol.
    """
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok == "--dataset" and i + 1 < len(argv):
            val = argv[i + 1].lower()
        elif tok.startswith("--dataset="):
            val = tok.split("=", 1)[1].lower()
        else:
            continue
        if val not in ("dacia", "rabi"):
            sys.exit(f"--dataset must be 'dacia' or 'rabi', got {val!r}")
        os.environ["ACTIVE_DATASET"] = val
        return val
    return None


_PREPARSED_DATASET = _preparse_dataset()

import config_v4 as config

# Dynamically import 12_lora.py for the shared data-loading utility
fisher_path = Path(__file__).parent / "12_lora.py"
if not fisher_path.exists():
    fisher_path = Path.cwd() / "12_lora.py"

spec = importlib.util.spec_from_file_location("fisher_lora", fisher_path)
fisher_lora = importlib.util.module_from_spec(spec)
sys.modules["fisher_lora"] = fisher_lora
spec.loader.exec_module(fisher_lora)

load_embeddings_filtered = fisher_lora.load_embeddings_filtered

# rabi_data.py sits next to this file in both layouts (local scripts/, server root),
# so a plain import works once sys.path has been extended above. Imported lazily-ish
# here (not inside main) so a missing file fails loudly at startup, not 40 minutes in.
import rabi_data
import torch_probe

# ════════════════════════════════════════════════════════════════════════════════
# Config constants (checklist #26: no magic numbers -- named here instead; use
# config_v4.py values when they exist there, else these local defaults)
# ════════════════════════════════════════════════════════════════════════════════
RANDOM_SEED = getattr(config, "RANDOM_SEED", 42)      # checklist #8
MIN_TEST_FOLD_SIZE = 50                                # skip folds smaller than this
N_SPATIAL_FOLDS = 5
DISCARD_THRESHOLD = 0.60                               # checklist #19
INNER_CV_FOLDS = 5                                     # for honest source scoring
PROBE_MAX_ITER = 1000                                  # LogisticRegression max_iter
MLP_HIDDEN = (256,)                                    # matches CropMLP in 02_run_baselines_v4
MLP_MAX_ITER = 300
BEST_SINGLE = "Best_Single"
ORACLE_SINGLE = "Oracle_Single"
ENSEMBLE_METHOD_NAMES = [BEST_SINGLE, ORACLE_SINGLE, "TopK", "Weighted", "SVE", "Stacking"]
# Ensemble methods compared head-to-head against Best_Single in the stats block.
FUSION_METHODS = ["TopK", "Weighted", "SVE", "Stacking"]
V2_METHOD_NAMES = ["ConfGated", "CalibratedTopK", "Stacking_L1", "LDA_SVE"]
# list() not an alias: an in-place += on either name must not mutate the other.
V2_FUSION_METHODS = list(V2_METHOD_NAMES)  # all v2 methods compared head-to-head vs Best_Single

CALIBRATION_CV = 3          # inner folds used to fit CalibratedTopK's calibrator
ISOTONIC_MIN_PER_CLASS = 1000   # below this, isotonic overfits -- fall back to Platt
CONF_GRID_QUANTILES = 20    # candidate ConfGated thresholds swept over TRAIN OOF
STACK_L1_C = 0.1            # inverse regularisation strength of the L1 meta-learner
STACK_L1_MAX_ITER = 5000    # saga needs far more epochs than lbfgs; see make_l1_logreg

log = logging.getLogger(__name__)


def _parse_sklearn_version():
    """(major, minor) of the installed sklearn, tolerant of '1.6.dev0'-style tags."""
    parts = []
    for token in sklearn.__version__.split(".")[:2]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    return tuple(parts)


SKLEARN_VERSION = _parse_sklearn_version()


def make_l1_logreg(C, seed, max_iter):
    """
    L1-penalised LogisticRegression, spelled the way THIS sklearn wants it.

    sklearn 1.9 deprecated `penalty=` in favour of `l1_ratio=` (l1_ratio=1 is the old
    penalty='l1'), and passing penalty='l1' there warns
    "Inconsistent values: penalty=l1 with l1_ratio=0.0" before the parameter is
    removed outright. Older versions do the opposite: `l1_ratio` is ignored unless
    penalty='elasticnet', so l1_ratio=1.0 alone silently fits an L2 model -- which
    would make Stacking_L1 a duplicate of Stacking without failing loudly.

    Neither spelling is portable, and this workstation and the amgpus server do not
    necessarily run the same sklearn, so choose by version instead of hard-coding.
    """
    kwargs = dict(solver="saga", C=C, max_iter=max_iter,
                  class_weight="balanced", random_state=seed)
    if SKLEARN_VERSION >= (1, 9):
        kwargs["l1_ratio"] = 1.0
    else:
        kwargs["penalty"] = "l1"
    return LogisticRegression(**kwargs)


def make_probe(probe_name, seed, n_classes=None):
    """
    Build the per-model classification head used on frozen embeddings.

    Probe choice is NOT a neutral implementation detail. A diagnostic on 2026-08-03
    showed a linear probe understates some backbones badly on DACIA5 -- Prithvi
    47.98% (LogReg) vs 70.95% (XGBoost) and AgriFM 7.09% vs 32.89% on the same
    spatial fold -- because their embeddings are not linearly separable. Since the
    ensemble result hinges on the spread of per-model competence, a probe that
    flatters one backbone and penalises another manufactures part of that spread.
    Hence one probe, applied identically to every model, selectable here.
    """
    if probe_name == "logreg":
        return LogisticRegression(max_iter=PROBE_MAX_ITER, class_weight="balanced",
                                  random_state=seed)
    if probe_name == "mlp":
        # early_stopping keeps the 250+ fits per run tractable and guards overfit.
        return MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, max_iter=MLP_MAX_ITER,
                             early_stopping=True, n_iter_no_change=10,
                             random_state=seed)
    if probe_name == "xgboost":
        if not HAS_XGB:
            raise RuntimeError("--probe xgboost requested but xgboost is not installed.")
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             tree_method="hist", random_state=seed, verbosity=0)
    if probe_name == "torchmlp":
        # Class-weighted torch MLP. sklearn's MLPClassifier has NO class_weight, which
        # on Rabi (56.8% Wheat) lets the probe buy accuracy by collapsing onto the
        # majority class - measured balanced accuracy 20.32% unweighted vs 38.19% with
        # weighting. DACIA's own baseline already trains its CropMLP under a weighted
        # CrossEntropyLoss, so this also removes an inconsistency between the two.
        if n_classes is None:
            raise ValueError("--probe torchmlp requires n_classes to be passed to make_probe().")
        return torch_probe.WeightedMLPProbe(
            n_classes=n_classes,
            hidden_dim=config.TRAIN_CONFIG["hidden_dim"],
            dropout=config.TRAIN_CONFIG["dropout"],
            lr=config.TRAIN_CONFIG["lr"],
            weight_decay=config.TRAIN_CONFIG["weight_decay"],
            epochs=config.TRAIN_CONFIG["epochs"],
            batch_size=config.TRAIN_CONFIG["batch_size"],
            patience=config.TRAIN_CONFIG["early_stop_patience"],
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"unknown probe '{probe_name}'")


def set_seed(seed):
    """Seed python's random and numpy's RNG so fold splitting / SVD init are reproducible."""
    random.seed(seed)
    np.random.seed(seed)


def setup_logging(exp_suffix, run_id):
    """Attach a console handler and a dated file handler (checklist #4/#5)."""
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    log_path = config.LOGS_DIR / f"18_ensemble_fusion_{exp_suffix}.log"
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    log.addHandler(fh)
    log.info(f"Run ID: {run_id} | Log: {log_path}")   # checklist #5


def evaluate_preds(y_true, y_pred):
    """Standard metric bundle (checklist #16): accuracy, macro F1, weighted F1, kappa."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def _full_proba(clf, X, n_classes):
    """
    Return predict_proba re-indexed into the FULL n_classes column space.

    sklearn's predict_proba returns one column per entry of `clf.classes_`, which
    contains only the classes actually observed in the training split. If a rare
    class (this dataset has several -- see daily_changes.md) is missing from a
    fold's train data, the returned matrix is narrower than n_classes and column j
    no longer means class j. Taking argmax over that raw matrix silently produces
    wrong labels, and averaging two models whose classes_ differ silently adds
    together probabilities for different crops.

    Expanding here makes the invariant explicit: the returned array is always
    (n_samples, n_classes) and column j always means class j, for every model and
    every fold, so argmax and cross-model averaging are both valid.
    """
    proba = clf.predict_proba(X)
    out = np.zeros((X.shape[0], n_classes), dtype=float)
    out[:, clf.classes_.astype(int)] = proba
    return out


def get_source_scores(X_tr_dict, y_tr, models, seed, n_classes, probe_name="logreg"):
    """
    Honest per-model quality score computed ONLY from the TRAIN split, used to
    pick the Top-K models and to weight the Weighted ensemble. Uses stratified
    K-fold CV *within* training data so no model is ever scored on rows it was
    fit on.

    Also returns the out-of-fold (OOF) probability matrix for each model, which
    the Stacking meta-classifier trains on. Building it here rather than in a
    second pass matters for correctness as much as speed: the meta-learner must
    see predictions made on rows the base model did NOT fit, otherwise the base
    models look far more accurate to it than they will be at test time and it
    learns to trust them blindly. Reusing this loop guarantees that property.

    StratifiedKFold requires every class to have at least n_splits members. This
    dataset has known rare classes (see daily_changes.md -- Bersem/Garlic
    historically near 0 F1), so a fixed n_splits=5 can crash the whole fold the
    moment a rare class' count in this particular train split drops below 5. We
    shrink n_splits to fit the rarest class present (floor of 2), and if even
    2-fold stratification isn't possible (a class with a single sample), we fall
    back to a plain (non-stratified) KFold so scoring degrades gracefully.

    Returns: (scores, oof)
      scores : dict[model] -> mean held-out accuracy across inner folds
      oof    : dict[model] -> (n_train, n_classes) out-of-fold probabilities
    """
    class_counts = np.bincount(y_tr, minlength=n_classes)
    min_class_count = int(class_counts[class_counts > 0].min())
    n_splits = min(INNER_CV_FOLDS, min_class_count)

    if n_splits < INNER_CV_FOLDS:
        log.warning(
            f"  [Source CV] Rarest class in this train split has only {min_class_count} "
            f"sample(s); reducing inner CV folds from {INNER_CV_FOLDS} to {max(n_splits, 2)}."
        )

    scores = {m: [] for m in models}
    if n_splits >= 2:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_args = (np.zeros(len(y_tr)), y_tr)  # StratifiedKFold only needs y's shape/values
    else:
        # A class with a single sample makes stratification impossible outright.
        # Clamp the fallback fold count to the sample count so KFold can't over-request.
        k = max(2, min(INNER_CV_FOLDS, len(y_tr)))
        log.warning(
            "  [Source CV] A class has only 1 sample in this train split -- stratified "
            f"inner CV is impossible. Falling back to plain (non-stratified) {k}-fold KFold."
        )
        splitter = KFold(n_splits=k, shuffle=True, random_state=seed)
        split_args = (np.zeros(len(y_tr)),)

    fold_indices = list(splitter.split(*split_args))

    oof = {m: np.zeros((len(y_tr), n_classes)) for m in models}
    for m in models:
        log.info(f"  [Source CV] Running inner CV for {m}...")
        X = X_tr_dict[m]
        for fit_idx, val_idx in fold_indices:
            scaler = StandardScaler().fit(X[fit_idx])
            clf = make_probe(probe_name, seed, n_classes)
            clf.fit(scaler.transform(X[fit_idx]), y_tr[fit_idx])
            proba = _full_proba(clf, scaler.transform(X[val_idx]), n_classes)
            oof[m][val_idx] = proba
            scores[m].append(accuracy_score(y_tr[val_idx], np.argmax(proba, axis=1)))
    return {m: float(np.mean(v)) for m, v in scores.items()}, oof


def tune_conf_threshold(oof_best, oof_ens, y_tr):
    """
    Pick the ConfGated confidence threshold that maximises accuracy of the gated rule
    on the TRAIN out-of-fold probabilities.

    This is free and leak-free: `oof_best` / `oof_ens` were produced by
    `get_source_scores`, where every row was predicted by a model that did NOT fit it,
    and no test label is involved. Tuning matters because the default 0.85 is a guess
    against an UNCALIBRATED softmax -- an MLP is typically overconfident, so a fixed
    0.85 can route ~100% of samples to the single model (making ConfGated a copy of
    Best_Single) or ~0% (making it a copy of Top-K). Either way the method answers
    nothing. Sweeping quantiles of the observed confidence distribution keeps the
    candidate grid on the scale the model actually produces.

    Returns: (threshold, oof_accuracy_at_that_threshold)
    """
    conf = oof_best.max(axis=1)
    pred_best = np.argmax(oof_best, axis=1)
    pred_ens = np.argmax(oof_ens, axis=1)

    # Quantiles of the confidence distribution, plus the two degenerate endpoints so
    # "always trust the single model" and "always trust the ensemble" stay reachable.
    grid = np.unique(np.concatenate([
        np.quantile(conf, np.linspace(0.0, 0.95, CONF_GRID_QUANTILES)),
        [0.0, 1.0 + 1e-9],
    ]))

    best_t, best_acc = float(grid[0]), -1.0
    for t in grid:
        acc = accuracy_score(y_tr, np.where(conf >= t, pred_best, pred_ens))
        if acc > best_acc:
            best_acc, best_t = float(acc), float(t)
    return best_t, best_acc


def run_cv_fold(fold_name, X_tr_dict, y_tr, X_te_dict, y_te, models,
                top_k, sve_dim, seed, n_classes, weight_temp, probe_name="logreg",
                enable_v2=False, conf_threshold=0.85, conf_auto=False):
    """
    Runs one CV fold end-to-end: honest source scoring, individual baselines,
    Best/Oracle single, Top-K, Weighted, and SVE. Returns (metrics_dict, preds_dict).
    Both dicts are keyed by method name (model names + the entries of
    ENSEMBLE_METHOD_NAMES) but a model that failed to fit in THIS fold simply will
    not have a key -- callers must not assume every method is present in every fold.
    """
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")
    log.info(f"  Train samples: {len(y_tr)} | Test samples: {len(y_te)} | Models: {models}")
    log.info(f"  Classes present in train: {sorted(set(y_tr.tolist()))} | "
             f"in test: {sorted(set(y_te.tolist()))}")

    # 0. Honest source-side scores (used for selection/weighting only, never for
    #    reporting -- reported test numbers always come from held-out X_te).
    source_scores, oof = get_source_scores(X_tr_dict, y_tr, models, seed, n_classes,
                                           probe_name)
    log.info(f"  [Source CV] scores: { {m: round(s, 4) for m, s in source_scores.items()} }")

    # 1. Train individual baselines on the FULL train split, evaluate on test split.
    indiv_results_te = {}
    probas_te = {}     # model -> (n_te, n_classes) full-width probability matrix
    for m in models:
        try:
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_tr_dict[m])
            X_test_s = scaler.transform(X_te_dict[m])

            clf = make_probe(probe_name, seed, n_classes)
            clf.fit(X_train_s, y_tr)

            # Expand to the full class space so argmax and cross-model averaging
            # both operate on a consistent column->class mapping (see _full_proba).
            prob_te = _full_proba(clf, X_test_s, n_classes)
            pred_te = np.argmax(prob_te, axis=1)

            indiv_results_te[m] = evaluate_preds(y_te, pred_te)
            probas_te[m] = prob_te
            log.info(f"  [Baseline] {m:<10} | Target Acc: {indiv_results_te[m]['accuracy']:.4f} "
                     f"| Source CV Acc: {source_scores[m]:.4f}")
        except Exception as e:  # checklist #27: log and continue, don't crash the fold
            log.error(f"  [Baseline] {m} failed in fold {fold_name}: {e}")

    usable_models = [m for m in models if m in probas_te]
    if len(usable_models) < 2:
        # Let the caller decide whether to skip this fold or abort -- do NOT
        # let one bad fold take every other fold's already-computed results down.
        raise RuntimeError(
            f"Fold {fold_name}: fewer than 2 usable models ({usable_models}), cannot ensemble."
        )

    # 2. Best single model, picked by honest source score (no test peeking).
    best_model_name = max(usable_models, key=lambda k: source_scores[k])
    best_preds = np.argmax(probas_te[best_model_name], axis=1)
    log.info(f"  --> Best Single (honest, source CV): {best_model_name} "
             f"| Target Acc: {indiv_results_te[best_model_name]['accuracy']:.4f}")

    # Oracle single = best by TEST accuracy. This CHEATS and is reported only to
    # quantify the selection regret of the honest rule above.
    oracle_model_name = max(usable_models, key=lambda k: indiv_results_te[k]["accuracy"])
    oracle_preds = np.argmax(probas_te[oracle_model_name], axis=1)
    regret = (indiv_results_te[oracle_model_name]["accuracy"]
              - indiv_results_te[best_model_name]["accuracy"])
    log.info(f"  --> Oracle Single (cheating): {oracle_model_name} "
             f"| Target Acc: {indiv_results_te[oracle_model_name]['accuracy']:.4f} "
             f"| selection regret: {regret:+.4f}")

    # 3. Top-K Ensemble (Late Fusion), ranked by honest source score.
    effective_k = min(top_k, len(usable_models))
    if effective_k < top_k:
        log.warning(f"  [Ensemble] --top-k={top_k} exceeds usable model count "
                    f"({len(usable_models)}); using K={effective_k}.")
    sorted_models = sorted(usable_models, key=lambda k: source_scores[k], reverse=True)
    top_models = sorted_models[:effective_k]
    log.info(f"  [Ensemble] Top-{effective_k} Models: {top_models}")
    top_k_probas = np.mean([probas_te[m] for m in top_models], axis=0)
    top_k_preds = np.argmax(top_k_probas, axis=1)
    res_top_k = evaluate_preds(y_te, top_k_preds)
    log.info(f"  --> Top-{effective_k} Target Acc: {res_top_k['accuracy']:.4f}")

    # 4. Weighted Ensemble (Late Fusion). Softmax-sharpened source scores: raw
    #    score/sum(score) weights are near-uniform for accuracies in a narrow band
    #    and would make this method indistinguishable from an unweighted mean.
    raw_scores = np.array([source_scores[m] for m in usable_models])
    logits = raw_scores / max(weight_temp, 1e-6)
    logits -= logits.max()                       # numerical stability
    weights = np.exp(logits)
    weights /= weights.sum()
    weighted_probas = np.zeros_like(probas_te[usable_models[0]])
    for idx, m in enumerate(usable_models):
        weighted_probas += probas_te[m] * weights[idx]
    weighted_preds = np.argmax(weighted_probas, axis=1)
    res_weighted = evaluate_preds(y_te, weighted_preds)
    log.info(f"  --> Weighted Target Acc: {res_weighted['accuracy']:.4f} "
             f"(T={weight_temp}, weights: { {m: round(w, 3) for m, w in zip(usable_models, weights)} })")

    # 5. SVE (Early Fusion): concatenate embeddings, scale, SVD, classify.
    X_tr_concat = np.concatenate([X_tr_dict[m] for m in usable_models], axis=1)
    X_te_concat = np.concatenate([X_te_dict[m] for m in usable_models], axis=1)

    scaler_concat = StandardScaler()
    X_tr_concat = scaler_concat.fit_transform(X_tr_concat)
    X_te_concat = scaler_concat.transform(X_te_concat)

    # TruncatedSVD requires n_components STRICTLY less than n_features, and cannot
    # exceed the sample count either.
    actual_sve_dim = int(min(sve_dim, X_tr_concat.shape[1] - 1, X_tr_concat.shape[0] - 1))
    svd = TruncatedSVD(n_components=actual_sve_dim, random_state=seed)
    X_tr_sve = svd.fit_transform(X_tr_concat)
    X_te_sve = svd.transform(X_te_concat)
    evr = float(svd.explained_variance_ratio_.sum())

    clf_sve = LogisticRegression(
        max_iter=PROBE_MAX_ITER, class_weight="balanced", random_state=seed
    )
    clf_sve.fit(X_tr_sve, y_tr)
    sve_probas = _full_proba(clf_sve, X_te_sve, n_classes)
    pred_sve = np.argmax(sve_probas, axis=1)
    res_sve = evaluate_preds(y_te, pred_sve)
    log.info(f"  --> SVE Target Acc: {res_sve['accuracy']:.4f} "
             f"(dims: {actual_sve_dim}/{X_tr_concat.shape[1]}, explained var: {evr:.3f})")

    # 6. Stacking (learned late fusion). Top-K and Weighted impose a FIXED
    #    combination rule; stacking learns one. The meta-classifier sees each
    #    model's out-of-fold probabilities as features, so it can discover that a
    #    given backbone is unreliable and assign it near-zero coefficients --
    #    the failure mode that sinks plain averaging when the roster is uneven.
    #    Train features are OOF (never fit on their own rows); test features come
    #    from the base models refit on the full train split.
    meta_tr = np.concatenate([oof[m] for m in usable_models], axis=1)
    meta_te = np.concatenate([probas_te[m] for m in usable_models], axis=1)
    clf_stack = LogisticRegression(
        max_iter=PROBE_MAX_ITER, class_weight="balanced", random_state=seed
    )
    clf_stack.fit(meta_tr, y_tr)
    stack_probas = _full_proba(clf_stack, meta_te, n_classes)
    stack_preds = np.argmax(stack_probas, axis=1)
    res_stack = evaluate_preds(y_te, stack_preds)

    # Per-model influence = total absolute meta-weight on that model's block of
    # columns, normalised. Shows directly whether stacking learned to ignore the
    # weak backbones.
    infl, blk = {}, n_classes
    for i, m in enumerate(usable_models):
        infl[m] = float(np.abs(clf_stack.coef_[:, i * blk:(i + 1) * blk]).sum())
    tot = sum(infl.values()) or 1.0
    infl = {m: v / tot for m, v in infl.items()}
    log.info(f"  --> Stacking Target Acc: {res_stack['accuracy']:.4f} "
             f"(meta-weight share: { {m: round(v, 3) for m, v in infl.items()} })")

    # ── V2 ensemble methods (--enable-v2) ────────────────────────────────────
    res_gated = res_cal = res_stack_l1 = res_lda = None
    gated_preds_arr = cal_preds_arr = stack_l1_preds_arr = lda_preds_arr = None
    infl_l1 = {}
    n_trusted = 0
    n_lda = 0

    if enable_v2:
        # Rarest class in THIS train split -- drives the calibrator choices below.
        train_class_counts = np.bincount(y_tr, minlength=n_classes)
        min_train_class_count = int(train_class_counts[train_class_counts > 0].min())

        # 7. ConfGated: use best single model when confident, ensemble otherwise.
        #    The single best model is used alone when max(prob) >= threshold; the
        #    Top-K ensemble is consulted only on the uncertain tail. This prevents
        #    dilution on the samples where the best model is already confident.
        best_proba = probas_te[best_model_name]
        ensemble_proba = top_k_probas  # reuse Top-K average for uncertain samples

        conf_tuned_acc = None
        if conf_auto:
            oof_ens = np.mean([oof[m] for m in top_models], axis=0)
            conf_threshold, conf_tuned_acc = tune_conf_threshold(
                oof[best_model_name], oof_ens, y_tr)
            log.info(f"  [ConfGated] threshold auto-tuned on TRAIN OOF: "
                     f"{conf_threshold:.4f} (OOF acc {conf_tuned_acc:.4f})")

        max_conf = best_proba.max(axis=1)
        conf_mask = max_conf >= conf_threshold

        gated_preds_arr = np.where(conf_mask,
                                    np.argmax(best_proba, axis=1),
                                    np.argmax(ensemble_proba, axis=1))
        res_gated = evaluate_preds(y_te, gated_preds_arr)
        n_trusted = int(conf_mask.sum())
        log.info(f"  --> ConfGated Acc: {res_gated['accuracy']:.4f} "
                 f"(trusted best on {n_trusted}/{len(y_te)} = {n_trusted/len(y_te):.1%}, "
                 f"ensemble on rest, threshold={conf_threshold:.4f})")

        # The number that decides whether gating can EVER help: on the uncertain
        # subset alone, is the ensemble actually better than the single model? If it
        # is not, no threshold rescues this method and the null result is structural,
        # not a tuning failure. Reported for both branches on both subsets.
        unc_mask = ~conf_mask
        for label, mask in (("confident", conf_mask), ("uncertain", unc_mask)):
            if not mask.any():
                log.info(f"  [ConfGated] {label} subset is empty at this threshold.")
                continue
            acc_b = accuracy_score(y_te[mask], np.argmax(best_proba[mask], axis=1))
            acc_e = accuracy_score(y_te[mask], np.argmax(ensemble_proba[mask], axis=1))
            log.info(f"  [ConfGated] {label:<9} n={int(mask.sum()):>6} | "
                     f"best_single={acc_b:.4f} | topk_ensemble={acc_e:.4f} | "
                     f"ensemble_gain={acc_e - acc_b:+.4f}")

        # 8. CalibratedTopK: probability calibration before averaging. Raw softmax
        #    outputs are poorly calibrated -- a 0.7 from CROMA and a 0.7 from Prithvi
        #    do not mean the same thing -- so a plain mean adds numbers that are not
        #    on a common scale.
        #
        #    Two deliberate settings here, both about attribution and rare classes:
        #      - ensemble=False. The default (True) makes predict_proba average the
        #        CALIBRATION_CV base models, each fitted on a (k-1)/k slice: that is
        #        BAGGING, so any gain could not be attributed to calibration at all.
        #        ensemble=False fits one model on the full train split and calibrates
        #        it from cross-validated predictions, isolating the calibration effect.
        #      - isotonic only when every class has enough samples to shape a monotone
        #        step function. Below ISOTONIC_MIN_PER_CLASS it overfits and emits
        #        exact 0.0 for rare classes, which then drags the average down; Platt
        #        scaling (sigmoid) has two parameters and degrades gracefully.
        cal_method = ("isotonic" if min_train_class_count >= ISOTONIC_MIN_PER_CLASS
                      else "sigmoid")
        cal_cv = min(CALIBRATION_CV, min_train_class_count)
        if cal_cv < 2:
            log.warning(f"  CalibratedTopK skipped: rarest train class has "
                        f"{min_train_class_count} sample(s), too few to cross-validate "
                        "a calibrator.")
        else:
            log.info(f"  [CalibratedTopK] method={cal_method} cv={cal_cv} "
                     f"(rarest train class: {min_train_class_count} samples)")
            try:
                cal_probas_te = {}
                for m in top_models:
                    cal_clf = CalibratedClassifierCV(
                        make_probe(probe_name, seed, n_classes),
                        method=cal_method, cv=cal_cv, ensemble=False,
                    )
                    scaler_cal = StandardScaler()
                    X_train_cal = scaler_cal.fit_transform(X_tr_dict[m])
                    X_test_cal = scaler_cal.transform(X_te_dict[m])
                    cal_clf.fit(X_train_cal, y_tr)
                    cal_probas_te[m] = _full_proba(cal_clf, X_test_cal, n_classes)

                cal_avg = np.mean([cal_probas_te[m] for m in top_models], axis=0)
                cal_preds_arr = np.argmax(cal_avg, axis=1)
                res_cal = evaluate_preds(y_te, cal_preds_arr)
                log.info(f"  --> CalibratedTopK Acc: {res_cal['accuracy']:.4f} "
                         f"(vs uncalibrated TopK {res_top_k['accuracy']:.4f}, "
                         f"delta {res_cal['accuracy'] - res_top_k['accuracy']:+.4f})")
            except Exception as e:
                log.error(f"  CalibratedTopK failed: {e}")

        # 9. Stacking_L1: L1-regularised meta-learner that can zero out weak models.
        #    L2 (default) spreads weight near-uniformly; L1 (Lasso) drives weak-model
        #    coefficients to exactly zero, concentrating weight on CROMA.
        try:
            clf_stack_l1 = make_l1_logreg(STACK_L1_C, seed, STACK_L1_MAX_ITER)
            clf_stack_l1.fit(meta_tr, y_tr)
            # saga is first-order and needs far more epochs than lbfgs, and some folds
            # will not converge at any practical budget: each model's block of columns
            # is a probability vector summing to 1, so the meta-features are exactly
            # collinear and the L1 optimum is not unique -- the optimiser drifts along
            # a flat ridge instead of settling. (Measured: raising the budget from
            # 5000 to 20000 fixed no fold and doubled the runtime.) The ACCURACY is
            # unaffected -- a point on the ridge still predicts the same -- but the
            # per-model meta-weights printed below are then one arbitrary point of
            # many, so surface that in the run log rather than only on stderr.
            n_it = int(np.max(clf_stack_l1.n_iter_))
            if n_it >= STACK_L1_MAX_ITER:
                log.warning(f"  Stacking_L1 did NOT converge ({n_it} iters); its "
                            "meta-weights are not trustworthy for this fold.")
            stack_l1_probas = _full_proba(clf_stack_l1, meta_te, n_classes)
            stack_l1_preds_arr = np.argmax(stack_l1_probas, axis=1)
            res_stack_l1 = evaluate_preds(y_te, stack_l1_preds_arr)

            for i, m in enumerate(usable_models):
                infl_l1[m] = float(np.abs(clf_stack_l1.coef_[:, i * n_classes:(i + 1) * n_classes]).sum())
            tot_l1 = sum(infl_l1.values()) or 1.0
            infl_l1 = {m: v / tot_l1 for m, v in infl_l1.items()}
            n_zero = sum(1 for v in infl_l1.values() if v < 0.01)
            log.info(f"  --> Stacking_L1 Acc: {res_stack_l1['accuracy']:.4f} "
                     f"(meta-weight: { {m: round(v, 3) for m, v in infl_l1.items()} }, "
                     f"{n_zero} model(s) effectively zeroed)")
        except Exception as e:
            log.error(f"  Stacking_L1 failed: {e}")

        # 10. LDA_SVE: supervised dimensionality reduction before classification.
        #     Replaces the unsupervised TruncatedSVD projection (which maximises
        #     variance, not class separation) with LDA (which maximises the ratio of
        #     between-class to within-class scatter), so weak-model noise directions
        #     that carry variance but no label information are dropped.
        #
        #     LDA is fitted on the SVD OUTPUT, not on the raw concatenation. Fitting it
        #     on the ~3800-dim concat means p >> n: the within-class scatter matrix is
        #     rank-deficient, the projection overfits, and solver='svd' must decompose
        #     an (n_train x 3800) matrix -- minutes of CPU and gigabytes of RAM per
        #     fold. The SVD ran already, so reusing its output is both a large speed-up
        #     and a principled regulariser.
        #
        #     n_components is bounded by the classes PRESENT in this train split, not
        #     by n_classes: sklearn rejects n_components > n_present_classes - 1, and a
        #     rare class missing from one fold would otherwise kill the method there.
        n_present = int(len(np.unique(y_tr)))
        n_lda = min(n_present - 1, X_tr_sve.shape[1])
        if n_lda < 1:
            log.warning(f"  LDA_SVE skipped: only {n_present} class(es) in this train split.")
        else:
            try:
                lda = LinearDiscriminantAnalysis(n_components=n_lda)
                X_tr_lda = lda.fit_transform(X_tr_sve, y_tr)
                X_te_lda = lda.transform(X_te_sve)

                clf_lda = LogisticRegression(
                    max_iter=PROBE_MAX_ITER, class_weight="balanced", random_state=seed
                )
                clf_lda.fit(X_tr_lda, y_tr)
                lda_probas = _full_proba(clf_lda, X_te_lda, n_classes)
                lda_preds_arr = np.argmax(lda_probas, axis=1)
                res_lda = evaluate_preds(y_te, lda_preds_arr)
                log.info(f"  --> LDA_SVE Acc: {res_lda['accuracy']:.4f} "
                         f"(dims: {X_tr_concat.shape[1]} concat -> {actual_sve_dim} SVD "
                         f"-> {n_lda} LDA, vs SVE {res_sve['accuracy']:.4f})")
            except Exception as e:
                log.error(f"  LDA_SVE failed: {e}")

    metrics = {
        BEST_SINGLE: indiv_results_te[best_model_name],
        ORACLE_SINGLE: indiv_results_te[oracle_model_name],
        "TopK": res_top_k,
        "Weighted": res_weighted,
        "SVE": res_sve,
        "Stacking": res_stack,
        "stacking_influence": infl,
        "probe": probe_name,
        "source_scores": source_scores,
        "best_single_model": best_model_name,
        "oracle_single_model": oracle_model_name,
        "selection_regret": float(regret),
        "top_k_models": top_models,
        "top_k_effective": int(effective_k),
        "weights": {m: float(w) for m, w in zip(usable_models, weights)},
        "sve_dim_used": actual_sve_dim,
        "sve_explained_variance": evr,
        "usable_models": usable_models,
    }
    # v2 method results (only present when --enable-v2 is active)
    if enable_v2:
        if res_gated is not None:
            metrics["ConfGated"] = {**res_gated,
                                    "conf_threshold": float(conf_threshold),
                                    "conf_auto_tuned": bool(conf_auto),
                                    "conf_oof_accuracy": conf_tuned_acc,
                                    "n_trusted": n_trusted, "n_total": int(len(y_te))}
        if res_cal is not None:
            metrics["CalibratedTopK"] = {**res_cal, "calibration_method": cal_method,
                                         "calibration_cv": int(cal_cv)}
        if res_stack_l1 is not None:
            metrics["Stacking_L1"] = {**res_stack_l1, "stacking_l1_influence": infl_l1}
        if res_lda is not None:
            metrics["LDA_SVE"] = {**res_lda, "lda_dims": n_lda}

    # Per-method (y_true, y_pred) for this fold, used to build pooled confusion
    # matrices. Only methods that actually ran this fold get a key here.
    preds = {
        BEST_SINGLE: (y_te, best_preds),
        ORACLE_SINGLE: (y_te, oracle_preds),
        "TopK": (y_te, top_k_preds),
        "Weighted": (y_te, weighted_preds),
        "SVE": (y_te, pred_sve),
        "Stacking": (y_te, stack_preds),
    }
    if enable_v2:
        if gated_preds_arr is not None:
            preds["ConfGated"] = (y_te, gated_preds_arr)
        if cal_preds_arr is not None:
            preds["CalibratedTopK"] = (y_te, cal_preds_arr)
        if stack_l1_preds_arr is not None:
            preds["Stacking_L1"] = (y_te, stack_l1_preds_arr)
        if lda_preds_arr is not None:
            preds["LDA_SVE"] = (y_te, lda_preds_arr)

    # Add each individual model that survived this fold.
    for m in models:
        if m in indiv_results_te:
            metrics[m] = indiv_results_te[m]
            preds[m] = (y_te, np.argmax(probas_te[m], axis=1))

    return metrics, preds


def pool_fold_predictions(pooled, fold_preds, methods, missing_seen):
    """
    Extends `pooled[m]` with this fold's (y_true, y_pred) for every method present
    in `fold_preds`. Methods missing from this fold (e.g. a model that failed to
    fit) are skipped rather than raising. `missing_seen` is a set used to warn only
    once per method instead of once per fold.
    """
    for m in methods:
        if m in fold_preds:
            pooled[m][0].extend(fold_preds[m][0])
            pooled[m][1].extend(fold_preds[m][1])
        elif m not in missing_seen:
            missing_seen.add(m)
            log.warning(f"  Method/model '{m}' absent from at least one fold -- skipped in pooling.")


def aggregate_cv_results(all_folds_results, methods):
    """
    Mean AND std of accuracy/f1_macro/f1_weighted/kappa across folds, per method,
    plus the fold count each mean is based on. Skips a (fold, method) pair if that
    method is absent from that fold instead of KeyError-ing, and reports NaN for a
    method that never succeeded in any fold.
    """
    metrics = ["accuracy", "f1_macro", "f1_weighted", "kappa"]
    agg = {m: {met: [] for met in metrics} for m in methods}
    for fold, res in all_folds_results.items():
        for m in methods:
            if m not in res:
                continue
            # Guard: skip non-metric entries (source_scores, best_single_model, etc.)
            if not isinstance(res[m], dict) or "accuracy" not in res[m]:
                continue
            for met in metrics:
                agg[m][met].append(res[m][met])
    out = {}
    for m, m_dict in agg.items():
        out[m] = {met: (float(np.mean(vals)) if vals else float("nan"))
                  for met, vals in m_dict.items()}
        out[m].update({f"{met}_std": (float(np.std(vals)) if vals else float("nan"))
                       for met, vals in m_dict.items()})
        out[m]["n_folds"] = len(m_dict["accuracy"])
    return out


def paired_fusion_stats(all_folds_results, metric="accuracy", fusion_methods=None):
    """
    Per-fold paired comparison of each fusion method against the honest Best_Single
    baseline: mean delta, std, win/tie/loss counts, and a paired t-test p-value.

    Only folds where BOTH methods ran are used. With ~5 folds per CV type these
    tests are underpowered by construction, so the win/loss count and mean delta
    are the honest headline -- the p-value is reported for completeness, not as a
    significance claim.
    """
    out = {}
    for method in (fusion_methods if fusion_methods is not None else FUSION_METHODS):
        deltas, fold_names = [], []
        for fold, res in all_folds_results.items():
            if not (isinstance(res.get(method), dict) and isinstance(res.get(BEST_SINGLE), dict)):
                continue
            deltas.append(res[method][metric] - res[BEST_SINGLE][metric])
            fold_names.append(fold)
        if not deltas:
            out[method] = {"n_folds": 0}
            continue
        d = np.array(deltas)
        entry = {
            "n_folds": int(len(d)),
            "per_fold_delta": {f: float(v) for f, v in zip(fold_names, d)},
            "mean_delta": float(d.mean()),
            "std_delta": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "wins": int((d > 0).sum()),
            "ties": int((d == 0).sum()),
            "losses": int((d < 0).sum()),
        }
        # A paired t-test on (method, best_single) is exactly a one-sample t-test on
        # their per-fold differences against 0 -- doing it that way keeps the pairing
        # explicit and avoids re-deriving the two aligned vectors from the dict.
        # Needs >=2 folds and non-zero variance.
        if len(d) > 1 and d.std(ddof=1) > 0:
            t_stat, p_val = sp_stats.ttest_1samp(d, 0.0)
            entry["t_stat"] = float(t_stat)
            entry["p_value_paired_t"] = float(p_val)
        out[method] = entry
    return out


def print_master_table(agg_data, cv_type, methods):
    """Print the final side-by-side comparison table with the 60% discard verdict (checklist #18/#19)."""
    log.info("\n" + "=" * 110)
    log.info(f"{cv_type.upper()} MASTER SUMMARY TABLE (mean +/- std across folds)")
    log.info("=" * 110)
    # Field width fits the longest v2 method name ("CalibratedTopK", 14 chars).
    log.info(f"| {'Method':<15} | Folds | Target Acc       | Macro F1         | Weighted F1 | Kappa  | Verdict |")
    log.info(f"|{'-'*17}|-------|------------------|------------------|-------------|--------|---------|")
    for m in methods:
        d = agg_data[m]
        if np.isnan(d["accuracy"]):
            log.info(f"| {m:<15} | {0:>5} | {'N/A':>16} | {'N/A':>16} | {'N/A':>11} | {'N/A':>6} | NO DATA |")
            continue
        verdict = "SUCCESS" if d["accuracy"] >= DISCARD_THRESHOLD else "FAILED"
        acc = f"{d['accuracy']:.2%} +/- {d['accuracy_std']:.2%}"
        f1m = f"{d['f1_macro']:.2%} +/- {d['f1_macro_std']:.2%}"
        log.info(
            f"| {m:<15} | {d['n_folds']:>5} | {acc:>16} | {f1m:>16} | "
            f"{d['f1_weighted']:11.2%} | {d['kappa']:6.3f} | {verdict:<7} |"
        )
    log.info("=" * 110)


def print_fusion_stats(stats_data, cv_type):
    """Print the paired fusion-vs-best-single comparison used to justify ensemble claims."""
    log.info(f"\n{cv_type.upper()} FUSION vs BEST_SINGLE (paired, per fold, accuracy)")
    log.info("-" * 100)
    log.info(f"| {'Method':<15} | Folds | Mean Delta | Std Delta | Win/Tie/Loss | Paired t p-value |")
    log.info(f"|{'-'*17}|-------|------------|-----------|--------------|------------------|")
    for method, s in stats_data.items():
        if not s.get("n_folds"):
            log.info(f"| {method:<15} | {0:>5} | {'N/A':>10} | {'N/A':>9} | {'N/A':>12} | {'N/A':>16} |")
            continue
        p = s.get("p_value_paired_t")
        p_str = f"{p:.4f}" if p is not None else "n/a"
        wtl = f"{s['wins']}/{s['ties']}/{s['losses']}"
        log.info(f"| {method:<15} | {s['n_folds']:>5} | {s['mean_delta']:+10.2%} | "
                 f"{s['std_delta']:9.2%} | {wtl:>12} | {p_str:>16} |")
    log.info("-" * 100)
    log.info("NOTE: with ~5 folds these tests are underpowered; read win/loss and mean delta, "
             "not the p-value, as the primary evidence.")


def save_confusion_matrices(pooled_preds, cv_type, class_names, run_id):
    """
    One pooled confusion matrix per method for this CV type (checklist #17).
    `labels=` is passed explicitly so a class entirely absent from one pooled split
    cannot shrink the matrix below len(class_names) and break tick-label alignment.
    """
    n_classes = len(class_names) if class_names is not None else None
    label_ids = np.arange(n_classes) if n_classes else None

    for method, (y_true_all, y_pred_all) in pooled_preds.items():
        if len(y_true_all) == 0:
            log.warning(f"No pooled predictions for '{method}' in {cv_type} CV -- skipping its confusion matrix.")
            continue
        cm = confusion_matrix(y_true_all, y_pred_all, labels=label_ids)
        labels = class_names if class_names is not None else sorted(set(y_true_all) | set(y_pred_all))
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
        plt.title(f"{cv_type} CV -- {method} (pooled across folds)")
        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.tight_layout()
        plot_path = config.PLOTS_DIR / f"cm_{method}_{cv_type}_{run_id}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()  # checklist #28
        log.info(f"Saved confusion matrix to {plot_path}")


def per_class_report(pooled_preds, class_names):
    """classification_report per method, for the JSON output (checklist #16 per-class F1).
    `labels=` passed explicitly for the same reason as save_confusion_matrices."""
    n_classes = len(class_names) if class_names is not None else None
    label_ids = np.arange(n_classes) if n_classes else None

    out = {}
    for method, (y_true_all, y_pred_all) in pooled_preds.items():
        if len(y_true_all) == 0:
            out[method] = {}
            continue
        out[method] = classification_report(
            y_true_all, y_pred_all, labels=label_ids, target_names=class_names,
            zero_division=0, output_dict=True,
        )
    return out


def print_per_class_summary(per_class_data, methods, cv_type, class_names):
    """Prints a console-friendly summary of the per-class F1 scores."""
    if class_names is None:
        return
    log.info(f"\n{cv_type.upper()} PER-CLASS F1 SCORE SUMMARY")
    log.info("-" * 95)
    header = f"| {'Method':<15} | " + " | ".join([f"{c[:7]:>7}" for c in class_names]) + " |"
    log.info(header)
    log.info("-" * len(header))

    for m in methods:
        if not per_class_data.get(m):
            log.info(f"| {m:<15} | {'(no data)':>{max(len(header) - 21, 9)}} |")
            continue
        row = f"| {m:<15} | "
        for c in class_names:
            val = per_class_data[m].get(c, {}).get('f1-score', 0.0)
            row += f"{val:7.2%} | "
        log.info(row)
    log.info("-" * len(header))


def write_markdown_table(path, exp_suffix, models, agg_temporal, agg_spatial,
                         stats_temporal, stats_spatial, methods, header_lines=None):
    """
    Emit a paste-ready markdown summary next to the other results_tables/ files, so
    the numbers can go straight into the abstract / supervisor doc without
    re-parsing the JSON.

    `header_lines` carries the run's dataset/protocol context (which dataset, how
    spatial folds were grouped, whether a temporal protocol exists at all). Without
    it a Rabi table and a DACIA table are indistinguishable once pasted, which is
    exactly how the abstract ended up mixing two protocols on 2026-08-03.
    """
    lines = [f"# FM Ensemble Fusion Results ({exp_suffix})", "",
             f"Models: {', '.join(models)}", ""]
    if header_lines:
        lines += header_lines + [""]
    for cv_type, agg in [("Temporal (leave-one-year-out)", agg_temporal),
                         ("Spatial (GroupKFold)", agg_spatial)]:
        lines += [f"## {cv_type}", "",
                  "| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |",
                  "|---|---:|---:|---:|---:|:---|"]
        for m in methods:
            d = agg[m]
            if np.isnan(d["accuracy"]):
                lines.append(f"| **{m}** | 0 | N/A | N/A | N/A | NO DATA |")
                continue
            verdict = "SUCCESS" if d["accuracy"] >= DISCARD_THRESHOLD else "FAILED"
            lines.append(
                f"| **{m}** | {d['n_folds']} | {d['accuracy']:.2%} ± {d['accuracy_std']:.2%} "
                f"| {d['f1_macro']:.2%} ± {d['f1_macro_std']:.2%} | {d['kappa']:.3f} | {verdict} |"
            )
        lines.append("")

    for cv_type, st in [("Temporal", stats_temporal), ("Spatial", stats_spatial)]:
        lines += [f"## {cv_type}: fusion vs honest Best_Single (paired per fold, accuracy)", "",
                  "| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |",
                  "|---|---:|---:|---:|:---:|---:|"]
        for method, s in st.items():
            if not s.get("n_folds"):
                lines.append(f"| **{method}** | 0 | N/A | N/A | N/A | N/A |")
                continue
            p = s.get("p_value_paired_t")
            p_str = f"{p:.4f}" if p is not None else "n/a"
            lines.append(
                f"| **{method}** | {s['n_folds']} | {s['mean_delta']:+.2%} | {s['std_delta']:.2%} "
                f"| {s['wins']}/{s['ties']}/{s['losses']} | {p_str} |"
            )
        lines.append("")

    lines += ["> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.",
              "> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the",
              "> two is the selection regret of the honest rule.",
              "> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"Saved markdown summary to {path}")


# Which metadata file supplies the spatial GroupKFold group key.
# Set from --spatial-group in main(); "patch_id" preserves the historical behaviour.
#
# WHY THIS IS SELECTABLE (2026-08-04):
#   metadata_patch_ids.npy comes from parts[4] of the filename
#   (S2_patch_20200218_101_1.tif), which 12b_extract_metadata.py documents as a
#   "geographic group". It is not one - parts[3] is the crop code and parts[4] is a
#   running index within a (date, crop) group. Measured: 52 distinct patch_ids
#   against 116 distinct GeoTIFF centroids, with 89 of those 116 centroids
#   appearing under more than one patch_id. Under GroupKFold(groups=patch_ids),
#   76.8-92.2% of test rows per fold sit on a field that is also in the training
#   fold, so the "spatial" protocol measures same-field recall.
#   "centroid" uses metadata_centroid_ids.npy from 12c_extract_centroid_metadata.py,
#   which groups by the true GeoTIFF centroid.
SPATIAL_GROUP_KEY = "patch_id"

_GROUP_FILES = {
    "patch_id": "metadata_patch_ids.npy",
    "centroid": "metadata_centroid_ids.npy",
}


def load_metadata_aligned(model_id, n_rows):
    """
    Load years / group IDs and align them to the present-class-filtered embeddings.

    The second return value is the spatial GroupKFold group key, selected by
    SPATIAL_GROUP_KEY (see the note above). It is still called `patch_ids`
    downstream so the change stays confined to this loader.

    `load_embeddings_filtered` drops rows whose label is not in PRESENT_CLASS_INDICES,
    but metadata_years.npy / metadata_patch_ids.npy are saved for the UNFILTERED
    row set. The same present-class mask must therefore be reconstructed from the
    RAW label files and applied to the metadata, or every downstream boolean mask
    is computed against the wrong rows.

    Previously a length mismatch here was swallowed silently, leaving the metadata
    unfiltered and producing either an IndexError deep in the CV loop or -- worse --
    silently wrong fold membership. It now raises with an explicit message.

    Returns: (years, patch_ids) both of length n_rows.
    """
    emb_dir = config.EMBEDDINGS_DIR
    years = np.load(emb_dir / "metadata_years.npy")

    # Pre-2026-08-04 line - always used the non-geographic patch_id grouping:
    #patch_ids = np.load(emb_dir / "metadata_patch_ids.npy")
    group_file = _GROUP_FILES[SPATIAL_GROUP_KEY]
    group_path = emb_dir / group_file
    if not group_path.exists():
        raise RuntimeError(
            f"Spatial group file {group_path} not found for --spatial-group "
            f"{SPATIAL_GROUP_KEY}. Generate it with "
            f"'python 12c_extract_centroid_metadata.py'."
        )
    patch_ids = np.load(group_path)

    if not getattr(config, "FILTER_TO_PRESENT_CLASSES", False):
        if len(years) != n_rows:
            raise RuntimeError(
                f"Metadata length {len(years)} != embedding rows {n_rows} for '{model_id}'. "
                "Regenerate metadata_years.npy / metadata_patch_ids.npy alongside the embeddings."
            )
        return years, patch_ids

    # Rebuild the present-class mask from the RAW (unfiltered) label files.
    mdl_dir = emb_dir / model_id
    y_tr_raw = y_te_raw = None
    for cand_tr, cand_te in [
        (mdl_dir / f"{model_id}_train_labels_y.npy", mdl_dir / f"{model_id}_test_labels_y.npy"),
        (mdl_dir / "train_labels_y.npy", mdl_dir / "test_labels_y.npy"),
        (emb_dir / f"{model_id}_train_labels_y.npy", emb_dir / f"{model_id}_test_labels_y.npy"),
        (emb_dir / "train_labels_y.npy", emb_dir / "test_labels_y.npy"),
    ]:
        if cand_tr.exists() and cand_te.exists():
            y_tr_raw = np.load(cand_tr)
            y_te_raw = np.load(cand_te)
            break
    if y_tr_raw is None:
        raise RuntimeError(
            f"FILTER_TO_PRESENT_CLASSES is on but no raw label files were found for '{model_id}'. "
            "Cannot align metadata to the filtered embeddings."
        )

    all_mask = np.concatenate([
        np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES),
        np.isin(y_te_raw, config.PRESENT_CLASS_INDICES),
    ], axis=0)

    if len(years) != len(all_mask):
        raise RuntimeError(
            f"Metadata length {len(years)} != raw label count {len(all_mask)} for '{model_id}'. "
            "metadata_years.npy must cover the same unfiltered rows as the label files."
        )
    years, patch_ids = years[all_mask], patch_ids[all_mask]

    if len(years) != n_rows:
        raise RuntimeError(
            f"Filtered metadata length {len(years)} != filtered embedding rows {n_rows} "
            f"for '{model_id}'."
        )
    return years, patch_ids


def load_dacia_dataset(model_ids):
    """
    DACIA5 loading path, unchanged from the pre-2026-08-04 behaviour.

    Returns: (X_all_dict, y_all, class_names, years, groups, loaded_models,
              reference_model). `years` is a real year vector, so the caller runs
              the temporal protocol.
    """
    X_all_dict, loaded_models = {}, []
    years = groups = y_all = class_names = reference_model = None

    for model_id in model_ids:
        log.info(f"Loading {model_id}...")
        try:
            X_tr, y_tr, X_te, y_te, cnames = load_embeddings_filtered(model_id)
            X_all = np.concatenate([X_tr, X_te], axis=0)
            y_model = np.concatenate([y_tr, y_te], axis=0)

            if y_all is None:
                y_all = y_model
                class_names = cnames
                reference_model = model_id
                years, groups = load_metadata_aligned(model_id, len(y_all))
                log.info(f"  Reference model '{model_id}': {len(y_all)} rows, "
                         f"dim={X_all.shape[1]}, metadata aligned.")
            else:
                # Late/early fusion both index models row-by-row, so every model must
                # describe the SAME patches in the SAME order. Report the two failure
                # modes distinctly instead of one opaque "mismatch".
                if len(y_model) != len(y_all):
                    raise ValueError(
                        f"row count {len(y_model)} != reference '{reference_model}' "
                        f"row count {len(y_all)} -- embeddings are not row-aligned, so "
                        "fusion would combine different patches. Re-extract this model."
                    )
                if not np.array_equal(y_all, y_model):
                    raise ValueError(
                        f"label vector differs from reference '{reference_model}' at "
                        f"{int((y_all != y_model).sum())} position(s) despite matching row count."
                    )

            X_all_dict[model_id] = X_all
            loaded_models.append(model_id)

        except Exception as e:
            log.error(f"Failed to load {model_id}, dropping it from the ensemble: {e}")

    return X_all_dict, y_all, class_names, years, groups, loaded_models, reference_model


def load_rabi_dataset(model_ids, n_blocks, seed, use_clean_index):
    """
    Rabi (UP India, Nov 2023 - Mar 2024) loading path.

    Differences from DACIA, all forced by the dataset rather than chosen:
      - One aligned split, so there is nothing to concatenate.
      - `years` is returned as None. Rabi is a single season; leave-one-year-out CV
        is not merely skipped for convenience, it is undefined. config records this
        as RABI_HAS_TEMPORAL_SPLIT = False.
      - Spatial groups are KMeans blocks over the lon/lat centroids, because all
        24,501 centroids are distinct and the shapefile has no district field.

    `use_clean_index` restricts to metadata_index_all_clean.npy (20,803 rows finite
    in EVERY model). Needed only when a NaN-bearing model such as gse is in the
    roster; otherwise it would cost the other models 15% of their data for nothing.

    Returns the same 7-tuple as load_dacia_dataset.
    """
    restrict_idx = None
    if use_clean_index:
        clean_path = Path(config.EMBEDDINGS_DIR) / config.RABI_META_CLEAN_IDX
        restrict_idx = np.load(clean_path)
        log.info(f"Restricting to the all-clean index ({len(restrict_idx)} rows) from "
                 f"{clean_path.name} -- required because a NaN-bearing model is in the roster.")

    X_all_dict, loaded_models = {}, []
    y_all = class_names = reference_model = None

    for model_id in model_ids:
        log.info(f"Loading {model_id}...")
        try:
            X, y_model, cnames = rabi_data.load_rabi_embeddings(
                model_id, config, restrict_idx=restrict_idx
            )
            if y_all is None:
                y_all, class_names, reference_model = y_model, cnames, model_id
                log.info(f"  Reference model '{model_id}': {len(y_all)} rows, dim={X.shape[1]}.")
            elif not np.array_equal(y_all, y_model):
                # rabi_data already raises on a row-count or per-model label mismatch,
                # so reaching here means the aligned index itself is inconsistent.
                raise ValueError(
                    f"label vector differs from reference '{reference_model}' at "
                    f"{int((y_all != y_model).sum())} position(s). Re-run build_aligned_index.py."
                )
            X_all_dict[model_id] = X
            loaded_models.append(model_id)
        except Exception as e:
            log.error(f"Failed to load {model_id}, dropping it from the ensemble: {e}")

    if not loaded_models:
        return X_all_dict, y_all, class_names, None, None, loaded_models, reference_model

    coords = rabi_data.load_rabi_coords(config, restrict_idx=restrict_idx)
    if len(coords) != len(y_all):
        raise RuntimeError(
            f"Rabi coords length {len(coords)} != label length {len(y_all)} after filtering."
        )
    groups = rabi_data.spatial_blocks(coords, n_blocks=n_blocks, seed=seed,
                                      cache_dir=config.EMBEDDINGS_DIR,
                                      cache_tag="clean" if use_clean_index else "core")
    log.info(f"Spatial grouping: KMeans over lon/lat centroids, "
             f"{len(np.unique(groups))} blocks requested {n_blocks}.")
    for row in rabi_data.describe_blocks(coords, groups):
        log.info(f"  block {row['block']:>2} | n={row['n']:>6} | "
                 f"centre ({row['lon']}, {row['lat']}) | extent {row['extent_km']} km")

    return X_all_dict, y_all, class_names, None, groups, loaded_models, reference_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["dacia", "rabi"], default=None,
                        help="Which dataset to run. Replaces the ACTIVE_DATASET "
                             "environment variable (which still works if omitted). "
                             "Consumed before config_v4 is imported -- see "
                             "_preparse_dataset().")
    parser.add_argument("--models", nargs="+", type=str,
                        default=["prithvi", "croma", "dofa", "universat"])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--sve-dim", type=int, default=128,
                        help="Number of singular components for SVE early fusion")
    parser.add_argument("--weight-temp", type=float, default=0.02,
                        help="Softmax temperature for Weighted fusion. Lower = sharper "
                             "(more weight on the best source-scoring model). 0.02 gives a "
                             "meaningful spread for accuracies in the 0.3-0.9 range.")
    parser.add_argument("--probe", type=str, default="mlp",
                        choices=["logreg", "mlp", "xgboost", "torchmlp"],
                        help="Classification head on frozen embeddings, applied identically "
                             "to every model. Default 'mlp': a linear probe understates "
                             "non-linearly-encoded backbones badly on DACIA5 (Prithvi 48.0%% "
                             "logreg vs 70.9%% xgboost), which inflates the apparent "
                             "competence spread the ensemble result depends on.")
    parser.add_argument("--exp-name", type=str, default="fm_ensemble")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--spatial-group", type=str, default="patch_id",
                        choices=["patch_id", "centroid"],
                        help="Group key for the spatial GroupKFold. 'patch_id' (default) "
                             "reproduces every result produced before 2026-08-04, but the "
                             "key is not geographic and leaks 77-92%% of test rows' fields "
                             "into the training fold. 'centroid' groups by the true GeoTIFF "
                             "centroid and requires metadata_centroid_ids.npy from "
                             "12c_extract_centroid_metadata.py. Ignored on Rabi, which "
                             "always groups by KMeans blocks over lon/lat.")
    parser.add_argument("--n-spatial-blocks", type=int, default=20,
                        help="Rabi only. Number of KMeans geographic blocks used as the "
                             "GroupKFold group key. All 24,501 Rabi centroids are distinct "
                             "and there is no district field, so folds must hold out whole "
                             "regions; 20 blocks means ~4 contiguous regions per fold. "
                             "A larger number makes the protocol easier (test fields sit "
                             "closer to training fields) and the accuracies higher.")
    parser.add_argument("--rabi-top-classes", type=int, default=None,
                        help="Rabi only. Restrict to the N most frequent classes. Default "
                             "(unset) keeps all 10 that pass the >=100-sample filter, which "
                             "is the headline configuration. Use --rabi-top-classes 8 as a "
                             "ROBUSTNESS CHECK that the fusion conclusion does not depend on "
                             "class count. Note this does NOT make Rabi comparable to DACIA's "
                             "8 classes - the two share only Wheat, so matching the count is "
                             "cosmetic; the handicap claim is a within-dataset relationship "
                             "and is unaffected by class count either way.")
    parser.add_argument("--save-preds", action="store_true",
                        help="Dump pooled per-method predictions to "
                             "results_json/ensemble_preds_{exp}_{RUN_ID}.npz. Required by "
                             "18b_ensemble_handicap_analysis.py for the error-co-occurrence "
                             "diagnostic, which cannot be recovered from the metrics JSON.")
    parser.add_argument("--rabi-clean-index", action="store_true",
                        help="Rabi only. Restrict to metadata_index_all_clean.npy (20,803 "
                             "rows finite in every model). Required when a NaN-bearing "
                             "model such as gse is in --models; otherwise leave off so the "
                             "other models keep all 23,910 filtered rows.")
    parser.add_argument("--enable-v2", action="store_true",
                        help="Enable v2 ensemble methods: ConfGated (confidence-gated "
                             "routing), CalibratedTopK (isotonic calibration before "
                             "averaging), Stacking_L1 (L1-regularised sparse meta-learner), "
                             "LDA_SVE (supervised early fusion via LDA). Off by default "
                             "for backward compatibility.")
    parser.add_argument("--conf-threshold", type=float, default=0.85,
                        help="ConfGated confidence threshold. Best single model is used "
                             "alone when max(prob) >= this value; the ensemble is consulted "
                             "only below it. Default 0.85. Ignored when --conf-auto is set.")
    parser.add_argument("--conf-auto", action="store_true",
                        help="Tune the ConfGated threshold per fold on the TRAIN out-of-fold "
                             "probabilities instead of using the fixed --conf-threshold. "
                             "Costs nothing (the OOF matrices already exist) and leaks "
                             "nothing (no test label is involved). Recommended: an "
                             "uncalibrated MLP softmax is overconfident, so a fixed 0.85 "
                             "tends to route nearly every sample to the single model, which "
                             "makes ConfGated an expensive copy of Best_Single.")
    args = parser.parse_args()

    global SPATIAL_GROUP_KEY
    SPATIAL_GROUP_KEY = args.spatial_group

    set_seed(args.seed)  # checklist #7

    start_time = time.time()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"{args.exp_name}_{timestamp}"
    setup_logging(exp_suffix, timestamp)

    dataset = getattr(config, "ACTIVE_DATASET", "dacia")

    # Fail loudly if the pre-parse did not take effect, rather than running the WRONG
    # dataset under the right --exp-name.
    if args.dataset is not None and dataset != args.dataset:
        sys.exit(f"--dataset={args.dataset} but config_v4 resolved ACTIVE_DATASET="
                 f"{dataset!r}. config_v4 was imported before the flag was applied.")

    log.info(f"Starting Ensemble CV: {exp_suffix}")
    log.info(f"Dataset: {dataset} | Embeddings dir: {config.EMBEDDINGS_DIR}")
    log.info(f"Models requested: {args.models}")
    log.info(f"Probe: {args.probe} | Top-K: {args.top_k} | SVE dims: {args.sve_dim} | Weight temp: {args.weight_temp} "
             f"| Seed: {args.seed} | Inner CV folds: {INNER_CV_FOLDS}")
    if args.enable_v2:
        gate = ("auto-tuned per fold on TRAIN OOF" if args.conf_auto
                else f"fixed {args.conf_threshold}")
        log.info(f"V2 methods ENABLED: {V2_METHOD_NAMES} | ConfGated threshold: {gate} "
                 f"| calibration cv: {CALIBRATION_CV} "
                 f"(isotonic only when the rarest train class has "
                 f">= {ISOTONIC_MIN_PER_CLASS} samples, else Platt/sigmoid)")
    if dataset == "rabi":
        # Applied before any embeddings are loaded, since it changes the class filter
        # that load_rabi_embeddings() and load_rabi_coords() both apply.
        rabi_data.TOP_N_CLASSES = args.rabi_top_classes
        log.info(f"Spatial group key: kmeans_blocks (k={args.n_spatial_blocks}) | "
                 f"clean index: {args.rabi_clean_index} | "
                 f"top-N classes: {args.rabi_top_classes or 'all (10)'}")
        log.info("Temporal CV is UNDEFINED on Rabi (single season Nov 2023 - Mar 2024) "
                 "and will be skipped -- see RABI_HAS_TEMPORAL_SPLIT in config_v4.py.")
    else:
        log.info(f"Spatial group key: {SPATIAL_GROUP_KEY} ({_GROUP_FILES[SPATIAL_GROUP_KEY]})")

    # 1. Load data for all requested models. Drop any model that fails to load
    #    (checklist #27) instead of aborting the whole run, provided >=2 remain.
    if dataset == "rabi":
        (X_all_dict, y_all, class_names, years, patch_ids,
         loaded_models, reference_model) = load_rabi_dataset(
            args.models, args.n_spatial_blocks, args.seed, args.rabi_clean_index)
    else:
        (X_all_dict, y_all, class_names, years, patch_ids,
         loaded_models, reference_model) = load_dacia_dataset(args.models)

    if len(loaded_models) < 2:
        log.error(f"Only {len(loaded_models)} model(s) loaded successfully -- "
                  "need at least 2 to ensemble. Aborting.")
        sys.exit(1)
    if len(loaded_models) < len(args.models):
        log.warning(f"Proceeding with {loaded_models} (dropped: {set(args.models) - set(loaded_models)})")
    models = loaded_models
    n_classes = len(class_names)

    # checklist #6: log data shape / class inventory before any training
    log.info(f"Models used: {models}")
    log.info(f"Total samples: {len(y_all)} | Classes: {n_classes} | Class names: {class_names}")
    log.info(f"Class distribution: {dict(zip(class_names, np.bincount(y_all, minlength=n_classes).tolist()))}")
    log.info(f"Embedding dims: { {m: int(X_all_dict[m].shape[1]) for m in models} }")

    # Methods shown in the master tables: each individual model + the ensembles.
    methods = models + ENSEMBLE_METHOD_NAMES
    all_fusion = list(FUSION_METHODS)
    if args.enable_v2:
        methods += V2_METHOD_NAMES
        all_fusion += V2_FUSION_METHODS

    # 2. TEMPORAL CV
    #    Skipped entirely when the dataset has no second year to hold out. This is
    #    a property of Rabi (one season, Nov 2023 - Mar 2024), not a runtime failure,
    #    so it is announced rather than logged as an error, and every downstream
    #    aggregation is fed an empty result dict (which already reports "NO DATA").
    temporal_results = {}
    temporal_pooled = {m: [[], []] for m in methods}  # method -> [y_true_all, y_pred_all]
    temporal_missing = set()
    has_temporal = years is not None

    if not has_temporal:
        log.info("\n" + "#" * 50 + "\n## TEMPORAL CV SKIPPED\n" + "#" * 50)
        log.info(f"Dataset '{dataset}' has a single season, so leave-one-year-out CV is "
                 "undefined -- there is no second year to hold out. All temporal rows in "
                 "the tables below will read NO DATA. Spatial CV is the only protocol here.")
    else:
        log.info("\n" + "#" * 50 + "\n## STARTING TEMPORAL CV\n" + "#" * 50)
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        log.info(f"Years available: {unique_years}")
        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask = (years == test_year)
            if test_mask.sum() < MIN_TEST_FOLD_SIZE:
                log.warning(f"Skipping year {test_year}: only {test_mask.sum()} test samples "
                            f"(< {MIN_TEST_FOLD_SIZE})")
                continue

            X_tr_dict = {m: X_all_dict[m][train_mask] for m in models}
            X_te_dict = {m: X_all_dict[m][test_mask] for m in models}
            y_tr_f = y_all[train_mask]
            y_te_f = y_all[test_mask]

            try:
                metrics, preds = run_cv_fold(
                    f"Temporal_Year_{test_year}", X_tr_dict, y_tr_f, X_te_dict, y_te_f,
                    models, args.top_k, args.sve_dim, args.seed, n_classes, args.weight_temp,
                    args.probe, enable_v2=args.enable_v2, conf_threshold=args.conf_threshold,
                    conf_auto=args.conf_auto,
                )
            except Exception as e:
                log.error(f"Temporal fold Year_{test_year} failed entirely, skipping: {e}")
                continue

            temporal_results[f"Year_{test_year}"] = metrics
            pool_fold_predictions(temporal_pooled, preds, methods, temporal_missing)

    agg_temporal = aggregate_cv_results(temporal_results, methods)
    stats_temporal = paired_fusion_stats(temporal_results, fusion_methods=all_fusion)
    print_master_table(agg_temporal, "Temporal", methods)
    print_fusion_stats(stats_temporal, "Temporal")
    temporal_pooled = {m: (np.array(v[0]), np.array(v[1])) for m, v in temporal_pooled.items()}
    if has_temporal:
        save_confusion_matrices(temporal_pooled, "Temporal", class_names, timestamp)
    temporal_per_class = per_class_report(temporal_pooled, class_names)
    if has_temporal:
        print_per_class_summary(temporal_per_class, methods, "Temporal", class_names)

    # 3. SPATIAL CV
    log.info("\n" + "#" * 50 + "\n## STARTING SPATIAL CV\n" + "#" * 50)
    spatial_results = {}
    spatial_pooled = {m: [[], []] for m in methods}
    spatial_missing = set()
    group_label = "kmeans block" if dataset == "rabi" else SPATIAL_GROUP_KEY
    valid_mask = (patch_ids != -1)
    y_valid = y_all[valid_mask]
    p_valid = patch_ids[valid_mask]
    n_groups = len(np.unique(p_valid))
    log.info(f"Spatial CV: {valid_mask.sum()} rows with a known {group_label}, "
             f"{n_groups} unique groups.")

    if valid_mask.sum() < MIN_TEST_FOLD_SIZE or n_groups < N_SPATIAL_FOLDS:
        log.error(f"Spatial CV skipped: need >= {MIN_TEST_FOLD_SIZE} rows and "
                  f">= {N_SPATIAL_FOLDS} {group_label} groups, got {valid_mask.sum()} rows / "
                  f"{n_groups} groups.")
    else:
        # GroupKFold guarantees no patch appears in both train and test (checklist #24).
        gkf = GroupKFold(n_splits=N_SPATIAL_FOLDS)
        X_valid_dict = {m: X_all_dict[m][valid_mask] for m in models}
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(y_valid, y_valid, groups=p_valid)):
            X_tr_dict = {m: X_valid_dict[m][tr_idx] for m in models}
            X_te_dict = {m: X_valid_dict[m][te_idx] for m in models}

            try:
                metrics, preds = run_cv_fold(
                    f"Spatial_Fold_{fold}", X_tr_dict, y_valid[tr_idx],
                    X_te_dict, y_valid[te_idx],
                    models, args.top_k, args.sve_dim, args.seed, n_classes,
                    args.weight_temp, args.probe,
                    enable_v2=args.enable_v2, conf_threshold=args.conf_threshold,
                    conf_auto=args.conf_auto,
                )
            except Exception as e:
                log.error(f"Spatial fold {fold} failed entirely, skipping: {e}")
                continue

            spatial_results[f"Fold_{fold}"] = metrics
            pool_fold_predictions(spatial_pooled, preds, methods, spatial_missing)

    agg_spatial = aggregate_cv_results(spatial_results, methods)
    stats_spatial = paired_fusion_stats(spatial_results, fusion_methods=all_fusion)
    print_master_table(agg_spatial, "Spatial", methods)
    print_fusion_stats(stats_spatial, "Spatial")
    spatial_pooled = {m: (np.array(v[0]), np.array(v[1])) for m, v in spatial_pooled.items()}
    save_confusion_matrices(spatial_pooled, "Spatial", class_names, timestamp)
    spatial_per_class = per_class_report(spatial_pooled, class_names)
    print_per_class_summary(spatial_per_class, methods, "Spatial", class_names)

    # 4. Save results (checklist #13)
    master_results = {
        "run_id": timestamp,
        "dataset": dataset,
        "embeddings_dir": str(config.EMBEDDINGS_DIR),
        "has_temporal_protocol": bool(has_temporal),
        "spatial_group_key": ("kmeans_blocks" if dataset == "rabi" else SPATIAL_GROUP_KEY),
        "n_spatial_blocks": (args.n_spatial_blocks if dataset == "rabi" else None),
        "rabi_clean_index": (bool(args.rabi_clean_index) if dataset == "rabi" else None),
        "rabi_top_classes": (args.rabi_top_classes if dataset == "rabi" else None),
        "n_samples": int(len(y_all)),
        "models_requested": args.models,
        "models_used": models,
        "reference_model": reference_model,
        "n_classes": n_classes,
        "class_names": class_names,
        "seed": args.seed,
        "top_k": args.top_k,
        "sve_dim": args.sve_dim,
        "weight_temp": args.weight_temp,
        "probe": args.probe,
        "discard_threshold": DISCARD_THRESHOLD,
        "inner_cv_folds": INNER_CV_FOLDS,
        "enable_v2": bool(args.enable_v2),
        "v2_methods": (V2_METHOD_NAMES if args.enable_v2 else []),
        "conf_threshold": (args.conf_threshold if args.enable_v2 else None),
        "conf_auto": (bool(args.conf_auto) if args.enable_v2 else None),
        "calibration_cv": (CALIBRATION_CV if args.enable_v2 else None),
        "isotonic_min_per_class": (ISOTONIC_MIN_PER_CLASS if args.enable_v2 else None),
        "temporal": temporal_results,
        "temporal_agg": agg_temporal,
        "temporal_fusion_stats": stats_temporal,
        "temporal_per_class": temporal_per_class,
        "spatial": spatial_results,
        "spatial_agg": agg_spatial,
        "spatial_fusion_stats": stats_spatial,
        "spatial_per_class": spatial_per_class,
    }

    out_json = config.RESULTS_JSON_DIR / f"ensemble_results_{exp_suffix}.json"

    def _sanitize(obj):
        """Replace NaN with None and numpy scalars with python types so json.dump
        produces valid JSON ('null', not the non-standard 'NaN')."""
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            obj = float(obj)
        if isinstance(obj, float) and np.isnan(obj):
            return None
        if isinstance(obj, np.ndarray):
            return _sanitize(obj.tolist())
        if isinstance(obj, dict):
            return {str(k): _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize(v) for v in obj]
        return obj

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_sanitize(master_results), f, indent=2)
    log.info(f"\nSaved ensemble results to {out_json}")

    # 4b. Pooled per-method predictions, for the diagnostics in
    #     18b_ensemble_handicap_analysis.py. The ambiguity/handicap decomposition
    #     runs off the per-fold accuracies already in the JSON, but ERROR
    #     CO-OCCURRENCE ("do the models make the same mistakes?", the question CKA
    #     cannot answer because it never sees labels) needs the actual predictions.
    #     Recomputing them means re-running every fit, so they are dumped here.
    if args.save_preds:
        preds_path = config.RESULTS_JSON_DIR / f"ensemble_preds_{exp_suffix}.npz"
        payload = {}
        for cv_name, pooled in [("temporal", temporal_pooled), ("spatial", spatial_pooled)]:
            for method, (y_true_arr, y_pred_arr) in pooled.items():
                if len(y_true_arr) == 0:
                    continue
                payload[f"{cv_name}__{method}__y_true"] = np.asarray(y_true_arr)
                payload[f"{cv_name}__{method}__y_pred"] = np.asarray(y_pred_arr)
        if payload:
            np.savez_compressed(preds_path, **payload)
            log.info(f"Saved pooled predictions ({len(payload)//2} method/CV series) to {preds_path}")
        else:
            log.warning("--save-preds requested but no fold produced pooled predictions.")

    tables_dir = config.EXP_ROOT / "results_tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    if dataset == "rabi":
        header_lines = [
            f"Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | {len(y_all)} samples | "
            f"{n_classes} classes | probe: {args.probe}",
            f"Spatial folds: GroupKFold over **{args.n_spatial_blocks} KMeans blocks** of the "
            "lon/lat centroids (whole regions held out).",
            "Temporal CV: **not applicable** - single season, no second year to hold out.",
        ]
    else:
        header_lines = [
            f"Dataset: **DACIA5 (Romania, 2020-2024)** | {len(y_all)} samples | "
            f"{n_classes} classes | probe: {args.probe}",
            f"Spatial folds: GroupKFold over `{SPATIAL_GROUP_KEY}`.",
        ]
    write_markdown_table(tables_dir / f"ensemble_table_{exp_suffix}.md", exp_suffix, models,
                         agg_temporal, agg_spatial, stats_temporal, stats_spatial, methods,
                         header_lines=header_lines)

    elapsed = time.time() - start_time
    log.info(f"Ensemble completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
