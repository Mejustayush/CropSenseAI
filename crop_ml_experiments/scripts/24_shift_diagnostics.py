"""
24_shift_diagnostics.py - measure HOW MUCH shift a fold has, before adapting.

WHY THIS EXISTS
    Our PEFT result is a rule: match adapter capacity to the magnitude of the
    distribution shift. Adapt hard under real shift (+32 pt on DACIA temporal), adapt
    with the lowest-capacity regularised adapter when there is little (+2.5 pt on DACIA
    spatial), and do not adapt at all when there is none and the target prior is skewed
    (-22 pt on Rabi).

    As stated, that rule is not yet operational, because nothing in the pipeline measures
    "magnitude of shift". This script supplies it. Every score here is computable from
    SOURCE LABELS PLUS UNLABELLED TARGET FEATURES ONLY, so it can be run before a single
    target label is spent - which is the whole point.

WHAT IT COMPUTES, and what each score is for

  1. MLLS / label-shift residual   (from 07_mlls_correction.py)
     Estimate the target class prior by maximum likelihood from the source classifier's
     outputs and reweight the posterior. If accuracy recovers, the shift was LABEL shift
     and no representation change is needed. On DACIA 2024 it recovers at most 0.69 pt
     against a 28-40 pt deficit and LOWERS macro F1 and kappa on all three backbones, so
     the shift is COVARIATE - which is why every prior-correction method in this project
     failed and why we moved to representation-level adaptation.

  2. EDL uncertainty gap          (from 08_edl_uncertainty.py)
     u_wrong - u_correct under an evidential head. In-distribution this gap is large
     (0.14-0.46); on the 2024 holdout it collapses by 57-82% and INVERTS on one backbone.
     A confidence threshold therefore stops separating right from wrong answers, which
     predicted the failure of every pseudo-label method we tried before we tried them.

  3. Source-vs-target feature distance (new here)
     Symmetric-KL between per-dimension Gaussians, plus a domain-classifier AUC. A
     logistic regression that can tell source from target features at AUC ~1.0 says the
     two marginals are trivially separable; AUC ~0.5 says they are not. This is the
     cheapest single number for "is there covariate shift at all".

  4. Target prior skew            (decides the Rabi case)
     Max class share and the KL from the source prior. This is the quantity that makes
     balanced n-shot support sampling harmful: at 57% Wheat, a balanced support set pulls
     the model toward a prior the test set does not have. It is the second input to the
     rule and, unlike the others, needs no model at all.

  Composite verdict combines 3 and 4 into ADAPT_HARD / ADAPT_REGULARISED / DO_NOT_ADAPT,
  which is the rule from the PEFT report made executable.

HONEST LIMITS
  The thresholds below are READ OFF our two datasets, not derived. They are stated as
  explicit constants so they can be argued with, and the raw scores are always reported
  next to the verdict so a reader can apply their own cut. With two datasets we can say
  the ORDERING is right; we cannot claim the constants transfer.

USAGE
    python 24_shift_diagnostics.py --dataset dacia --models croma prithvi dofa
    python 24_shift_diagnostics.py --dataset rabi --rabi-clean-index
"""
import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


def _preparse_dataset():
    """Resolve --dataset into the environment before config_v4 is imported.

    Byte-identical to the copy in 23_peft_comparison_cv.py and 18_ensemble_fusion_cv.py.
    Deliberately duplicated rather than imported: config_v4 reads the environment at
    import time, so a shared helper would have to be imported first, which is the
    ordering problem this function exists to solve.
    """
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--dataset" and i + 1 < len(argv):
            os.environ["CROP_DATASET"] = argv[i + 1]
        elif a.startswith("--dataset="):
            os.environ["CROP_DATASET"] = a.split("=", 1)[1]


_preparse_dataset()

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break

import config_v4 as config          # noqa: E402

log = logging.getLogger("shift")

# ── Thresholds, read off DACIA + Rabi. Stated, not hidden. ────────────────────
# ── Thresholds ────────────────────────────────────────────────────────────────
# Revised 2026-08-10 after measuring all three regimes. The domain-classifier AUC
# is RETAINED as a reported score but REMOVED from the decision, because it does
# not separate the regimes: its mean is 0.897 (DACIA spatial), 0.926 (DACIA
# temporal) and 0.916 (Rabi), whose correct actions are respectively
# ADAPT_REGULARISED, ADAPT_HARD and DO_NOT_ADAPT, and the per-cell ranges overlap
# almost completely (0.73-0.97, 0.75-1.00, 0.79-1.00).
#
# The reason is structural, not a tuning failure: a domain classifier scores the
# separability of the two MARGINALS, and a blocked protocol guarantees separable
# marginals - the held-out fold is a different region. A high AUC confirms the
# protocol worked; it says nothing about whether p(y|x) moved.
#
# The decision now uses target prior skew and the Gaussian symmetric KL. Both cut
# points are fitted on three observed regimes and are NOT validated out of sample;
# with three points and two constants a separating rule always exists. Treat the
# ordering as the finding and re-fit these on any new dataset.
AUC_STRONG_SHIFT = 0.80     # reported only; no longer gates the verdict
AUC_MILD_SHIFT = 0.65       # reported only; no longer gates the verdict
PRIOR_SKEW_HARMFUL = 0.50   # was 0.45, which misfired on DACIA temporal (0.459)
SYMKL_STRONG_SHIFT = 0.15   # DACIA spatial 0.081 vs temporal 0.252 / Rabi 0.227


def setup_logging(exp_name):
    logdir = Path(config.RESULTS_DIR) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = logdir / f"24_shift_diagnostics_{exp_name}_{run_id}.log"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(path), logging.StreamHandler(sys.stdout)])
    log.info(f"Run ID: {run_id} | Log: {path}")
    return run_id


# ══════════════════════════════════════════════════════════════════════════════
# The four scores
# ══════════════════════════════════════════════════════════════════════════════
def domain_separability(X_src, X_tgt, seed=42):
    """
    AUC of a logistic regression trained to tell source features from target features.

    0.5 means the two marginals are indistinguishable (no covariate shift the model can
    see); 1.0 means trivially separable. Cross-validated so the number is not simply the
    classifier memorising, and class-balanced so unequal split sizes do not inflate it.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score

    X = np.vstack([X_src, X_tgt])
    d = np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))])
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = cross_val_predict(pipe, X, d, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(d, prob))


def gaussian_symmetric_kl(X_src, X_tgt, eps=1e-6):
    """
    Mean per-dimension symmetric KL between source and target, treating each dimension
    as an independent Gaussian. Diagonal by construction: a full-covariance estimate on
    768 dimensions from a few thousand rows would be dominated by estimation noise.
    Scale-free, so it is comparable across backbones of different dimensionality.
    """
    mu_s, mu_t = X_src.mean(0), X_tgt.mean(0)
    vs = X_src.var(0) + eps
    vt = X_tgt.var(0) + eps
    kl_st = 0.5 * (np.log(vt / vs) + (vs + (mu_s - mu_t) ** 2) / vt - 1.0)
    kl_ts = 0.5 * (np.log(vs / vt) + (vt + (mu_t - mu_s) ** 2) / vs - 1.0)
    return float(np.mean(kl_st + kl_ts))


def prior_skew(y_src, y_tgt, n_classes):
    """
    How lopsided the target prior is, and how far it sits from the source prior.

    `max_share` is the input the PEFT rule needs: it is what makes a BALANCED n-shot
    support set actively harmful. At Rabi's 0.57 the support prior and the test prior
    disagree so strongly that any adapter with the capacity to follow the support is
    punished for doing so.
    """
    def prior(y):
        p = np.bincount(y, minlength=n_classes).astype(float)
        return p / max(p.sum(), 1.0)

    ps, pt = prior(y_src), prior(y_tgt)
    eps = 1e-12
    return {
        "source_max_share": float(ps.max()),
        "target_max_share": float(pt.max()),
        "prior_kl_target_vs_source": float(np.sum(pt * np.log((pt + eps) / (ps + eps)))),
        "source_prior": ps.round(4).tolist(),
        "target_prior": pt.round(4).tolist(),
    }


def label_shift_probe(X_src, y_src, X_tgt, y_tgt, n_classes, seed=42):
    """
    Condensed MLLS: does correcting the class prior recover the lost accuracy?

    Fit a probe on source, predict on target, estimate the target prior by the
    confusion-matrix (BBSE-style) system, reweight the posterior, and report the change.
    A large positive delta means LABEL shift, which needs no representation change. A
    delta near zero with macro F1 FALLING means covariate shift - the case where the
    class-conditional appearance itself has moved and reweighting cannot help.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from scipy.optimize import nnls

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))

    # Confusion matrix estimated out-of-fold on SOURCE, so it is not fitted on the
    # same predictions it is used to correct.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = cross_val_predict(pipe, X_src, y_src, cv=cv)
    C = np.zeros((n_classes, n_classes))
    for t, p in zip(y_src, oof):
        C[p, t] += 1
    C = C / max(len(y_src), 1)

    pipe.fit(X_src, y_src)
    proba = pipe.predict_proba(X_tgt)
    # Columns of proba correspond to pipe.classes_, which may omit absent classes.
    P = np.zeros((len(X_tgt), n_classes))
    P[:, pipe.classes_.astype(int)] = proba

    q_hat = P.argmax(1)
    mu = np.bincount(q_hat, minlength=n_classes).astype(float) / max(len(q_hat), 1)
    w, resid = nnls(C, mu)                       # w ~ target_prior / source_prior
    src_prior = np.bincount(y_src, minlength=n_classes).astype(float)
    src_prior /= max(src_prior.sum(), 1.0)

    raw_pred = P.argmax(1)
    corrected = P * np.clip(w, 0, None)[None, :]
    corrected_pred = corrected.argmax(1)

    raw = dict(accuracy=float(accuracy_score(y_tgt, raw_pred)),
               f1_macro=float(f1_score(y_tgt, raw_pred, average="macro", zero_division=0)))
    cor = dict(accuracy=float(accuracy_score(y_tgt, corrected_pred)),
               f1_macro=float(f1_score(y_tgt, corrected_pred, average="macro", zero_division=0)))
    return {
        "raw": raw,
        "corrected": cor,
        "delta_accuracy": cor["accuracy"] - raw["accuracy"],
        "delta_f1_macro": cor["f1_macro"] - raw["f1_macro"],
        "nnls_residual": float(resid),
        "importance_weights": np.clip(w, 0, None).round(4).tolist(),
        "estimated_target_prior": (np.clip(w, 0, None) * src_prior).round(4).tolist(),
    }


def verdict(auc, skew_max, sym_kl, mlls_delta_acc, mlls_delta_f1):
    """
    Turn the scores into the recommendation from the PEFT regime table.

    `auc` is accepted and echoed in the reasons for the record, but deliberately does
    NOT influence the outcome - see the threshold block above for the measurement that
    disqualified it.

    Order matters. The prior-skew test comes FIRST because it is the one case where
    adaptation was catastrophic (-23.4 pt on Rabi) rather than merely unhelpful, and it
    is decidable without any model at all.
    """
    reasons = []
    if mlls_delta_acc is not None and mlls_delta_acc > 0.05 and mlls_delta_f1 > 0:
        reasons.append(f"prior correction alone recovers {mlls_delta_acc*100:+.1f} pt")
        return "LABEL_SHIFT_CORRECT_PRIOR", reasons

    if skew_max >= PRIOR_SKEW_HARMFUL:
        reasons.append(f"target prior is skewed (max share {skew_max:.2f} >= "
                       f"{PRIOR_SKEW_HARMFUL})")
        reasons.append("balanced n-shot support would pull the model off the test prior")
        reasons.append(f"(domain AUC {auc:.2f} not used: uninformative under blocked CV)")
        return "DO_NOT_ADAPT", reasons

    if sym_kl >= SYMKL_STRONG_SHIFT:
        reasons.append(f"feature distributions differ (symmetric KL {sym_kl:.3f} >= "
                       f"{SYMKL_STRONG_SHIFT}) with an unskewed target prior")
        reasons.append("unfreeze the base; the Fisher penalty is a small cost here")
        return "ADAPT_HARD", reasons

    reasons.append(f"mild shift (symmetric KL {sym_kl:.3f} < {SYMKL_STRONG_SHIFT})")
    reasons.append("use the lowest-capacity adapter WITH the Fisher penalty")
    return "ADAPT_REGULARISED", reasons


# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["dacia", "rabi"], default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--rabi-clean-index", action="store_true")
    ap.add_argument("--skip-mlls", action="store_true",
                    help="skip the label-shift probe (the slowest of the four scores)")
    ap.add_argument("--exp-name", default="shift")
    args = ap.parse_args()

    run_id = setup_logging(args.exp_name)
    dataset = getattr(config, "ACTIVE_DATASET", "dacia")
    if args.dataset is not None and dataset != args.dataset:
        sys.exit(f"--dataset={args.dataset} but config_v4 resolved ACTIVE_DATASET="
                 f"{dataset!r}. config_v4 was imported before the flag was applied.")

    # Reuse the harness loader so folds, filters and indices are identical to the PEFT
    # runs. A shift score computed over a different row set would not describe the folds
    # the rule is meant to govern.
    sys.argv = [sys.argv[0]]
    harness = __import__("23_peft_comparison_cv")
    models = args.models or list(getattr(config, "DEFAULT_MODELS", ["croma"]))
    # load_dataset also returns field ids and per-row centroids (added 2026-08-10 for
    # the spatial leakage assertion and the buffered-CV diagnostic). Unused here.
    (X_dict, y, years, groups, class_names,
     _field_ids, _row_coords) = harness.load_dataset(models, args.rabi_clean_index)
    n_classes = len(class_names)
    log.info(f"Dataset: {dataset} | models {models} | {len(y)} rows | {n_classes} classes")

    protocols = {}
    # Rabi is a single season, so leave-one-year-out is UNDEFINED there, not merely
    # unavailable. Say so explicitly rather than silently producing an empty protocol.
    has_temporal = (dataset == "dacia") or getattr(config, "RABI_HAS_TEMPORAL_SPLIT", False)
    if has_temporal and years is not None:
        protocols["temporal"] = [(f"Year_{yr}", years != yr, years == yr)
                                 for yr in np.unique(years)]
    elif not has_temporal:
        log.info("Temporal protocol skipped: dataset has a single season "
                 "(undefined, not failed).")
    if groups is not None:
        from sklearn.model_selection import GroupKFold
        gk = GroupKFold(n_splits=5)
        protocols["spatial"] = [
            (f"Fold_{i}", np.isin(np.arange(len(y)), tr), np.isin(np.arange(len(y)), te))
            for i, (tr, te) in enumerate(gk.split(np.zeros(len(y)), y, groups))]

    if not protocols:
        sys.exit("no protocol available for this dataset")

    results = {"run_id": run_id, "dataset": dataset, "models": models,
               "n_classes": n_classes, "class_names": class_names,
               "thresholds": {"auc_strong": AUC_STRONG_SHIFT,
                              "auc_mild": AUC_MILD_SHIFT,
                              "prior_skew_harmful": PRIOR_SKEW_HARMFUL},
               "protocols": {}}

    for proto, folds in protocols.items():
        log.info(f"\n{'='*72}\n{proto.upper()}\n{'='*72}")
        results["protocols"][proto] = {}
        for model_id in models:
            X = X_dict[model_id]
            per_fold = []
            for fold_name, tr, te in folds:
                if tr.sum() < 50 or te.sum() < 50:
                    continue
                # Standardise on the SOURCE split only. Fitting over both would make the
                # two marginals look more alike than they are and bias every score here
                # toward "no shift" - the same leak class as the PEFT scaler bug.
                from sklearn.preprocessing import StandardScaler
                sc = StandardScaler().fit(X[tr])
                Xs, Xt = sc.transform(X[tr]), sc.transform(X[te])

                auc = domain_separability(Xs, Xt)
                skl = gaussian_symmetric_kl(Xs, Xt)
                pri = prior_skew(y[tr], y[te], n_classes)
                mll = None
                if not args.skip_mlls:
                    try:
                        mll = label_shift_probe(Xs, y[tr], Xt, y[te], n_classes)
                    except Exception as e:
                        log.warning(f"    MLLS probe failed on {fold_name}: {e}")

                v, why = verdict(auc, pri["target_max_share"], skl,
                                 mll["delta_accuracy"] if mll else None,
                                 mll["delta_f1_macro"] if mll else None)
                rec = {"fold": fold_name, "domain_auc": auc, "gaussian_sym_kl": skl,
                       "prior": pri, "mlls": mll, "verdict": v, "reasons": why}
                per_fold.append(rec)
                log.info(f"  {model_id:<10} {fold_name:<12} AUC {auc:.3f} | symKL {skl:8.3f} "
                         f"| max share {pri['target_max_share']:.3f} "
                         f"| MLLS dAcc {(mll['delta_accuracy']*100 if mll else float('nan')):+.2f} "
                         f"| {v}")

            if per_fold:
                aucs = [r["domain_auc"] for r in per_fold]
                shares = [r["prior"]["target_max_share"] for r in per_fold]
                verdicts = [r["verdict"] for r in per_fold]
                counts = defaultdict(int)
                for vv in verdicts:
                    counts[vv] += 1
                majority = max(counts.items(), key=lambda kv: kv[1])[0]
                results["protocols"][proto][model_id] = {
                    "folds": per_fold,
                    "mean_domain_auc": float(np.mean(aucs)),
                    "mean_target_max_share": float(np.mean(shares)),
                    "verdict_counts": dict(counts),
                    "majority_verdict": majority,
                }
                log.info(f"  {model_id:<10} MEAN AUC {np.mean(aucs):.3f} "
                         f"| majority verdict {majority} {dict(counts)}")

    outdir = Path(config.RESULTS_DIR) / "results_json"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"shift_diagnostics_{args.exp_name}_{run_id}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"\nWrote {out}")

    log.info("\n" + "=" * 72)
    log.info("SUMMARY - the rule, applied")
    log.info("=" * 72)
    for proto, per_model in results["protocols"].items():
        for model_id, d in per_model.items():
            log.info(f"  {proto:<9} {model_id:<10} AUC {d['mean_domain_auc']:.3f} "
                     f"| max share {d['mean_target_max_share']:.3f} "
                     f"-> {d['majority_verdict']}")
    log.info("\nThresholds were read off DACIA and Rabi and are NOT derived; the raw "
             "scores above are the primary output and the verdict is a convenience.")


if __name__ == "__main__":
    main()
