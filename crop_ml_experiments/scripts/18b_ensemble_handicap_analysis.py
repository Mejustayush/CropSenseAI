#!/usr/bin/env python3
"""
18b_ensemble_handicap_analysis.py
----------------------------------
The "why" behind the ensemble numbers: does fusion help, and is the sign predictable
BEFORE building the ensemble?

On DACIA5 the answer was that ensemble benefit is governed by the COMPETENCE HANDICAP
(mean individual error minus best individual error, Krogh & Vedelsby 1995) and not by
representational similarity (CKA/SVCCA). The sign flipped between handicaps of 9.6 and
11.2 points. That analysis lived in a throwaway scratchpad file; this script is the
tracked version, so the same claim can be reproduced on Rabi (or any dataset) from
committed code.

WHAT IT COMPUTES
  1. HANDICAP, per fold, from the individual model accuracies already in the results
     JSON:
         handicap = mean_error(all models) - min_error(best model)
     Fusion must overcome this before it can beat the best single model, so a large
     handicap predicts that averaging will LOSE. No ensemble need be built to know it.

  2. HANDICAP vs FUSION DELTA. Pairs each fold's handicap with that fold's
     (fusion - Best_Single) accuracy delta, already stored in *_fusion_stats. Across
     several runs with different model rosters this traces out the sign flip.

  3. ERROR CO-OCCURRENCE, from the pooled predictions dumped by
     `18_ensemble_fusion_cv.py --save-preds`:
         ratio = P(both models wrong) / (P(A wrong) * P(B wrong))
     A ratio of 1.0 means errors are independent, which is the condition under which
     averaging is guaranteed to help. Above 1.0 the models fail on the same samples.
     DACIA measured 2.15x. This is the quantity CKA CANNOT see, because CKA never
     looks at the labels - which is the whole reason representational diversity failed
     to predict ensemble gain.

Input:
  results/results_json/ensemble_results_{exp}_{RUN_ID}.json   (one or more, --results)
  results/results_json/ensemble_preds_{exp}_{RUN_ID}.npz      (optional, for part 3)

Output:
  results_tables/handicap_analysis_{RUN_ID}.md      paste-ready summary
  results/results_json/handicap_analysis_{RUN_ID}.json
  results/plots/handicap_vs_delta_{RUN_ID}.png      the sign-flip figure
  results/logs/18b_handicap_{RUN_ID}.log

Usage:
    cd crop_ml_experiments
    # one run
    python 18b_ensemble_handicap_analysis.py \
        --results results/results_json/ensemble_results_rabi_all7_20260804_085535.json

    # several rosters together - this is what shows the sign flip
    python 18b_ensemble_handicap_analysis.py \
        --results results/results_json/ensemble_results_rabi_*.json \
        --cv spatial --exp-name rabi_handicap

Prerequisites: numpy, matplotlib, seaborn. No GPU, no embeddings - reads only the
result files, so it is seconds to run.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # headless server-safe backend (checklist #28)
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config_v4 as config

RUN_ID = time.strftime("%Y%m%d_%H%M%S")
log = logging.getLogger(__name__)

# Methods that are ensembles rather than individual backbones. Anything in the
# per-fold metrics dict that is NOT one of these (and is not a bookkeeping key) is
# treated as an individual model.
ENSEMBLE_KEYS = {"Best_Single", "Oracle_Single", "TopK", "Weighted", "SVE", "Stacking"}
NON_METRIC_KEYS = {
    "stacking_influence", "probe", "source_scores", "best_single_model",
    "oracle_single_model", "selection_regret", "top_k_models", "top_k_effective",
    "weights", "sve_dim_used", "sve_explained_variance", "usable_models",
}
FUSION_METHODS = ["TopK", "Weighted", "SVE", "Stacking"]


def setup_logging():
    """Console + timestamped file handler (checklist #4/#5)."""
    for h in log.handlers[:]:
        log.removeHandler(h)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    path = config.LOGS_DIR / f"18b_handicap_{RUN_ID}.log"
    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    log.info(f"Run ID: {RUN_ID} | Log: {path}")
    return path


def individual_accuracies(fold_metrics):
    """
    Pull {model: accuracy} out of one fold's metrics dict.

    The dict mixes per-model metrics, per-ensemble metrics and bookkeeping entries,
    so filter to entries that are dicts carrying an 'accuracy' AND are not ensemble
    method names.
    """
    out = {}
    for key, val in fold_metrics.items():
        if key in ENSEMBLE_KEYS or key in NON_METRIC_KEYS:
            continue
        if isinstance(val, dict) and "accuracy" in val and val["accuracy"] is not None:
            out[key] = float(val["accuracy"])
    return out


def compute_handicap(accs):
    """
    Krogh & Vedelsby competence handicap, in accuracy points.

        handicap = mean individual error - best individual error

    Returns None when fewer than 2 models are present (a handicap is undefined for a
    single model).

    CAVEAT, stated because it matters for how hard this can be pushed: the ambiguity
    decomposition is derived under SQUARED loss for regression. Applying it to
    classification error is a heuristic, defensible as a descriptive diagnostic but
    not an exact identity. Do not present it as proven theory.
    """
    if len(accs) < 2:
        return None
    errors = np.array([1.0 - a for a in accs.values()])
    return float(errors.mean() - errors.min())


def analyse_run(path, cv_type):
    """
    Extract per-fold (handicap, fusion deltas, model roster) from one results JSON.

    Returns a dict, or None if the requested CV type produced no folds (e.g. the
    temporal protocol on Rabi, which does not exist).
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    folds = data.get(cv_type, {})
    if not folds:
        log.warning(f"  {Path(path).name}: no '{cv_type}' folds -- skipping. "
                    f"(dataset={data.get('dataset', 'dacia')}, "
                    f"has_temporal={data.get('has_temporal_protocol')})")
        return None

    stats = data.get(f"{cv_type}_fusion_stats", {})
    rows = []
    for fold_name, fold_metrics in folds.items():
        accs = individual_accuracies(fold_metrics)
        handicap = compute_handicap(accs)
        if handicap is None:
            continue
        best_single = fold_metrics.get("Best_Single", {}).get("accuracy")
        row = {
            "fold": fold_name,
            "handicap": handicap,
            "n_models": len(accs),
            "best_model_acc": float(max(accs.values())),
            "mean_model_acc": float(np.mean(list(accs.values()))),
            "best_single_acc": best_single,
            "deltas": {},
        }
        for method in FUSION_METHODS:
            per_fold = stats.get(method, {}).get("per_fold_delta", {})
            if fold_name in per_fold:
                row["deltas"][method] = float(per_fold[fold_name])
            elif isinstance(fold_metrics.get(method), dict) and best_single is not None:
                # Fall back to recomputing the delta if the stats block is absent.
                row["deltas"][method] = float(fold_metrics[method]["accuracy"] - best_single)
        rows.append(row)

    if not rows:
        return None

    return {
        "file": str(path),
        "run_id": data.get("run_id"),
        "dataset": data.get("dataset", "dacia"),
        "models": data.get("models_used", []),
        "probe": data.get("probe"),
        "spatial_group_key": data.get("spatial_group_key"),
        "n_samples": data.get("n_samples"),
        "cv_type": cv_type,
        "folds": rows,
        "mean_handicap": float(np.mean([r["handicap"] for r in rows])),
        "mean_deltas": {
            m: float(np.mean([r["deltas"][m] for r in rows if m in r["deltas"]]))
            for m in FUSION_METHODS
            if any(m in r["deltas"] for r in rows)
        },
        "wins": {
            m: int(sum(1 for r in rows if r["deltas"].get(m, 0) > 0))
            for m in FUSION_METHODS
        },
        "n_folds": len(rows),
    }


def error_cooccurrence(npz_path, cv_type, model_names):
    """
    P(both wrong) / (P(A wrong) * P(B wrong)) for every model pair, from the pooled
    predictions dumped by `18_ensemble_fusion_cv.py --save-preds`.

    1.0 = independent errors, the regime in which averaging is guaranteed to help.
    Above 1.0 = the models fail on the SAME samples, so averaging has less to fix
    than representational diversity suggests.

    Returns (pairs, summary) or (None, None) if the file lacks this CV type.
    """
    z = np.load(npz_path)
    wrong = {}
    for m in model_names:
        kt, kp = f"{cv_type}__{m}__y_true", f"{cv_type}__{m}__y_pred"
        if kt in z and kp in z:
            wrong[m] = (z[kt] != z[kp])

    if len(wrong) < 2:
        return None, None

    lengths = {m: len(v) for m, v in wrong.items()}
    if len(set(lengths.values())) != 1:
        log.warning(f"  Pooled prediction lengths differ across models ({lengths}); "
                    "co-occurrence needs identical pooling. Skipping.")
        return None, None

    names = sorted(wrong)
    pairs, ratios = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa, pb = wrong[a].mean(), wrong[b].mean()
            both = (wrong[a] & wrong[b]).mean()
            expected = pa * pb
            ratio = float(both / expected) if expected > 0 else float("nan")
            pairs.append({"a": a, "b": b, "p_a_wrong": float(pa), "p_b_wrong": float(pb),
                          "p_both_wrong": float(both), "expected_if_independent": float(expected),
                          "ratio": ratio})
            if np.isfinite(ratio):
                ratios.append(ratio)

    summary = {
        "n_pairs": len(pairs),
        "mean_ratio": float(np.mean(ratios)) if ratios else float("nan"),
        "min_ratio": float(np.min(ratios)) if ratios else float("nan"),
        "max_ratio": float(np.max(ratios)) if ratios else float("nan"),
        "n_samples": int(len(next(iter(wrong.values())))),
    }
    return pairs, summary


def plot_handicap_vs_delta(runs, method, out_path):
    """
    The figure the whole argument rests on: handicap (x) against fusion delta (y),
    one point per fold, coloured by run. The horizontal line at y=0 is where fusion
    stops helping; if the handicap governs the sign, points cross it left to right.
    """
    plt.figure(figsize=(7.5, 5))
    cmap = plt.get_cmap("tab10")
    for i, r in enumerate(runs):
        xs = [f["handicap"] * 100 for f in r["folds"] if method in f["deltas"]]
        ys = [f["deltas"][method] * 100 for f in r["folds"] if method in f["deltas"]]
        if not xs:
            continue
        label = f"{'+'.join(m[:4] for m in r['models'])} (n={len(xs)})"
        plt.scatter(xs, ys, s=70, alpha=0.8, color=cmap(i % 10),
                    edgecolors="black", linewidths=0.5, label=label)

    plt.axhline(0, color="black", lw=1.2, ls="--")
    plt.xlabel("Competence handicap (mean - best individual error, accuracy points)")
    plt.ylabel(f"{method} minus Best_Single (accuracy points)")
    plt.title(f"Does the handicap predict whether fusion helps?  ({method})")
    plt.legend(fontsize=7, loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()                                # checklist #28
    log.info(f"Saved plot to {out_path}")


def write_markdown(path, runs, cooc, cv_type):
    """Paste-ready summary: per-run handicap table, then the co-occurrence table."""
    lines = [f"# Ensemble Handicap Analysis ({cv_type} CV)", "",
             "`handicap` = mean individual error - best individual error "
             "(Krogh & Vedelsby 1995). Fusion must overcome it before it can beat the "
             "best single model, and it is computable from individual scores alone - "
             "i.e. **before** building any ensemble.", "",
             "| Dataset | Models | Folds | Mean handicap | TopK Δ | Weighted Δ | SVE Δ | Stacking Δ | TopK folds won |",
             "|---|---|---:|---:|---:|---:|---:|---:|:---:|"]
    for r in runs:
        d = r["mean_deltas"]
        fmt = lambda m: (f"{d[m]:+.2f} pt" if m in d else "N/A")
        lines.append(
            f"| {r['dataset']} | {', '.join(r['models'])} | {r['n_folds']} "
            f"| {r['mean_handicap']*100:.2f} pt | "
            + " | ".join(f"{(d[m]*100):+.2f}" if m in d else "N/A" for m in FUSION_METHODS)
            + f" | {r['wins']['TopK']}/{r['n_folds']} |"
        )
    lines.append("")

    lines += ["## Per-fold detail", "",
              "| Run | Fold | Handicap | Best model acc | Mean model acc | TopK Δ |",
              "|---|---|---:|---:|---:|---:|"]
    for r in runs:
        tag = "+".join(m[:4] for m in r["models"])
        for f in r["folds"]:
            tk = f["deltas"].get("TopK")
            lines.append(
                f"| {tag} | {f['fold']} | {f['handicap']*100:.2f} pt | "
                f"{f['best_model_acc']:.2%} | {f['mean_model_acc']:.2%} | "
                + (f"{tk*100:+.2f} pt |" if tk is not None else "N/A |")
            )
    lines.append("")

    if cooc and cooc.get("pairs"):
        s = cooc["summary"]
        lines += [
            "## Error co-occurrence", "",
            "`ratio` = P(both wrong) / (P(A wrong) × P(B wrong)). "
            "**1.0 = independent errors**, the regime where averaging is guaranteed to "
            "help. Above 1.0 the backbones fail on the *same* samples. CKA cannot "
            "detect this at all, because CKA never uses the labels - which is why "
            "representational diversity does not predict ensemble gain.", "",
            f"Pooled over {s['n_samples']} predictions, {s['n_pairs']} pairs. "
            f"**Mean ratio {s['mean_ratio']:.2f}x** (range {s['min_ratio']:.2f}-{s['max_ratio']:.2f}).",
            "",
            "| Model A | Model B | P(A wrong) | P(B wrong) | P(both) | If independent | Ratio |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for p in sorted(cooc["pairs"], key=lambda x: -x["ratio"]):
            lines.append(
                f"| {p['a']} | {p['b']} | {p['p_a_wrong']:.3f} | {p['p_b_wrong']:.3f} "
                f"| {p['p_both_wrong']:.3f} | {p['expected_if_independent']:.3f} "
                f"| **{p['ratio']:.2f}x** |"
            )
        lines.append("")

    lines += ["> Caveat: the ambiguity decomposition is derived under squared loss for",
              "> regression. Applying it to classification error is a descriptive",
              "> heuristic, not an exact identity - defensible as a diagnostic, but it",
              "> should not be presented as proven theory.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"Saved markdown summary to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True,
                    help="One or more ensemble_results_*.json files. Passing several "
                         "rosters together is what reveals the handicap sign flip.")
    ap.add_argument("--preds", default=None,
                    help="ensemble_preds_*.npz from --save-preds, for the "
                         "error-co-occurrence table. Defaults to the sibling file of "
                         "the FIRST --results entry if it exists.")
    ap.add_argument("--cv", default="spatial", choices=["spatial", "temporal"],
                    help="Which protocol to analyse. Rabi has no temporal protocol.")
    ap.add_argument("--exp-name", default="handicap")
    args = ap.parse_args()

    setup_logging()
    log.info(f"Analysing {len(args.results)} result file(s) | CV: {args.cv}")

    runs = []
    for p in args.results:
        r = analyse_run(p, args.cv)
        if r is None:
            continue
        runs.append(r)
        log.info(f"  {Path(p).name}: {r['dataset']} | {len(r['models'])} models | "
                 f"{r['n_folds']} folds | mean handicap {r['mean_handicap']*100:.2f} pt "
                 f"| mean TopK delta {r['mean_deltas'].get('TopK', float('nan'))*100:+.2f} pt")

    if not runs:
        log.error(f"No usable '{args.cv}' results in any input file. Nothing to analyse.")
        sys.exit(1)

    # Error co-occurrence, if a predictions dump is available.
    cooc = None
    preds_path = args.preds
    if preds_path is None:
        guess = Path(args.results[0]).with_name(
            Path(args.results[0]).name.replace("ensemble_results_", "ensemble_preds_")
        ).with_suffix(".npz")
        preds_path = str(guess) if guess.exists() else None

    if preds_path and Path(preds_path).exists():
        log.info(f"Computing error co-occurrence from {Path(preds_path).name}")
        pairs, summary = error_cooccurrence(preds_path, args.cv, runs[0]["models"])
        if pairs:
            cooc = {"pairs": pairs, "summary": summary, "source": str(preds_path)}
            log.info(f"  {summary['n_pairs']} pairs | mean ratio {summary['mean_ratio']:.2f}x "
                     f"(1.00 = independent errors) over {summary['n_samples']} predictions")
            for p in sorted(pairs, key=lambda x: -x["ratio"])[:5]:
                log.info(f"    {p['a']:<10} vs {p['b']:<10} ratio {p['ratio']:.2f}x")
    else:
        log.warning("No predictions .npz found -- skipping error co-occurrence. "
                    "Re-run 18_ensemble_fusion_cv.py with --save-preds to enable it.")

    # Console summary table (checklist #18)
    log.info("\n" + "=" * 100)
    log.info(f"{args.cv.upper()} HANDICAP SUMMARY")
    log.info("=" * 100)
    log.info("| Models                          | Folds | Handicap | TopK Δ   | Wins |")
    log.info("|---------------------------------|-------|----------|----------|------|")
    for r in runs:
        tag = "+".join(m[:6] for m in r["models"])[:31]
        tk = r["mean_deltas"].get("TopK")
        log.info(f"| {tag:<31} | {r['n_folds']:>5} | {r['mean_handicap']*100:7.2f}p | "
                 + (f"{tk*100:+7.2f}p" if tk is not None else "    N/A ")
                 + f" | {r['wins']['TopK']}/{r['n_folds']}  |")
    log.info("=" * 100)

    tables_dir = config.EXP_ROOT / "results_tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_markdown(tables_dir / f"handicap_analysis_{args.exp_name}_{RUN_ID}.md",
                   runs, cooc, args.cv)

    for method in ["TopK", "Weighted"]:
        plot_handicap_vs_delta(
            runs, method,
            config.PLOTS_DIR / f"handicap_vs_delta_{method}_{args.exp_name}_{RUN_ID}.png")

    out = {"run_id": RUN_ID, "cv_type": args.cv, "runs": runs, "cooccurrence": cooc}
    out_path = config.RESULTS_JSON_DIR / f"handicap_analysis_{args.exp_name}_{RUN_ID}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log.info(f"Saved analysis to {out_path}")


if __name__ == "__main__":
    main()
