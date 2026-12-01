#!/usr/bin/env python3
"""
06_generate_report.py
─────────────────────
Compile ALL experiment results into formatted tables and publication-ready
plots for the "Remote Sensing Letter" paper.

Generates:
  - Table 2: Baseline results (Foundation Model × Classifier)
  - Table 3: Continual Learning ablation (BWT comparison)
  - Table 4: Few-shot generalization (1/5/10-shot)
  - Comparison: Baseline best vs ProtoNet best
  - Confusion matrices, accuracy bar charts, few-shot line plots
  - XAI summary

Usage:
    python scripts/06_generate_report.py
"""
from __future__ import annotations
import sys
import json
import csv
from pathlib import Path

import numpy as np

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
    print("⚠️  matplotlib/seaborn not available — skipping plots")

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


def load_results(filename: str) -> dict | None:
    """Load a results JSON file."""
    path = config.RESULTS_JSON_DIR / filename
    if not path.exists():
        print(f"⚠️  Not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Table 2: Baseline Results
# ─────────────────────────────────────────────────────────────────────────────

def generate_table2(baseline: dict):
    """Generate Table 2: Foundation Model × Classifier grid."""
    print("\n" + "=" * 90)
    print("📋 TABLE 2: Baseline Results — Foundation Model × Classifier")
    print("=" * 90)

    results = baseline.get("results", {})
    if not results:
        print("   No baseline results found.")
        return

    headers = ["Foundation Model", "Classifier", "OA", "F1 (Macro)", "Kappa",
               "Emb Dim", "Train (s)", "Infer (ms/sample)"]
    rows = []

    for model_id, model_res in results.items():
        emb_dim = model_res.get("embedding_dim", "?")
        for clf_name, metrics in model_res.get("classifiers", {}).items():
            n_test = model_res.get("num_test", 1)
            rows.append([
                model_id.upper(),
                clf_name,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['f1_macro']:.4f}",
                f"{metrics['kappa']:.4f}",
                str(emb_dim),
                f"{metrics['train_time_sec']:.3f}",
                f"{metrics['inference_time_sec'] / max(n_test, 1) * 1000:.3f}",
            ])

    if HAS_TABULATE:
        print(tabulate(rows, headers=headers, tablefmt="grid"))
    else:
        for row in rows:
            print("  ".join(str(c) for c in row))

    # Save as CSV
    csv_path = config.RESULTS_DIR / "table2_baseline.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"\n💾 CSV saved: {csv_path}")

    # Best combination
    best = max(
        ((m, c, r["classifiers"][c]["accuracy"])
         for m, r in results.items()
         for c in r.get("classifiers", {})),
        key=lambda x: x[2],
    )
    print(f"\n🏆 Best Baseline: {best[0].upper()} + {best[1]} → OA = {best[2]:.4f}")
    return best


# ─────────────────────────────────────────────────────────────────────────────
# Table 3: Continual Learning Ablation
# ─────────────────────────────────────────────────────────────────────────────

def generate_table3(cl_results: dict):
    """Generate Table 3: CL Ablation — BWT comparison."""
    print("\n" + "=" * 90)
    print("📋 TABLE 3: Continual Learning Ablation — BWT Comparison")
    print("=" * 90)

    results = cl_results.get("results", {})
    if not results:
        print("   No CL results found.")
        return

    headers = ["Foundation Model", "Strategy", "BWT ↑", "Avg Accuracy",
               "Forgetting?", "Time (s)"]
    rows = []

    for model_id, model_res in results.items():
        for strategy, metrics in model_res.get("strategies", {}).items():
            bwt = metrics["bwt"]
            forgetting = "Yes ⚠️" if bwt < -0.02 else "Minimal ✅" if bwt < 0 else "None ✅"
            rows.append([
                model_id.upper(),
                strategy,
                f"{bwt:.4f}",
                f"{metrics['avg_accuracy']:.4f}",
                forgetting,
                f"{metrics['time_sec']:.1f}",
            ])

    if HAS_TABULATE:
        print(tabulate(rows, headers=headers, tablefmt="grid"))

    # Save CSV
    csv_path = config.RESULTS_DIR / "table3_continual.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"\n💾 CSV saved: {csv_path}")

    # Key finding
    for model_id, model_res in results.items():
        strats = model_res.get("strategies", {})
        if "DER++" in strats and "NaiveFT" in strats:
            der_bwt = strats["DER++"]["bwt"]
            ft_bwt = strats["NaiveFT"]["bwt"]
            improvement = ft_bwt - der_bwt
            print(f"\n📊 Key Finding ({model_id.upper()}):")
            print(f"   DER++ reduces forgetting by {abs(improvement):.4f} "
                  f"compared to Naive FT")
            if "EWC" in strats:
                ewc_bwt = strats["EWC"]["bwt"]
                print(f"   EWC BWT={ewc_bwt:.4f} vs DER++ BWT={der_bwt:.4f}")

    # Plot BWT comparison
    if HAS_PLOT:
        plot_bwt_comparison(results)


def plot_bwt_comparison(results: dict):
    """Bar chart comparing BWT across strategies."""
    fig, ax = plt.subplots(figsize=(10, 6))

    models = list(results.keys())
    strategies = ["NaiveFT", "EWC", "DER++"]
    colors = ["#e74c3c", "#f39c12", "#27ae60"]

    x = np.arange(len(models))
    width = 0.25

    for i, strategy in enumerate(strategies):
        bwts = []
        for m in models:
            strats = results[m].get("strategies", {})
            bwts.append(strats.get(strategy, {}).get("bwt", 0))

        bars = ax.bar(x + i * width, bwts, width, label=strategy,
                      color=colors[i], alpha=0.85)
        for bar, bwt in zip(bars, bwts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{bwt:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Foundation Model")
    ax.set_ylabel("Backward Transfer (BWT) ↑")
    ax.set_title("Method 3.3 — Continual Learning: Catastrophic Forgetting")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.upper() for m in models])
    ax.legend()
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.3)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plot_path = config.PLOTS_DIR / "bwt_comparison.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"📊 BWT plot saved: {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Table 4: Few-Shot Generalization
# ─────────────────────────────────────────────────────────────────────────────

def generate_table4(protonet: dict):
    """Generate Table 4: Few-shot generalization."""
    print("\n" + "=" * 90)
    print("📋 TABLE 4: Few-Shot Generalization — ProtoNet")
    print("=" * 90)

    results = protonet.get("results", {})
    if not results:
        print("   No ProtoNet results found.")
        return

    all_shots = set()
    for model_res in results.values():
        for key in model_res.get("shot_results", {}):
            all_shots.add(key)
    shots_sorted = sorted(all_shots, key=lambda x: int(x.split("-")[0]))

    headers = ["Foundation Model"] + [f"{s} Accuracy" for s in shots_sorted]
    rows = []

    for model_id, model_res in results.items():
        row = [model_id.upper()]
        for shot in shots_sorted:
            r = model_res.get("shot_results", {}).get(shot, {})
            if r:
                row.append(f"{r['mean_accuracy']:.4f} ± {r['std_accuracy']:.4f}")
            else:
                row.append("—")
        rows.append(row)

    if HAS_TABULATE:
        print(tabulate(rows, headers=headers, tablefmt="grid"))

    csv_path = config.RESULTS_DIR / "table4_fewshot.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"\n💾 CSV saved: {csv_path}")

    # Best at highest shot
    if shots_sorted:
        best_shot = shots_sorted[-1]
        best = max(
            ((m, r["shot_results"].get(best_shot, {}).get("mean_accuracy", 0))
             for m, r in results.items()),
            key=lambda x: x[1],
        )
        print(f"\n🏆 Best ProtoNet ({best_shot}): {best[0].upper()} → Acc = {best[1]:.4f}")

    # Plot few-shot lines
    if HAS_PLOT:
        plot_fewshot_lines(results)


def plot_fewshot_lines(results: dict):
    """Line plot: accuracy vs shots for each model."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("husl", len(results))

    for i, (model_id, model_res) in enumerate(results.items()):
        shot_data = model_res.get("shot_results", {})
        shots = sorted(shot_data.keys(), key=lambda x: int(x.split("-")[0]))
        k_vals = [int(s.split("-")[0]) for s in shots]
        accs = [shot_data[s]["mean_accuracy"] for s in shots]
        stds = [shot_data[s]["std_accuracy"] for s in shots]

        ax.errorbar(k_vals, accs, yerr=stds, marker="o", linewidth=2, capsize=5,
                    label=model_id.upper(), color=colors[i])

    ax.set_xlabel("K (number of shots)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Method 2 — ProtoNet: Few-Shot Generalization")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xticks([1, 5, 10])
    plt.tight_layout()

    plot_path = config.PLOTS_DIR / "fewshot_comparison.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"📊 Few-shot plot saved: {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Cross-Method Comparison
# ─────────────────────────────────────────────────────────────────────────────

def generate_comparison(baseline: dict, protonet: dict):
    """Compare best baseline vs best ProtoNet."""
    print("\n" + "=" * 90)
    print("📋 COMPARISON: Best Baseline vs Best ProtoNet")
    print("=" * 90)

    baseline_results = baseline.get("results", {})
    protonet_results = protonet.get("results", {})

    best_base = max(
        ((m, c, r["classifiers"][c]["accuracy"])
         for m, r in baseline_results.items()
         for c in r.get("classifiers", {})),
        key=lambda x: x[2],
        default=None,
    )

    best_proto = None
    for model_id, model_res in protonet_results.items():
        for shot_key, r in model_res.get("shot_results", {}).items():
            acc = r.get("mean_accuracy", 0)
            if best_proto is None or acc > best_proto[2]:
                best_proto = (model_id, shot_key, acc, r.get("std_accuracy", 0))

    if best_base and best_proto:
        rows = [
            ["Best Baseline", f"{best_base[0].upper()} + {best_base[1]}",
             f"{best_base[2]:.4f}", "—"],
            ["Best ProtoNet", f"{best_proto[0].upper()} ({best_proto[1]})",
             f"{best_proto[2]:.4f}", f"± {best_proto[3]:.4f}"],
        ]
        headers = ["Method", "Configuration", "Accuracy", "Std"]

        if HAS_TABULATE:
            print(tabulate(rows, headers=headers, tablefmt="grid"))

        diff = best_proto[2] - best_base[2]
        direction = "better" if diff > 0 else "worse"
        print(f"\n📊 ProtoNet is {abs(diff):.4f} ({abs(diff)*100:.2f}%) "
              f"{direction} than baseline")

        if diff > 0:
            print("   ✅ Meta-learning direction VALIDATED — proceed with paper!")
        elif diff > -0.02:
            print("   ⚠️  Results are close — may improve with more training")
        else:
            print("   ❌ Baseline is significantly better — reconsider approach")


# ─────────────────────────────────────────────────────────────────────────────
# Confusion Matrix Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrices(baseline: dict):
    """Plot confusion matrices for the best classifier per model."""
    if not HAS_PLOT:
        return

    results = baseline.get("results", {})
    for model_id, model_res in results.items():
        class_names = model_res.get("class_names", [])
        best_clf = max(
            model_res.get("classifiers", {}).items(),
            key=lambda x: x[1]["accuracy"],
        )
        clf_name, metrics = best_clf
        cm = np.array(metrics["confusion_matrix"])

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix: {model_id.upper()} + {clf_name}")
        plt.tight_layout()

        plot_path = config.PLOTS_DIR / "confusion_matrices" / f"cm_{model_id}_{clf_name}.png"
        plt.savefig(plot_path, dpi=200)
        plt.close()
        print(f"📊 CM saved: {plot_path}")


def plot_baseline_bars(baseline: dict):
    """Bar chart comparing classifiers across models."""
    if not HAS_PLOT:
        return

    results = baseline.get("results", {})
    if not results:
        return

    models = list(results.keys())
    classifiers = list(next(iter(results.values())).get("classifiers", {}).keys())

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(models))
    width = 0.2
    colors = sns.color_palette("husl", len(classifiers))

    for i, clf in enumerate(classifiers):
        accs = [results[m]["classifiers"].get(clf, {}).get("accuracy", 0)
                for m in models]
        bars = ax.bar(x + i * width, accs, width, label=clf,
                      color=colors[i], alpha=0.85)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{acc:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Foundation Model")
    ax.set_ylabel("Overall Accuracy")
    ax.set_title("Method 1 — Baseline: Foundation Model × Classifier")
    ax.set_xticks(x + width * (len(classifiers) - 1) / 2)
    ax.set_xticklabels([m.upper() for m in models])
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plot_path = config.PLOTS_DIR / "baseline_accuracy_comparison.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"📊 Baseline bar chart saved: {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("🚀 Step 6: Generate Report — Tables & Plots for Paper")
    print("=" * 60)

    # Load all results
    baseline = load_results("baseline_results.json")
    protonet = load_results("protonet_results.json")
    continual = load_results("continual_results.json")
    xai = load_results("xai_results.json")

    # ── Tables ────────────────────────────────────────────────────────────────
    if baseline:
        generate_table2(baseline)
        plot_baseline_bars(baseline)
        plot_confusion_matrices(baseline)

    if continual:
        generate_table3(continual)

    if protonet:
        generate_table4(protonet)

    if baseline and protonet:
        generate_comparison(baseline, protonet)

    # ── XAI Summary ───────────────────────────────────────────────────────────
    if xai:
        print("\n" + "=" * 90)
        print("📋 XAI SUMMARY — Temporal Attribution")
        print("=" * 90)
        for model_id, res in xai.get("results", {}).items():
            print(f"\n  {model_id.upper()}:")
            print(f"    Temporal classifier test accuracy: "
                  f"{res.get('final_test_acc', '?'):.4f}")
            print(f"    Plots saved to: {config.PLOTS_DIR / 'xai'}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("✅ Report generation complete!")
    print(f"   Results:  {config.RESULTS_DIR}")
    print(f"   Plots:    {config.PLOTS_DIR}")
    tables = []
    if baseline:
        tables.append(f"Table 2: {config.RESULTS_DIR / 'table2_baseline.csv'}")
    if continual:
        tables.append(f"Table 3: {config.RESULTS_DIR / 'table3_continual.csv'}")
    if protonet:
        tables.append(f"Table 4: {config.RESULTS_DIR / 'table4_fewshot.csv'}")
    for t in tables:
        print(f"   {t}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
