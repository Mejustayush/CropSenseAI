"""Plot the anchor effect against penalty strength, one panel per regime.

Replaces the four numeric anchor columns of the decomposition table with a figure, on
the supervisor's suggestion. The quantity plotted is

    anchor(lambda) = mean_models[ accuracy(fisher_X, lambda) - accuracy(unfrozen_X) ]

at 20 shots and rank 4, which is exactly what the table's anchor columns report, so
the figure and the table cannot disagree.

A zero reference line carries the whole point, since the claim is a change of SIGN
between regimes rather than a change of magnitude. Series are separated by hue AND by
marker shape, so identity survives greyscale printing and colour-vision deficiency.
Palette validated with the dataviz validator (worst adjacent CVD dE 11.6, normal 25.7).

Run:
    python 28_plot_lambda_anchor.py
"""
import json
import sys
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps
ps.apply(base=6.4)          # noqa: E402
import numpy as np                        # noqa: E402

JSON_DIR = Path(__file__).resolve().parents[1] / "results" / "results_json"
OUT_DIR = Path(__file__).resolve().parents[2] / "paper" / "cods2026" / "figures"

RANK, SHOT = "4", "20"
LAMBDAS = [10, 100, 1000, 10000]
FAMILIES = [("lora", "LoRA", "o"), ("dora", "DoRA", "s"), ("ia3", "IA$^3$", "^")]
COLORS = {"lora": ps.BLUE, "dora": ps.ORANGE, "ia3": ps.PURPLE}
INK, CONTEXT = ps.INK, ps.CONTEXT

REGIMES = [("dacia", "temporal", "(a) strong shift\nDACIA5 temporal"),
           ("dacia", "spatial", "(b) mild shift\nDACIA5 spatial"),
           ("rabi", "spatial", "(c) skewed prior\nUP Rabi")]


def load(prefix):
    for f in sorted(os.listdir(JSON_DIR)):
        if f.startswith(prefix) and f.endswith(".json"):
            return json.load(open(JSON_DIR / f, encoding="utf-8"))
    raise FileNotFoundError(prefix)


def acc(d, model, proto, method):
    try:
        return d["results"][model][proto][RANK][SHOT][method]["accuracy"]
    except KeyError:
        return None


def mean_over(d, proto, method, roster):
    v = [acc(d, m, proto, method) for m in roster]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


# Baselines at lambda = 1000 come from the two runs the paper's main table uses.
base_d = load("peft_comparison_clean_dacia_20260809_230003")
base_d["results"].update(load("peft_comparison_clean_dacia_universat")["results"])
base_r = load("peft_comparison_clean_rabi_20260809_230008")
BASE = {"dacia": base_d, "rabi": base_r}
ROSTER = {"dacia": sorted(base_d["results"]), "rabi": sorted(base_r["results"])}
SWEEP = {10: "peft_comparison_lam10_", 100: "peft_comparison_lam100_",
         10000: "peft_comparison_lam10000_"}

fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.70), dpi=400, sharey=False)

for ax, (ds, proto, title) in zip(axes, REGIMES):
    base, roster = BASE[ds], ROSTER[ds]
    ax.axhline(0, color=ps.INK, lw=0.8, zorder=2)
    for fam, label, marker in FAMILIES:
        unfroz = mean_over(base, proto, "unfrozen_" + fam, roster)
        ys = []
        for lam in LAMBDAS:
            d = base if lam == 1000 else load(SWEEP[lam] + ds)
            ys.append(100 * (mean_over(d, proto, "fisher_" + fam, roster) - unfroz))
        ax.fill_between(LAMBDAS, ys, 0, color=COLORS[fam], alpha=0.09,
                        linewidth=0, zorder=1)
        ax.plot(LAMBDAS, ys, color=COLORS[fam], lw=1.6, marker=marker,
                markersize=4.0, markeredgewidth=0.6, markeredgecolor="white",
                label=label, zorder=3,
                clip_on=False)
        print(f"{ds:6s} {proto:9s} {fam:5s} " +
              " ".join(f"{y:+6.2f}" for y in ys))
    ax.set_xscale("log")
    ax.set_xticks(LAMBDAS)
    ax.set_xticklabels(["$10$", "$10^2$", "$10^3$", "$10^4$"])
    # Log minor ticks fall between the four sampled values and only add clutter,
    # since nothing was measured there.
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlim(8, 13000)
    ax.set_title(title, fontsize=6.4, color=INK, loc="left", pad=3, fontweight="bold")
    ax.set_xlabel(r"penalty strength $\lambda$", fontsize=5.8, color=INK,
                  labelpad=1.0)
    ax.tick_params(labelsize=5.4, colors=INK, length=2, width=0.4, pad=1.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.5)
        ax.spines[sp].set_color(CONTEXT)

axes[0].set_ylabel("anchor effect\n(accuracy points)", fontsize=6.2, color=INK,
                   labelpad=1.5)
axes[0].legend(fontsize=5.8, frameon=False, loc="lower left",
               handlelength=1.4, borderpad=0.15, labelspacing=0.2)

fig.subplots_adjust(wspace=0.30)
OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT_DIR / f"lambda_anchor.{ext}", bbox_inches="tight")
print("wrote", OUT_DIR / "lambda_anchor.pdf")
