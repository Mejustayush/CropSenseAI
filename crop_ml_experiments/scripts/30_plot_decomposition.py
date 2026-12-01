"""Plot the capacity and anchor decomposition of Table 5.

The sign flip is the paper's central claim and the table states it as nine signed
numbers, which the reader has to compare column by column. Here capacity and anchor sit
side by side against a common zero line, so the flip between the first and third regime
is visible at once.

Diverging encoding, not categorical: the quantity has a meaningful zero and the claim is
about which side of it each bar falls on. Capacity and anchor are told apart by hue, and
the zero line does the rest. No grid, small canvas, as requested.

Run:
    python 30_plot_decomposition.py
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps                  # noqa: E402
ps.apply(base=6.6)

JSON_DIR = Path(__file__).resolve().parents[1] / "results" / "results_json"
OUT_DIR = Path(__file__).resolve().parents[2] / "paper" / "cods2026" / "figures"

RANK, SHOT = "4", "20"
FAMILIES = [("lora", "LoRA"), ("dora", "DoRA"), ("ia3", "IA$^3$")]
CAP_C, ANC_C = ps.BLUE, ps.ORANGE
INK, CONTEXT = ps.INK, ps.CONTEXT

REGIMES = [("dacia", "temporal", "(a) strong shift"),
           ("dacia", "spatial", "(b) mild shift"),
           ("rabi", "spatial", "(c) skewed prior")]


def load(prefix):
    for f in sorted(os.listdir(JSON_DIR)):
        if f.startswith(prefix) and f.endswith(".json"):
            return json.load(open(JSON_DIR / f, encoding="utf-8"))
    raise FileNotFoundError(prefix)


def acc(d, m, p, me):
    try:
        return d["results"][m][p][RANK][SHOT][me]["accuracy"]
    except KeyError:
        return None


def mean_over(d, p, me, roster):
    v = [acc(d, m, p, me) for m in roster]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


base_d = load("peft_comparison_clean_dacia_20260809_230003")
base_d["results"].update(load("peft_comparison_clean_dacia_universat")["results"])
base_r = load("peft_comparison_clean_rabi_20260809_230008")
BASE = {"dacia": base_d, "rabi": base_r}
ROSTER = {"dacia": sorted(base_d["results"]), "rabi": sorted(base_r["results"])}

fig, axes = plt.subplots(1, 3, figsize=(3.33, 1.85), dpi=400)
h = 0.32

for ax, (ds, proto, title) in zip(axes, REGIMES):
    d, roster = BASE[ds], ROSTER[ds]
    ys = np.arange(len(FAMILIES))
    for k, (fam, label) in enumerate(FAMILIES):
        frozen = mean_over(d, proto, fam, roster)
        unfroz = mean_over(d, proto, "unfrozen_" + fam, roster)
        fisher = mean_over(d, proto, "fisher_" + fam, roster)
        cap, anc = 100 * (unfroz - frozen), 100 * (fisher - unfroz)
        for val, yy, col, lab in ((cap, ys[k] + h / 2, CAP_C, "capacity"),
                                  (anc, ys[k] - h / 2, ANC_C, "anchor")):
            ax.barh(yy, val, height=h, color=ps.tint(col, 0.30), edgecolor=col,
                    linewidth=0.7, zorder=2, label=lab if k == 0 else None)
            ax.text(val + (0.6 if val >= 0 else -0.6), yy, f"{val:+.1f}",
                    ha="left" if val >= 0 else "right", va="center",
                    fontsize=4.8, color=col, fontweight="bold", zorder=4)
        print(f"{ds:6s} {proto:9s} {fam:5s} capacity {cap:+7.2f}  anchor {anc:+6.2f}")
    ax.axvline(0, color=INK, lw=0.8, zorder=3)
    ax.margins(x=0.30)
    ax.set_yticks(ys)
    ax.set_yticklabels([f[1] for f in FAMILIES], fontsize=5.8, color=INK, fontweight="bold")
    ax.invert_yaxis()
    ax.set_title(title, fontsize=6.2, color=INK, loc="left", pad=3, fontweight="bold")
    ax.set_xlabel("accuracy points", fontsize=5.8, color=INK, labelpad=1.5, fontweight="bold")
    ax.tick_params(labelsize=5.2, colors=ps.INK_2, length=2.0, width=0.5, pad=1.2)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["bottom"].set_color(CONTEXT)

h1, l1 = axes[0].get_legend_handles_labels()
fig.legend(h1, l1, fontsize=5.6, frameon=False, ncol=2, loc="lower center",
           bbox_to_anchor=(0.5, 0.03), handlelength=1.1, columnspacing=1.4)

fig.subplots_adjust(wspace=0.46, bottom=0.26)
OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT_DIR / f"decomposition.{ext}", bbox_inches="tight")
print("wrote", OUT_DIR / "decomposition.pdf")
