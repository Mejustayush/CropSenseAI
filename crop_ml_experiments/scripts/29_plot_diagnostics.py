"""Plot the three label-free diagnostics per foundation model and fold.

Table 3 reports one average per score per regime, which forces the text to *assert*
that the AUC ranges overlap. This figure shows every model-fold value behind those
averages, so the reader can see the overlap for AUC and the separation for prior skew
instead of taking them on trust.

Design notes. One ink, not one colour per regime: the adapter families already own the
three-hue categorical palette in the penalty-strength figure, and reusing those hues for
regimes here would attach one colour to two different entities. Regime is carried by
x position instead, so this is a single-series chart and needs no legend. Panels are
separate because the three scores have unrelated ranges, and a shared axis would flatten
two of them.

Run:
    python 29_plot_diagnostics.py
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

INK, CONTEXT, ACCENT = ps.INK, ps.CONTEXT, ps.BLUE

REGIMES = [("dacia", "temporal", "DACIA5\ntemporal"),
           ("dacia", "spatial", "DACIA5\nspatial"),
           ("rabi", "spatial", "UP Rabi")]

SCORES = [("domain_auc", "(a) discriminator AUC", "not usable"),
          ("gaussian_sym_kl", "(b) symmetric KL $d$", "graded within a dataset"),
          ("skew", "(c) prior skew $s$", "separates the regimes")]


def load(ds):
    for f in sorted(os.listdir(JSON_DIR)):
        if f.startswith(f"shift_diagnostics_shift_{ds}") and f.endswith(".json"):
            return json.load(open(JSON_DIR / f, encoding="utf-8"))
    raise FileNotFoundError(ds)


def values(ds, proto, score):
    """Every per-model, per-fold value of one score in one regime."""
    d = load(ds)
    out = []
    for model, blk in d["protocols"][proto].items():
        for fold in blk["folds"]:
            if score == "skew":
                v = fold["prior"]["target_max_share"]
            else:
                v = fold[score]
            if v is not None:
                out.append(v)
    return np.asarray(out, dtype=float)


fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.35), dpi=400)
rng = np.random.default_rng(0)

for ax, (score, title, note) in zip(axes, SCORES):
    for x, (ds, proto, _) in enumerate(REGIMES):
        v = values(ds, proto, score)
        # jitter only horizontally, so no value is misread off the y axis
        ax.scatter(x + rng.uniform(-0.16, 0.16, len(v)), v, s=5, c=ACCENT,
                   alpha=0.45, linewidths=0, zorder=2)
        ax.plot([x - 0.28, x + 0.28], [v.mean()] * 2, color=INK, lw=1.4, zorder=3)
        print(f"{title[:22]:24s} {ds:6s} {proto:9s} n={len(v):3d} "
              f"mean={v.mean():.3f} range={v.min():.2f}-{v.max():.2f}")
    ax.set_xticks(range(len(REGIMES)))
    ax.set_xticklabels([r[2] for r in REGIMES], fontsize=5.4, color=INK)
    ax.set_xlim(-0.55, len(REGIMES) - 0.45)
    ax.set_title(f"{title}\n{note}", fontsize=6.0, color=INK, loc="left", pad=3)
    ax.tick_params(labelsize=5.4, colors=INK, length=2, width=0.4, pad=1.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.5)
        ax.spines[sp].set_color(CONTEXT)

axes[0].set_ylim(0.5, 1.02)
axes[0].set_ylabel("score", fontsize=5.8, color=INK, labelpad=1.5)

# Symmetric KL spans 0.01 to 3.9, so a linear axis puts one Rabi fold at the top and
# every other point on the floor. Log scale keeps the within-regime spread readable.
axes[1].set_yscale("log")
axes[1].tick_params(axis="y", which="minor", length=0)

fig.subplots_adjust(wspace=0.28)
OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT_DIR / f"diagnostics.{ext}", bbox_inches="tight")
print("wrote", OUT_DIR / "diagnostics.pdf")
