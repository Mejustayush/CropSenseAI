"""Figure that replaces the 35-row main results table.

One panel per regime, one row per foundation model, one mark per configuration, drawn on
a shared axis of accuracy points relative to that model's unadapted probe. The table gave
absolute accuracies, which are not comparable across backbones; the distance from the
probe is, so the figure shows what the table's reader had to compute by hand.

Colour carries the treatment of the head, marker shape carries the adapter family, so
identity never rests on colour alone. Palette checked with the dataviz validator:
lightness band, chroma floor, CVD separation, normal-vision floor and contrast all pass
against a light surface.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps
ps.apply(base=6.4)

_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break

RESULTS = _here.parent / "results" / "results_json"
OUT_DIR = _here.parents[1] / "paper" / "cods2026" / "figures"

# treatment -> colour, family -> marker
TREAT = [("", "adapter only", ps.BLUE),
         ("unfrozen_", "adapter $+$ head", ps.ORANGE),
         ("fisher_", "adapter $+$ anchored head", ps.PURPLE)]
FAM = [("lora", "LoRA", "o"), ("dora", "DoRA", "s"), ("ia3", "IA$^3$", "^")]
INK, CONTEXT = ps.INK, ps.CONTEXT

# the JSON keys are lower-case internal names; the paper uses these
NAMES = {"terramind": "TerraMind", "croma": "CROMA", "agrifm": "AgriFM",
         "universat": "UniverSat", "prithvi": "Prithvi", "dofa": "DOFA",
         "terrafm": "TerraFM", "tessera": "TESSERA", "gse": "AlphaEarth"}


def load(prefix):
    for f in sorted(os.listdir(RESULTS)):
        if f.startswith(prefix) and f.endswith(".json"):
            return json.load(open(RESULTS / f, encoding="utf-8"))
    raise FileNotFoundError(prefix)


bd = load("peft_comparison_clean_dacia_20260809_230003")
bd["results"].update(load("peft_comparison_clean_dacia_universat")["results"])
br = load("peft_comparison_clean_rabi_20260809_230008")
BASE = {"dacia": bd, "rabi": br}

REGIMES = [("dacia", "temporal", "(a) strong shift"),
           ("dacia", "spatial", "(b) mild shift"),
           ("rabi", "spatial", "(c) skewed prior")]


def acc(ds, proto, model, method, shot="20", rank="4"):
    return 100 * BASE[ds]["results"][model][proto][rank][shot][method]["accuracy"]


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), dpi=300)

for ax, (ds, proto, title) in zip(axes, REGIMES):
    models = sorted(BASE[ds]["results"],
                    key=lambda m: -acc(ds, proto, m, "lora", shot="0"))
    ys = range(len(models))
    for yi, m in zip(ys, models):
        probe = acc(ds, proto, m, "lora", shot="0")
        for pre, _, colour in TREAT:
            for fam, _, marker in FAM:
                ax.scatter(acc(ds, proto, m, pre + fam) - probe, yi,
                           s=17, marker=marker, c=colour, alpha=0.92,
                           linewidths=0.5, edgecolors="white", zorder=3)
    for yy in range(0, len(models), 2):
        ax.axhspan(yy - 0.5, yy + 0.5, color=ps.BAND, zorder=0)
    ax.axvline(0, color=INK, lw=0.9, zorder=2)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([NAMES.get(m, m) for m in models], fontsize=5.8, color=INK)
    ax.set_ylim(-0.7, len(models) - 0.3)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=6.6, color=INK, loc="left", pad=3, fontweight="bold")
    ax.set_xlabel("accuracy points vs probe", fontsize=5.8, color=INK, labelpad=1.5)
    ax.tick_params(labelsize=5.4, colors=INK, length=2, width=0.4, pad=1.2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(CONTEXT)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.grid(False)

handles = [Line2D([], [], marker="o", ls="", ms=3.4, c=c, label=lab)
           for _, lab, c in TREAT]
handles += [Line2D([], [], marker=mk, ls="", ms=3.4, c=CONTEXT, label=lab)
            for _, lab, mk in FAM]
fig.tight_layout(pad=0.35, w_pad=1.0)
fig.legend(handles=handles, fontsize=5.6, frameon=False, ncol=6,
           loc="lower center", bbox_to_anchor=(0.5, 0.005),
           handletextpad=0.3, columnspacing=1.1, labelcolor=INK)
fig.subplots_adjust(bottom=0.20)
OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT_DIR / f"main_results.{ext}", bbox_inches="tight")
print("wrote", OUT_DIR / "main_results.pdf")

for ds, proto, title in REGIMES:
    models = sorted(BASE[ds]["results"])
    for pre, lab, _ in TREAT:
        vals = [acc(ds, proto, m, pre + "lora") - acc(ds, proto, m, "lora", shot="0")
                for m in models]
        print(f"  {title:18s} {lab:26s} LoRA mean {sum(vals) / len(vals):+6.2f}")
