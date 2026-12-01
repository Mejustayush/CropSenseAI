"""The architecture diagram.

Drawn to the conventions a workflow figure in this literature uses: a chevron ribbon
naming the stages, square-cornered boxes with thin rules and pale fills, and orthogonal
elbow connectors rather than curves. The classification head, the only trainable part
and the object all three treatments act on, is a bordered group along the foot carrying
its own layer sequence as nested boxes.

Units are percentages, 0-100 across and 0-32 up, so the whole figure is 7.0 x 2.24 in.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps

ps.apply(base=6.0)
OUT = Path(__file__).resolve().parents[2] / "paper" / "cods2026" / "figures"

fig, ax = plt.subplots(figsize=(7.0, 2.24), dpi=400)
ax.set_xlim(0, 100)
ax.set_ylim(0, 32)
ax.axis("off")

TXT, SUB = 5.6, 4.6          # box title, box subtitle
EDGE = 0.75                  # rule weight on every box


def rect(x0, y0, x1, y1, colour, fill=0.10, dashed=False, z=3, lw=EDGE):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=0.45",
                                fc=ps.tint(colour, fill), ec=colour, lw=lw, zorder=z,
                                ls=(0, (2.2, 1.4)) if dashed else "solid"))


def box(x0, y0, x1, y1, title, sub=None, colour=ps.BLUE, dashed=False, z=3):
    rect(x0, y0, x1, y1, colour, dashed=dashed, z=z)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if sub:
        ax.text(cx, cy + 1.05, title, ha="center", va="center", fontsize=TXT,
                fontweight="bold", color=ps.INK, zorder=z + 1)
        ax.text(cx, cy - 1.15, sub, ha="center", va="center", fontsize=SUB,
                color=ps.INK_2, zorder=z + 1)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=TXT,
                fontweight="bold", color=ps.INK, zorder=z + 1)
    return (x0, y0, x1, y1)


def diamond(cx, cy, w, h, title, sub=None, colour=ps.ORANGE):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy),
                          (cx, cy - h / 2), (cx - w / 2, cy)], closed=True,
                         fc=ps.tint(colour, 0.12), ec=colour, lw=EDGE, zorder=3))
    ax.text(cx, cy + (0.95 if sub else 0), title, ha="center", va="center",
            fontsize=TXT, fontweight="bold", color=ps.INK, zorder=4)
    if sub:
        ax.text(cx, cy - 1.25, sub, ha="center", va="center", fontsize=SUB,
                color=ps.INK_2, zorder=4)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def elbow(pts, colour=ps.INK_2, lw=0.7, dashed=False, label=None, lab_at=0,
          lab_dy=0.7, lab_dx=0.0, lab_va="bottom", z=2):
    """Orthogonal connector through the given waypoints, arrowhead on the last leg."""
    verts = list(pts)
    ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1)),
                           fc="none", ec=colour, lw=lw, zorder=z,
                           ls=(0, (2.2, 1.4)) if dashed else "solid",
                           joinstyle="miter"))
    ax.add_patch(FancyArrowPatch(verts[-2], verts[-1], arrowstyle="-|>",
                                 mutation_scale=5.5, lw=lw, color=colour, zorder=z,
                                 shrinkA=0, shrinkB=0))
    if label:
        px, py = verts[lab_at]
        ax.text(px + lab_dx, py + lab_dy, label, ha="center", va=lab_va,
                fontsize=4.6, color=ps.INK_2, zorder=6)


R = lambda b: (b[2], (b[1] + b[3]) / 2)
L = lambda b: (b[0], (b[1] + b[3]) / 2)
T = lambda b: ((b[0] + b[2]) / 2, b[3])
B = lambda b: ((b[0] + b[2]) / 2, b[1])

# ---- chevron ribbon ---------------------------------------------------------
RIB_Y0, RIB_H, NOTCH = 28.0, 3.6, 1.6
STAGES = [("1. Inputs", 0.5, 15.5, ps.BLUE),
          ("2. Diagnose  (no target labels)", 15.5, 40.0, ps.TEAL),
          ("3. Decide", 40.0, 56.5, ps.ORANGE),
          ("4. Adapt  (n labels per class)", 56.5, 85.0, ps.PURPLE),
          ("5. Evaluate", 85.0, 99.5, ps.TEAL)]
for k, (name, x0, x1, col) in enumerate(STAGES):
    lead = 0 if k == 0 else NOTCH
    pts = [(x0 - lead, RIB_Y0), (x1 - NOTCH, RIB_Y0), (x1, RIB_Y0 + RIB_H / 2),
           (x1 - NOTCH, RIB_Y0 + RIB_H), (x0 - lead, RIB_Y0 + RIB_H),
           (x0, RIB_Y0 + RIB_H / 2)]
    if k == 0:
        pts = pts[:-1] + [(x0, RIB_Y0 + RIB_H / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=ps.tint(col, 0.22), ec=col,
                         lw=0.7, zorder=2))
    ax.text((x0 + x1) / 2 - NOTCH / 2, RIB_Y0 + RIB_H / 2, name, ha="center",
            va="center", fontsize=5.6, fontweight="bold", color=ps.INK, zorder=3)

# ---- 1. inputs --------------------------------------------------------------
b1 = box(1.0, 21.0, 14.0, 25.2, "Source split", "abundant labels", ps.BLUE)
b2 = box(1.0, 14.6, 14.0, 18.8, "Frozen model", "9 RSFMs", ps.TEAL)
b3 = box(1.0, 8.2, 14.0, 12.4, "Target split", r"unlabelled, $+\,n$/class", ps.BLUE)

# ---- 2. diagnose ------------------------------------------------------------
d1 = box(18.5, 21.0, 37.5, 25.2, r"Prior skew  $\mathbf{s}$",
         "max class share of target prior", ps.TEAL)
d2 = box(18.5, 14.6, 37.5, 18.8, r"Symmetric KL  $\mathbf{d}$",
         "Gaussian fit, source vs target", ps.TEAL)
d3 = box(18.5, 8.2, 37.5, 12.4, "Discriminator AUC",
         "flat across regimes, NOT usable", ps.RED, dashed=True)

# ---- 3. decide --------------------------------------------------------------
q1 = diamond(47.5, 23.1, 13.2, 7.6, r"$\mathbf{s}$ large?", "prior skewed")
q2 = diamond(47.5, 12.4, 13.2, 8.0, r"how large is $\mathbf{d}$?", None)

# ---- 4. adapt ---------------------------------------------------------------
t1 = box(58.0, 21.0, 83.5, 25.2, r"Adapter only    $\lambda \rightarrow \infty$",
         r"head held at $\theta^{*}$, lowest capacity", ps.BLUE)
t2 = box(58.0, 14.6, 83.5, 18.8, r"Adapter $+$ anchored head    $\lambda{=}10^{3}$",
         r"head moves, pulled back to $\theta^{*}$", ps.PURPLE)
t3 = box(58.0, 8.2, 83.5, 12.4, r"Adapter $+$ head    $\lambda = 0$",
         "head moves freely, highest capacity", ps.ORANGE)

# ---- 5. evaluate ------------------------------------------------------------
rect(86.5, 12.8, 99.5, 20.8, ps.TEAL)
ax.text(93.0, 19.3, "Accuracy", ha="center", va="center", fontsize=TXT,
        fontweight="bold", color=ps.INK, zorder=5)
ax.text(93.0, 15.6, "on the target rows not\nused for adaptation,\nunder blocked CV",
        ha="center", va="center", fontsize=4.3, color=ps.INK_2, zorder=5,
        linespacing=1.35)
ev = (86.5, 12.8, 99.5, 20.8)

# ---- the classification head ------------------------------------------------
HX0, HY0, HX1, HY1 = 1.0, 0.6, 99.5, 5.9
rect(HX0, HY0, HX1, HY1, ps.INK_2, fill=0.0, lw=0.85, z=3)
ax.add_patch(FancyBboxPatch((HX0, HY0), HX1 - HX0, HY1 - HY0,
                            boxstyle="round,pad=0,rounding_size=0.45",
                            fc="#ffffff", ec="none", zorder=2.5))
ax.text(2.4, HY1 - 1.5, "Classification head", fontsize=5.6, fontweight="bold",
        color=ps.INK, ha="left", va="center", zorder=5)
ax.text(2.4, HY0 + 1.4, "the only trainable part", fontsize=4.4,
        color=ps.INK_2, ha="left", va="center", zorder=5)

LAYERS = [(r"Linear  $d \rightarrow 256$", ps.PURPLE), ("LayerNorm", ps.TEAL),
          ("GELU", ps.TEAL), ("dropout 0.3", ps.TEAL),
          (r"Linear  $256 \rightarrow C$", ps.PURPLE)]
lx0, lx1, ly, lh, lgap = 24.0, 76.0, HY0 + 1.05, 3.1, 2.1
lw_ = (lx1 - lx0 - lgap * (len(LAYERS) - 1)) / len(LAYERS)
for k, (lab, col) in enumerate(LAYERS):
    x = lx0 + k * (lw_ + lgap)
    rect(x, ly, x + lw_, ly + lh, col, fill=0.13, lw=0.6, z=4)
    ax.text(x + lw_ / 2, ly + lh / 2, lab, ha="center", va="center",
            fontsize=4.6, color=ps.INK, zorder=5)
    if k < len(LAYERS) - 1:
        ax.annotate("", (x + lw_ + lgap - 0.1, ly + lh / 2), (x + lw_ + 0.1, ly + lh / 2),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=4.0, lw=0.5,
                                    color=ps.CONTEXT), zorder=5)
ax.text(88.0, HY1 - 1.5, r"adapter into both purple layers", fontsize=4.5,
        color=ps.INK_2, ha="center", va="center", zorder=5)
ax.text(88.0, HY0 + 1.4, r"LoRA $\cdot$ DoRA $\cdot$ IA$^{3}$  $\Rightarrow$  9 configs",
        fontsize=4.5, color=ps.INK_2, ha="center", va="center", zorder=5)

# ---- connectors -------------------------------------------------------------
elbow([(7.5, 21.0), (7.5, 18.8)])
elbow([(7.5, 12.4), (7.5, 14.6)])
elbow([(14.0, 16.7), (16.2, 16.7), (16.2, 23.1), (18.5, 23.1)])
elbow([(14.0, 16.7), (18.5, 16.7)])
elbow([(14.0, 16.7), (16.2, 16.7), (16.2, 10.3), (18.5, 10.3)],
      colour=ps.RED, dashed=True)
elbow([(37.5, 23.1), (40.9, 23.1)])
elbow([(37.5, 16.7), (39.6, 16.7), (39.6, 12.4), (41.0, 12.4)])
elbow([(47.5, 19.3), (47.5, 16.4)], label="no", lab_at=0, lab_dx=1.6, lab_dy=-2.1)
elbow([(54.1, 23.1), (58.0, 23.1)], label="yes", lab_at=0, lab_dx=1.9, lab_dy=0.55)
elbow([(54.1, 12.4), (55.6, 12.4), (55.6, 16.7), (58.0, 16.7)],
      label="small $d$", lab_at=2, lab_dx=-0.75, lab_dy=0.45)
elbow([(54.1, 12.4), (55.6, 12.4), (55.6, 10.3), (58.0, 10.3)],
      label="large $d$", lab_at=2, lab_dx=-0.75, lab_dy=-0.45, lab_va="top")
elbow([(83.5, 23.1), (85.2, 23.1), (85.2, 17.6), (86.5, 17.6)])
elbow([(83.5, 16.7), (86.5, 16.7)])
elbow([(83.5, 10.3), (85.2, 10.3), (85.2, 15.8), (86.5, 15.8)])
# cached embeddings feed the head; the three treatments act on its base weights
elbow([(14.0, 16.7), (16.2, 16.7), (16.2, 3.3), (24.0, 3.3)],
      colour=ps.CONTEXT, dashed=True)
ax.text(17.2, 6.4, "cached embeddings", fontsize=4.4, color=ps.CONTEXT,
        ha="left", va="bottom", zorder=6)
for x in (67.0, 73.5, 80.0):
    elbow([(x, 8.2), (x, 5.9)], colour=ps.INK_2, dashed=True, lw=0.6)
ax.text(57.0, 6.4, "three treatments of these base weights", fontsize=4.4,
        color=ps.INK_2, ha="right", va="bottom", zorder=6)

for p in ax.patches:
    p.set_clip_on(False)
for t in ax.texts:
    t.set_clip_on(False)

fig.subplots_adjust(left=0.004, right=0.996, top=0.995, bottom=0.005)
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"pipeline.{ext}", bbox_inches="tight", pad_inches=0.015)
print("wrote", OUT / "pipeline.pdf")
