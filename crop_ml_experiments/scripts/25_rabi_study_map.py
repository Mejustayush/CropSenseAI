"""Study map for the in-house UP Rabi ground truth (paper Figure 1).

Two panels, one column wide:
  (a) all 20,249 field centroids that survive the class filter, over the study area
  (b) the same points in grey with the 20 KMeans block boundaries drawn as convex
      hulls, which is the geometry the blocked cross-validation actually uses

Deliberately two inks plus black outlines: one data hue, one recessive context
grey. Colouring the 20 blocks (or even the 5 folds) would need more categorical
hues than a scatter can carry without pairs becoming indistinguishable under
colour-vision deficiency, and the blocking geometry is what the reader needs, not
block identity.

Reads the aligned metadata written by build_aligned_index.py. The class filter
here must stay identical to rabi_data._class_mask, otherwise the figure describes
a different row set than the tables do.

Run:  python 25_rabi_study_map.py [--emb-dir DIR] [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
from scipy.spatial import ConvexHull      # noqa: E402
from sklearn.model_selection import GroupKFold   # noqa: E402

_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break

SERIES = "#2a78d6"      # the one data hue
CONTEXT = "#9aa0a6"     # recessive grey for de-emphasised points
INK = "#1a1a19"

# Raw 45-class ids kept by config.RABI_PRESENT_CLASS_INDICES. Hardcoded so the
# figure can be built from the metadata alone, and asserted against the block
# file's length so a drift in either cannot pass silently.
PRESENT = [10, 15, 23, 24, 29, 30, 32, 34, 38, 42]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=None,
                    help="directory holding metadata_*.npy (default: from config_v4)")
    ap.add_argument("--out", default=None, help="output directory for the figure")
    ap.add_argument("--n-blocks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.emb_dir:
        d = Path(args.emb_dir)
    else:
        import config_v4 as config
        d = Path(config.EMBEDDINGS_DIR)

    coords = np.load(d / "metadata_coords_lonlat.npy")
    labels = np.load(d / "metadata_labels_y.npy")
    clean = np.load(d / "metadata_index_all_clean.npy")
    blocks = np.load(d / f"metadata_spatial_blocks_k{args.n_blocks}_seed{args.seed}_clean.npy")
    names = json.load(open(d / "class_names.json"))

    keep = np.isin(labels[clean], PRESENT)
    xy = coords[clean][keep]
    y = labels[clean][keep]
    if len(xy) != len(blocks):
        raise RuntimeError(
            f"class filter yields {len(xy)} rows but the block file has {len(blocks)}. "
            "PRESENT is out of sync with config.RABI_PRESENT_CLASS_INDICES."
        )

    wheat = (y == 42).mean()
    print(f"rows {len(xy)} | classes {len(set(y.tolist()))} | Wheat {wheat:.4f}")
    print(f"lon {xy[:,0].min():.3f}..{xy[:,0].max():.3f}  "
          f"lat {xy[:,1].min():.3f}..{xy[:,1].max():.3f}")
    for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(y, y, groups=blocks)):
        print(f"  fold{i} test n={len(te):5d} blocks={sorted(set(blocks[te].tolist()))}")

    # Side by side, not stacked: stacked cost 5.0in of a 9.25in column, which is
    # most of a sixth of the paper. Two panels at 1.9in read the same and cost less.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.4, 1.95), dpi=400)

    ax1.scatter(xy[:, 0], xy[:, 1], s=0.7, c=SERIES, alpha=0.30,
                linewidths=0, rasterized=True)
    ax1.set_title(f"(a) {len(xy):,} centroids", fontsize=7, color=INK, loc="left", pad=3)

    ax2.scatter(xy[:, 0], xy[:, 1], s=0.7, c=CONTEXT, alpha=0.30,
                linewidths=0, rasterized=True)
    for b in np.unique(blocks):
        pts = xy[blocks == b]
        if len(pts) < 3:
            continue
        h = ConvexHull(pts)
        ring = np.vstack([pts[h.vertices], pts[h.vertices][:1]])
        ax2.plot(ring[:, 0], ring[:, 1], color=INK, lw=0.6, alpha=0.85)
    ax2.set_title(f"(b) {len(np.unique(blocks))} blocks", fontsize=7, color=INK,
                  loc="left", pad=3)

    for ax in (ax1, ax2):
        ax.set_aspect("equal")
        ax.set_xlabel("longitude ($^\\circ$E)", fontsize=7, color=INK)
        ax.set_ylabel("latitude ($^\\circ$N)", fontsize=7, color=INK)
        ax.tick_params(labelsize=6.5, colors=INK, length=2, width=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_linewidth(0.5)
            ax.spines[s].set_color(CONTEXT)

    fig.tight_layout(pad=0.4)
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[2] / "paper/cods2026/figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out / f"rabi_study_map.{ext}"
        fig.savefig(p, bbox_inches="tight")
        print("wrote", p)


if __name__ == "__main__":
    main()
