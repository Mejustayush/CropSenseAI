"""Publication study-area map for the UP Rabi ground truth (paper Figure 1).

Layout, one row of three panels spanning both columns:
    (a) India with Uttar Pradesh located
    (b) Uttar Pradesh with its 75 district boundaries and all 20,249 sample points
    (c) the 20 KMeans blocks the spatial folds are drawn from

Kept to a single short row on purpose. A full-width float can only be set at the top
of a page in two-column mode, and an earlier two-row version was tall enough that
LaTeX could not place it at all and deferred it to the back of the paper.

Deliberately two inks plus outlines. Colouring the folds would need five categorical
hues, which fails the all-pairs normal-vision separation floor (worst pair dE 12.9
against a floor of 15), so fold membership is stated in the text instead.

Boundaries. The national outline is DataMeet's India boundary, which depicts the
country as India officially defines it, including Jammu and Kashmir, Ladakh and
Aksai Chin. GADM is NOT used for the national outline: its India stops at 35.5 N
and omits those territories, which is not an acceptable depiction for a paper
submitted to an Indian venue. GADM level 2 is still used for Uttar Pradesh's
district lines, which are internal and undisputed. Read as GeoJSON with shapely so
that geopandas/fiona are not required. Download once with --fetch.

Run:
    python 26_rabi_study_map_gis.py --fetch          # get boundaries (once)
    python 26_rabi_study_map_gis.py --emb-dir DIR    # build the figure
"""
import argparse
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch                      # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import Polygon as MplPoly     # noqa: E402
from scipy.spatial import ConvexHull                   # noqa: E402
from shapely.geometry import shape                    # noqa: E402
from sklearn.model_selection import GroupKFold        # noqa: E402

_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break

SERIES = "#2a78d6"     # the one data hue
LAND = "#eceee9"       # neutral land fill
LAND_2 = "#dfe3dc"     # highlighted land
CONTEXT = "#9aa0a6"    # district hairlines
INK = "#1a1a19"

STATE = "UttarPradesh"        # GADM writes it without a space
PRESENT = [10, 15, 23, 24, 29, 30, 32, 34, 38, 42]
GADM = {
    1: "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_1.json.zip",
    2: "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_2.json.zip",
}


def fetch(gis_dir):
    gis_dir.mkdir(parents=True, exist_ok=True)
    for lvl, url in GADM.items():
        z = gis_dir / f"gadm41_IND_{lvl}.json.zip"
        if not (gis_dir / f"gadm41_IND_{lvl}.json").exists():
            if not z.exists():
                print("downloading level", lvl)
                urllib.request.urlretrieve(url, z)
            with zipfile.ZipFile(z) as f:
                f.extractall(gis_dir)
        print("have level", lvl)


def geoms(path, key=None, value=None):
    """Shapely geometries from a GADM GeoJSON, optionally filtered on a property."""
    d = json.load(open(path, encoding="utf-8"))
    out = []
    for ft in d["features"]:
        if key and ft["properties"].get(key) != value:
            continue
        out.append(shape(ft["geometry"]))
    return out


def draw(ax, gs, face, edge, lw, z=1, alpha=1.0):
    """Draw shapely (multi)polygons as matplotlib patches, holes ignored."""
    for g in gs:
        parts = g.geoms if g.geom_type == "MultiPolygon" else [g]
        for p in parts:
            ax.add_patch(MplPoly(np.asarray(p.exterior.coords), closed=True,
                                 facecolor=face, edgecolor=edge, linewidth=lw,
                                 zorder=z, alpha=alpha))


def scalebar(ax, x, y, km, lat):
    """Horizontal bar `km` long, converted to degrees of longitude at latitude lat."""
    dx = km / (111.320 * np.cos(np.deg2rad(lat)))
    ax.plot([x, x + dx], [y, y], color=INK, lw=1.8, solid_capstyle="butt", zorder=9)
    for xx in (x, x + dx):
        ax.plot([xx, xx], [y, y + 0.10], color=INK, lw=1.0, zorder=9)
    ax.text(x + dx / 2, y + 0.16, f"{km} km", ha="center", va="bottom",
            fontsize=5.6, color=INK, zorder=9)


def north(ax, x, y):
    ax.annotate("N", xy=(x, y), xytext=(x, y - 0.62), ha="center", va="top",
                fontsize=6.2, color=INK, zorder=9,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9,
                                shrinkA=0, shrinkB=0))


def tidy(ax, lw=0.5):
    ax.set_aspect("equal")
    ax.tick_params(labelsize=5.6, colors=INK, length=1.8, width=0.4, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(lw)
        ax.spines[s].set_color(CONTEXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=None)
    ap.add_argument("--gis-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--n-blocks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    gis = Path(a.gis_dir) if a.gis_dir else root / "crop_ml_experiments/data/gis"
    if a.fetch:
        fetch(gis)
        return

    l1, l2 = gis / "gadm41_IND_1.json", gis / "gadm41_IND_2.json"
    ind = gis / "india_official_outline.geojson"
    if not l1.exists():
        sys.exit("boundaries missing - run with --fetch first")
    if not ind.exists():
        sys.exit("india_official_outline.geojson missing - see the module docstring")

    india = geoms(ind)
    up = geoms(l1, "NAME_1", STATE)
    districts = geoms(l2, "NAME_1", STATE)
    print(f"india outline polys {len(india)} | UP {len(up)} | districts {len(districts)}")
    ib = india[0].bounds
    print(f"  national outline reaches {ib[3]:.2f} N "
          f"({'includes' if ib[3] > 36.5 else 'OMITS'} the northern territories)")

    d = Path(a.emb_dir) if a.emb_dir else Path(__import__("config_v4").EMBEDDINGS_DIR)
    coords = np.load(d / "metadata_coords_lonlat.npy")
    labels = np.load(d / "metadata_labels_y.npy")
    clean = np.load(d / "metadata_index_all_clean.npy")
    blocks = np.load(d / f"metadata_spatial_blocks_k{a.n_blocks}_seed{a.seed}_clean.npy")
    keep = np.isin(labels[clean], PRESENT)
    xy = coords[clean][keep]
    y = labels[clean][keep]
    if len(xy) != len(blocks):
        raise RuntimeError(f"{len(xy)} rows vs {len(blocks)} block labels")
    print(f"points {len(xy)} | classes {len(set(y.tolist()))}")

    folds = list(GroupKFold(n_splits=5).split(y, y, groups=blocks))
    ub = up[0].bounds
    pad = 0.25
    xlim = (ub[0] - pad, ub[2] + pad)
    ylim = (ub[1] - pad, ub[3] + pad)
    midlat = (ub[1] + ub[3]) / 2

    fig = plt.figure(figsize=(3.33, 2.30), dpi=400)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.86, 1.22],
                          height_ratios=[1.0, 1.0], wspace=0.30, hspace=0.30,
                          left=0.115, right=0.99, top=0.935, bottom=0.09)

    # ---- (a) India, UP located -------------------------------------------
    axa = fig.add_subplot(gs[:, 0])
    draw(axa, india, LAND, "white", 0.2, z=1)
    draw(axa, up, SERIES, INK, 0.4, z=2)
    axa.set_xlim(67.0, 98.0)
    axa.set_ylim(6.5, 37.8)
    axa.set_title("(a) study region", fontsize=6.0, color=INK, loc="left", pad=1.5)
    tidy(axa)
    axa.set_xticks([70, 80, 90])
    axa.set_yticks([10, 20, 30])

    # ---- (b) UP districts + sample points --------------------------------
    axb = fig.add_subplot(gs[0, 1])
    draw(axb, up, LAND_2, "none", 0, z=1)
    draw(axb, districts, "none", CONTEXT, 0.22, z=2)
    draw(axb, up, "none", INK, 0.55, z=3)
    axb.scatter(xy[:, 0], xy[:, 1], s=0.30, c=SERIES, alpha=0.35, linewidths=0,
                rasterized=True, zorder=4)
    axb.set_xlim(*xlim)
    axb.set_ylim(ylim[0] - 0.55, ylim[1])
    axb.set_title(f"(b) {len(xy):,} fields, 75 districts", fontsize=6.6, color=INK,
                  loc="left", pad=2)
    scalebar(axb, xlim[0] + 0.55, ylim[0] - 0.34, 150, midlat)
    north(axb, xlim[1] - 0.35, ylim[1] - 0.20)
    tidy(axb)

    # ---- (c) the 20 spatial blocks ---------------------------------------
    axc = fig.add_subplot(gs[1, 1])
    draw(axc, up, LAND, "none", 0, z=1)
    draw(axc, up, "none", INK, 0.55, z=4)
    axc.scatter(xy[:, 0], xy[:, 1], s=0.30, c=CONTEXT, alpha=0.30, linewidths=0,
                rasterized=True, zorder=2)
    for b in np.unique(blocks):
        pts = xy[blocks == b]
        if len(pts) < 3:
            continue
        h = ConvexHull(pts)
        ring = np.vstack([pts[h.vertices], pts[h.vertices][:1]])
        axc.plot(ring[:, 0], ring[:, 1], color=SERIES, lw=0.45, alpha=0.9, zorder=3)
    axc.set_xlim(*xlim)
    axc.set_ylim(ylim[0] - 0.55, ylim[1])
    axc.set_title(f"(c) {len(np.unique(blocks))} spatial blocks", fontsize=6.6,
                  color=INK, loc="left", pad=2)
    tidy(axc)

    # every panel gets a light frame, so the three read as three panels
    for ax in (axa, axb, axc):
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(CONTEXT)
            ax.spines[side].set_linewidth(0.5)
    axc.set_xlabel("lon ($^\circ$E)", fontsize=5.4, color=INK, labelpad=0.5)
    for ax in (axa, axb):
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
    axa.set_ylabel("lat ($^\circ$N)", fontsize=5.4, color=INK, labelpad=0.5)
    for ax in (axa, axb, axc):
        ax.tick_params(labelsize=4.8, length=1.6, width=0.4, pad=1.0)

    # locator arrows from the highlighted state to the two panels that enlarge it
    for ax_to in (axb, axc):
        con = ConnectionPatch(xyA=(80.9, 26.8), coordsA=axa.transData,
                              xyB=(0.0, 0.5), coordsB=ax_to.transAxes,
                              arrowstyle="-|>", mutation_scale=5.0, lw=0.6,
                              color=INK, shrinkA=1.5, shrinkB=1.5, zorder=20)
        fig.add_artist(con)

    for i, (tr, te) in enumerate(folds):
        print(f"  fold {i+1}: held out {len(te):5d} fields, "
              f"blocks {sorted(set(blocks[te].tolist()))}")

    out = Path(a.out) if a.out else root / "paper/cods2026/figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "rabi_study_map.pdf", bbox_inches="tight")
    fig.savefig(out / "rabi_study_map.png", bbox_inches="tight")
    print("wrote", out / "rabi_study_map.pdf")


if __name__ == "__main__":
    main()
