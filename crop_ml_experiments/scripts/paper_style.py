"""One place for the paper's figure style, so every figure looks like the same document.

The categorical palette passes the six checks of the dataviz validator against a light
surface: lightness band, chroma floor, CVD separation (worst adjacent pair 20.4 deutan),
normal-vision floor (27.6) and 3:1 contrast. Do not substitute a colour here without
re-running the validator.
"""
import matplotlib as mpl

# --- categorical, in fixed order. Never cycle, never reorder per chart. -------
BLUE = "#1f6feb"   # holding / capacity / adapter only
ORANGE = "#e8590c"  # updating / anchor  / adapter + head
PURPLE = "#7048e8"  # anchored          / adapter + anchored head
TEAL = "#0d9488"   # spare fourth slot
SERIES = [BLUE, ORANGE, PURPLE, TEAL]

# --- ink and surface ----------------------------------------------------------
INK = "#14171a"        # primary text
INK_2 = "#4b5563"      # secondary text
CONTEXT = "#9aa0a6"    # axes, rules
FAINT = "#e5e7eb"      # dividers
SURFACE = "#ffffff"
BAND = "#f6f7f9"       # stage bands in the block diagram
RED = "#c2255c"        # reserved: the measurement that is not usable


def tint(hex_colour, amount=0.12):
    """A pale fill of a series colour, for box interiors."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r = round(r + (255 - r) * (1 - amount))
    g = round(g + (255 - g) * (1 - amount))
    b = round(b + (255 - b) * (1 - amount))
    return f"#{r:02x}{g:02x}{b:02x}"


def apply(base=7.0):
    """Typography and axis defaults. base is the body font size in points."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": base,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": CONTEXT,
        "axes.linewidth": 0.6,
        "axes.titlesize": base + 0.8,
        "axes.titleweight": "bold",
        "axes.labelsize": base - 0.4,
        "axes.grid": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": base - 1.0,
        "ytick.labelsize": base - 1.0,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "legend.frameon": False,
        "legend.fontsize": base - 1.0,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
