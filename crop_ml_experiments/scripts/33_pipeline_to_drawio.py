"""Emit the architecture diagram as a .drawio file, from the same coordinates.

The PDF that goes into the paper is produced by 32_pipeline_diagram.py. This writes an
editable copy for hand adjustment. Both read the same table below, so the two stay in
step as long as edits are made here and not only in draw.io.

Percentage units are scaled up by SCALE and the y axis is flipped, because draw.io
measures from the top left in pixels.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[2] / "paper" / "cods2026" / "figures"
SCALE, HEIGHT = 11.0, 31.0

BLUE, ORANGE, PURPLE, TEAL, RED = "#1f6feb", "#e8590c", "#7048e8", "#0d9488", "#c2255c"
INK, INK_2, GREY = "#14171a", "#4b5563", "#9aa0a6"


def tint(hex_colour, amount=0.12):
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    f = 1 - amount
    return "#%02x%02x%02x" % (round(r + (255 - r) * f), round(g + (255 - g) * f),
                              round(b + (255 - b) * f))


def X(v):
    return round(v * SCALE, 1)


def Y(v):
    return round((HEIGHT - v) * SCALE, 1)


cells = []


def node(cid, x0, y0, x1, y1, title, sub=None, colour=BLUE, dashed=False, shape="box"):
    """A box or rhombus. Title bold, subtitle a size smaller, matching the PDF."""
    val = "&lt;b&gt;" + escape(title) + "&lt;/b&gt;"
    if sub:
        val += "&lt;br&gt;&lt;font style=&quot;font-size:8px;&quot;&gt;" \
               + escape(sub) + "&lt;/font&gt;"
    style = ("rhombus;" if shape == "rhombus" else "rounded=1;arcSize=6;") + \
            ("whiteSpace=wrap;html=1;fillColor=%s;strokeColor=%s;fontSize=10;"
             "fontColor=%s;align=center;verticalAlign=middle;"
             % (tint(colour, 0.10), colour, INK)) + \
            ("dashed=1;dashPattern=3 2;" if dashed else "")
    cells.append(
        '        <mxCell id="%s" value="%s" style="%s" vertex="1" parent="1">\n'
        '          <mxGeometry x="%s" y="%s" width="%s" height="%s" as="geometry" />\n'
        '        </mxCell>' % (cid, val, style, X(x0), Y(y1), X(x1 - x0), Y(y0) - Y(y1)))


def chevron(cid, x0, x1, y0, y1, title, colour):
    style = ("shape=step;perimeter=stepPerimeter;whiteSpace=wrap;html=1;fixedSize=1;"
             "size=14;fillColor=%s;strokeColor=%s;fontSize=10;fontStyle=1;fontColor=%s;"
             % (tint(colour, 0.22), colour, INK))
    cells.append(
        '        <mxCell id="%s" value="%s" style="%s" vertex="1" parent="1">\n'
        '          <mxGeometry x="%s" y="%s" width="%s" height="%s" as="geometry" />\n'
        '        </mxCell>' % (cid, escape(title), style, X(x0), Y(y1), X(x1 - x0),
                               Y(y0) - Y(y1)))


def label(cid, x, y, text, size=8, colour=INK_2, bold=False, w=30, align="center"):
    style = ("text;html=1;strokeColor=none;fillColor=none;align=%s;verticalAlign=middle;"
             "fontSize=%s;fontColor=%s;%s" % (align, size, colour,
                                              "fontStyle=1;" if bold else ""))
    cells.append(
        '        <mxCell id="%s" value="%s" style="%s" vertex="1" parent="1">\n'
        '          <mxGeometry x="%s" y="%s" width="%s" height="16" as="geometry" />\n'
        '        </mxCell>' % (cid, escape(text), style, X(x), Y(y) - 8, X(w)))


def edge(cid, src, tgt, text="", dashed=False, colour=INK_2):
    style = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=%s;fontSize=8;"
             "fontColor=%s;endArrow=blockThin;endFill=1;" % (colour, INK_2)) + \
            ("dashed=1;dashPattern=3 2;" if dashed else "")
    cells.append(
        '        <mxCell id="%s" value="%s" style="%s" edge="1" parent="1" '
        'source="%s" target="%s">\n'
        '          <mxGeometry relative="1" as="geometry" />\n'
        '        </mxCell>' % (cid, escape(text), style, src, tgt))


# ---- the same table 32_pipeline_diagram.py draws ---------------------------
chevron("s1", 0.5, 15.5, 27.0, 30.6, "1. Inputs", BLUE)
chevron("s2", 15.5, 40.0, 27.0, 30.6, "2. Diagnose  (no target labels)", TEAL)
chevron("s3", 40.0, 56.5, 27.0, 30.6, "3. Decide", ORANGE)
chevron("s4", 56.5, 85.0, 27.0, 30.6, "4. Adapt  (n labels per class)", PURPLE)
chevron("s5", 85.0, 99.5, 27.0, 30.6, "5. Evaluate", TEAL)

node("b1", 1.0, 21.0, 14.0, 25.2, "Source split", "abundant labels", BLUE)
node("b2", 1.0, 14.6, 14.0, 18.8, "Frozen model", "9 RSFMs", TEAL)
node("b3", 1.0, 8.2, 14.0, 12.4, "Target split", "unlabelled, + n/class", BLUE)

node("d1", 18.5, 21.0, 37.5, 25.2, "Prior skew  s", "max class share of target prior", TEAL)
node("d2", 18.5, 14.6, 37.5, 18.8, "Symmetric KL  d", "Gaussian fit, source vs target", TEAL)
node("d3", 18.5, 8.2, 37.5, 12.4, "Discriminator AUC",
     "flat across regimes, NOT usable", RED, dashed=True)

node("q1", 40.9, 18.6, 54.1, 26.6, "s large?", "prior skewed", ORANGE, shape="rhombus")
node("q2", 40.9, 8.4, 54.1, 16.4, "how large is d?", None, ORANGE, shape="rhombus")

node("t1", 58.0, 21.0, 83.5, 25.2, "Adapter only    λ → ∞",
     "head held at θ*, lowest capacity", BLUE)
node("t2", 58.0, 14.6, 83.5, 18.8, "Adapter + anchored head    λ = 10³",
     "head moves, pulled back to θ*", PURPLE)
node("t3", 58.0, 8.2, 83.5, 12.4, "Adapter + head    λ = 0",
     "head moves freely, highest capacity", ORANGE)

node("ev", 86.5, 12.8, 99.5, 20.8, "Accuracy",
     "on the target rows not used for adaptation, under blocked CV", TEAL)

# the classification head, a group with its layer sequence nested inside
cells.append(
    '        <mxCell id="hd" value="" style="rounded=1;arcSize=4;whiteSpace=wrap;html=1;'
    'fillColor=#ffffff;strokeColor=%s;strokeWidth=1.2;" vertex="1" parent="1">\n'
    '          <mxGeometry x="%s" y="%s" width="%s" height="%s" as="geometry" />\n'
    '        </mxCell>' % (INK_2, X(1.0), Y(5.9), X(98.5), Y(0.6) - Y(5.9)))
label("hdt", 2.4, 4.4, "Classification head", size=10, colour=INK, bold=True,
      w=22, align="left")
label("hds", 2.4, 2.0, "the only trainable part", size=8, w=22, align="left")
LAYERS = [("l1", "Linear  d → 256", PURPLE), ("l2", "LayerNorm", TEAL),
          ("l3", "GELU", TEAL), ("l4", "dropout 0.3", TEAL),
          ("l5", "Linear  256 → C", PURPLE)]
lx0, lx1, gap = 24.0, 76.0, 2.1
wid = (lx1 - lx0 - gap * 4) / 5
for k, (cid, lab, col) in enumerate(LAYERS):
    x = lx0 + k * (wid + gap)
    node(cid, x, 1.65, x + wid, 4.75, lab, None, col)
for k in range(4):
    edge("le%d" % k, LAYERS[k][0], LAYERS[k + 1][0])
label("adl", 78.0, 4.4, "adapter into both purple layers", w=20, align="center")
label("ad2", 78.0, 2.0, "LoRA · DoRA · IA³  ⇒  9 configs", w=20,
      align="center")

edge("e1", "b1", "b2")
edge("e2", "b3", "b2")
edge("e3", "b2", "d1")
edge("e4", "b2", "d2")
edge("e5", "b2", "d3", dashed=True, colour=RED)
edge("e6", "d1", "q1")
edge("e7", "d2", "q2")
edge("e8", "q1", "q2", "no")
edge("e9", "q1", "t1", "yes")
edge("e10", "q2", "t2", "small d")
edge("e11", "q2", "t3", "large d")
edge("e12", "t1", "ev")
edge("e13", "t2", "ev")
edge("e14", "t3", "ev")
edge("e15", "b2", "hd", "cached embeddings", dashed=True, colour=GREY)
edge("e16", "t3", "hd", "three treatments of these base weights", dashed=True)

xml = ('<mxfile host="app.diagrams.net">\n'
       '  <diagram id="pipeline" name="pipeline">\n'
       '    <mxGraphModel dx="1400" dy="800" grid="1" gridSize="10" guides="1" '
       'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
       'pageWidth="1150" pageHeight="380" math="0" shadow="0">\n'
       '      <root>\n        <mxCell id="0" />\n        <mxCell id="1" parent="0" />\n'
       + '\n'.join(cells) +
       '\n      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n')

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "pipeline.drawio").write_text(xml, encoding="utf-8")

import xml.etree.ElementTree as ET
r = ET.fromstring(xml)
C = r.findall(".//mxCell")
V = [c for c in C if c.get("vertex") == "1"]
E = [c for c in C if c.get("edge") == "1"]
ids = {c.get("id") for c in V}
bad = [c.get("id") for c in E if c.get("source") not in ids or c.get("target") not in ids]
print("wrote", OUT / "pipeline.drawio")
print(f"valid XML. boxes {len(V)}, arrows {len(E)}")
print("edges with a missing endpoint:", bad or "none")
