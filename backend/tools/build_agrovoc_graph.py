"""
build_agrovoc_graph.py
----------------------
Map every crop class CropSense serves onto AGROVOC, FAO's agricultural thesaurus,
and save the part of its concept hierarchy those classes sit in.

Why: the deployed heads separate crop families far better than individual crops.
On the Uttar Pradesh head, grouping 13 crops into 8 hand written families lifted
macro-F1 from 29.18 to 39.15 (tools/experiment_label_space.py). AGROVOC replaces
that hand written grouping with a published one, applied the same way to all
three label sets.

AGROVOC describes a crop twice, and only one of the two fits a field:

  the product branch  (plant products > ...) classifies by use as food. It files
      chickpeas, lentils, peas and soybeans under "vegetables", mustard under
      "condiments", and sugar cane directly under "plant products". Correct for a
      market, wrong for a field: a chickpea field is a pulse field.
  the crop branch     (crops > ...) classifies what is grown: cereal crops, grain
      legumes, oil crops, vegetable crops, fibre crops, sugar crops, feed crops,
      fruit crops, nut crops. Above that it groups oil and fibre crops as
      industrial crops, and vegetable, sugar and fruit crops as food crops.

The product concepts do not link across to the crop branch, so each class is given
both: its product concept, which identifies the crop, and its crop-type concept,
which places it in the hierarchy. Families and distances come from the crop
branch. The crop-type choice is the one curated step; everything above it is
AGROVOC's own structure. Choices that override where AGROVOC files the product
carry a note.

Output: backend/ontology/agrovoc_graph.json. Committed, so experiments and serving
never depend on the AGROVOC endpoint being reachable.

Usage:
    python tools/build_agrovoc_graph.py
"""
from __future__ import annotations

import json
import time
from collections import deque
from datetime import date
from pathlib import Path

import requests

BACKEND_DIR = Path(__file__).resolve().parent.parent
OUT = BACKEND_DIR / "ontology" / "agrovoc_graph.json"

SPARQL = "https://agrovoc.fao.org/sparql"
BASE = "http://aims.fao.org/aos/agrovoc/"

#: AGROVOC crop-branch concepts used as crop types.
CROP_TYPES = {
    "c_25512": "cereal crops",
    "c_3351": "grain legumes",
    "c_5328": "oil crops",
    "c_8165": "vegetable crops",
    "c_7503": "sugar crops",
    "c_2876": "fibre crops",
    "c_2829": "feed crops",
    "c_3120": "fruit crops",
    "c_5266": "nut crops",
    "c_34134": "tree crops",
    "c_34007": "fallow",
    "c_6887": "scrublands",
}

#: class name -> (product or specific concept, crop-type concept, note)
CLASS_CONCEPTS = {
    "Wheat": ("c_8373", "c_25512", ""),
    "Winter Wheat": ("c_8412", "c_25512", ""),
    "Maize": ("c_12332", "c_25512", ""),
    "Corn": ("c_12332", "c_25512", "USDA Corn is maize"),
    "Rice": ("c_6599", "c_25512", ""),
    "Oats": ("c_5287", "c_25512", ""),
    "Triticale": ("c_7949", "c_25512", ""),
    "Sorghum": ("c_435824c5", "c_25512",
                "AGROVOC files sorghum under feed crops; USDA Sorghum is mostly grain sorghum"),
    "Dbl Crop WinWht/Corn": ("c_8412", "c_25512", "double crop, both components cereals"),
    "Dbl Crop Triticale/Corn": ("c_7949", "c_25512", "double crop, both components cereals"),
    "Dbl Crop WinWht/Sorghum": ("c_8412", "c_25512", "double crop, both components cereals"),
    "Dbl Crop WinWht/Soybeans": ("c_8412", "c_25512",
                                 "double crop, typed by its winter wheat component"),
    "Chickpea/Lentil": ("c_3351", "c_3351", "merged class, so the parent of both"),
    "Gram": ("c_9785", "c_3351", "gram is chickpea; AGROVOC's product branch files it under vegetables"),
    "Lentil": ("c_12140", "c_3351", "product branch files it under vegetables"),
    "Pea": ("c_13177", "c_3351",
            "Uttar Pradesh Rabi pea is largely a pulse; product branch files peas under vegetables"),
    "Green pea": ("c_13177", "c_3351",
                  "AgriFieldNet name for the same crop as Pea, kept on the same concept "
                  "so the two label sets agree"),
    "Pigeon pea": ("c_13356", "c_3351", ""),
    "Mustard": ("c_fd07a050", "c_5328",
                "mustard seed, under oilseeds; the plain 'mustard' concept is the condiment"),
    "Soybeans": ("c_14477", "c_5328",
                 "oil crop as in FAOSTAT; product branch files soybeans under vegetables"),
    "Vegetable": ("c_8165", "c_8165", "generic class"),
    "Cauliflower": ("c_1394", "c_8165", ""),
    "Potato": ("c_13551", "c_8165", "AGROVOC: root vegetables > vegetables"),
    "Garlic": ("c_11091", "c_8165", ""),
    "Tomatoes": ("c_7805", "c_8165", ""),
    "Sugarcane": ("c_7501", "c_7503", ""),
    "Cotton": ("c_1926", "c_2876", ""),
    "Barseem_Fodder": ("c_7911", "c_2829", "berseem, Trifolium alexandrinum"),
    "Alfalfa": ("c_4693", "c_2829", "Medicago sativa"),
    "Other Hay/Non Alfalfa": ("c_3508", "c_2829", ""),
    "Mango Orchard": ("c_12367", "c_3120", ""),
    "Grapes": ("c_3359", "c_3120", ""),
    "Olives": ("c_12926", "c_3120", ""),
    "Pomegranates": ("c_13505", "c_3120", ""),
    "Cherries": ("c_1534", "c_3120", ""),
    "Citrus": ("c_1641", "c_3120", ""),
    "Almonds": ("c_8734", "c_5266", ""),
    "Walnuts": ("c_15254", "c_5266", ""),
    "Pecans": ("c_13178", "c_5266", ""),
    "Pistachios": ("c_13413", "c_5266", ""),
    "Other Tree Crops": ("c_34134", "c_34134", ""),
    "Fallow": ("c_34007", "c_34007", "a land resource in AGROVOC, not a crop"),
    "Scrub": ("c_6887", "c_6887", "a land resource in AGROVOC, not a crop"),
}

#: Not classes, but placed in the same graph. The poppy field tested near Barabanki
#: came back as mustard: AGROVOC files poppy seed and mustard seed together under
#: oilseeds, so that was a within-family error.
EXTRA_CONCEPTS = {
    "opium poppy (taxon)": "c_5546",
    "poppy seed": "c_25498",
}

ANCESTORS = """PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT DISTINCT ?x ?xl ?p WHERE {
  <%s> skos:broader* ?x .
  ?x skos:prefLabel ?xl . FILTER(lang(?xl) = "en")
  OPTIONAL { ?x skos:broader ?p }
}"""


def sparql(session: requests.Session, query: str, attempts: int = 4) -> list[dict]:
    """The public endpoint returns 504 under load, so retry with backoff."""
    for i in range(attempts):
        try:
            r = session.post(SPARQL, data={"query": query},
                             headers={"Accept": "application/sparql-results+json"}, timeout=90)
            if r.ok:
                return r.json()["results"]["bindings"]
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError("AGROVOC SPARQL endpoint did not answer")


def main() -> int:
    session = requests.Session()
    uris = {BASE + c for c in CROP_TYPES}
    uris |= {BASE + p for p, _, _ in CLASS_CONCEPTS.values()}
    uris |= {BASE + c for c in EXTRA_CONCEPTS.values()}

    nodes, edges = {}, set()
    for i, uri in enumerate(sorted(uris), 1):
        rows = sparql(session, ANCESTORS % uri)
        if not rows:
            raise RuntimeError(f"{uri} not found in AGROVOC")
        for row in rows:
            x = row["x"]["value"]
            nodes[x] = row["xl"]["value"]
            if "p" in row:
                edges.add((x, row["p"]["value"]))
        print(f"  ancestors fetched {i}/{len(uris)}", end="\r")
    print()

    class_concepts = {
        name: {"concept": BASE + p, "concept_label": nodes[BASE + p],
               "crop_type": BASE + t, "crop_type_label": nodes[BASE + t], "note": note}
        for name, (p, t, note) in CLASS_CONCEPTS.items()
    }
    graph = {
        "source": SPARQL,
        "retrieved": date.today().isoformat(),
        "class_concepts": class_concepts,
        "extra_concepts": {k: BASE + v for k, v in EXTRA_CONCEPTS.items()},
        "nodes": nodes,
        "edges": sorted([list(e) for e in edges]),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(graph, indent=1, ensure_ascii=False), encoding="utf-8")

    parents: dict[str, list[str]] = {}
    for child, parent in edges:
        parents.setdefault(child, []).append(parent)

    def chain(uri: str) -> str:
        order, seen, q = [], {uri}, deque([uri])
        while q:
            u = q.popleft()
            order.append(nodes[u])
            for p in parents.get(u, []):
                if p not in seen:
                    seen.add(p)
                    q.append(p)
        return " > ".join(order[:5])

    print(f"{len(nodes)} concepts, {len(edges)} broader links -> {OUT}\n")
    print("crop types (crop branch):")
    for code in CROP_TYPES:
        print(f"  {chain(BASE + code)}")
    print("\nclasses:")
    for name, cc in class_concepts.items():
        print(f"  {name:26s} {cc['crop_type_label']:16s} product: {chain(cc['concept'])}")
    for name, uri in graph["extra_concepts"].items():
        print(f"  [{name}] {chain(uri)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
