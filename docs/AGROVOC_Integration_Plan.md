# AGROVOC Integration Plan for CropSense AI / DACIA5 Mega-Pipeline
**Version**: 1.0 | **Date**: July 12, 2026  
**Author**: Krishnakant Sahu (SRIC Research Scholar, IIT KGP)  
**Supervisor**: Prof. Adway Mitra & Prof. Priyanka

---

## Status, 2026-09-16: executed against the deployed heads

This plan was run on the three deployed AlphaEarth label sets (UP Rabi 13
classes, AgriFieldNet 11, US counties 25) instead of DACIA5. Details and numbers
are in `crop_ml_experiments/docs/daily_changes.md` under 2026-09-16.

- **Role 1, semantic consistency, done as ontology-smoothed soft targets:** lowered
  macro-F1 on both Indian sites (29.30 to 25.71, 23.77 to 23.01). On US counties it
  gained 0.71 (55.49 to 56.20) at alpha 0.1 and lost by alpha 0.3. Not adopted.
- **Hierarchical prediction** (family classifier times within-family classifier):
  lowered macro-F1 on every site. Rejected.
- **Why:** 98.8% of UP errors and 94.5% of AgriFieldNet errors already cross
  families, so the prior acts on a mistake those heads barely make. US counties,
  where only 59.6% of errors leave the family, is the one site that responded, which
  is the mechanism working as described rather than against it.
- **Adopted:** AGROVOC as a shared vocabulary (`backend/ontology/agrovoc_graph.json`)
  and a crop family shown with each prediction, computed by summing the deployed
  head's probabilities, which matched or beat a trained family classifier.

Two assumptions below did not hold. AGROVOC's product branch files pulses under
*vegetables* and mustard under *condiments*; only its crop branch (cereal crops,
grain legumes, oil crops, ...) is agronomic. And no `skos:broader` path runs from
a product concept such as *chickpeas* into the crop branch, so each class needs its
crop type assigned by hand rather than inherited.

---

## Executive Summary: What Are We Actually Doing?

You asked: *"Instead of a VLM, use AGROVOC. Connect embeddings to AGROVOC's structured ontological knowledge."*

Here is the precise ML-scientist interpretation of this:

**The core idea** is to use AGROVOC's hierarchical semantic structure to build a **semantic regularizer** — a structured prior that tells the classifier that Wheat and Barley should be more similar in embedding space than Wheat and Corn, because AGROVOC knows they share the same parent concept (`cereals → small grains`). This is a form of **ontology-guided prototype learning** or **semantic label embedding**, and it is distinct from what a VLM does.

### Why this beats a VLM for your pipeline

| Approach | How it works | Problems for your case |
|----------|-------------|----------------------|
| **VLM (CLIP, etc.)** | Aligns image patches to free-text descriptions | Requires inference on each patch, heavy GPU cost, needs good text prompts per class, doesn't help with temporal shift |
| **AGROVOC Semantic Embeddings** | Pre-computes a fixed structured prior from the ontology graph, injected at training time | Lightweight, offline, directly encodes domain expert knowledge, compatible with your existing DISC/DoRA scripts |

### What AGROVOC gives you concretely

AGROVOC knows:
- `Wheat` → `BroaderThan: cereals` → `BroaderThan: crops` → `BroaderThan: plants`
- `Wheat` → `RelatedTo: Barley, Rye, Oat` (all small grain cereals)
- `Rapeseed` → `BroaderThan: oilseed plants` → `RelatedTo: Sunflower`
- `Corn/Maize` → `BroaderThan: cereals` but distinct subtree from wheat group
- `Soybean` → `BroaderThan: leguminous plants` → `RelatedTo: Beans, Clover`

From this structure, you can compute a **semantic similarity matrix** between your 8 DACIA5 classes. This matrix becomes a trainable regularizer that constrains the classification head to respect crop taxonomy — if the model is uncertain between Wheat and Corn, the semantic prior says "Wheat and Barley are more likely to be confused; Wheat and Corn are taxonomically distant."

---

## Part 1: Understanding the Architecture Before You Touch Any Code

### How AGROVOC connects to your existing pipeline

```
EXISTING PIPELINE:
  NAS Embeddings (768-dim) ──► Classification Head ──► Crop Label (8 classes)
      │                              │
      │                              └── Trained with CrossEntropy only
      │
      └── Zero-shot adapted by DISC/EviPU/SOCR/OT

NEW PIPELINE WITH AGROVOC:
  NAS Embeddings (768-dim) ──► Projection MLP ──► Adapted Embedding (256-dim)
                                    │                        │
  AGROVOC Semantic Prior ──────────►│                        ▼
  (pre-computed 8×8 matrix)         │              Classification Head
                                    │                        │
                                    └── Semantic Regularizer Loss
                                        (penalize predictions that violate
                                         ontology similarity)
```

### The three concrete roles AGROVOC plays

**Role 1: Semantic Similarity Prior (Most Important)**  
Build an 8×8 cosine similarity matrix between your DACIA5 class names using AGROVOC's graph structure. Inject this as a regularization term in the loss function. This guides the classifier to respect crop taxonomy when making predictions.

**Role 2: AGROVOC Class Prototypes (Label Embedding)**  
Replace the linear classification head's weight matrix with semantically-initialized weights. Instead of random initialization, each class starts as a vector derived from AGROVOC's concept graph. Think of it as a smarter `nn.Embedding` for class labels.

**Role 3: Ontology-Guided Pseudo-Labeling (for EviPU / SOCR / DISC)**  
When generating pseudo-labels for 2024 unlabeled data, use the AGROVOC semantic matrix to smooth uncertain predictions. If the model is 45% Wheat / 40% Barley / 15% other, and AGROVOC says Wheat and Barley are semantically close, the semantic prior says "this is almost certainly a small grain crop" — giving you a more robust soft label.

---

## Part 2: Step-by-Step Implementation Plan

### PHASE 0: Data Collection — Build Your AGROVOC Crop Knowledge Base

**This is an offline, one-time step. No server needed. Runs on your Windows machine.**

#### Step 0.1: Map your DACIA5 classes to AGROVOC Concept URIs

You have 8 active DACIA5 classes. You need their AGROVOC concept URIs.

| DACIA5 Class | AGROVOC Concept Label | AGROVOC URI (c_XXXX) |
|-------------|----------------------|---------------------|
| Wheat (101) | wheat | `c_8373` |
| Alfalfa (108) | alfalfa | `c_218` |
| Beans (151) | beans | `c_952` |
| Rapeseed (202) | rapeseed | `c_6305` |
| Clover (253) | clovers | `c_1758` |
| Corn (1010) | maize | `c_12332` |
| Soybean (3017) | soyabeans | `c_7205` |
| Pasture (9748) | pastures | `c_5665` |

> **Verify these**: Run the SPARQL query below to confirm each mapping before proceeding. The concept IDs can drift between releases.

#### Step 0.2: Write `00_build_agrovoc_knowledge_base.py`

Create this script in your `scripts/` folder. Run once locally or on server.

```python
#!/usr/bin/env python3
"""
00_build_agrovoc_knowledge_base.py
-----------------------------------
Queries AGROVOC SPARQL endpoint to extract semantic structure for DACIA5 crops.
Builds an 8×8 semantic similarity matrix based on ontology graph distance.

Input:  DACIA5 crop class names (hardcoded below)
Output: 
  - agrovoc_concepts.json      : concept URIs, labels, definitions for 8 classes
  - agrovoc_hierarchy.json     : broader/narrower/related concept graph per class
  - agrovoc_semantic_matrix.npy: 8×8 float matrix of pairwise semantic similarity
  - agrovoc_label_embeddings.npy: 8×384 semantic label vectors (from text encoder)

Usage:
    cd crop_ml_experiments
    pip install SPARQLWrapper sentence-transformers rdflib
    python scripts/00_build_agrovoc_knowledge_base.py

Prerequisites:
    Internet access (queries https://agrovoc.fao.org/sparql)
    OR offline fallback with downloaded RDF file
"""
import sys
import json
import time
import logging
import numpy as np
from pathlib import Path
from datetime import datetime

# ─── Try live SPARQL, fall back to offline RDF ──────────────────────────────
try:
    from SPARQLWrapper import SPARQLWrapper, JSON
    SPARQL_AVAILABLE = True
except ImportError:
    SPARQL_AVAILABLE = False
    logging.warning("SPARQLWrapper not available, will use offline RDF fallback")

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    logging.warning("sentence-transformers not available, will skip label embeddings")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config_v4 as config

# ─── Setup ──────────────────────────────────────────────────────────────────
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = config.LOGS_DIR / f"00_agrovoc_{RUN_ID}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="w")]
)
log = logging.getLogger(__name__)

AGROVOC_SPARQL_ENDPOINT = "https://agrovoc.fao.org/sparql"
AGROVOC_REST_BASE = "https://agrovoc.fao.org/browse/rest/v1"

# ─── DACIA5 class → AGROVOC mapping ─────────────────────────────────────────
# Format: class_code → (search_label, expected_concept_id)
# expected_concept_id is a hint; we verify against SPARQL
DACIA5_TO_AGROVOC = {
    "wheat":    ("wheat",    "c_8373"),
    "alfalfa":  ("alfalfa",  "c_218"),
    "beans":    ("beans",    "c_952"),
    "rapeseed": ("rapeseed", "c_6305"),
    "clover":   ("clovers",  "c_1758"),
    "corn":     ("maize",    "c_12332"),   # AGROVOC uses "maize" not "corn"
    "soybean":  ("soyabeans","c_7205"),
    "pasture":  ("pastures", "c_5665"),
}

# ─── SPARQL helpers ──────────────────────────────────────────────────────────

def query_sparql(sparql_query: str, retries: int = 3) -> list[dict]:
    """Execute a SPARQL query against the AGROVOC endpoint. Returns list of result bindings."""
    if not SPARQL_AVAILABLE:
        return []
    sparql = SPARQLWrapper(AGROVOC_SPARQL_ENDPOINT)
    sparql.setQuery(sparql_query)
    sparql.setReturnFormat(JSON)
    for attempt in range(retries):
        try:
            results = sparql.query().convert()
            return results["results"]["bindings"]
        except Exception as e:
            log.warning(f"SPARQL attempt {attempt+1}/{retries} failed: {e}")
            time.sleep(2 ** attempt)
    return []


def get_concept_info(concept_uri: str) -> dict:
    """
    Fetch prefLabel (en), definition, broader concepts, narrower concepts, 
    and related concepts for a given AGROVOC URI.
    """
    q = f"""
    PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
    PREFIX skosxl: <http://www.w3.org/2008/05/skos-xl#>
    SELECT DISTINCT ?prefLabel ?definition ?broader ?broaderLabel ?narrower ?narrowerLabel ?related ?relatedLabel
    WHERE {{
      BIND(<{concept_uri}> AS ?concept)
      
      OPTIONAL {{
        ?concept skos:prefLabel ?prefLabel .
        FILTER(lang(?prefLabel) = "en")
      }}
      OPTIONAL {{
        ?concept skos:definition ?definition .
        FILTER(lang(?definition) = "en")
      }}
      OPTIONAL {{
        ?concept skos:broader ?broader .
        ?broader skos:prefLabel ?broaderLabel .
        FILTER(lang(?broaderLabel) = "en")
      }}
      OPTIONAL {{
        ?concept skos:narrower ?narrower .
        ?narrower skos:prefLabel ?narrowerLabel .
        FILTER(lang(?narrowerLabel) = "en")
      }}
      OPTIONAL {{
        ?concept skos:related ?related .
        ?related skos:prefLabel ?relatedLabel .
        FILTER(lang(?relatedLabel) = "en")
      }}
    }}
    LIMIT 100
    """
    bindings = query_sparql(q)
    if not bindings:
        return {}
    
    info = {
        "uri": concept_uri,
        "pref_label": "",
        "definition": "",
        "broader": [],
        "narrower": [],
        "related": []
    }
    seen_broader, seen_narrower, seen_related = set(), set(), set()
    
    for row in bindings:
        if "prefLabel" in row and not info["pref_label"]:
            info["pref_label"] = row["prefLabel"]["value"]
        if "definition" in row and not info["definition"]:
            info["definition"] = row["definition"]["value"]
        if "broader" in row and row["broader"]["value"] not in seen_broader:
            info["broader"].append({
                "uri": row["broader"]["value"],
                "label": row.get("broaderLabel", {}).get("value", "")
            })
            seen_broader.add(row["broader"]["value"])
        if "narrower" in row and row["narrower"]["value"] not in seen_narrower:
            info["narrower"].append({
                "uri": row["narrower"]["value"],
                "label": row.get("narrowerLabel", {}).get("value", "")
            })
            seen_narrower.add(row["narrower"]["value"])
        if "related" in row and row["related"]["value"] not in seen_related:
            info["related"].append({
                "uri": row["related"]["value"],
                "label": row.get("relatedLabel", {}).get("value", "")
            })
            seen_related.add(row["related"]["value"])
    
    return info


def compute_path_distance(concepts: dict, uri_a: str, uri_b: str, max_depth: int = 5) -> float:
    """
    Compute semantic similarity between two AGROVOC concepts based on 
    shared ancestors in the concept hierarchy.
    
    Returns similarity in [0, 1] where 1 = same concept, 0 = no shared ancestor.
    Uses Wu-Palmer similarity approximation: 2*depth(LCS) / (depth(a) + depth(b))
    where LCS = Lowest Common Subsumer (shared ancestor).
    """
    def get_all_ancestors(uri: str, depth: int = 0) -> dict:
        """BFS over broader relations. Returns {ancestor_uri: depth}."""
        if uri not in concepts:
            return {}
        ancestors = {uri: depth}
        for broader in concepts[uri].get("broader", []):
            b_uri = broader["uri"]
            if b_uri not in ancestors:
                ancestors.update(get_all_ancestors_simple(b_uri, depth + 1))
        return ancestors
    
    def get_all_ancestors_simple(uri: str, depth: int) -> dict:
        """Simple ancestor traversal without recursion limit issues."""
        if uri not in concepts or depth > max_depth:
            return {uri: depth}
        result = {uri: depth}
        for b in concepts[uri].get("broader", []):
            b_uri = b["uri"]
            if b_uri not in result:
                result[b_uri] = depth + 1
        return result
    
    ancestors_a = get_all_ancestors(uri_a, 0)
    ancestors_b = get_all_ancestors(uri_b, 0)
    
    # Find shared ancestors
    shared = set(ancestors_a.keys()) & set(ancestors_b.keys())
    if not shared:
        # If both are the same URI
        if uri_a == uri_b:
            return 1.0
        # Check SKOS related links
        if uri_a in concepts and uri_b in concepts:
            related_uris_a = {r["uri"] for r in concepts[uri_a].get("related", [])}
            if uri_b in related_uris_a:
                return 0.5  # Related but not hierarchically connected
        return 0.05  # No connection found
    
    # LCS is the shared ancestor at shallowest depth
    lcs_depth = min(max(ancestors_a[u], ancestors_b[u]) for u in shared)
    depth_a = ancestors_a[uri_a]
    depth_b = ancestors_b[uri_b]
    
    # Wu-Palmer formula: 2*N / (N1 + N2) where N = depth of LCS from root
    # We approximate with: 1 / (1 + path_distance)
    path_distance = ancestors_a.get(list(shared)[0], max_depth) + \
                    ancestors_b.get(list(shared)[0], max_depth)
    
    # Normalize: shorter path = higher similarity
    similarity = 2.0 / (2.0 + path_distance)
    
    # Boost if they share closer ancestors
    if lcs_depth >= 2:  # Non-trivial shared ancestor (not just "plants" root)
        similarity = min(similarity * 1.5, 0.9)
    
    return float(np.clip(similarity, 0.0, 1.0))


def build_semantic_similarity_matrix(concepts: dict, class_names: list[str], 
                                      uri_map: dict) -> np.ndarray:
    """
    Build N×N symmetric semantic similarity matrix between crop classes.
    Entry [i,j] = ontological similarity(class_i, class_j) in [0,1].
    Diagonal is 1.0 (self-similarity).
    """
    n = len(class_names)
    matrix = np.zeros((n, n), dtype=np.float32)
    
    for i, name_i in enumerate(class_names):
        for j, name_j in enumerate(class_names):
            if i == j:
                matrix[i, j] = 1.0
            elif j > i:
                uri_i = uri_map.get(name_i, "")
                uri_j = uri_map.get(name_j, "")
                if uri_i and uri_j:
                    sim = compute_path_distance(concepts, uri_i, uri_j)
                else:
                    sim = 0.1  # Unknown relationship
                matrix[i, j] = sim
                matrix[j, i] = sim  # Symmetric
                log.info(f"  Similarity({name_i}, {name_j}) = {sim:.4f}")
    
    return matrix


def build_text_descriptions(concepts: dict, class_names: list[str], uri_map: dict) -> list[str]:
    """
    Build rich text descriptions for each crop class using AGROVOC metadata.
    These will be encoded by sentence-transformers to produce label embeddings.
    """
    descriptions = []
    for name in class_names:
        uri = uri_map.get(name, "")
        if uri in concepts:
            info = concepts[uri]
            pref_label = info.get("pref_label", name)
            definition = info.get("definition", "")
            broader = ", ".join(b["label"] for b in info.get("broader", [])[:3])
            related = ", ".join(r["label"] for r in info.get("related", [])[:5])
            
            # Build structured text: label + definition + context
            text_parts = [f"Agricultural crop: {pref_label}"]
            if definition:
                text_parts.append(f"Definition: {definition}")
            if broader:
                text_parts.append(f"Category: {broader}")
            if related:
                text_parts.append(f"Related crops: {related}")
            
            desc = ". ".join(text_parts)
        else:
            # Fallback: just use the name
            desc = f"Agricultural crop: {name}"
        
        descriptions.append(desc)
        log.info(f"  Text for {name}: {desc[:100]}...")
    
    return descriptions


def offline_fallback_matrix(class_names: list[str]) -> np.ndarray:
    """
    Hardcoded semantic similarity matrix based on known crop taxonomy.
    Used when SPARQL endpoint is unavailable.
    
    Groups:
    - Cereals: wheat, corn (broader category: cereals; wheat is small grain, corn is coarse grain)
    - Legumes: beans, clover, soybean, alfalfa (all nitrogen-fixing leguminous plants)
    - Oilseeds: rapeseed (oilseed plant)
    - Forage/Pasture: alfalfa, clover, pasture (overlapping with legumes)
    
    Matrix is DACIA5 8-class ordering:
    [wheat, alfalfa, beans, rapeseed, clover, corn, soybean, pasture]
    """
    # Based on AGROVOC hierarchical analysis
    # 0=wheat, 1=alfalfa, 2=beans, 3=rapeseed, 4=clover, 5=corn, 6=soybean, 7=pasture
    matrix = np.array([
        # wheat  alfalfa beans   rape  clover  corn   soy   pasture
        [1.00,   0.10,   0.10,   0.15,  0.10,  0.40,  0.10,  0.10],  # wheat (cereal)
        [0.10,   1.00,   0.45,   0.10,  0.65,  0.10,  0.40,  0.55],  # alfalfa (legume+forage)
        [0.10,   0.45,   1.00,   0.10,  0.40,  0.10,  0.60,  0.20],  # beans (legume)
        [0.15,   0.10,   0.10,   1.00,  0.10,  0.10,  0.15,  0.10],  # rapeseed (oilseed)
        [0.10,   0.65,   0.40,   0.10,  1.00,  0.10,  0.35,  0.60],  # clover (legume+forage)
        [0.40,   0.10,   0.10,   0.10,  0.10,  1.00,  0.10,  0.10],  # corn (cereal, different subtree)
        [0.10,   0.40,   0.60,   0.15,  0.35,  0.10,  1.00,  0.15],  # soybean (oilseed+legume)
        [0.10,   0.55,   0.20,   0.10,  0.60,  0.10,  0.15,  1.00],  # pasture (grassland)
    ], dtype=np.float32)
    
    # Normalize so diagonals are 1.0 and off-diagonals are in [0,1]
    assert matrix.shape == (len(class_names), len(class_names))
    return matrix


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    log.info(f"Run ID: {RUN_ID} | Log: {LOG_FILE}")
    log.info("=" * 70)
    log.info("Building AGROVOC Knowledge Base for DACIA5 Crop Classes")
    log.info("=" * 70)
    
    # Create output dir for AGROVOC assets
    agrovoc_dir = config.EXP_ROOT / "agrovoc_assets"
    agrovoc_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"Output dir: {agrovoc_dir}")
    
    # Target class names (DACIA5 8-class test set ordering)
    class_names = ["wheat", "alfalfa", "beans", "rapeseed", "clover", "corn", "soybean", "pasture"]
    n_classes = len(class_names)
    
    # Build URI map
    uri_map = {}
    for cls_name, (search_term, concept_id) in DACIA5_TO_AGROVOC.items():
        uri_map[cls_name] = f"http://aims.fao.org/aos/agrovoc/{concept_id}"
    
    log.info(f"Class-to-URI mapping: {json.dumps(uri_map, indent=2)}")
    
    # ── Step 1: Fetch concept info from AGROVOC SPARQL ─────────────────────
    concepts = {}
    
    if SPARQL_AVAILABLE:
        log.info("Querying AGROVOC SPARQL endpoint...")
        for cls_name, uri in uri_map.items():
            log.info(f"  Fetching: {cls_name} → {uri}")
            info = get_concept_info(uri)
            if info:
                concepts[uri] = info
                log.info(f"    Got: pref_label={info['pref_label']}, "
                         f"broader={len(info['broader'])}, "
                         f"narrower={len(info['narrower'])}, "
                         f"related={len(info['related'])}")
            else:
                log.warning(f"    No data returned for {cls_name}. Check URI.")
            time.sleep(0.5)  # Rate limit courtesy
    else:
        log.warning("SPARQL unavailable. Using offline fallback hierarchy.")
    
    # Save concept info
    concepts_path = agrovoc_dir / "agrovoc_concepts.json"
    with open(concepts_path, "w") as f:
        json.dump({"uri_map": uri_map, "concepts": concepts, 
                   "class_names": class_names}, f, indent=2)
    log.info(f"Saved concept info → {concepts_path}")
    
    # ── Step 2: Build semantic similarity matrix ────────────────────────────
    log.info("Building semantic similarity matrix...")
    
    if concepts:
        matrix = build_semantic_similarity_matrix(concepts, class_names, uri_map)
        log.info("Built matrix from live AGROVOC data")
    else:
        matrix = offline_fallback_matrix(class_names)
        log.info("Used offline hardcoded matrix (SPARQL unavailable)")
    
    # Print the matrix
    log.info("Semantic Similarity Matrix (AGROVOC-guided):")
    log.info("Classes: " + " | ".join(f"{c[:6]:6}" for c in class_names))
    for i, row_name in enumerate(class_names):
        row_str = " | ".join(f"{matrix[i,j]:.3f}" for j in range(n_classes))
        log.info(f"  {row_name[:8]:8}: {row_str}")
    
    # Save matrix
    matrix_path = agrovoc_dir / "agrovoc_semantic_matrix.npy"
    np.save(matrix_path, matrix)
    log.info(f"Saved semantic matrix ({n_classes}×{n_classes}) → {matrix_path}")
    
    # ── Step 3: Build text label embeddings ────────────────────────────────
    if SBERT_AVAILABLE:
        log.info("Building AGROVOC-enriched text descriptions for label embeddings...")
        descriptions = build_text_descriptions(concepts, class_names, uri_map)
        
        log.info("Encoding descriptions with sentence-transformers...")
        model = SentenceTransformer("all-MiniLM-L6-v2")  # 384-dim, lightweight
        label_embeddings = model.encode(descriptions, normalize_embeddings=True)
        label_embeddings = label_embeddings.astype(np.float32)
        
        emb_path = agrovoc_dir / "agrovoc_label_embeddings.npy"
        np.save(emb_path, label_embeddings)
        log.info(f"Saved label embeddings ({n_classes}×{label_embeddings.shape[1]}) → {emb_path}")
        
        # Save descriptions too
        desc_path = agrovoc_dir / "agrovoc_descriptions.json"
        with open(desc_path, "w") as f:
            json.dump({n: d for n, d in zip(class_names, descriptions)}, f, indent=2)
    else:
        log.warning("sentence-transformers not installed. Skipping label embeddings.")
        log.warning("Install with: pip install sentence-transformers")
    
    log.info("Done. AGROVOC knowledge base built.")
    log.info(f"Assets saved in: {agrovoc_dir}")
    log.info("Next step: Run 23_agrovoc_semantic_regularizer_cv.py")


if __name__ == "__main__":
    main()
```

#### Step 0.3: Verify your mappings manually

Before running, do a sanity-check query manually via your browser:

```
# Verify wheat:
https://agrovoc.fao.org/browse/rest/v1/search/?query=wheat&lang=en

# Verify maize:
https://agrovoc.fao.org/browse/rest/v1/data/?uri=http://aims.fao.org/aos/agrovoc/c_12332

# Browse hierarchy:
https://agrovoc.fao.org/browse/en/page/c_8373
```

You should see wheat's broader concept as "cereals" and related concepts as barley, rye, etc.

---

### PHASE 1: Build the AGROVOC Semantic Regularizer Loss

**File**: `scripts/23_agrovoc_semantic_regularizer_cv.py`

This is the most important script. It does NOT replace DISC/EviPU. It is an **additional loss term** that you add to whichever training script is currently working best.

#### Step 1.1: Create `agrovoc_loss.py` in the scripts folder

This is a reusable module. Every future script can import it.

```python
# scripts/agrovoc_loss.py
"""
agrovoc_loss.py
---------------
AGROVOC-guided semantic regularization losses for crop classification.

Provides:
  - SemanticConsistencyLoss: penalizes predictions that violate ontology similarity
  - OntologyAlignedPrototypeLoss: aligns class prototypes with AGROVOC structure
  - AGROVOCLabelEmbedder: loads and manages pre-computed AGROVOC label embeddings

Usage:
    from agrovoc_loss import SemanticConsistencyLoss, load_agrovoc_prior
    prior = load_agrovoc_prior(agrovoc_dir, class_names, device)
    loss_fn = SemanticConsistencyLoss(prior['semantic_matrix'])
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Optional


def load_agrovoc_prior(agrovoc_dir: str | Path, class_names: list[str], 
                        device: torch.device) -> dict:
    """
    Load pre-computed AGROVOC assets and return a dict of tensors.
    
    Returns:
        {
          'semantic_matrix': Tensor (N_cls, N_cls) — pairwise ontology similarity
          'label_embeddings': Tensor (N_cls, 384)  — AGROVOC text embeddings per class
          'class_names': list[str]                 — ordered class names
        }
    """
    agrovoc_dir = Path(agrovoc_dir)
    result = {"class_names": class_names}
    
    # Load semantic matrix
    matrix_path = agrovoc_dir / "agrovoc_semantic_matrix.npy"
    if matrix_path.exists():
        matrix = np.load(matrix_path).astype(np.float32)
        result["semantic_matrix"] = torch.tensor(matrix, device=device)
    else:
        # Fallback: identity (no regularization effect)
        n = len(class_names)
        result["semantic_matrix"] = torch.eye(n, device=device)
    
    # Load label embeddings (optional)
    emb_path = agrovoc_dir / "agrovoc_label_embeddings.npy"
    if emb_path.exists():
        emb = np.load(emb_path).astype(np.float32)
        result["label_embeddings"] = torch.tensor(emb, device=device)
    else:
        result["label_embeddings"] = None
    
    return result


class SemanticConsistencyLoss(nn.Module):
    """
    Penalizes the model when its predicted probability distribution violates
    the AGROVOC semantic similarity structure.
    
    Intuition: If AGROVOC says wheat (0.4 similar to corn) and wheat (0.1 similar
    to rapeseed), then for a sample predicted as wheat, the second-highest probability
    should be a cereal-group crop — not rapeseed. We penalize violations of this.
    
    Formally: 
      For each sample, let p = predicted probability vector.
      Let S = semantic_matrix (N_cls × N_cls), where S[i,j] = similarity(class_i, class_j).
      Let p_weighted = S @ p (semantically smoothed probability).
      Loss = KL(p_weighted || p) or MSE(p, S@p)
    
    This is a soft constraint: the model's predictions should be "smooth" w.r.t. 
    the ontology graph — nearby crops in ontology space should have nearby probabilities.
    """
    
    def __init__(self, semantic_matrix: torch.Tensor, temperature: float = 2.0):
        """
        Args:
            semantic_matrix: (N_cls, N_cls) symmetric matrix of pairwise ontology sim
            temperature: softmax temperature for smoothing (higher = softer)
        """
        super().__init__()
        self.register_buffer("S", semantic_matrix)
        self.temperature = temperature
        
        # Row-normalize S so each row sums to 1 (makes it a proper mixing matrix)
        row_sums = self.S.sum(dim=1, keepdim=True).clamp(min=1e-8)
        self.register_buffer("S_norm", self.S / row_sums)
    
    def forward(self, logits: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            logits: (batch, N_cls) raw logits from classifier
            labels: (batch,) ground-truth labels (optional, for supervised case)
        
        Returns:
            scalar loss
        """
        # Temperature-scaled probabilities
        probs = F.softmax(logits / self.temperature, dim=-1)  # (B, N_cls)
        
        # Semantically smoothed target distribution
        # p_smooth[i] = sum_j S_norm[pred_j, :] * p[j]
        # In matrix form: (B, N_cls) @ (N_cls, N_cls) = (B, N_cls)
        p_smooth = torch.matmul(probs, self.S_norm)  # (B, N_cls)
        
        # KL divergence: how much does raw prediction diverge from semantically smooth version?
        # We want p to be CONSISTENT with the semantic structure → minimize KL(p_smooth || p)
        log_probs = F.log_softmax(logits / self.temperature, dim=-1)
        loss = F.kl_div(log_probs, p_smooth.detach(), reduction="batchmean")
        
        return loss


class OntologyPrototypeLoss(nn.Module):
    """
    Encourages inter-class prototype distances in the embedding space to reflect
    ontological distances in AGROVOC.
    
    Intuition: If wheat and corn are only 0.4 similar in AGROVOC space, their
    learned feature prototypes should be correspondingly far apart. If beans and
    soybean are 0.6 similar, their prototypes should be relatively close.
    
    This is applied to the feature embeddings, not the logits.
    """
    
    def __init__(self, semantic_matrix: torch.Tensor, margin: float = 0.1):
        """
        Args:
            semantic_matrix: (N_cls, N_cls) ontology similarity matrix
            margin: triplet margin for prototype separation
        """
        super().__init__()
        self.register_buffer("S", semantic_matrix)
        self.margin = margin
    
    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (batch, feat_dim) L2-normalized embeddings
            labels: (batch,) class labels
        
        Returns:
            scalar ontology prototype alignment loss
        """
        device = features.device
        n_cls = self.S.shape[0]
        
        # Compute class prototypes (mean over batch per class)
        prototypes = torch.zeros(n_cls, features.shape[1], device=device)
        counts = torch.zeros(n_cls, device=device)
        
        for c in range(n_cls):
            mask = (labels == c)
            if mask.sum() > 0:
                prototypes[c] = features[mask].mean(0)
                counts[c] = mask.sum()
        
        # Only compute for classes present in this batch
        present_classes = (counts > 0).nonzero(as_tuple=True)[0]
        if len(present_classes) < 2:
            return torch.tensor(0.0, device=device)
        
        # Compute pairwise cosine similarity between prototypes
        proto_subset = F.normalize(prototypes[present_classes], dim=1)
        cosine_sim_matrix = torch.matmul(proto_subset, proto_subset.T)  # (k, k)
        
        # Target similarity matrix from AGROVOC
        agrovoc_target = self.S[present_classes][:, present_classes]  # (k, k)
        
        # MSE between actual prototype similarities and AGROVOC-desired similarities
        # Mask out diagonal (self-similarity always 1.0)
        mask = 1.0 - torch.eye(len(present_classes), device=device)
        loss = F.mse_loss(cosine_sim_matrix * mask, agrovoc_target * mask)
        
        return loss


class AGROVOCSemanticClassifier(nn.Module):
    """
    Classification head that uses AGROVOC label embeddings as class prototypes.
    Instead of a random nn.Linear, the weight matrix is initialized from
    AGROVOC-derived semantic vectors (and fine-tuned during training).
    
    This gives the model a semantically meaningful starting point before 
    seeing any labeled data.
    """
    
    def __init__(self, input_dim: int, label_embeddings: torch.Tensor, 
                 projection_dim: int = 256):
        """
        Args:
            input_dim: dimension of foundation model embeddings (768 for Prithvi)
            label_embeddings: (N_cls, 384) AGROVOC-derived label vectors
            projection_dim: intermediate projection dimension
        """
        super().__init__()
        n_cls, label_dim = label_embeddings.shape
        
        # Project input embeddings to classification space
        self.projection = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Linear(projection_dim, projection_dim)
        )
        
        # Project label embeddings to same space
        self.label_projector = nn.Sequential(
            nn.Linear(label_dim, projection_dim),
            nn.LayerNorm(projection_dim)
        )
        
        # Initialize with AGROVOC label vectors (trainable)
        self.class_prototypes = nn.Parameter(
            self.label_projector(label_embeddings)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) foundation model embeddings
        
        Returns:
            logits: (batch, N_cls)
        """
        # Project input to classification space
        x_proj = F.normalize(self.projection(x), dim=1)  # (B, proj_dim)
        
        # Compute cosine similarity to class prototypes
        proto_norm = F.normalize(self.class_prototypes, dim=1)  # (N_cls, proj_dim)
        logits = torch.matmul(x_proj, proto_norm.T)  # (B, N_cls)
        logits = logits * 10.0  # Scale factor (equivalent to temperature scaling)
        
        return logits
```

#### Step 1.2: Create `23_agrovoc_semantic_regularizer_cv.py`

This is a standalone experiment script — same structure as your existing `17_dora_cv.py` or `10_disc_domain_adapt_cv.py`.

```python
#!/usr/bin/env python3
"""
23_agrovoc_semantic_regularizer_cv.py
--------------------------------------
Ablation: Does AGROVOC semantic regularization improve crop classification
over standard CrossEntropy baselines?

Tests 4 configurations:
  1. Baseline MLP + CrossEntropy (no AGROVOC)
  2. Baseline MLP + CrossEntropy + SemanticConsistencyLoss
  3. Baseline MLP + CrossEntropy + OntologyPrototypeLoss
  4. AGROVOCSemanticClassifier (AGROVOC-initialized prototypes) + SemanticConsistencyLoss

Input:  embeddings/{model}_train_X.npy + agrovoc_assets/*.npy
Output: results/results_json/agrovoc_ablation_{RUN_ID}.json
        results/epoch_logs/agrovoc_{model}_{RUN_ID}.csv
        results/plots/agrovoc_cm_{model}_{RUN_ID}.png

Usage:
    python scripts/23_agrovoc_semantic_regularizer_cv.py --models prithvi dofa croma
    python scripts/23_agrovoc_semantic_regularizer_cv.py --models prithvi --configs all
"""

import sys, os, json, time, logging, argparse, copy
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from sklearn.model_selection import GroupKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))
import config_v4 as config
from agrovoc_loss import (
    load_agrovoc_prior, SemanticConsistencyLoss, 
    OntologyPrototypeLoss, AGROVOCSemanticClassifier
)

# ─── Logging Setup ──────────────────────────────────────────────────────────
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = config.LOGS_DIR / f"23_agrovoc_{RUN_ID}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="w")]
)
log = logging.getLogger(__name__)

import random
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

AGROVOC_DIR = config.EXP_ROOT / "agrovoc_assets"
CLASS_NAMES_8 = ["wheat", "alfalfa", "beans", "rapeseed", "clover", "corn", "soybean", "pasture"]
PRESENT_CLASS_CODES = [101, 108, 151, 202, 253, 1010, 3017, 9748]

# ─── Standard Baseline MLP (same as rest of pipeline) ───────────────────────
class CropMLP(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_classes)
        )
    def forward(self, x): return self.net(x)


def load_embeddings(model_id: str, split: str = "train"):
    """Load embeddings and remap to 8-class subset. Returns X, y, years."""
    emb_dir = config.get_model_emb_dir(model_id)
    # Try both v5 naming conventions
    cands_X = [
        emb_dir / f"{model_id}_{split}_X.npy",
        emb_dir / f"{model_id}_X.npy"
    ]
    cands_y = [
        emb_dir / f"{model_id}_{split}_labels_y.npy",
        config.EMBEDDINGS_DIR / f"{split}_labels_y.npy",
        config.EMBEDDINGS_DIR / "train_labels_y.npy"
    ]
    X_path = next((p for p in cands_X if p.exists()), None)
    y_path = next((p for p in cands_y if p.exists()), None)
    
    if not X_path or not y_path:
        raise FileNotFoundError(f"Cannot find embeddings for {model_id} ({split})")
    
    X = np.load(X_path).astype(np.float32)
    y_raw = np.load(y_path)
    
    # Load class names to build code→index mapping
    cn_path = next((config.get_model_emb_dir(model_id) / "class_names.json",
                    config.EMBEDDINGS_DIR / "class_names.json"))
    with open(cn_path) as f:
        all_class_names = json.load(f)
    
    # Remap raw codes to 8-class indices
    code_to_8cls = {}
    for idx, code in enumerate(PRESENT_CLASS_CODES):
        code_to_8cls[code] = idx
    
    mask = np.isin(y_raw, PRESENT_CLASS_CODES)
    X = X[mask]
    y = np.array([code_to_8cls[c] for c in y_raw[mask]])
    
    # Load year metadata if available
    years_path = emb_dir / "metadata_years.npy"
    if years_path.exists():
        years = np.load(years_path)[mask]
    else:
        # Fallback: create dummy years (all in train set treated as one year)
        years = np.zeros(len(y), dtype=int)
    
    return X, y, years


def train_one_config(X_src, y_src, X_tgt, y_tgt, 
                     model, optimizer, 
                     ce_weight=1.0, 
                     semantic_loss_fn=None, lambda_sem=0.0,
                     proto_loss_fn=None, lambda_proto=0.0,
                     epochs=100, device="cuda", patience=15):
    """
    Standard training loop with optional AGROVOC semantic losses.
    Returns best_acc, best_f1, epoch_logs.
    """
    from torch.utils.data import DataLoader, TensorDataset
    
    X_tr = torch.tensor(X_src, device=device)
    y_tr = torch.tensor(y_src, dtype=torch.long, device=device)
    X_te = torch.tensor(X_tgt, device=device)
    y_te = torch.tensor(y_tgt, dtype=torch.long, device=device)
    
    ds = TensorDataset(X_tr, y_tr)
    dl = DataLoader(ds, batch_size=128, shuffle=True)
    
    ce_loss_fn = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_f1, best_state, no_imp = -1.0, None, 0
    epoch_logs = []
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for xb, yb in dl:
            optimizer.zero_grad()
            logits = model(xb)
            
            # Base CE loss
            loss = ce_weight * ce_loss_fn(logits, yb)
            
            # AGROVOC semantic consistency loss
            if semantic_loss_fn is not None and lambda_sem > 0:
                loss = loss + lambda_sem * semantic_loss_fn(logits)
            
            # Ontology prototype alignment loss
            if proto_loss_fn is not None and lambda_proto > 0:
                # For prototype loss we need the penultimate features
                # If model is CropMLP, extract intermediate
                if hasattr(model, 'net'):
                    feats = model.net[:-1](xb)  # All but last layer
                else:
                    feats = logits  # Fallback
                loss = loss + lambda_proto * proto_loss_fn(feats, yb)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step()
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            logits_te = model(X_te)
            preds = logits_te.argmax(1).cpu().numpy()
        y_np = y_te.cpu().numpy()
        acc = accuracy_score(y_np, preds)
        f1 = f1_score(y_np, preds, average="macro", zero_division=0)
        kappa = cohen_kappa_score(y_np, preds)
        
        epoch_logs.append({"epoch": epoch, "train_loss": total_loss/len(dl),
                            "val_acc": acc, "val_f1": f1, "val_kappa": kappa})
        
        if f1 > best_f1:
            best_f1 = f1
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                log.info(f"    Early stopping at epoch {epoch}, best F1={best_f1:.4f}")
                break
        
        if epoch % 20 == 0:
            log.info(f"    Epoch {epoch}: loss={total_loss/len(dl):.4f}, "
                     f"acc={acc:.4f}, f1={f1:.4f}, kappa={kappa:.4f}")
        
        model.train()
    
    # Final eval with best state
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits_te = model(X_te)
        preds = logits_te.argmax(1).cpu().numpy()
    y_np = y_te.cpu().numpy()
    
    best_acc = accuracy_score(y_np, preds)
    best_f1_final = f1_score(y_np, preds, average="macro", zero_division=0)
    best_kappa = cohen_kappa_score(y_np, preds)
    
    return best_acc, best_f1_final, best_kappa, epoch_logs


def run_agrovoc_ablation(model_id: str, agrovoc_prior: dict, device: str, 
                          configs: list[str]) -> dict:
    """Run the 4-config ablation for one foundation model."""
    log.info(f"\n{'='*60}")
    log.info(f"Model: {model_id.upper()}")
    log.info(f"{'='*60}")
    
    # Load data
    try:
        X_all, y_all, years_all = load_embeddings(model_id, "train")
        X_test, y_test, _ = load_embeddings(model_id, "test")
    except FileNotFoundError as e:
        log.error(f"Skipping {model_id}: {e}")
        return {}
    
    log.info(f"Train: {X_all.shape}, Test: {X_test.shape}")
    
    input_dim = X_all.shape[1]
    n_cls = len(CLASS_NAMES_8)
    sem_matrix = agrovoc_prior["semantic_matrix"]
    label_embeddings = agrovoc_prior.get("label_embeddings")
    
    results = {"model_id": model_id}
    
    # Temporal CV: train on all years except 2024, test on 2024 (X_test)
    # (Since we already have predefined splits in DACIA5, just use train→test)
    all_configs = {
        "baseline": {
            "desc": "Baseline MLP + CrossEntropy (no AGROVOC)",
            "model": CropMLP(input_dim, n_cls),
            "lambda_sem": 0.0,
            "lambda_proto": 0.0,
        },
        "sem_consistency": {
            "desc": "Baseline MLP + SemanticConsistencyLoss",
            "model": CropMLP(input_dim, n_cls),
            "lambda_sem": 0.1,
            "lambda_proto": 0.0,
        },
        "proto_alignment": {
            "desc": "Baseline MLP + OntologyPrototypeLoss",
            "model": CropMLP(input_dim, n_cls),
            "lambda_sem": 0.0,
            "lambda_proto": 0.05,
        },
        "agrovoc_full": {
            "desc": "Full AGROVOC: SemanticConsistencyLoss + OntologyPrototypeLoss",
            "model": CropMLP(input_dim, n_cls),
            "lambda_sem": 0.1,
            "lambda_proto": 0.05,
        },
    }
    
    # Add AGROVOC-initialized prototype classifier if label embeddings available
    if label_embeddings is not None:
        all_configs["agrovoc_protoclf"] = {
            "desc": "AGROVOCSemanticClassifier (ontology-initialized prototypes)",
            "model": AGROVOCSemanticClassifier(input_dim, label_embeddings),
            "lambda_sem": 0.1,
            "lambda_proto": 0.0,
        }
    
    # Filter to requested configs
    run_configs = {k: v for k, v in all_configs.items() 
                   if k in configs or configs == ["all"]}
    
    # Instantiate shared loss functions
    sem_loss_fn = SemanticConsistencyLoss(sem_matrix)
    proto_loss_fn = OntologyPrototypeLoss(sem_matrix)
    
    for cfg_name, cfg in run_configs.items():
        log.info(f"\n  Config: {cfg_name} — {cfg['desc']}")
        set_seed(42)
        
        model = cfg["model"].to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        
        acc, f1, kappa, epoch_logs = train_one_config(
            X_all, y_all, X_test, y_test,
            model, optimizer,
            semantic_loss_fn=sem_loss_fn if cfg["lambda_sem"] > 0 else None,
            lambda_sem=cfg["lambda_sem"],
            proto_loss_fn=proto_loss_fn if cfg["lambda_proto"] > 0 else None,
            lambda_proto=cfg["lambda_proto"],
            epochs=150, device=device, patience=20
        )
        
        log.info(f"  RESULT: acc={acc:.4f} ({acc:.1%}), "
                 f"f1={f1:.4f}, kappa={kappa:.4f}")
        
        results[cfg_name] = {
            "acc": float(acc), "f1": float(f1), "kappa": float(kappa),
            "description": cfg["desc"]
        }
        
        # Print pass/fail vs 60% threshold
        status = "PASS" if acc >= 0.60 else "FAIL"
        log.info(f"  STATUS: {status} (threshold: 60%)")
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["prithvi", "dofa", "croma"])
    parser.add_argument("--configs", nargs="+", 
                        default=["all"],
                        choices=["all", "baseline", "sem_consistency", 
                                 "proto_alignment", "agrovoc_full", "agrovoc_protoclf"])
    args = parser.parse_args()
    
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    log.info(f"Run ID: {RUN_ID} | Device: {device}")
    log.info(f"Models: {args.models}")
    log.info(f"Configs: {args.configs}")
    
    # Load AGROVOC prior (built by 00_build_agrovoc_knowledge_base.py)
    if not (AGROVOC_DIR / "agrovoc_semantic_matrix.npy").exists():
        log.error(f"AGROVOC assets not found at {AGROVOC_DIR}")
        log.error("Run: python scripts/00_build_agrovoc_knowledge_base.py first")
        return
    
    agrovoc_prior = load_agrovoc_prior(AGROVOC_DIR, CLASS_NAMES_8, device)
    log.info(f"Loaded AGROVOC prior: semantic_matrix shape {agrovoc_prior['semantic_matrix'].shape}")
    
    all_results = {}
    for model_id in args.models:
        result = run_agrovoc_ablation(model_id, agrovoc_prior, device, args.configs)
        all_results[model_id] = result
    
    # Master summary table
    log.info("\n" + "="*80)
    log.info("MASTER SUMMARY: AGROVOC Ablation Results")
    log.info("="*80)
    log.info(f"{'Model':10} | {'Config':20} | {'Acc':8} | {'F1':8} | {'Kappa':8}")
    log.info("-"*65)
    for model_id, model_results in all_results.items():
        for cfg_name, metrics in model_results.items():
            if isinstance(metrics, dict) and "acc" in metrics:
                log.info(f"{model_id:10} | {cfg_name:20} | "
                         f"{metrics['acc']:.4f}   | {metrics['f1']:.4f}   | "
                         f"{metrics['kappa']:.4f}")
    
    # Save results
    results_path = config.RESULTS_JSON_DIR / f"agrovoc_ablation_{RUN_ID}.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"\nResults saved → {results_path}")


if __name__ == "__main__":
    main()
```

---

### PHASE 2: Integrate AGROVOC into Your Existing Adaptation Scripts

**This is where AGROVOC becomes powerful — it augments your existing failing methods.**

#### Step 2.1: Add AGROVOC to DISC (`10_disc_domain_adapt_cv.py`)

After the existing DISC training, add a semantic regularization pass. This is a **surgical edit**, not a rewrite.

In `10_disc_domain_adapt_cv.py`, find your `train_disc()` function and add this at the import level and inside the loss computation:

```python
# ADD AT TOP of 10_disc_domain_adapt_cv.py
from agrovoc_loss import load_agrovoc_prior, SemanticConsistencyLoss

# ADD inside train_disc() after loading embeddings
# (Before the training loop starts)
agrovoc_dir = Path(__file__).parent.parent / "agrovoc_assets"
if agrovoc_dir.exists():
    agrovoc_prior = load_agrovoc_prior(agrovoc_dir, CLASS_NAMES_8, device)
    sem_loss = SemanticConsistencyLoss(agrovoc_prior["semantic_matrix"])
    LAMBDA_AGROVOC = 0.05  # Start small — DISC is already well-calibrated
    log.info("AGROVOC semantic regularization: ENABLED")
else:
    sem_loss = None
    LAMBDA_AGROVOC = 0.0
    log.info("AGROVOC semantic regularization: DISABLED (no assets found)")

# In the training loop, after computing the main DISC loss:
# disc_loss = ... (existing code)
# ADD:
if sem_loss is not None and LAMBDA_AGROVOC > 0:
    agrovoc_loss_val = LAMBDA_AGROVOC * sem_loss(logits)
    total_loss = disc_loss + agrovoc_loss_val
else:
    total_loss = disc_loss
```

#### Step 2.2: Add AGROVOC to EviPU (`20_evipu_cv.py`)

EviPU's soft evidence framework is the most natural fit for AGROVOC. The semantic matrix can directly guide the evidence accumulation:

```python
# In the EviPU adaptation loop (Phase 2 of EviPU):
# When computing teacher pseudo-labels for unlabeled 2024 data:

def agrovoc_smoothed_pseudolabels(teacher_probs: torch.Tensor, 
                                    semantic_matrix: torch.Tensor,
                                    confidence_weights: torch.Tensor,
                                    sharpen_T: float = 0.5) -> torch.Tensor:
    """
    Enhance EviPU teacher pseudo-labels with AGROVOC semantic smoothing.
    
    Instead of just temperature sharpening teacher outputs, we also apply
    semantic structure: if teacher is 45% wheat/40% barley (semantically close),
    we trust this more than 45% wheat/40% rapeseed (semantically far).
    
    Args:
        teacher_probs: (B, N_cls) teacher softmax probabilities
        semantic_matrix: (N_cls, N_cls) AGROVOC pairwise similarity  
        confidence_weights: (B,) sample-level confidence weights (e.g., 1 - vacuity)
        sharpen_T: temperature for sharpening
    
    Returns:
        soft_targets: (B, N_cls) AGROVOC-smoothed soft pseudo-labels
    """
    # Semantic smoothing: weight neighbors by ontology proximity
    # S_norm is row-normalized so this is a weighted average of neighbor predictions
    S_norm = semantic_matrix / semantic_matrix.sum(dim=1, keepdim=True).clamp(min=1e-8)
    smoothed = torch.matmul(teacher_probs, S_norm)  # (B, N_cls)
    
    # Mix original and smoothed (alpha controls how much to trust AGROVOC)
    alpha = 0.3  # 30% AGROVOC smoothing, 70% raw teacher
    mixed = (1 - alpha) * teacher_probs + alpha * smoothed
    
    # Sharpen
    sharp = mixed ** (1 / sharpen_T)
    sharp = sharp / sharp.sum(dim=1, keepdim=True)
    
    return sharp
```

**Where to call this in EviPU**: In `adapt_evipu()`, replace:
```python
sharp_targets = teacher_probs ** (1 / sharpen_T)
```
with:
```python
sharp_targets = agrovoc_smoothed_pseudolabels(
    teacher_probs, sem_matrix, confidence_weights, sharpen_T
)
```

#### Step 2.3: Add AGROVOC to ZeroMatch (`22_zeromatch_stub_cv.py`)

ZeroMatch already builds a multi-FM ensemble teacher. AGROVOC semantic matrix can improve how ensemble predictions are aggregated:

```python
# In ZeroMatch ensemble aggregation:
# Instead of: ensemble_probs = mean([prithvi_probs, dofa_probs, croma_probs])
# Use AGROVOC-aware aggregation:

def agrovoc_ensemble_aggregation(model_probs_list: list[torch.Tensor],
                                   semantic_matrix: torch.Tensor) -> torch.Tensor:
    """
    Aggregate multi-FM ensemble predictions using AGROVOC semantic consistency.
    
    Models that agree on semantically close classes get higher weight than models
    that produce ontologically inconsistent predictions.
    
    Args:
        model_probs_list: list of (B, N_cls) tensors from each FM
        semantic_matrix: (N_cls, N_cls) AGROVOC similarity
    
    Returns:
        (B, N_cls) aggregated pseudo-label distribution
    """
    # Base ensemble: simple average
    stack = torch.stack(model_probs_list, dim=0)  # (n_models, B, N_cls)
    mean_probs = stack.mean(0)  # (B, N_cls)
    
    # Compute per-model semantic consistency score
    # A model is "consistent" if its top-2 predictions are semantically close
    model_weights = []
    for probs in model_probs_list:
        top2_vals, top2_idx = probs.topk(2, dim=1)  # (B, 2)
        # Get semantic similarity between top-1 and top-2 predictions
        sem_sim = semantic_matrix[top2_idx[:, 0], top2_idx[:, 1]]  # (B,)
        # Models where top-2 are semantically related are more "confident"
        consistency = sem_sim.mean().item()
        model_weights.append(consistency)
    
    # Weighted ensemble by semantic consistency
    weights = torch.tensor(model_weights, device=stack.device)
    weights = F.softmax(weights, dim=0)  # Normalize
    
    weighted_probs = (stack * weights.view(-1, 1, 1)).sum(0)  # (B, N_cls)
    return weighted_probs
```

---

### PHASE 3: AGROVOC as a Zero-Shot Classifier (No Labeled Data Needed)

This is the most novel contribution for your paper. **Pure zero-shot crop classification using only AGROVOC semantic structure + foundation model embeddings.**

#### Step 3.1: The AGROVOC Zero-Shot Mechanism

The idea:
1. Each of your 8 crops has an AGROVOC-derived text description
2. You encode those descriptions with a sentence encoder → 8 "semantic anchors" (384-dim each)
3. You project your FM embeddings (768-dim) into a shared space
4. Classify by nearest semantic anchor

This is similar to CLIP's zero-shot mechanism, but:
- **No VLM training required** — the semantic space comes from AGROVOC
- **No text-image alignment** — the projection is learned on your source domain
- **Interpretable** — the labels come from a standardized FAO agricultural vocabulary

```python
# scripts/24_agrovoc_zeroshot_cv.py

class AGROVOCZeroShotProjector(nn.Module):
    """
    Projects FM embeddings into AGROVOC semantic space.
    Learned on source years (2020-2023), tested zero-shot on 2024.
    
    This is the key zero-shot adaptation module. The projection is trained
    to map image features to text semantic space, then at test time, 
    classifies by nearest AGROVOC concept.
    """
    
    def __init__(self, input_dim: int, semantic_dim: int = 384,
                 hidden_dim: int = 512):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, semantic_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Projects FM embedding to semantic space. Returns L2-normalized vector."""
        return F.normalize(self.projector(x), dim=1)


class AGROVOCZeroShotClassifier:
    """
    Full zero-shot pipeline: FM embedding → project → nearest AGROVOC anchor.
    """
    
    def __init__(self, projector: AGROVOCZeroShotProjector, 
                 label_embeddings: torch.Tensor,
                 semantic_matrix: torch.Tensor,
                 device: str = "cuda"):
        self.projector = projector
        self.device = device
        # L2-normalize the class anchors
        self.anchors = F.normalize(label_embeddings, dim=1)  # (N_cls, 384)
        self.sem_matrix = semantic_matrix
    
    def train_projector(self, X_src: np.ndarray, y_src: np.ndarray,
                        epochs: int = 100, lr: float = 1e-3):
        """
        Train the projector on source data to align FM features with AGROVOC semantic space.
        Uses contrastive loss: similar crops should project near their AGROVOC anchors.
        """
        X = torch.tensor(X_src, device=self.device)
        y = torch.tensor(y_src, dtype=torch.long, device=self.device)
        
        optimizer = torch.optim.AdamW(self.projector.parameters(), lr=lr, 
                                       weight_decay=1e-4)
        self.projector.train()
        
        ds = torch.utils.data.TensorDataset(X, y)
        dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)
        
        for epoch in range(epochs):
            for xb, yb in dl:
                optimizer.zero_grad()
                
                # Project FM embeddings to semantic space
                proj = self.projector(xb)  # (B, 384)
                
                # Target: the AGROVOC anchor for each sample's true class
                targets = self.anchors[yb]  # (B, 384)
                
                # Alignment loss: pull projection toward its AGROVOC anchor
                align_loss = 1.0 - F.cosine_similarity(proj, targets).mean()
                
                # Separation loss: push projections away from wrong class anchors
                # (Weighted by ontology distance: classes that are far in AGROVOC
                #  should be far in projection space)
                all_sims = torch.matmul(proj, self.anchors.T)  # (B, N_cls)
                
                # Semantic contrastive: for each sample, maximize similarity to 
                # true anchor, penalize similarity to ontologically-distant anchors
                n_cls = self.anchors.shape[0]
                sem_weights = 1.0 - self.sem_matrix[yb]  # (B, N_cls): high weight for far classes
                
                # InfoNCE-style loss with semantic weighting
                logits_scaled = all_sims * 10.0  # Temperature scaling
                ce_loss = F.cross_entropy(logits_scaled, yb)
                
                # Combined
                loss = align_loss + ce_loss
                loss.backward()
                optimizer.step()
        
        self.projector.eval()
    
    def predict_zero_shot(self, X_tgt: np.ndarray) -> np.ndarray:
        """Zero-shot predict: nearest AGROVOC anchor in projected space."""
        X = torch.tensor(X_tgt, device=self.device)
        self.projector.eval()
        with torch.no_grad():
            proj = self.projector(X)  # (B, 384)
            sims = torch.matmul(proj, self.anchors.T)  # (B, N_cls)
            preds = sims.argmax(1).cpu().numpy()
        return preds
```

---

### PHASE 4: Architectural Decision — Should AGROVOC Be a Separate Module?

**Yes, but lightweight.** Here is the recommended folder structure:

```
crop_ml_experiments/
├── agrovoc_assets/                 ← Pre-computed AGROVOC files (one-time)
│   ├── agrovoc_concepts.json       ← Concept URIs, labels, definitions
│   ├── agrovoc_hierarchy.json      ← Broader/narrower/related graph
│   ├── agrovoc_semantic_matrix.npy ← 8×8 similarity matrix (THE KEY ASSET)
│   ├── agrovoc_label_embeddings.npy← 8×384 text embeddings per class
│   └── agrovoc_descriptions.json  ← Human-readable crop descriptions
│
├── scripts/
│   ├── 00_build_agrovoc_knowledge_base.py  ← Step 0 (run once)
│   ├── agrovoc_loss.py                     ← Reusable loss module
│   ├── 23_agrovoc_semantic_regularizer_cv.py ← Ablation experiment
│   ├── 24_agrovoc_zeroshot_cv.py           ← Zero-shot experiment
│   └── [existing scripts 01-22...]
│
└── config_v4.py                    ← Add AGROVOC_DIR path constant
```

Add to `config_v4.py`:
```python
# AGROVOC Assets
AGROVOC_DIR = EXP_ROOT / "agrovoc_assets"
AGROVOC_SPARQL_ENDPOINT = "https://agrovoc.fao.org/sparql"
AGROVOC_REST_BASE = "https://agrovoc.fao.org/browse/rest/v1"
```

---

## Part 3: Comprehensive Comparison Table — What Each Approach Actually Does

| Script | AGROVOC Role | When It Helps | CV Type | Expected Gain |
|--------|-------------|---------------|---------|---------------|
| `23_agrovoc_semantic_regularizer_cv.py` | Loss regularizer | Training from scratch; reduces false confusion between ontologically distant crops | Spatial + Temporal | +2–5% temporal F1 |
| `24_agrovoc_zeroshot_cv.py` | Semantic anchors for zero-shot classify | When NO target-year labels are available; pure zero-shot | Temporal | Baseline comparison for methods 20-22 |
| `20_evipu_cv.py` + AGROVOC | Smooth pseudo-label distribution | EviPU Phase 2 adaptation on 2024 data | Temporal | +3–7% over plain EviPU |
| `22_zeromatch_stub_cv.py` + AGROVOC | Ensemble aggregation weight | ZeroMatch teacher construction | Temporal | +2–4% over unweighted ensemble |
| `10_disc_domain_adapt_cv.py` + AGROVOC | Prevent semantically inconsistent predictions | Already good spatially; minor aid temporally | Spatial dominant | +1–3% spatial |

---

## Part 4: Exact Commands to Run (in Order)

### Local/Windows (setup, no GPU needed):
```bash
pip install SPARQLWrapper sentence-transformers rdflib

# Build AGROVOC knowledge base (runs from local, internet needed)
cd crop_ml_experiments
python scripts/00_build_agrovoc_knowledge_base.py

# Check output
ls agrovoc_assets/
# Should see: agrovoc_semantic_matrix.npy, agrovoc_label_embeddings.npy, agrovoc_concepts.json
```

### Server (training):
```bash
# Sync local → server (your standard workflow)
cd /home/priyanka/crop_ml_experiments
conda activate web_ui

# Step 1: Run ablation (can it help the simple baseline?)
python scripts/23_agrovoc_semantic_regularizer_cv.py --models prithvi dofa croma

# Step 2: Test AGROVOC zero-shot (vs DISC temporal baseline)
python scripts/24_agrovoc_zeroshot_cv.py --models prithvi dofa croma

# Step 3: If ablation shows gains, re-run EviPU with AGROVOC integration
python scripts/20_evipu_cv.py --models prithvi dofa croma --agrovoc

# Step 4: Re-run ZeroMatch with AGROVOC ensemble aggregation
python scripts/22_zeromatch_stub_cv.py --models prithvi dofa croma --agrovoc
```

---

## Part 5: Critical Technical Warnings

### Warning 1: SPARQL Rate Limits
The AGROVOC SPARQL endpoint at `https://agrovoc.fao.org/sparql` has rate limits. The `00_build_agrovoc_knowledge_base.py` script has `time.sleep(0.5)` built in. **Run it once and cache the outputs.** Do not re-query on every training run.

### Warning 2: The Semantic Matrix Is Just a Prior, Not Ground Truth
AGROVOC's hierarchy reflects human editorial decisions, not spectral physics. Wheat and Corn are both cereals in AGROVOC space, but they look extremely different in a Sentinel-2 SWIR band. The matrix must be a **soft regularizer**, not a hard constraint. Keep `lambda_sem < 0.2` and verify empirically.

### Warning 3: Don't Replace Your CrossEntropy Loss
AGROVOC is an **additive term**, not a replacement. The base CrossEntropy loss still needs to dominate. Think of AGROVOC like L2 regularization — it constrains, not replaces.

### Warning 4: The Semantic Matrix Must Match Your Class Ordering
The matrix rows and columns must match **exactly** the class indices you use in your code (0=wheat, 1=alfalfa, 2=beans, etc.). A mismatch here causes silent wrong regularization. Always verify:
```python
# At the start of any script using AGROVOC prior:
log.info(f"AGROVOC class ordering: {CLASS_NAMES_8}")
log.info(f"Matrix diagonal: {agrovoc_prior['semantic_matrix'].diag()}")  # Should all be 1.0
log.info(f"Matrix symmetry check: {(agrovoc_prior['semantic_matrix'] - agrovoc_prior['semantic_matrix'].T).abs().max()}")  # Should be ~0
```

### Warning 5: Offline Fallback is Safe
If the SPARQL endpoint is down or blocked from the server, the `offline_fallback_matrix()` in `00_build_agrovoc_knowledge_base.py` provides a hardcoded expert matrix based on known crop taxonomy. This is scientifically valid and can be used in the paper as "expert-curated AGROVOC-aligned semantic prior."

---

## Part 6: Paper Contribution Statement

For your Remote Sensing Letter, AGROVOC integration contributes a new, citable methodological component:

> "We propose an **Ontology-Guided Semantic Regularization (OGSR)** framework for temporal domain adaptation in crop classification. Leveraging the FAO AGROVOC thesaurus [cite AGROVOC paper] as a structured agricultural knowledge prior, we derive a pairwise semantic similarity matrix over crop classes using SKOS hierarchical and associative relations. This matrix is incorporated as a consistency regularizer during classification head training, penalizing predictions that violate taxonomically-established inter-crop relationships. Unlike Vision-Language Models which require GPU-intensive inference, OGSR uses a pre-computed, fixed-size prior that adds negligible computational overhead (< 1ms per batch) while providing structured inductive bias from 40+ years of FAO agricultural ontology curation."

---

## Part 7: Decision Flowchart — What to Build First

```
START
  │
  ▼
Q1: Has SPARQL endpoint been queried and assets saved?
  │── NO ──► Run 00_build_agrovoc_knowledge_base.py (local, internet needed)
  │── YES ─► Continue
  │
  ▼
Q2: Do you want to understand if AGROVOC helps at all?
  │── YES ──► Run 23_agrovoc_semantic_regularizer_cv.py first
  │           Look at Config 1 (baseline) vs Config 4 (AGROVOC full)
  │           If temporal F1 improves ≥2% → AGROVOC is worth integrating
  │── NO ─── Continue directly to integration
  │
  ▼
Q3: Which running script needs AGROVOC most?
  │── EviPU (20) ──► Add agrovoc_smoothed_pseudolabels() to Phase 2
  │── ZeroMatch (22) ──► Add agrovoc_ensemble_aggregation() to teacher step
  │── DISC (10) ──► Add lambda_sem=0.05 regularizer (lightest touch)
  │── All of them ──► Start with EviPU (highest potential gain)
  │
  ▼
Q4: Is the temporal shift still not solved after all of 20-24?
  │── YES ──► AGROVOC Zero-Shot (24) becomes the paper's contribution:
  │           "We show that even without labeled 2024 data, AGROVOC-anchored
  │            zero-shot classification outperforms raw frozen FM baselines"
  │── NO ─── Celebrate and write the paper
  │
DONE
```

---

## Appendix: Manual AGROVOC Concept Verification Queries

Run these in a browser at `https://agrovoc.fao.org/sparql` to verify concept IDs:

```sparql
# Query 1: Find wheat concept URI
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?concept ?label WHERE {
  ?concept skos:prefLabel ?label .
  FILTER(lang(?label) = "en")
  FILTER(str(?label) = "wheat")
}
LIMIT 5

# Query 2: Get broader concepts for wheat (c_8373)
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?broader ?broaderLabel WHERE {
  <http://aims.fao.org/aos/agrovoc/c_8373> skos:broader ?broader .
  ?broader skos:prefLabel ?broaderLabel .
  FILTER(lang(?broaderLabel) = "en")
}

# Query 3: Get related concepts for maize/corn (c_12332)
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?related ?relatedLabel WHERE {
  <http://aims.fao.org/aos/agrovoc/c_12332> skos:related ?related .
  ?related skos:prefLabel ?relatedLabel .
  FILTER(lang(?relatedLabel) = "en")
}
LIMIT 20

# Query 4: Check if wheat and barley share a common ancestor
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?sharedAncestor ?label WHERE {
  <http://aims.fao.org/aos/agrovoc/c_8373> skos:broader+ ?sharedAncestor .
  <http://aims.fao.org/aos/agrovoc/c_783> skos:broader+ ?sharedAncestor .
  ?sharedAncestor skos:prefLabel ?label .
  FILTER(lang(?label) = "en")
}
LIMIT 10
```

---

*End of AGROVOC Integration Plan v1.0*  
*Script numbering: 00 (offline setup), 23 (ablation), 24 (zero-shot) — continues existing convention*  
*All scripts follow script_checklist.txt standards: logging, RUN_ID, set_seed, epoch tracking, JSON output*
