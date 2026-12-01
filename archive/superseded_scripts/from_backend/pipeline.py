"""
pipeline.py
───────────
The complete ML pipeline in one function.
FastAPI calls run_pipeline(). run_phase1.py also calls it directly for local testing.

Flow:
  1. Spatial validation (polygon → centroid, bbox, area check)
  2. ** Dynamic World land cover check (Early Stopping) **  ← NEW
  3. Fetch satellite patch (CDSE or synthetic)
  4. Compute NDVI (still useful as a field-level indicator)
  5. Generate embedding (dummy or Prithvi)
  6. Classify (softmax over 7 crop classes)
  7. Similarity search (mock → later Qdrant)

If Dynamic World says the area is NOT cropland (water, trees, built-up, etc.),
steps 3–7 are skipped entirely and the response returns early_stopped=True.
"""
from __future__ import annotations
import numpy as np
import time
from spatial_utils import (
    geojson_to_polygon, validate_and_repair,
    check_aoi_area, get_centroid, get_bbox,
)
from satellite_fetcher import fetch_sentinel2_patch
from dynamic_world import check_land_cover
import config


# ── Crop class labels (extend as needed) ─────────────────────────────────────
CROP_LABELS = ["Wheat", "Mustard", "Sugarcane", "Potato", "Pea", "Pigeon Pea", "Chickpea/Lentil"]


def run_pipeline(geojson_geometry: dict) -> dict:
    """
    Full pipeline: GeoJSON geometry → prediction dict.

    Parameters
    ----------
    geojson_geometry : GeoJSON geometry object (type + coordinates)
                       as sent by the React frontend.

    Returns
    -------
    dict with keys:
        centroid      : {"lon": float, "lat": float}
        area_m2       : float
        early_stopped : bool   — True if DW rejected the area before ML ran
        land_cover    : dict   — Dynamic World result (always present)

        # Only present when early_stopped == False:
        patch_shape   : [C, H, W]
        bands         : list of band names
        embedding_dim : int
        prediction    : {"class": str, "confidence": float}
        probabilities : {"Wheat": float, ...}
        similarity    : [{"label": str, "score": float}, ...]
        ndvi          : float
        processing_ms : int
    """
    t0 = time.monotonic()

    # ── Step 1: Spatial validation ────────────────────────────────────────────
    polygon  = geojson_to_polygon(geojson_geometry)
    polygon  = validate_and_repair(polygon)
    area_m2  = check_aoi_area(polygon)          # raises ValueError if too large
    centroid = get_centroid(polygon)             # (lon, lat)
    bbox     = get_bbox(polygon)

    # ── Step 2: Dynamic World land cover check (EARLY STOPPING) ───────────────
    land_cover = check_land_cover(geojson_geometry)

    if not land_cover["should_proceed"]:
        # ── EARLY EXIT — non-crop area detected ──────────────────────────────
        processing_ms = int((time.monotonic() - t0) * 1000)
        return {
            "centroid":       {"lon": centroid[0], "lat": centroid[1]},
            "area_m2":        round(area_m2, 2),
            "early_stopped":  True,
            "land_cover":     land_cover,
            "processing_ms":  processing_ms,
            # These are None/empty when early stopped
            "patch_shape":    None,
            "bands":          None,
            "embedding_dim":  None,
            "prediction":     None,
            "probabilities":  None,
            "similarity":     None,
            "ndvi":           None,
        }

    # ── Step 3: Fetch satellite patch ─────────────────────────────────────────
    patch = fetch_sentinel2_patch(bbox)          # (C, H, W) float32

    # ── Step 4: Compute NDVI (still useful as field indicator) ────────────────
    band_idx = {b: i for i, b in enumerate(config.S2_BANDS)}
    ndvi = _compute_ndvi(patch, band_idx)

    # ── Step 5: Generate embedding ────────────────────────────────────────────
    embedding = _get_embedding(patch)            # (D,) float32

    # ── Step 6: Classify ─────────────────────────────────────────────────────
    prediction, probabilities = _classify(embedding)

    # ── Step 7: Similarity (prototype: cosine against random stored vectors) ──
    similarity = _mock_similarity(embedding)

    processing_ms = int((time.monotonic() - t0) * 1000)

    return {
        "centroid":      {"lon": centroid[0], "lat": centroid[1]},
        "area_m2":       round(area_m2, 2),
        "early_stopped": False,
        "land_cover":    land_cover,
        "patch_shape":   list(patch.shape),
        "bands":         config.S2_BANDS,
        "embedding_dim": len(embedding),
        "prediction":    prediction,
        "probabilities": probabilities,
        "similarity":    similarity,
        "ndvi":          round(float(ndvi), 4),
        "processing_ms": processing_ms,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _compute_ndvi(patch: np.ndarray, band_idx: dict) -> float:
    if "B04" not in band_idx or "B8A" not in band_idx:
        return 0.0
    red  = patch[band_idx["B04"]]
    nir  = patch[band_idx["B8A"]]
    denom = nir + red
    denom[denom == 0] = 1e-9
    return float(((nir - red) / denom).mean())


def _get_embedding(patch: np.ndarray) -> np.ndarray:
    """
    Route to the correct embedding backend based on EMBEDDING_MODEL in config.
    Prototype: "dummy" returns a deterministic random 768-dim vector.
    Real:      "prithvi" loads Prithvi-100M from HuggingFace.
    """
    model = config.EMBEDDING_MODEL.lower()

    if model == "dummy":
        return _dummy_embedding(patch)
    elif model == "prithvi":
        return _prithvi_embedding(patch)
    else:
        raise ValueError(f"Unknown EMBEDDING_MODEL: {model}. Use 'dummy' or 'prithvi'.")


def _dummy_embedding(patch: np.ndarray) -> np.ndarray:
    """
    Deterministic 768-dim embedding derived from the patch statistics.
    Good enough to drive the full UI without a GPU.
    When you swap in a real model, the rest of the pipeline stays unchanged.
    """
    rng   = np.random.default_rng(int(patch.mean() * 1e6) % (2**32))
    base  = rng.standard_normal(768).astype(np.float32)
    # Blend in real spectral information so similar patches give similar embeddings
    stats = np.concatenate([patch.mean(axis=(1, 2)), patch.std(axis=(1, 2))])
    # Normalise stats to zero mean, unit std
    stats = (stats - stats.mean()) / (stats.std() + 1e-9)
    # Repeat to fill 768 dims
    tile  = np.tile(stats, 768 // len(stats) + 1)[:768].astype(np.float32)
    emb   = 0.7 * base + 0.3 * tile
    # L2-normalise (Qdrant cosine distance expects this)
    emb   = emb / (np.linalg.norm(emb) + 1e-9)
    return emb


def _prithvi_embedding(patch: np.ndarray) -> np.ndarray:
    """
    Real Prithvi-100M embedding via HuggingFace.
    Uncomment and use when GPU is available and HuggingFace model is downloaded.

    Install: pip install transformers timm einops
    Model:   ibm-nasa-geospatial/Prithvi-100M
    """
    try:
        import torch
        from transformers import AutoModel
    except ImportError:
        raise ImportError(
            "torch and transformers are required for Prithvi. "
            "Run: pip install torch transformers timm einops"
        )

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"

    # ── Load model (cached after first call) ──────────────────────────────────
    if not hasattr(_prithvi_embedding, "_model"):
        print("Loading Prithvi-100M from HuggingFace (first run — downloads ~400MB) …")
        _prithvi_embedding._model = AutoModel.from_pretrained(
            "ibm-nasa-geospatial/Prithvi-100M",
            trust_remote_code=True,
        ).to(device).eval()
        print("Prithvi-100M loaded ✓")

    model = _prithvi_embedding._model

    # ── Prepare input tensor ──────────────────────────────────────────────────
    # Prithvi expects (batch, time, channels, H, W) — single time step here
    import torch
    tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,C,H,W)

    with torch.no_grad():
        outputs = model(tensor)
        # Pool spatial dimensions to get a single vector
        embedding = outputs.last_hidden_state.mean(dim=[1, 2, 3]).squeeze(0)

    return embedding.cpu().numpy().astype(np.float32)


def _classify(embedding: np.ndarray) -> tuple[dict, dict]:
    """
    Prototype classifier: linear probe on the embedding.
    In the real pipeline this is your trained PyTorch classification head.

    Returns (prediction_dict, probabilities_dict).
    """
    # Prototype: project embedding to class scores with a fixed random matrix
    # Replace with:  torch.load("classifier_head.pt")(torch.from_numpy(embedding))
    rng    = np.random.default_rng(99)
    W      = rng.standard_normal((len(CROP_LABELS), len(embedding))).astype(np.float32)
    logits = W @ embedding
    # Softmax
    exp    = np.exp(logits - logits.max())
    probs  = exp / exp.sum()

    top_idx  = int(np.argmax(probs))
    pred_cls = CROP_LABELS[top_idx]
    conf     = float(probs[top_idx])

    prob_dict = {label: round(float(p), 4) for label, p in zip(CROP_LABELS, probs)}
    return {"class": pred_cls, "confidence": round(conf, 4)}, prob_dict


def _mock_similarity(embedding: np.ndarray) -> list[dict]:
    """
    Prototype similarity: compare against synthetic stored embeddings.
    In the real pipeline this queries Qdrant with the embedding vector.

    Returns a list of {"label": str, "score": float} sorted by score desc.
    """
    results = []
    rng = np.random.default_rng(7)
    for label in CROP_LABELS:
        # Slightly perturb the embedding to simulate stored vectors
        stored = embedding + rng.standard_normal(len(embedding)).astype(np.float32) * 0.3
        stored = stored / (np.linalg.norm(stored) + 1e-9)
        # Cosine similarity (both L2-normalised → just dot product)
        score = float(np.dot(embedding, stored))
        results.append({"label": label, "score": round(score, 4)})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results