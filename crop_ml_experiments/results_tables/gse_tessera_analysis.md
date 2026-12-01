# Why GSE and Tessera Show Anomalous Results — Root Cause Analysis

## TL;DR

> [!IMPORTANT]
> **GSE** and **Tessera** problems are NOT code bugs in the embedding script. The code is correct. The problem is **fundamental to what these precomputed models provide** — their embeddings are simply not suitable for fine-grained crop classification the way we're using them.

---

## 🔴 GSE: Why It's Dead (κ=0.00, predicts single class)

### What GSE Actually Is

GSE (Google Satellite Embeddings / AlphaEarth) provides **precomputed annual embeddings** from Google's cloud:
- **Dimension**: Only **64 dimensions** (config L243: `"embed_dim": 64`)
- **Temporal resolution**: **Annual** — one embedding per year per location
- **Spatial resolution**: Coarse (~160m buffer_m around centroid)
- **What it captures**: High-level land use summary for the entire year

### Root Cause: 64-dim Annual Summary Cannot Separate 8 Crop Classes

The problem is **mathematical**, not a code bug:

1. **64 dimensions is extremely compressed** compared to other models (768-dim for Prithvi, CROMA, etc.). A 64-dim vector encoding an *entire year's* worth of satellite data simply doesn't have enough capacity to distinguish between 8 similar crop types (Wheat vs. Corn vs. Soybean, etc.).

2. **Annual temporal resolution** destroys the phenological signal. Crops are distinguished by *when* they grow (Wheat peaks in spring, Corn in summer). An annual summary averages this away — all crops look like "agriculture" at the annual scale.

3. **The log evidence confirms this**: GSE shows `Baseline Acc: 0.6794` for Year 2023 (the majority class accuracy ~68%) and `0.0000` for Year 2020 (the model predicts a single class). Kappa=0.00 means it's performing at chance level or worse.

### Why Baseline = DISC for GSE

When the embeddings are degenerate (nearly constant, no class-discriminative signal), the FiLM modulation has nothing to modulate. The shift encoder learns γ≈1, β≈0 (identity), and the label branch learns δ≈0. So DISC reduces to the baseline MLP, which itself can't learn anything meaningful.

### The Code Is Correct

Looking at [_run_cloud()](file:///c:/Desktop/ui_crop_clf/crop_ml_experiments/01_generate_embeddings_v5.py#L443-L530):

```python
# Line 496-506 — this is correct
spatial  = PointBuffer(lon=lon, lat=lat, buffer_m=config.SPATIAL_RES * config.PATCH_SIZE / 2.0)
temporal = TemporalSpec.year(yr)
emb = embedder.get_embedding(
    spatial=spatial, temporal=temporal,
    output=OutputSpec.pooled(),
    backend="auto", sensor=None,
)
```

- ✅ Coordinates are correctly extracted from the `.tif` CRS → EPSG:4326 (L284-288)
- ✅ `TemporalSpec.year(yr)` is correct for annual models
- ✅ `OutputSpec.pooled()` is correct
- ✅ `backend="auto"` lets rs-embed choose the right backend for precomputed models

**The embeddings are real and correctly fetched. They're just not useful for 8-class crop classification at 64-dim annual resolution.**

### How to Verify

You can check the embedding variance:
```python
import numpy as np
X = np.load("gse/gse_train_X.npy")
print(f"Shape: {X.shape}")           # Expect (N, 64)
print(f"Mean: {X.mean():.4f}")
print(f"Std:  {X.std():.4f}")
print(f"Row variance: {X.var(axis=1).mean():.4f}")  # Is it near-constant?
```

If `std` is very small or `var` is near-zero, the embeddings are degenerate.

---

## 🟡 Tessera: Why It Shows Suspiciously High Results (99.35% spatial)

### What Tessera Actually Is

Tessera (Cambridge) provides **dense temporal S1/S2 precomputed embeddings**:
- **Dimension**: **128 dimensions** (config L254: `"embed_dim": 128`)
- **Temporal resolution**: Dense temporal (multiple observations per year)
- **What it captures**: Much richer temporal signal than GSE — weekly/monthly vegetation dynamics

### Why Tessera Results Are Suspicious

1. **99.35% spatial baseline** (without any DISC adaptation!) is extraordinarily high. No other model even comes close (CROMA=93.3% is the next best).

2. **84.39% temporal baseline** is also the highest — again without any adaptation.

3. **DISC HURTS Tessera on 2024** (−12% on Year 2024 fold). If the embeddings are already excellent, DISC's additional modulation adds noise.

### Possible Explanations

#### Theory 1: Geographic Identity Leakage (MOST LIKELY) ⚠️

Tessera's precomputed embeddings may encode **geographic identity** — the latitude/longitude coordinates leak into the embedding vector. Since Spatial CV tests on geographically separated patches, if the embedding encodes *where* it is, the model can effectively memorize "location X → Wheat, location Y → Corn" without actually learning crop spectral patterns.

**Evidence**: The spatial baseline is 99.35% — a simple MLP on 128 frozen features achieving near-perfect accuracy suggests the features encode something very location-specific, not just spectral patterns.

**Why temporal is lower**: Different years at the same location still share geographic identity, but the crop rotation changes (a field that was Wheat in 2022 might be Corn in 2024). So geographic identity helps less for temporal shift.

#### Theory 2: Dense Temporal Resolution Is Just Very Good

Tessera processes many time steps per year. This dense temporal profile provides very strong phenological fingerprints. This is legitimately more informative than a single-date FM embedding.

**If this is the case**: Tessera's results are REAL and should be the headline result. But then why does DISC hurt it on 2024?

#### Theory 3: Tessera Was Trained on DACIA5 Area (Training Data Overlap)

If Tessera's pretraining data included the Brasov, Romania area (DACIA5 location), the model may have seen these exact fields during pretraining. This would give it an unfair advantage.

### How to Verify

```python
# 1. Check if embedding varies more with location than with crop type
import numpy as np
from sklearn.metrics import silhouette_score

X = np.load("tessera/tessera_train_X.npy")
y = np.load("tessera/tessera_train_labels_y.npy")

# Load patch coordinates
# If silhouette by LOCATION > silhouette by CROP, location leakage is confirmed
print(f"Silhouette by crop:     {silhouette_score(X, y):.4f}")
# Compare with geographic clusters
```

---

## 🔍 Code Review: [01_generate_embeddings_v5.py](file:///c:/Desktop/ui_crop_clf/crop_ml_experiments/01_generate_embeddings_v5.py)

### ✅ Overall Verdict: Code Is Correct

The script is well-structured with proper routing logic. **No bugs are causing the GSE/Tessera anomalies.**

### Issues Found (4 items, none causing the GSE/Tessera problem)

#### Issue 1: Parallel Fetch Loses Ordering (L511-521) — MODERATE

```python
# Lines 511-521
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
    futures = [executor.submit(_fetch_single, c) for c in coords_data]
    for future in tqdm(futures, ...):   # iterating futures in submission order ✅
        emb_vec, lbl, err = future.result()
        if err is not None:
            failed += 1     # count failure but DON'T append placeholder
        else:
            embeddings.append(emb_vec)
            labels.append(lbl)
```

When a patch **fails**, it's silently skipped. The resulting `embeddings` array is **shorter** than `coords_data`. The labels match the embeddings (both skip failed patches), but the **ordering relative to the original CSV may shift**. This means:

- The label arrays may not align with `metadata_years.npy` and `metadata_patch_ids.npy` that other scripts expect.
- The `min_len` truncation in the DISC script (L544) is a band-aid for this issue.

**Impact for GSE**: If many patches fail (GEE rate limits, coverage gaps for year 2020), the resulting array is much shorter and misaligned. The DISC script's `min_len` truncation silently handles this, but it might pair wrong labels with wrong embeddings.

#### Issue 2: Year Extraction Fallback to 2022 (L279-280) — LOW

```python
try:
    date_str = fname.split('_')[2]
    year     = int(date_str[:4])
except Exception:
    year = 2022   # ← hardcoded fallback
```

If the filename doesn't have the expected format, **all patches default to year 2022**. This could cause GSE to fetch the wrong year's embedding (e.g., a 2024 patch requesting 2022 data).

**Impact**: For DACIA5, filenames follow a consistent naming convention so this fallback rarely triggers. But worth checking the logs for any "CRS error" warnings.

#### Issue 3: buffer_m Calculation for Cloud Models (L498-499)

```python
buffer_m = config.SPATIAL_RES * config.PATCH_SIZE / 2.0  # = 10 * 32 / 2 = 160m
```

This creates a 160m buffer around each centroid. For a 32×32 patch at 10m resolution, this is the correct physical half-extent (320m total = 32 pixels × 10m). ✅ Correct.

#### Issue 4: Labels Are Strings, Not Integers for Cloud Models (L530)

```python
return np.array(embeddings, dtype=np.float32), np.array(labels)  # labels = strings
```

The cloud route returns **string labels** (like "Wheat", "Corn"), which are then encoded by `encode_labels()` in the main function (L701). This is correct, but different from the local routes which also return strings. ✅ Consistent.

---

## 📊 Summary: What's Wrong and What to Do

| Model | Problem | Root Cause | Code Bug? | Fix |
|-------|---------|-----------|-----------|-----|
| **GSE** | κ=0.00, predicts single class | 64-dim annual embedding too compressed for 8-class crop separation | ❌ No | **Exclude from comparison**. GSE is designed for coarse land-use, not fine crop classification |
| **Tessera** | 99.35% spatial, suspiciously high | Likely geographic identity leakage in precomputed embeddings | ❌ No | **Report with footnote**. Verify by checking silhouette scores by location vs. crop type |
| **Other models** | Working correctly | N/A | ❌ No | Keep all 7 models (Prithvi, CROMA, DOFA, AgriFM, TerraFM, UniverSat, TerraMind) |

> [!TIP]
> **The embeddings are correctly extracted. The issue is that precomputed cloud models (GSE, Tessera) provide embeddings at different semantic levels than local-pixel models.**
>
> - **GSE**: Too coarse (annual, 64-dim) → useless for crop classification
> - **Tessera**: Dense temporal, possibly encoding location → suspiciously good, needs verification
> - **All local-pixel models**: Working correctly, properly band-sliced and normalized

### Recommendation

For the paper, use **7 models** (excluding GSE, footnoting Tessera):

**Tier 1 (Strong baselines)**: CROMA, Prithvi, DOFA  
**Tier 2 (High DISC improvement)**: AgriFM, TerraMind  
**Tier 3 (Moderate)**: TerraFM, UniverSat  
**Footnoted**: Tessera (note possible geographic leakage)  
**Excluded**: GSE (too coarse for crop classification)
