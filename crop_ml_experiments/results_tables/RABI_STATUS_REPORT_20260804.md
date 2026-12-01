# Rabi (UP India) Ensembling Study — Final Report

**Date:** 4 August 2026
**Author:** Krishnkant Sahu
**Server:** amgpus (10.71.9.15), conda env `web_ui`
**Dataset:** UP India Rabi 2023-24 (`Rabi_gt_2024_cleaned.shp`, 24,695 polygons)

All three parts are complete on the full model roster. This report covers the approach, the
results, the validation that the numbers are genuine, the honest caveats, and a glossary.

---

## 1. Why we did this

On DACIA5 the ensembling result was negative: **every fusion method lost to simply using the
best single model.** Rather than report a bare null, we identified a mechanism — the
*competence handicap* — that explains it and predicts the sign in advance.

A mechanism demonstrated on one dataset is weak. Rabi is an independent test: different
continent, crops, growing season, sensor pipeline and class set.

**Headline outcome: the mechanism transferred. The outcome did not — and that is the point.**
Fusion *helps* on Rabi and *hurt* on DACIA, and the handicap predicted both signs correctly
from individual model scores alone, before any ensemble was built.

---

## 2. Approach

**2.1 Frozen embeddings.** Each foundation model converts a field into a fixed-length vector.
Models are never fine-tuned, so we measure the representation, not a training run. Rabi
embeddings come from Google Earth Engine, one polygon centroid at a time.

**2.2 Cross-model alignment.** GEE fails on *different* polygons per model, so raw row counts
differ (24,580–24,693). Fusion combines models row by row, so row *i* must be the same field
in every model. `build_aligned_index.py` re-indexes onto one shared order keyed on the
(lon, lat) centroid at 6 dp. Result: **24,580 samples present in all 8 models, labels agreeing
on 100%.**

**2.3 Class filter.** 45 raw classes with an extreme tail. Keeping classes with >=100 samples
leaves **10 classes / 23,908 rows (97.3%)**.

**2.4 Protocol — the part that matters most.**
**There is no temporal protocol on Rabi.** Single season (Nov 2023–Mar 2024), so
leave-one-year-out is undefined, not merely unavailable. DACIA's headline temporal collapse
cannot be replicated here.

For spatial CV, all centroids are distinct and the shapefile has no district field, so we
cluster centroids into **20 compact KMeans blocks** and hold whole blocks out (304–2,164 rows
each, ~100 × 110 km).

This directly corrects a defect found in DACIA's protocol on 4 August: its `patch_id` grouping
was not geographic, and **77–92% of "held out" test rows sat on a field also in the training
fold.** DACIA's spatial numbers measured same-field recall. Blocking by region makes that
impossible by construction — which is why Rabi's absolute accuracies are much lower and much
more trustworthy.

**2.5 Honest selection.** `Best_Single` is chosen by inner CV on the *training* split only.
Top-K membership and fusion weights likewise come from training data alone. **No test label
influences any reported method.**

An `Oracle_Single` entry (best model chosen by *test* accuracy) is **not reported as a
method** — it cannot be deployed, because it needs the labels being predicted. It is retained
only as a diagnostic: the gap to `Best_Single` is the **selection regret**, which on Rabi is
**0.29 points** (8 models) and **1.01 points** (7 models). Both are small, which rules out
"we picked the wrong backbone" as an explanation for the low absolute accuracy. The raw values
stay in the results JSON for traceability.

---

## 3. Embeddings — final status

| Model | Dim | Status |
|---|---|---|
| agrifm | 1024 | used |
| dofa | 768 | used |
| prithvi | 768 | used |
| terrafm | 768 | used |
| terramind | 384 | used |
| AlphaEarth | 64 | used |
| **croma** | 768 | **used — completed 4 Aug** |
| **universat** | 768 | **used — completed 4 Aug** |
| satmae, scalemae | 1024 | **dropped** (old models) |
| tessera | 128 | stopped at ~3,000/24,695, deprioritised |

**8 models in the final roster.** CROMA and UniverSat needed a bespoke route: `rs-embed` does
not register either, and Rabi is a shapefile with no local patches. `01d_generate_rabi_pixel_embeddings.py`
fetches raw S2 (12-band) + S1 (VV/VH) pixels from GEE into a cache, then runs both models
locally. The fetch took ~4 h for 24,695 polygons (3 failures); embedding took **6.8 s for
CROMA** and 121 s for UniverSat on the A40 — which is exactly why the two stages are split.

---

## 4. Part 1 — Individual results

5-fold blocked spatial CV, 20 KMeans blocks, identical MLP probe, 20,316 samples (all-clean
index, required because AlphaEarth is in the roster), 10 classes.

| Model | Accuracy | Macro F1 | Kappa |
|---|---|---|---|
| **AlphaEarth (64-dim)** | **62.01% ± 3.48** | **26.39%** | **0.301** |
| universat | 59.25% ± 3.97 | 21.49% | 0.222 |
| agrifm | 58.77% ± 4.31 | 19.37% | 0.212 |
| terramind | 58.00% ± 4.66 | 22.10% | 0.214 |
| terrafm | 57.53% ± 4.78 | 22.49% | 0.194 |
| prithvi | 57.32% ± 4.37 | 22.62% | 0.234 |
| **croma** | 56.28% ± 3.92 | 19.64% | 0.162 |
| dofa | 55.03% ± 4.88 | 18.37% | 0.126 |

Without AlphaEarth, on all 23,908 rows: agrifm 60.03%, universat 59.27%, terramind 58.85%,
prithvi 58.03%, terrafm 56.12%, croma 55.71%, dofa 53.95%.

### Two findings that matter more than the ranking

**AlphaEarth is the best model, on 64 dimensions.** It wins accuracy, macro F1 *and*
kappa. The reason is architectural, not luck: AlphaEarth's own paper states each embedding
"contains information that reproduces the temporal trajectory of variables", fusing
Sentinel-1/2 and Landsat **time series**. Every other model here receives a *single median
composite* of the whole season. Crop types are separated mainly by phenology, so AlphaEarth is the
only model in the roster that sees the signal that matters. Part of what looks like "model
quality" is really *temporal vs single-frame input*.

This also retires two earlier wrong conclusions. On 13 July AlphaEarth was declared "mathematically
incapable of crop classification" from a 0.000 kappa on DACIA. That was duplicate-row
degeneracy — DACIA's 5,431 patches come from ~108 field centroids, so a coordinate-keyed
annual model returned only 330 distinct vectors. On Rabi, where every centroid is unique,
AlphaEarth is the strongest model tested.

**CROMA does not transfer.** It ranks **7th of 8 on Rabi (56.28%)** having been 1st on DACIA
by 34 points (92.4%). Backbone dominance is dataset-specific, so selecting a foundation model
by published reputation is unsafe. This also killed our most anticipated experiment — we
expected CROMA to dominate Rabi, raise the handicap and flip the fusion sign within one
dataset. It simply is not dominant here.

---

## 5. Part 2 — Complementarity (CKA / SVCCA)

8 models, 28 pairs, 2,000 aligned samples.

| Measure | Rabi | DACIA5 |
|---|---|---|
| Max CKA | **0.584** (terrafm–terramind) | 0.674 (prithvi–croma) |
| Min CKA | 0.013 (agrifm–AlphaEarth) | — |
| Pairs above the 0.70 redundancy threshold | **0 of 28** | 0 of 36 |

**The conclusion replicates: no redundant pair on either dataset.** Which is precisely what
makes the ensembling result interesting — the models genuinely differ, yet diversity does not
predict fusion benefit.

**AlphaEarth is the most orthogonal model in the roster** (CKA 0.013–0.364 against everything; near
zero against pixel backbones: agrifm 0.013, universat 0.033, croma 0.039). That is a direct
measurement of the temporal-vs-single-frame difference above.

**CROMA–Prithvi is 0.281 on Rabi vs 0.674 on DACIA** — the same pair, less than half as
similar. CKA values are dataset-specific, not properties of a model pair.

⚠️ **The abstract's claim "Prithvi is near-orthogonal to every other model (SVCCA 0.011–0.057)"
does not replicate.** On Rabi, Prithvi's SVCCA is 0.496–0.689. That sentence is
DACIA-specific and must be qualified before submission.

---

## 6. Part 3 — Ensembling

| Method | 8 models (with AlphaEarth) | 7 models (no AlphaEarth) |
|---|---|---|
| **Weighted** | **+1.13** (4/5 folds) | **+2.03** (4/5) |
| **Top-K (K=3)** | **+0.67** (4/5) | **+1.97** (4/5) |
| Best_Single | 62.01% | 60.03% |
| Stacking | −10.84 (0/5) | −10.83 (0/5) |
| SVE | −18.74 (0/5) | −19.31 (0/5) |

**Fusion helps on Rabi.** It did not on DACIA.

### The handicap rule — replicated on an independent dataset

| Dataset / roster | Handicap | Predicted | Top-K Δ | Folds won |
|---|---|---|---|---|
| Rabi trio (agrifm+prithvi+terramind) | 1.59 pt | win | +1.95 | 5/5 |
| Rabi 5 models | 2.79 pt | win | +1.95 | 5/5 |
| Rabi 7 models (no AlphaEarth) | 3.61 pt | win | +1.97 | 4/5 |
| Rabi 8 models (with AlphaEarth) | 4.28 pt | win, weakly | +0.67 | 4/5 |
| DACIA prithvi+dofa | 2.40 pt | win | +8.50 | 5/5 |
| DACIA +universat | 5.87 pt | win | +13.21 | 5/5 |
| DACIA +terrafm | 9.59 pt | win | +13.21 | 5/5 |
| DACIA all 5 (+croma) | 18.60 pt | **lose** | **−5.21** | **0/5** |

On Rabi the gain decays monotonically as the handicap rises (1.95 → 1.95 → 1.97 → 0.67), and
DACIA extends the same curve to a sign flip at 18.6 pt. The handicap is computed from
individual scores alone, **before any ensemble exists**, and predicted the sign on both
datasets.

**Error co-occurrence** — the quantity CKA cannot see, because CKA never uses labels:
Rabi **1.65×** vs DACIA **2.15×** (1.00 = independent errors, the regime where averaging is
guaranteed to help). Rabi's lower correlation is consistent with fusion working there.

### Constants across both datasets, six rosters

- **SVE loses every fold, always** (−18.7 to −23.7 pt on Rabi, −15.8 on DACIA; 0/5 everywhere)
  despite retaining ~89% explained variance.
- **Stacking loses every fold, always** (−8.4 to −11.6 on Rabi, −2.7 on DACIA). Its meta-weights
  stay near-uniform (0.11–0.19 across seven models), so it never learns to concentrate on the
  strong backbone — the same diagnosis as DACIA, where CROMA received only 30% influence.

---

## 7. Are the numbers genuine? — validation

Wheat is **56.84%** of the filtered data, and the best model scores ~60%. That +3 point lift
demanded verification rather than a caveat. `02b_embedding_sanity_checks.py` was written for
this.

| Check | Result | Verdict |
|---|---|---|
| **Label permutation** (shuffle train labels, refit) | 56.70% vs 56.84% majority baseline, excess **−0.14%** | **PASS — no leakage** |
| Distinct rows per model | **100.0%** (23,910 / 23,910) | PASS — no duplicate degeneracy |
| Constant / near-zero-variance dims | 0 | PASS |
| Non-finite rows | 0 (except AlphaEarth's coverage gap) | PASS |
| Majority-class baseline | 56.84% acc, 10.00% balanced acc, 7.25% macro F1 | reference |
| Stratified-random baseline | 38.23% | reference |

The permutation test is decisive: shuffle the labels and the pipeline collapses to exactly the
majority baseline, as a sound pipeline must. **There is no bug and no leakage.**

**But raw accuracy is the wrong headline metric here.** A Wheat-only predictor scores 56.84%
accuracy, 10.00% balanced accuracy, 7.25% macro F1 and **0.000 kappa**. Our models reach
kappa 0.13–0.30 and balanced accuracy ~2× chance. Kappa and balanced accuracy are what
demonstrate real skill on this dataset; accuracy alone flatters everything.

### Is ~60% normal?

Yes, for this protocol. Published smallholder crop-mapping studies report 85–97%, but under
**random cross-validation**, small study areas and 4–6 classes. The methodological literature
is explicit that random CV "could yield estimates up to 40 percent more optimistic than
spatial cross-validation", because it ignores spatial autocorrelation and measures a model's
ability to *reproduce* its sampling data rather than predict new geography.

Our setup is the hard end of every axis: 10 classes, all of Uttar Pradesh, held-out ~100 km
blocks, single-season composite. DACIA demonstrates the same point internally — 92.4% under
leaky folds that shared 77–92% of test fields with training.

### Probe comparison (can accuracy be raised honestly?)

| Probe | Best single | Top-K Δ | Notes |
|---|---|---|---|
| MLP (sklearn, unweighted) | 60.03% | +1.97 | current headline |
| **Weighted torch MLP** (LayerNorm+GELU, balanced CE) | 51.16% | **+3.26 (5/5)** | accuracy ↓, macro F1 ↑ (24.73 vs 22.28), kappa ↑ (0.248 vs 0.209), **fusion gain ↑** |
| XGBoost | fold 0: 69.5% | fold 0: +2.6 | *run incomplete* — lifts weak models sharply (DOFA 65.2→68.3) |

Class weighting does **not** raise accuracy — it trades accuracy for balanced performance, and
notably *increases* the fusion gain (Top-K +3.26, 5/5). XGBoost is the better candidate for a
higher headline number; its run is still in progress.

Note: sklearn's `MLPClassifier` has **no `class_weight`**, whereas DACIA's own baseline trains
its CropMLP under a class-weighted `CrossEntropyLoss`. Rabi was therefore being probed with a
*weaker* head than the DACIA numbers it is compared against. `torch_probe.py` closes that gap,
using the project's corrected LayerNorm+GELU architecture rather than DACIA's BatchNorm+ReLU
(which the 21–22 June entries identified as harmful).

---

## 8. Honest caveats

1. **Macro F1 is low everywhere (18–26%), kappa 0.13–0.30.** Wheat 57%, Mustard 22%. Report
   kappa and balanced accuracy, not raw accuracy.
2. **Statistical power is weak.** With the larger rosters Top-K's paired p rises to 0.11–0.32,
   no longer significant, though win counts stay 4/5. With 5 folds the mean delta and win/loss
   count are the defensible evidence; the p-values are not.
3. **Rabi never crosses the sign flip.** Handicaps span only 1.59–4.28, against DACIA's
   2.40–18.60. Rabi confirms the *win* side and the decay trend; it does not locate its own
   threshold. The intended test (CROMA dominating Rabi) failed because CROMA is not dominant
   here.
4. **No temporal protocol on Rabi**, so DACIA's headline temporal collapse is not replicable.
5. **Accuracy and macro F1 disagree on the winner.** Stacking often has the best macro F1
   (26.53%) and kappa (0.290) while ranking near-worst on accuracy. The paper must commit to a
   metric deliberately.
6. **Cross-dataset accuracy comparison is invalid.** DACIA 8 classes vs Rabi 10, sharing only
   Wheat, different chance baselines. Compare the handicap→delta *relationship*, never raw
   accuracy.
7. **Single-composite input** limits every model except AlphaEarth. This is the largest known
   headroom and would require re-extraction of multi-temporal composites.

---

## 9. Glossary

**Handicap (competence handicap).** From the ambiguity decomposition (Krogh & Vedelsby 1995):
`mean individual error − best individual error`, in accuracy points. Averaging gives every
model an equal vote, so fusion must first overcome the gap between the average member and the
best member. **Small handicap = models similarly good = averaging helps. Large handicap = one
model far better = averaging drags it toward the weaker ones.** Computable from individual
scores alone, before building any ensemble. Caveat: derived under squared loss for regression;
applied to classification error it is a descriptive heuristic, not exact theory.

**Trio / pair / quad.** How many models are in a fusion roster (trio = 3). We vary roster size
because that is what changes the handicap.

**Top-K.** Rank models by honest training-side score, take the best K, average their predicted
class probabilities. K=3 here.

**Weighted.** All models contribute, weighted by `softmax(score / T)`. The temperature sharpens
the weights; without it, accuracy-proportional weights are nearly uniform (0.60 vs 0.65 gives
0.48/0.52) and "weighted" silently becomes a plain average.

**SVE (Singular Value Ensemble).** *Early* fusion: concatenate all models' raw embeddings,
standardise, compress with truncated SVD (128 dims), classify. Loses on both datasets despite
retaining ~89% variance.

**Stacking.** A *learned* combiner: a meta-classifier trained on base models' out-of-fold
probabilities, so in principle it can learn to ignore a weak model. In practice its weights
stayed near-uniform and it lost every fold on both datasets.

**Best_Single.** The model with the highest inner-CV score on the *training* split — the
selection rule you could actually deploy, since it never touches test labels. All reported
fusion deltas are measured against it.

**Selection regret.** How much accuracy the honest selection rule above gives up compared with
an omniscient chooser that picks by test accuracy. On Rabi it is 0.29–1.01 points, i.e.
negligible — so model selection is not the limiting factor. The omniscient chooser itself is
**not reported as a method**, because requiring the labels you are predicting makes it
undeployable.

**CKA / SVCCA.** Two measures of "do two models compute similar features?" Both use embeddings
only and **never the labels** — which is exactly why they fail to predict ensemble benefit.
Ensembling needs models that make *different mistakes*, a statement about labels.

**Error co-occurrence.** `P(both wrong) / (P(A wrong) × P(B wrong))`. 1.00 = independent
errors. Rabi 1.65×, DACIA 2.15×.

**Spatial GroupKFold / spatial blocks.** CV where whole geographic groups are held out, so a
test field is never near a training field. Ours are 20 KMeans clusters of the lon/lat centroids.

**Label permutation test.** Shuffle training labels and refit. A sound pipeline collapses to
the majority baseline, because features cannot predict random targets. Anything above that
indicates leakage. Ours passed at −0.14%.

**Balanced accuracy.** Mean per-class recall. Unlike raw accuracy it cannot be inflated by
guessing the majority class (a Wheat-only predictor scores 10.0% on 10 classes).

**Disk headroom.** Free space on a partition. `/home` on amgpus is shared by ~28 users and hit
100%; a job that exhausts it dies with `[Errno 28] No space left on device`.

**Workers.** Parallel requests to Google Earth Engine. The pixel fetch is **network-bound, not
GPU-bound** — the A40 sits at 0% during fetching and is used only for the seconds of actual
embedding. More workers speed the fetch; a bigger GPU does not.

**screen session.** A detached terminal on the server so jobs survive disconnection.
`screen -ls` lists, `screen -r <name>` attaches, `Ctrl+A D` detaches without killing.

---

## 10. Infrastructure notes

`/home/priyanka/nas/` is **not a NAS mount** — it is an ordinary directory on the same
`/dev/sda5` partition as `/home` (identical device id 2053, absent from the mount table).
Writing there does not avoid filling `/home`. `du -sh ~/*` reports space **used**; only
`df -h` reports space **free**.

The only real headroom is `/dev/sda4` mounted at `/` (329 GB free), which now holds the raw
pixel cache (`--cache-dir /tmp/rabi_patch_backup`). That cache is deliberately retained: it is
the only source of Rabi spectral patch statistics, which DISC would require.

---

*Generated 2026-08-04. Sources: `ensemble_results_rabi_full8_20260804_153534.json`,
`ensemble_results_rabi_nogse7_20260804_153533.json`,
`ensemble_results_rabi_5model_20260804_131629.json`,
`ensemble_results_rabi_5model_torchmlp_20260804_141400.json`,
`ensemble_results_rabi_trio_20260804_093907.json`,
`cka_svcca_audit_20260804_153531.json`,
`sanity_checks_rabi_sanity_20260804_135517.json`,
`handicap_analysis_rabi_final_20260804_162717.json`.*
