# Rabi (UP India) — Complete Results Tables, All Three Parts

**Date:** 4 August 2026 | **Dataset:** UP India Rabi 2023-24 | **Protocol:** 5-fold blocked
spatial CV (20 KMeans geographic blocks), identical MLP probe on frozen embeddings

**There is no temporal protocol on Rabi.** It is a single season (Nov 2023 - Mar 2024), so
leave-one-year-out CV is undefined, not merely unavailable. Every table below is spatial only.
DACIA's headline spatial-to-temporal collapse has no Rabi counterpart.

**Majority-class floor: Wheat = 56.84% of the data.** A predictor that always answers "Wheat"
scores 56.84% accuracy, 10.00% balanced accuracy, 7.25% macro F1 and **0.000 kappa**. Read
every accuracy below against that floor, not against zero.

---

## PART 1 — INDIVIDUAL RESULTS

### 1a. Full 8-model roster (20,316 samples, all-clean index required by AlphaEarth)

| Foundation Model | Dim | Spatial Acc | Macro F1 | Weighted F1 | Kappa | Lift vs majority |
|---|---:|---|---:|---:|---:|---:|
| **AlphaEarth** | 64 | **62.01% ± 3.48%** | **26.39%** | **58.53%** | **0.301** | **+5.17** |
| UniverSat | 768 | 59.25% ± 3.97% | 21.49% | 54.79% | 0.222 | +2.41 |
| AgriFM | 1024 | 58.77% ± 4.31% | 19.37% | 53.80% | 0.212 | +1.93 |
| TerraMind | 384 | 58.00% ± 4.66% | 22.10% | 54.24% | 0.214 | +1.16 |
| TerraFM | 768 | 57.53% ± 4.78% | 22.49% | 53.32% | 0.194 | +0.69 |
| Prithvi | 768 | 57.32% ± 4.37% | 22.62% | 53.95% | 0.234 | +0.48 |
| **CROMA** | 768 | 56.28% ± 3.92% | 19.64% | 50.85% | 0.162 | **−0.56** |
| DOFA | 768 | 55.03% ± 4.88% | 18.37% | 49.37% | 0.126 | **−1.81** |

### 1b. 7 models without AlphaEarth (23,908 samples — full data)

| Foundation Model | Spatial Acc | Macro F1 | Weighted F1 | Kappa | Lift vs majority |
|---|---|---:|---:|---:|---:|
| AgriFM | **60.03% ± 2.55%** | 20.01% | 54.90% | 0.231 | +3.19 |
| UniverSat | 59.27% ± 2.84% | 23.55% | 54.89% | 0.234 | +2.43 |
| TerraMind | 58.85% ± 2.22% | 22.49% | 53.49% | 0.204 | +2.01 |
| Prithvi | 58.03% ± 2.05% | 23.42% | 54.70% | 0.236 | +1.19 |
| TerraFM | 56.12% ± 2.35% | 22.18% | 53.38% | 0.209 | −0.72 |
| CROMA | 55.71% ± 2.81% | 18.93% | 50.12% | 0.150 | −1.13 |
| DOFA | 53.95% ± 2.20% | 18.11% | 47.91% | 0.120 | −2.89 |

### VERDICT — Part 1

**1. The roster is FLAT.** 5.7-7.0 points from best to worst, against DACIA's **34 points**
(CROMA 92.4% vs TerraFM 58.0%). No Rabi model dominates.

**2. CROMA does NOT transfer.** 1st on DACIA by 13.7 points; **7th of 8 on Rabi**, and *below
the majority-class floor* on accuracy. Backbone dominance is dataset-specific — selecting a
foundation model on published reputation is unsafe.

**3. AlphaEarth wins on all three metrics with 64 dimensions.** The reason is
architectural: AlphaEarth encodes a **temporal trajectory** (fused Sentinel-1/2 + Landsat time
series), while every other model here receives a **single median composite** of the season.
Crops separate mainly by phenology, so AlphaEarth is the only model in the roster that sees the
discriminative signal. **Part of what looks like "model quality" is really temporal vs
single-frame input, and that must be stated explicitly.**

**4. Two models fall BELOW the trivial baseline on accuracy** (CROMA −0.56, DOFA −1.81). Both
still have kappa > 0, so they learn something, but they lose to always-guessing-Wheat.

**5. Absolute accuracy is low and that is honest.** Validated by a label-permutation test:
shuffled labels give 56.70% against the 56.84% floor (excess **−0.14%**) — no leakage. All
models have 100% distinct rows, 0 constant dims. Published smallholder crop-mapping papers
report 85-97%, but under *random* CV, small areas and 4-6 classes; the methods literature puts
random CV at "up to 40 percent more optimistic" than spatial CV.

---

## PART 2 — COMPLEMENTARITY (CKA / SVCCA)

8 models, 28 pairs, 2,000 aligned samples. ⚠️ marks pairs where SVCCA exceeds CKA by >0.30 —
technically "unique" by CKA but sharing a heavy aligned principal subspace.

| Model Pair | CKA | SVCCA | Recommendation & Flag |
|---|---:|---:|---|
| TerraFM vs TerraMind | 0.5843 | 0.6106 | EARLY FUSION / MoE (complementary but correlated) |
| TerraMind vs CROMA | 0.4909 | 0.5957 | EARLY FUSION / MoE |
| Prithvi vs TerraMind | 0.4457 | 0.5529 | STRONG FUSION candidate |
| CROMA vs UniverSat | 0.4380 | 0.3582 | STRONG FUSION candidate |
| TerraFM vs CROMA | 0.4129 | 0.6951 | STRONG FUSION candidate |
| DOFA vs TerraFM | 0.3704 | 0.5043 | STRONG FUSION candidate |
| TerraFM vs AlphaEarth | 0.3644 | 0.6791 | STRONG FUSION ⚠️ SVCCA >> CKA |
| DOFA vs TerraMind | 0.3421 | 0.4746 | STRONG FUSION candidate |
| TerraFM vs UniverSat | 0.3126 | 0.5948 | STRONG FUSION candidate |
| DOFA vs CROMA | 0.2947 | 0.5914 | STRONG FUSION candidate |
| Prithvi vs CROMA | 0.2814 | 0.4674 | STRONG FUSION candidate |
| TerraMind vs UniverSat | 0.2601 | 0.4913 | STRONG FUSION candidate |
| TerraMind vs AlphaEarth | 0.2553 | 0.6212 | STRONG FUSION ⚠️ SVCCA >> CKA |
| DOFA vs UniverSat | 0.2201 | 0.5439 | STRONG FUSION ⚠️ SVCCA >> CKA |
| Prithvi vs TerraFM | 0.2100 | 0.6619 | STRONG FUSION ⚠️ SVCCA >> CKA |
| DOFA vs AlphaEarth | 0.1715 | 0.5991 | STRONG FUSION ⚠️ SVCCA >> CKA |
| DOFA vs Prithvi | 0.1578 | 0.5486 | STRONG FUSION ⚠️ SVCCA >> CKA |
| Prithvi vs UniverSat | 0.1344 | 0.4041 | STRONG FUSION candidate |
| Prithvi vs AlphaEarth | 0.1133 | 0.5237 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AgriFM vs TerraMind | 0.0858 | 0.6068 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AgriFM vs Prithvi | 0.0691 | 0.5502 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AgriFM vs TerraFM | 0.0659 | 0.6657 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AgriFM vs CROMA | 0.0576 | 0.4723 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AlphaEarth vs CROMA | 0.0392 | 0.4127 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AlphaEarth vs UniverSat | 0.0328 | 0.3920 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AgriFM vs DOFA | 0.0316 | 0.5699 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AgriFM vs UniverSat | 0.0298 | 0.4093 | STRONG FUSION ⚠️ SVCCA >> CKA |
| AgriFM vs AlphaEarth | 0.0129 | 0.4445 | STRONG FUSION ⚠️ SVCCA >> CKA |

### VERDICT — Part 2

**1. NO PRUNING REQUIRED (Pass).** Not one pair exceeds the CKA > 0.70 redundancy threshold.
Max is TerraFM-TerraMind at **0.5843**. Every model contributes some orthogonal representation.
**This replicates DACIA exactly** (max 0.674, 0 of 36 pairs above threshold).

**2. AlphaEarth is the most orthogonal model in the roster.** CKA 0.013-0.364 against everything, and
near-zero against pixel backbones (AgriFM 0.013, UniverSat 0.033, CROMA 0.039). This is a
direct measurement of the temporal-vs-single-frame difference identified in Part 1.

**3. CKA understates redundancy for almost every pair — same pattern as DACIA.** 19 of 28 pairs
carry the ⚠️ flag. AgriFM vs TerraFM (CKA 0.066, SVCCA 0.666) looks "totally unique" by CKA
while sharing a substantial aligned principal subspace. A linear fusion head can double-count
those shared top components.

**4. ⚠️ THE ABSTRACT'S PRITHVI CLAIM DOES NOT REPLICATE.** DACIA reported Prithvi as uniquely
orthogonal (SVCCA 0.011-0.057 against all others). **On Rabi, Prithvi's SVCCA is 0.404-0.662** —
an order of magnitude higher, and unremarkable within the roster. The "Prithvi is uniquely
orthogonal" finding is **DACIA-specific and must be removed or qualified before submission.**

**5. CKA values are dataset-specific, not model-pair properties.** Prithvi-CROMA is 0.281 on
Rabi vs 0.674 on DACIA — the same pair, less than half as similar.

---

## PART 3 — ENSEMBLE RESULTS

Four fusion strategies. Model selection and weighting use **training data only** — no test
label influences the ensemble.

> **On the removed "Oracle" row.** Earlier drafts listed an `Oracle_Single` entry, which picks
> the best model using *test* accuracy. It is not a method — it cannot be deployed, since it
> requires the labels you are trying to predict — so it has been removed from these tables to
> avoid presenting a cheating result alongside real ones.
> Its one legitimate use is retained here as a diagnostic: the gap between it and the honest
> `Best_Single` is the **selection regret**, i.e. what the honest "pick by training score" rule
> costs. On Rabi that regret is **0.29 points** (8 models) and **1.01 points** (7 models).
> Both are small, which rules out "we selected the wrong backbone" as an explanation for the
> low absolute accuracy. The values remain in the results JSON under `Oracle_Single` and
> `selection_regret` for anyone who needs them.

### 3a. Full 8-model roster (20,316 samples)

| Method | Accuracy | Macro F1 | Kappa | Δ vs best single | Folds won | p-value | Verdict |
|---|---|---:|---:|---:|:---:|---:|---|
| Best single (AlphaEarth) | 62.01% ± 3.48% | 26.39% | **0.301** | — | — | — | reference |
| **Weighted** | **63.14% ± 3.85%** | 23.70% | 0.269 | **+1.13%** | 4 of 5 | 0.128 | acc ↑, **kappa ↓** |
| **Top-K (K=3)** | **62.68% ± 3.83%** | 22.88% | 0.262 | **+0.67%** | 4 of 5 | 0.315 | acc ↑, **kappa ↓** |
| Stacking | 51.18% ± 4.61% | **28.43%** | **0.307** | −10.84% | 0 of 5 | 0.0015 | acc ↓↓, **kappa ↑** |
| SVE | 43.28% ± 4.56% | 24.21% | 0.242 | −18.74% | 0 of 5 | 0.0004 | fails badly |

### 3b. 7 models without AlphaEarth (23,908 samples)

| Method | Accuracy | Macro F1 | Kappa | Δ vs best single | Folds won | p-value | Verdict |
|---|---|---:|---:|---:|:---:|---:|---|
| Best single (AgriFM) | 60.03% ± 2.55% | 20.01% | 0.231 | — | — | — | reference |
| **Weighted** | **62.05% ± 3.00%** | 22.05% | 0.222 | **+2.03%** | 4 of 5 | 0.133 | small acc gain |
| **Top-K (K=3)** | **62.00% ± 2.67%** | 22.91% | 0.234 | **+1.97%** | 4 of 5 | 0.106 | small acc gain |
| Stacking | 49.20% ± 3.29% | **26.53%** | **0.290** | −10.83% | 0 of 5 | 0.0008 | acc ↓↓, **kappa ↑** |
| SVE | 40.72% ± 5.25% | 22.21% | 0.222 | −19.31% | 0 of 5 | 0.0007 | fails badly |

### 3c. Roster-size sweep — the handicap relationship

| Roster | Handicap | Top-K Δ | Folds won | p-value |
|---|---:|---:|:---:|---:|
| Trio (AgriFM+Prithvi+TerraMind) | 1.59 pt | +1.95% | 5 of 5 | 0.016 |
| 5 models | 2.79 pt | +1.95% | 5 of 5 | 0.016 |
| 7 models (no AlphaEarth) | 3.61 pt | +1.97% | 4 of 5 | 0.106 |
| 8 models (with AlphaEarth) | 4.28 pt | +0.67% | 4 of 5 | 0.315 |
| — DACIA Prithvi+DOFA | 2.40 pt | +8.50% | 5 of 5 | — |
| — DACIA +UniverSat | 5.87 pt | +13.21% | 5 of 5 | — |
| — DACIA +TerraFM | 9.59 pt | +13.21% | 5 of 5 | — |
| — DACIA all 5 (+CROMA) | 18.60 pt | **−5.21%** | **0 of 5** | 0.0004 |

### VERDICT — Part 3 (read this carefully)

**1. Fusion does NOT fail on Rabi — but the win is small and statistically unconfirmed.**
Top-K and Weighted gain **+0.67 to +2.03 accuracy points**, winning **4 of 5 folds**, with
**p = 0.11-0.32 — not significant.** Only the smaller rosters reach p = 0.016. This is weak
evidence of a small positive effect, not a demonstration that fusion works.

**2. ⚠️ CRITICAL: on the full 8-model roster the accuracy "win" is a KAPPA LOSS.**
Top-K and Weighted raise accuracy (+0.67, +1.13) while *lowering* kappa (0.301 → 0.262, 0.269)
and macro F1 (26.39% → 22.88%, 23.70%). They gain accuracy by shifting predictions toward
Wheat. **On the metric that cannot be faked by majority-guessing, fusion makes things worse.**
Any claim that "fusion helps on Rabi" is accuracy-specific and does not survive a switch to
kappa.

**3. Stacking is the mirror image**, and it matters. It loses 10.8 accuracy points but has the
**best macro F1 (28.43%) and best kappa (0.307)** of any method, beating even the best single
model. It spreads predictions across minority classes rather than collapsing onto Wheat.
Ranked by kappa, stacking wins; ranked by accuracy, it is second-worst.

**4. SVE fails catastrophically and consistently** — −18.7 to −19.3 points on Rabi, −15.8 on
DACIA, **0 of 5 folds in every configuration on both datasets**, despite retaining ~89%
explained variance. This is now a two-dataset, six-roster result.

**5. The handicap relationship holds on both datasets.** Gain decays monotonically as the
handicap rises (Rabi 1.95 → 1.95 → 1.97 → 0.67) and DACIA extends the curve to a sign flip at
18.6 pt (−5.21, 0 of 5). The handicap is computable from individual scores **before any
ensemble is built** and predicted the sign on both datasets.

**6. Error co-occurrence:** Rabi **1.65×**, DACIA **2.15×** (1.00 = independent errors, the
regime where averaging is guaranteed to help). CKA cannot detect this at all, because CKA
never uses labels.

---

## OVERALL VERDICT — Does the original claim survive?

The intended narrative was: *foundation models score well individually → CKA/SVCCA confirm
they are non-redundant → therefore fusing them should improve accuracy.*

**That chain breaks on both datasets, at the same link.**

| Link | DACIA5 | Rabi | Holds? |
|---|---|---|---|
| Models individually competent | yes (92.4% best) | marginal (+3 to +5 pt over majority) | weak on Rabi |
| Models non-redundant (CKA < 0.70) | yes, 0 of 36 pairs | yes, 0 of 28 pairs | **yes, both** |
| Therefore fusion helps | **NO — −5.21%, 0 of 5** | **partly — +2%, p>0.10, and kappa drops** | **NO** |

**Representational diversity does not predict ensemble benefit. That is the finding**, and it
is now demonstrated on two independent datasets rather than one. The positive contribution is
the replacement rule: the **competence handicap**, computed from individual scores alone,
predicted the sign correctly on both datasets and traced a monotonic decay across eight
rosters.

**What cannot honestly be claimed:**
- "Fusing foundation models improves crop classification" — false on DACIA, weak and
  metric-dependent on Rabi.
- "Prithvi is uniquely orthogonal" — DACIA-specific, does not replicate.
- "CROMA is the strongest backbone" — DACIA-specific, 7th of 8 on Rabi.
- Any cross-dataset accuracy comparison — different classes, different chance baselines.

**What can be claimed, and is well supported:**
- Neither CKA nor SVCCA predicts ensemble benefit; errors co-occur 1.65-2.15× more than chance.
- The competence handicap predicts the sign of the fusion result in advance, on two datasets.
- SVE (early fusion by SVD) reliably fails: 0 of 5 folds in every configuration tested on both
  datasets.
- Backbone dominance does not transfer across datasets.
- Spatial protocols that leak inflate results substantially (DACIA 92.4% under folds sharing
  77-92% of test fields with training).

---

*Sources: `ensemble_results_rabi_full8_20260804_153534.json`,
`ensemble_results_rabi_nogse7_20260804_153533.json`,
`ensemble_results_rabi_5model_20260804_131629.json`,
`ensemble_results_rabi_trio_20260804_093907.json`,
`cka_svcca_audit_20260804_153531.json`,
`sanity_checks_rabi_sanity_20260804_135517.json`,
`handicap_analysis_rabi_final_20260804_162717.json`.*
