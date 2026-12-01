# EviPU Adaptation Results (Run: 2026-07-07)

> Run ID: `20260707_104749` | Models: 9 | CV: 5-fold Temporal + 5-fold Spatial | Runs per fold: 3 (averaged)
> Script: `20_evipu_cv.py` | Method: DISC + EviPU (Evidential PU Learning with EMA Teacher)

---

## 1. Temporal Domain Shift (Leave-One-Year-Out CV)

| Foundation Model | Baseline Acc | Baseline F1 | Baseline Kappa | EviPU Acc | EviPU F1 | EviPU Kappa | Delta Acc | Delta F1 | 60% Threshold | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **CROMA** | 58.90% | 33.57% | 0.4446 | 57.67% | 33.26% | 0.4345 | **-1.23%** | -0.31% | X Fail | FAILED |
| **TESSERA** | 83.05% | 64.37% | 0.7509 | 83.94% | 66.45% | 0.7626 | **+0.88%** | +2.08% | Pass | SUSPICIOUS |
| **PRITHVI** | 40.70% | 22.42% | 0.2425 | 39.42% | 22.06% | 0.2327 | **-1.27%** | -0.35% | X Fail | FAILED |
| **TERRAFM** | 40.31% | 19.18% | 0.2154 | 40.55% | 19.22% | 0.2173 | **+0.24%** | +0.04% | X Fail | FAILED |
| **TERRAMIND** | 38.00% | 18.75% | 0.1976 | 38.81% | 19.62% | 0.2051 | **+0.81%** | +0.86% | X Fail | FAILED |
| **DOFA** | 33.69% | 20.15% | 0.1604 | 32.41% | 19.50% | 0.1550 | **-1.27%** | -0.65% | X Fail | FAILED |
| **UNIVERSAT** | 33.56% | 18.18% | 0.1776 | 32.14% | 18.80% | 0.1721 | **-1.42%** | +0.62% | X Fail | FAILED |
| **AGRIFM** | 31.84% | 16.91% | 0.1417 | 29.30% | 16.18% | 0.1306 | **-2.54%** | -0.72% | X Fail | FAILED |
| **GSE** | 29.09% | 6.25% | 0.0000 | 29.09% | 6.25% | 0.0000 | **+0.00%** | +0.00% | X Fail | DEAD |

**Temporal Average (excl. GSE & Tessera):** Baseline 39.63% -> EviPU 38.55% (**Delta = -1.08%**)

---

## 2. Spatial Domain Shift (5-Fold GroupKFold CV)

| Foundation Model | Baseline Acc | Baseline F1 | Baseline Kappa | EviPU Acc | EviPU F1 | EviPU Kappa | Delta Acc | Delta F1 | 60% Threshold | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **TESSERA** | 99.36% | 96.79% | 0.9919 | 99.41% | 97.12% | 0.9926 | **+0.05%** | +0.33% | Pass | SUSPICIOUS |
| **CROMA** | 87.00% | 68.70% | 0.8328 | 87.53% | 71.26% | 0.8398 | **+0.52%** | +2.55% | Pass | MARGINAL |
| **TERRAMIND** | 70.68% | 37.15% | 0.6123 | 70.95% | 37.35% | 0.6169 | **+0.27%** | +0.20% | Pass | MARGINAL |
| **TERRAFM** | 69.46% | 36.72% | 0.5916 | 69.66% | 39.13% | 0.5987 | **+0.19%** | +2.41% | Pass | MARGINAL |
| **DOFA** | 69.38% | 43.93% | 0.5972 | 69.28% | 47.34% | 0.5990 | **-0.10%** | +3.41% | Pass | MARGINAL |
| **PRITHVI** | 68.00% | 46.87% | 0.5860 | 68.09% | 47.33% | 0.5876 | **+0.09%** | +0.45% | Pass | MARGINAL |
| **UNIVERSAT** | 65.13% | 34.80% | 0.5365 | 66.37% | 37.81% | 0.5549 | **+1.24%** | +3.00% | Pass | MARGINAL |
| **AGRIFM** | 57.65% | 26.77% | 0.4326 | 57.98% | 26.98% | 0.4377 | **+0.33%** | +0.22% | X Fail | FAILED |
| **GSE** | 33.25% | 6.87% | 0.0000 | 33.25% | 6.87% | 0.0000 | **+0.00%** | +0.00% | X Fail | DEAD |

**Spatial Average (excl. GSE & Tessera):** Baseline 68.04% -> EviPU 68.27% (**Delta = +0.23%**)

---

## 3. Per-Fold Temporal Breakdown (Core 3 Models)

Shows accuracy per leave-one-year-out fold: `Baseline -> EviPU`

| Model | Y2020 (test) | Y2021 (test) | Y2022 (test) | Y2023 (test) | Y2024 (test) |
|---|---|---|---|---|---|
| **PRITHVI** | 31.4% -> 30.6% | 36.2% -> 35.3% | 49.8% -> 49.3% | 57.6% -> 55.7% | 28.4% -> 26.2% |
| **DOFA** | 17.5% -> 15.9% | 27.3% -> 25.4% | 44.2% -> 43.1% | 49.9% -> 47.9% | 29.5% -> 29.8% |
| **CROMA** | 32.9% -> 31.6% | 61.0% -> 58.1% | 72.9% -> 73.4% | 78.1% -> 76.4% | 49.6% -> 48.9% |

Key Observation: EviPU slightly degrades accuracy on almost every fold. The adaptation Phase 2 is either doing nothing or slightly corrupting the learned representations.

---

## 4. Comparison vs. Previous Run (Old EviPU -- Pre Bug-Fix)

| Foundation Model | Old EviPU Temporal Acc | New EviPU Temporal Acc | Change | Old EviPU Spatial Acc | New EviPU Spatial Acc | Change |
|---|---|---|---|---|---|---|
| **DOFA** | 26.26% | 32.41% | **+6.15%** | 49.41% | 69.28% | **+19.87%** |
| **PRITHVI** | 31.14% | 39.42% | **+8.28%** | 51.96% | 68.09% | **+16.13%** |
| **CROMA** | 25.32% | 57.67% | **+32.35%** | 60.93% | 87.53% | **+26.60%** |
| **AGRIFM** | 26.44% | 29.30% | **+2.86%** | 47.71% | 57.98% | **+10.27%** |

The bug fixes worked massively! The old run had catastrophic Phase 2 collapse (especially CROMA temporal dropping from 60% to 25%). The new run now preserves the baseline properly. However, the adaptation itself still adds essentially zero improvement.

---

## 5. Cross-Method Comparison (Temporal Shift -- CROMA Only)

| Method | Type | CROMA Temporal Acc | Notes |
|---|---|---|---|
| **Frozen Baseline** | None | ~46% | No adaptation (2024 fold only) |
| **DISC (Global Optuna)** | Unsupervised | 50.68% | FiLM zero-shot modulation |
| **DISC+EDL+nnPU** | Unsupervised | ~48% | Mega-Pipeline v1 (FAILED) |
| **EviPU (This Run)** | Unsupervised | 57.67%* | DISC + Evidential PU (*5-fold avg) |
| **LoRA (20-shot)** | Supervised | ~75% | Standard LoRA |
| **DoRA (20-shot)** | Supervised | 75.32% | Weight-Decomposed LoRA (BEST) |
| **Oracle Centroid** | Cheating | 85.5% | Uses test labels |

*Note: EviPU's 57.67% is a 5-fold temporal average (includes easier Y2022/Y2023 folds). On the hardest 2024 fold alone, CROMA EviPU scores only 48.87%, which is comparable to DISC's 48.08% on the same fold.

---

## 6. Model-Level Anomalies

### GSE (AlphaEarth) -- DEAD
- 0.000 Kappa across ALL folds (temporal + spatial)
- Baseline = Adapted (EviPU has zero effect)
- Root Cause: 64-dim annual summary embeddings are too compressed for 8-class crop separation. Exclude from all future comparisons.

### TESSERA -- SUSPICIOUS
- 99.36% spatial baseline WITHOUT any adaptation
- Temporal: 83.05% baseline is far higher than any other model
- Root Cause: Likely geographic identity leakage in precomputed dense temporal embeddings. Results should not be trusted for honest method comparison.

---

## 7. Overall Verdict

### FAILED: EviPU did NOT solve the temporal shift problem.

**Evidence:**
1. **7 out of 7 valid models failed** the 60% temporal threshold (excluding GSE dead & Tessera suspicious)
2. **Average temporal accuracy dropped by -1.08%** after EviPU adaptation (Phase 2 actively hurts)
3. **Phase 2 early stops very quickly** (6-13 epochs out of 20), suggesting the EMA teacher is not generating useful pseudo-labels
4. **The gap to supervised methods remains massive**: EviPU best temporal (CROMA 57.67%) vs DoRA (75.32%) = **17.65% gap**
5. **Spatial performance is essentially flat** (+0.23% average), meaning EviPU adds nothing over the frozen baseline even in the easier spatial shift scenario

### Why EviPU Failed:
- The EMA teacher pseudo-labels on temporally shifted 2024 data are **wrong**. The teacher was trained on 2020-2023 source data, so it confidently mislabels 2024 crops whose spectral signatures have shifted
- The confidence weighting (1 - vacuity) does not help because the model is **confidently wrong** on temporally shifted data (same "Confidently Wrong" phenomenon seen in Prithvi EDL results)
- The vacuity floor (0.3) prevents total collapse but also prevents meaningful adaptation

### What This Means for the Project:
1. **Pure unsupervised temporal adaptation remains unsolved** -- neither DISC, EviPU, nor DISC+EDL+nnPU can crack it
2. **Next experiments to run**: Optimal Transport (`20_optimal_transport_cv.py`), OpenMatch SOCR (`21_openmatch_socr_cv.py`), ZeroMatch (`22_zeromatch_stub_cv.py`)
3. **If all unsupervised methods fail**: DoRA with 20-shot (75.32%) is the proven, honest fallback
4. **For the paper**: This negative result is itself valuable -- it proves that temporal agricultural shifts are fundamentally different from the spatial/atmospheric shifts that DISC handles easily
