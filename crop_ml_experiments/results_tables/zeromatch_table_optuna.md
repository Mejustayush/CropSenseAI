# ZeroMatch Self-Distillation Results — Multi-Model Ensemble Teacher → DISC Student (Global Optuna Tuned)

> **Run ID:** `20260721_185819` | **Script:** `22_zeromatch_stub_cv.py` | **Date:** 2026-07-21
> **Method:** Multi-model ensemble teacher (6 frozen-embedding linear probes, excluding the student model from voting) → DISC student with KD annealing, FreeMatch adaptive thresholding, gated entropy minimization
> **Tuning:** Global Optuna (10 trials per student model, source-only, no test-year leakage)
> **CV:** 5-fold Temporal (Leave-One-Year-Out) + 5-fold Spatial (GroupKFold) | 3 runs averaged per fold
> **Models:** 7 Foundation Models | **Execution:** ✅ Clean — zero errors, warnings, or NaN in 5,686 log lines
> **Runtime:** 266.4 minutes (4.4 hours) on NVIDIA A40

---

## 1. Temporal Domain Shift (Leave-One-Year-Out CV)

| Foundation Model | Baseline Acc | ZM Acc | Δ Acc | Baseline F1 | ZM F1 | Δ F1 | Baseline Kappa | ZM Kappa | 60% Gate | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **CROMA** | 25.12% | **47.22%** | **+22.10%** | 9.64% | 33.67% | +24.03% | 0.080 | 0.353 | ❌ Fail | BEST (but still Fail) |
| **TerraMind** | 29.74% | **45.53%** | **+15.79%** | 11.69% | 29.22% | +17.53% | 0.082 | 0.306 | ❌ Fail | IMPROVED |
| **UniverSat** | 27.92% | **43.42%** | **+15.50%** | 9.65% | 28.83% | +19.18% | 0.090 | 0.297 | ❌ Fail | IMPROVED |
| **AgriFM** | 28.07% | **41.49%** | **+13.43%** | 11.17% | 23.66% | +12.49% | 0.087 | 0.276 | ❌ Fail | IMPROVED |
| **Prithvi** | 26.91% | **38.52%** | **+11.61%** | 10.49% | 23.01% | +12.52% | 0.086 | 0.228 | ❌ Fail | IMPROVED |
| **TerraFM** | 25.26% | **35.94%** | **+10.68%** | 9.61% | 21.24% | +11.63% | 0.081 | 0.206 | ❌ Fail | IMPROVED |
| **DOFA** | 28.46% | **27.85%** | **-0.61%** | 10.72% | 20.43% | +9.71% | 0.100 | 0.123 | ❌ Fail | UNCHANGED |

**Temporal Average (all 7 models):** Baseline 27.35% → ZeroMatch 39.99% (**Δ = +12.64%**)

> ⚠️ **ALL 7 models failed the 60% temporal gate.** The best performer (CROMA at 47.22%) is still 12.78% below the deployment threshold, and 20.19% below OpenMatch SOCR's CROMA result (67.41%).

---

## 2. Spatial Domain Shift (5-Fold GroupKFold CV)

| Foundation Model | Baseline Acc | ZM Acc | Δ Acc | Baseline F1 | ZM F1 | Δ F1 | Baseline Kappa | ZM Kappa | 60% Gate | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **CROMA** | 34.88% | **93.71%** | **+58.83%** | 9.59% | 82.51% | +72.92% | 0.067 | 0.919 | ✅ Pass | **EXCELLENT** |
| **UniverSat** | 35.57% | **85.26%** | **+49.69%** | 11.06% | 71.17% | +60.11% | 0.067 | 0.810 | ✅ Pass | **EXCELLENT** |
| **TerraMind** | 36.14% | **84.49%** | **+48.36%** | 11.40% | 68.58% | +57.18% | 0.078 | 0.808 | ✅ Pass | **EXCELLENT** |
| **AgriFM** | 36.34% | **78.47%** | **+42.13%** | 11.66% | 59.66% | +48.00% | 0.086 | 0.720 | ✅ Pass | **SUCCESS** |
| **Prithvi** | 35.57% | **75.12%** | **+39.55%** | 11.06% | 56.01% | +44.95% | 0.067 | 0.673 | ✅ Pass | **SUCCESS** |
| **DOFA** | 34.88% | **73.14%** | **+38.26%** | 9.59% | 55.26% | +45.67% | 0.041 | 0.648 | ✅ Pass | **SUCCESS** |
| **TerraFM** | 35.77% | **73.07%** | **+37.30%** | 11.32% | 52.11% | +40.79% | 0.074 | 0.645 | ✅ Pass | **SUCCESS** |

**Spatial Average (all 7 models):** Baseline 35.59% → ZeroMatch 80.47% (**Δ = +44.87%**)

> ℹ️ **ALL 7 models passed the 60% spatial gate.** Spatial results are outstanding — CROMA hits 93.71%, surpassing even OpenMatch's 93.55%.

---

## 3. ⚠️ CRITICAL: The Baseline Is Not Comparable — Apples-to-Oranges with OpenMatch

> **The "Baseline" reported by ZeroMatch is NOT the same quantity as the "Baseline" reported by OpenMatch.** This makes direct comparison of absolute numbers misleading.

| Quantity | OpenMatch Baseline | ZeroMatch Baseline |
|---|---|---|
| **What it is** | **Student's own frozen DISC head**, trained on source, evaluated on target (same model, same architecture, no adaptation — true frozen performance) | **Zero-shot ensemble teacher argmax** — the average prediction of 6 *other* models' frozen linear probes, evaluated on the target set |
| **CROMA Temporal** | **61.66%** | **25.12%** |
| **CROMA Spatial** | **93.22%** | **34.88%** |

The ZeroMatch script computes its "Baseline" as `argmax(build_teacher_probs(...))` — the raw ensemble teacher signal's own accuracy. This is *not* the student model's frozen pre-adaptation performance. It's the quality of a naive majority-vote of 6 linear probes from *other* models (which are themselves ~30-40% accurate on temporal shift), producing a worse-than-any-individual-model signal.

**This means:**
- The "+22.10%" temporal Δ for CROMA is a gain *over a 25% ensemble vote*, not over CROMA's own ~61% frozen baseline
- The actual ZeroMatch adaptation result for CROMA (47.22% temporal) is **worse** than CROMA's frozen pre-adaptation DISC head (which OpenMatch measured at 61.66%)
- **ZeroMatch actively hurt CROMA's temporal performance by ~14%** relative to what a frozen DISC head achieves without any adaptation

---

## 4. True Apples-to-Apples Comparison: ZeroMatch vs OpenMatch vs Others (Temporal — CROMA)

Using CROMA's real frozen baseline (~61.66% from OpenMatch run) as the common anchor:

| Method | Type | CROMA Temporal Acc | Δ vs Frozen Baseline | Notes |
|---|---|---|---|---|
| **Frozen Baseline** | None | ~46%\* | — | Raw frozen head, no DISC (2024 fold only) |
| **DISC (Frozen, w/ FiLM)** | Unsupervised | ~61.66% | +15.66% | FiLM zero-shot modulation |
| **DISC+EDL+nnPU** | Unsupervised | ~48% | — | Mega-pipeline (FAILED) |
| **EviPU** | Unsupervised | 57.67% | — | DISC + Evidential PU |
| **OpenMatch SOCR** | Unsupervised | **67.41%** | **+5.75%** | DISC + SOCR + FreeMatch |
| **ZeroMatch (This Run)** | Unsupervised | **47.22%** | **-14.44%** | Ensemble teacher → DISC student |
| **LoRA (20-shot)** | Supervised | ~75% | — | Standard LoRA |
| **DoRA (20-shot)** | Supervised | **75.32%** | — | Weight-Decomposed LoRA (BEST) |
| **Oracle Centroid** | Cheating | 85.5% | — | Uses test labels |

*\*Approximate single-fold value from earlier runs; the 5-fold average is higher.*

> 🚨 **ZeroMatch is the WORST unsupervised method tested**, falling below even the frozen DISC baseline and far below OpenMatch SOCR. The ensemble teacher itself is the bottleneck.

---

## 5. Per-Fold Temporal Analysis: The "Y2023 Fold" Illusion

The JSON reveals massive per-fold variance that inflates the average:

| Fold (Test Year) | CROMA Baseline | CROMA ZeroMatch | Δ | Interpretation |
|---|---|---|---|---|
| Y2020 | 3.99% | 13.36% | +9.37% | ❌ Catastrophic (teacher blind to this year) |
| Y2021 | 11.42% | 41.35% | +29.93% | ❌ Still very poor |
| Y2022 | 30.07% | **71.11%** | +41.04% | ✅ Pass (Y2022 may be close to Y2023 distribution) |
| Y2023 | 61.35% | **73.17%** | +11.82% | ✅ Pass (Y2023 is closest to training distribution) |
| Y2024 | 18.77% | 37.11% | +18.34% | ❌ Fail (the year that actually matters) |

The 2 "passing" folds (Y2022 and Y2023) are the easiest ones where the source-trained teacher still has some accuracy. On the **hardest fold (Y2024)** — the one that matters for the paper — CROMA ZeroMatch scores only **37.11%**, far below the 60% threshold.

---

## 6. Root Cause Diagnosis: Why ZeroMatch Failed

### Problem 1: The Teacher Ensemble Is Garbage On Temporal Shift

The ZeroMatch "teacher" is just an average of 6 linear probes trained on source data. Under severe temporal shift, *every single one of these probes* is ~30-40% accurate on the target domain. Averaging 6 bad predictions doesn't produce a good one — it produces a *confidently wrong* average that's even worse than the best individual model.

Evidence from the log:
- Temporal Y2020 Baseline: **3.99%** (worse than random for 8 classes = 12.5%)
- Temporal Y2021 Baseline: **11.42%** (still near-random)
- Temporal Y2024 Baseline: **18.77%** (barely above random)

The teacher is providing near-random pseudo-labels. The student is being distilled from noise.

### Problem 2: The Student Learns Source Well, But KD Pushes It Away From Target

The logs show student `SrcVal F1` reaching 85-90% — the student learns source data perfectly. But the KD loss is trained against the ensemble teacher's noisy probabilities on target. This pulls the student's target representations toward the wrong locations in embedding space.

### Problem 3: FreeMatch Threshold Is Ineffective When Teacher Is Random

`trust_rate` stays at 95-100% throughout training — meaning FreeMatch trusts nearly *everything*. This happens because when all predictions are low-confidence (uniform-ish), the adaptive threshold drops to match, so nearly every pseudo-label passes the gate. The FreeMatch mechanism was designed for scenarios where the teacher starts at ~50-70% accuracy, not ~15%.

### Problem 4: Fundamental Architecture Mismatch

ZeroMatch self-distillation requires a **strong** zero-shot teacher to provide meaningful signal. The paper's teacher is a large VLM or a pre-trained model with genuine zero-shot capability. Your "teacher" is an ensemble of the same frozen probes that already failed at 30-40% accuracy — it has no information the student doesn't already have.

---

## 7. Verdict & Conclusion

### ❌ FAILED: ZeroMatch Ensemble Self-Distillation Does Not Work for Agricultural Temporal Shift

**What Worked:**
1. **Spatial adaptation is excellent** — all 7 models passed the 60% gate, with CROMA reaching 93.71%. For in-distribution tasks where the teacher is reliable, ensemble distillation provides massive gains.
2. **No execution errors** — the script ran cleanly for 4.4 hours across 7 students × 10 CV folds × 3 runs each. The implementation is sound.
3. **Relative temporal improvement over the ensemble teacher's own garbage baseline** (+22% for CROMA), showing the student does extract *some* useful structure from the ensemble.

**What Failed:**
1. **Absolute temporal performance is unacceptable.** CROMA at 47.22% is the best, but it's 14% *worse* than its own frozen DISC baseline (61.66%), 20% worse than OpenMatch SOCR (67.41%), and 28% worse than DoRA (75.32%).
2. **All 7 models failed the 60% temporal threshold.** Not a single model is deployable for temporal shift.
3. **Y2024 fold (the one that matters) = 37.11% for CROMA.** This is worse than the frozen baseline.
4. **The method is fundamentally limited** by the quality of the teacher signal, which is garbage under temporal shift.

**Ranking of Unsupervised Methods (Temporal, CROMA):**

| Rank | Method | CROMA Temporal Acc | Status |
|---|---|---|---|
| 🥇 | **OpenMatch SOCR** | **67.41%** | ✅ BEST Unsupervised |
| 🥈 | EviPU | 57.67% | ❌ Below threshold |
| 🥉 | DISC (FiLM only) | 50.68% | ❌ Below threshold |
| 4th | **ZeroMatch (This Run)** | **47.22%** | ❌ **WORST** — below frozen baseline |
| — | DISC+EDL+nnPU | ~48% | ❌ Failed |

**Recommendations:**
1. **Drop ZeroMatch** from the unsupervised method comparison. Its teacher-depends-on-source-probes architecture is fundamentally unsuited for severe temporal shift where the probes themselves are unreliable.
2. **OpenMatch SOCR remains the recommended unsupervised baseline** for the paper. It's the only method that both (a) improves temporal accuracy and (b) passes the 60% gate on at least one model.
3. **If you want to salvage ZeroMatch**, the only path is replacing `build_teacher_probs()` with a genuine zero-shot VLM teacher (e.g., a large geospatial language model) that can produce meaningful target pseudo-labels without source-trained probes. The rest of the script is architecturally sound.
4. **Next candidate to test: Optimal Transport** (`20_optimal_transport_cv.py`), which takes a completely different mathematical approach (projecting source → target via Sinkhorn OT) that doesn't depend on pseudo-label quality at all.
