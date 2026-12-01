# OpenMatch SOCR Adaptation Results (Run: 2026-07-13)

> Run ID: `20260713_112532` | Models: 9 | CV: 5-fold Temporal + 5-fold Spatial
> Script: `21_openmatch_socr_cv.py` | Method: DISC + OpenMatch (SOCR + FreeMatch SAT)

---

## 1. Temporal Domain Shift (Leave-One-Year-Out CV)

| Foundation Model | Baseline Acc | Baseline F1 | Baseline Kappa | OpenMatch Acc | OpenMatch F1 | OpenMatch Kappa | Delta Acc | Delta F1 | 60% Threshold | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **CROMA** | 64.00% | 39.98% | 0.5094 | 69.53% | 43.20% | 0.5642 | **+5.53%** | +3.22% | Pass | SUCCESS |
| **TESSERA** | 82.34% | 68.26% | 0.7572 | 82.67% | 68.62% | 0.7568 | **+0.33%** | +0.36% | Pass | SUSPICIOUS |
| **PRITHVI** | 40.81% | 24.54% | 0.2544 | 43.38% | 25.19% | 0.2826 | **+2.57%** | +0.65% | X Fail | FAILED |
| **UNIVERSAT** | 43.11% | 29.72% | 0.2948 | 42.72% | 29.78% | 0.3006 | **-0.39%** | +0.06% | X Fail | FAILED |
| **TERRAMIND** | 36.96% | 24.29% | 0.2232 | 39.76% | 24.18% | 0.2601 | **+2.80%** | -0.11% | X Fail | FAILED |
| **AGRIFM** | 37.54% | 22.51% | 0.2424 | 35.80% | 22.02% | 0.2278 | **-1.74%** | -0.49% | X Fail | FAILED |
| **TERRAFM** | 35.40% | 22.30% | 0.1926 | 35.70% | 21.41% | 0.1998 | **+0.30%** | -0.89% | X Fail | FAILED |
| **DOFA** | 35.19% | 21.76% | 0.1923 | 38.62% | 22.33% | 0.2024 | **+3.43%** | +0.57% | X Fail | FAILED |
| **GSE** | 28.96% | 6.23% | 0.0000 | 28.96% | 6.23% | 0.0000 | **+0.00%** | +0.00% | X Fail | DEAD |

**Temporal Average (excl. GSE & Tessera):** Baseline 41.86% -> OpenMatch 43.64% (**Delta = +1.78%**)

---

## 2. Spatial Domain Shift (5-Fold GroupKFold CV)

| Foundation Model | Baseline Acc | Baseline F1 | Baseline Kappa | OpenMatch Acc | OpenMatch F1 | OpenMatch Kappa | Delta Acc | Delta F1 | 60% Threshold | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **TESSERA** | 99.34% | 97.25% | 0.9917 | 99.32% | 97.20% | 0.9914 | **-0.02%** | -0.05% | Pass | SUSPICIOUS |
| **CROMA** | 93.28% | 82.53% | 0.9138 | 92.86% | 83.85% | 0.9083 | **-0.42%** | +1.32% | Pass | MARGINAL |
| **UNIVERSAT** | 84.64% | 70.24% | 0.8017 | 83.28% | 69.03% | 0.7825 | **-1.36%** | -1.21% | Pass | MARGINAL |
| **PRITHVI** | 76.39% | 59.80% | 0.6931 | 77.96% | 60.31% | 0.7111 | **+1.57%** | +0.51% | Pass | MARGINAL |
| **AGRIFM** | 75.91% | 55.10% | 0.6855 | 75.55% | 54.29% | 0.6800 | **-0.36%** | -0.81% | Pass | MARGINAL |
| **TERRAMIND** | 74.43% | 57.20% | 0.6674 | 72.08% | 54.40% | 0.6312 | **-2.35%** | -2.80% | Pass | MARGINAL |
| **DOFA** | 72.52% | 53.69% | 0.6425 | 73.16% | 54.69% | 0.6492 | **+0.64%** | +1.00% | Pass | MARGINAL |
| **TERRAFM** | 68.04% | 48.11% | 0.5817 | 69.17% | 48.00% | 0.5935 | **+1.13%** | -0.11% | Pass | MARGINAL |
| **GSE** | 33.13% | 6.84% | 0.0000 | 33.13% | 6.84% | 0.0000 | **+0.00%** | +0.00% | X Fail | DEAD |

**Spatial Average (excl. GSE & Tessera):** Baseline 77.89% -> OpenMatch 77.72% (**Delta = -0.17%**)

---

## 3. Overall Verdict

### PARTIAL SUCCESS: OpenMatch improved Temporal performance, but most models still failed to generalize.

**Evidence:**
1. **CROMA achieved a +5.53% bump** on Temporal shift, moving its average accuracy from 64.00% up to 69.53%. This is a notable success!
2. **Average temporal accuracy increased by +1.78%** across valid models, meaning OpenMatch's pseudo-labeling is providing positive knowledge transfer, unlike EviPU which degraded performance.
3. However, **6 out of 7 valid models STILL failed** the 60% temporal threshold. 
4. The models that were weak on the baseline (DOFA, Prithvi, TerraMind) saw small bumps (+2% to +3%), but they started so low (~35-40%) that they are still far from deployment-ready.
5. Spatial performance was essentially flat (-0.17%), proving OpenMatch is not harming in-distribution accuracy.

### Conclusion:
The OpenMatch SOCR pipeline works better than EviPU, successfully extracting some temporal adaptation signal without collapsing. However, the improvement (+1.78% avg) is simply not strong enough to solve the catastrophic 50-point accuracy drop caused by the 2024 phenological shift. CROMA is the only model that crosses into viable territory (69.53%), though it still lags behind 20-shot DoRA (75.32%).
