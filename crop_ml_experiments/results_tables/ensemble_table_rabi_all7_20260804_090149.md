# FM Ensemble Fusion Results (rabi_all7_20260804_090149)

Models: agrifm, dofa, prithvi, satmae, scalemae, terrafm, terramind

Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | 23910 samples | 10 classes | probe: mlp
Spatial folds: GroupKFold over **20 KMeans blocks** of the lon/lat centroids (whole regions held out).
Temporal CV: **not applicable** - single season, no second year to hold out.

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **agrifm** | 0 | N/A | N/A | N/A | NO DATA |
| **dofa** | 0 | N/A | N/A | N/A | NO DATA |
| **prithvi** | 0 | N/A | N/A | N/A | NO DATA |
| **satmae** | 0 | N/A | N/A | N/A | NO DATA |
| **scalemae** | 0 | N/A | N/A | N/A | NO DATA |
| **terrafm** | 0 | N/A | N/A | N/A | NO DATA |
| **terramind** | 0 | N/A | N/A | N/A | NO DATA |
| **Best_Single** | 0 | N/A | N/A | N/A | NO DATA |
| **Oracle_Single** | 0 | N/A | N/A | N/A | NO DATA |
| **TopK** | 0 | N/A | N/A | N/A | NO DATA |
| **Weighted** | 0 | N/A | N/A | N/A | NO DATA |
| **SVE** | 0 | N/A | N/A | N/A | NO DATA |
| **Stacking** | 0 | N/A | N/A | N/A | NO DATA |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **agrifm** | 5 | 60.04% ± 6.01% | 19.54% ± 2.38% | 0.203 | SUCCESS |
| **dofa** | 5 | 54.99% ± 5.73% | 16.39% ± 2.11% | 0.109 | FAILED |
| **prithvi** | 5 | 58.60% ± 5.64% | 21.35% ± 3.43% | 0.216 | FAILED |
| **satmae** | 5 | 55.35% ± 7.17% | 10.51% ± 2.08% | 0.015 | FAILED |
| **scalemae** | 5 | 55.31% ± 6.03% | 19.96% ± 3.72% | 0.167 | FAILED |
| **terrafm** | 5 | 56.47% ± 4.73% | 22.28% ± 1.91% | 0.207 | FAILED |
| **terramind** | 5 | 57.53% ± 6.24% | 23.30% ± 2.13% | 0.228 | FAILED |
| **Best_Single** | 5 | 60.04% ± 6.01% | 19.54% ± 2.38% | 0.203 | SUCCESS |
| **Oracle_Single** | 5 | 60.31% ± 5.86% | 20.21% ± 1.76% | 0.221 | SUCCESS |
| **TopK** | 5 | 61.99% ± 6.16% | 22.53% ± 2.73% | 0.237 | SUCCESS |
| **Weighted** | 5 | 61.88% ± 6.13% | 21.38% ± 2.64% | 0.215 | SUCCESS |
| **SVE** | 5 | 37.05% ± 7.09% | 20.22% ± 1.00% | 0.188 | FAILED |
| **Stacking** | 5 | 49.54% ± 6.51% | 25.35% ± 2.04% | 0.276 | FAILED |

## Temporal: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 0 | N/A | N/A | N/A | N/A |
| **Weighted** | 0 | N/A | N/A | N/A | N/A |
| **SVE** | 0 | N/A | N/A | N/A | N/A |
| **Stacking** | 0 | N/A | N/A | N/A | N/A |

## Spatial: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +1.95% | 1.08% | 5/0/0 | 0.0156 |
| **Weighted** | 5 | +1.84% | 1.82% | 4/0/1 | 0.0874 |
| **SVE** | 5 | -22.99% | 4.34% | 0/0/5 | 0.0003 |
| **Stacking** | 5 | -10.50% | 2.13% | 0/0/5 | 0.0004 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
