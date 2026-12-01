# FM Ensemble Fusion Results (rabi_5model_20260804_131629)

Models: agrifm, dofa, prithvi, terrafm, terramind

Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | 23910 samples | 10 classes | probe: mlp
Spatial folds: GroupKFold over **20 KMeans blocks** of the lon/lat centroids (whole regions held out).
Temporal CV: **not applicable** - single season, no second year to hold out.

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **agrifm** | 0 | N/A | N/A | N/A | NO DATA |
| **dofa** | 0 | N/A | N/A | N/A | NO DATA |
| **prithvi** | 0 | N/A | N/A | N/A | NO DATA |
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
| **terrafm** | 5 | 56.47% ± 4.73% | 22.28% ± 1.91% | 0.207 | FAILED |
| **terramind** | 5 | 57.53% ± 6.24% | 23.30% ± 2.13% | 0.228 | FAILED |
| **Best_Single** | 5 | 60.04% ± 6.01% | 19.54% ± 2.38% | 0.203 | SUCCESS |
| **Oracle_Single** | 5 | 60.31% ± 5.86% | 20.21% ± 1.76% | 0.221 | SUCCESS |
| **TopK** | 5 | 61.99% ± 6.16% | 22.53% ± 2.73% | 0.237 | SUCCESS |
| **Weighted** | 5 | 61.93% ± 5.96% | 21.77% ± 2.75% | 0.222 | SUCCESS |
| **SVE** | 5 | 36.33% ± 8.01% | 19.52% ± 1.60% | 0.185 | FAILED |
| **Stacking** | 5 | 50.26% ± 7.28% | 25.99% ± 2.57% | 0.275 | FAILED |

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
| **Weighted** | 5 | +1.89% | 1.49% | 4/0/1 | 0.0471 |
| **SVE** | 5 | -23.71% | 5.58% | 0/0/5 | 0.0007 |
| **Stacking** | 5 | -9.78% | 2.73% | 0/0/5 | 0.0013 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
