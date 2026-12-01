# FM Ensemble Fusion Results (rabi_trio_20260804_093907)

Models: agrifm, prithvi, terramind

Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | 23910 samples | 10 classes | probe: mlp
Spatial folds: GroupKFold over **20 KMeans blocks** of the lon/lat centroids (whole regions held out).
Temporal CV: **not applicable** - single season, no second year to hold out.

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **agrifm** | 0 | N/A | N/A | N/A | NO DATA |
| **prithvi** | 0 | N/A | N/A | N/A | NO DATA |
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
| **prithvi** | 5 | 58.60% ± 5.64% | 21.35% ± 3.43% | 0.216 | FAILED |
| **terramind** | 5 | 57.53% ± 6.24% | 23.30% ± 2.13% | 0.228 | FAILED |
| **Best_Single** | 5 | 60.04% ± 6.01% | 19.54% ± 2.38% | 0.203 | SUCCESS |
| **Oracle_Single** | 5 | 60.31% ± 5.86% | 20.21% ± 1.76% | 0.221 | SUCCESS |
| **TopK** | 5 | 61.99% ± 6.16% | 22.53% ± 2.73% | 0.237 | SUCCESS |
| **Weighted** | 5 | 61.96% ± 5.95% | 21.74% ± 2.71% | 0.226 | SUCCESS |
| **SVE** | 5 | 37.58% ± 9.93% | 20.01% ± 1.38% | 0.191 | FAILED |
| **Stacking** | 5 | 51.44% ± 6.91% | 25.36% ± 2.92% | 0.281 | FAILED |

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
| **Weighted** | 5 | +1.92% | 0.86% | 5/0/0 | 0.0076 |
| **SVE** | 5 | -22.46% | 6.72% | 0/0/5 | 0.0017 |
| **Stacking** | 5 | -8.60% | 1.59% | 0/0/5 | 0.0003 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
