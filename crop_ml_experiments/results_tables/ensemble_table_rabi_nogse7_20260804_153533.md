# FM Ensemble Fusion Results (rabi_nogse7_20260804_153533)

Models: agrifm, dofa, prithvi, terrafm, terramind, croma, universat

Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | 23908 samples | 10 classes | probe: mlp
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
| **croma** | 0 | N/A | N/A | N/A | NO DATA |
| **universat** | 0 | N/A | N/A | N/A | NO DATA |
| **Best_Single** | 0 | N/A | N/A | N/A | NO DATA |
| **Oracle_Single** | 0 | N/A | N/A | N/A | NO DATA |
| **TopK** | 0 | N/A | N/A | N/A | NO DATA |
| **Weighted** | 0 | N/A | N/A | N/A | NO DATA |
| **SVE** | 0 | N/A | N/A | N/A | NO DATA |
| **Stacking** | 0 | N/A | N/A | N/A | NO DATA |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **agrifm** | 5 | 60.03% ± 2.55% | 20.01% ± 2.01% | 0.231 | SUCCESS |
| **dofa** | 5 | 53.95% ± 2.20% | 18.11% ± 1.77% | 0.120 | FAILED |
| **prithvi** | 5 | 58.03% ± 2.05% | 23.42% ± 2.60% | 0.236 | FAILED |
| **terrafm** | 5 | 56.12% ± 2.35% | 22.18% ± 1.13% | 0.209 | FAILED |
| **terramind** | 5 | 58.85% ± 2.22% | 22.49% ± 2.58% | 0.204 | FAILED |
| **croma** | 5 | 55.71% ± 2.81% | 18.93% ± 3.18% | 0.150 | FAILED |
| **universat** | 5 | 59.27% ± 2.84% | 23.55% ± 2.39% | 0.234 | FAILED |
| **Best_Single** | 5 | 60.03% ± 2.55% | 20.01% ± 2.01% | 0.231 | SUCCESS |
| **Oracle_Single** | 5 | 61.04% ± 2.43% | 22.32% ± 1.73% | 0.249 | SUCCESS |
| **TopK** | 5 | 62.00% ± 2.67% | 22.91% ± 1.58% | 0.234 | SUCCESS |
| **Weighted** | 5 | 62.05% ± 3.00% | 22.05% ± 1.70% | 0.222 | SUCCESS |
| **SVE** | 5 | 40.72% ± 5.25% | 22.21% ± 2.29% | 0.222 | FAILED |
| **Stacking** | 5 | 49.20% ± 3.29% | 26.53% ± 3.71% | 0.290 | FAILED |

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
| **TopK** | 5 | +1.97% | 2.12% | 4/0/1 | 0.1057 |
| **Weighted** | 5 | +2.03% | 2.41% | 4/0/1 | 0.1328 |
| **SVE** | 5 | -19.31% | 4.60% | 0/0/5 | 0.0007 |
| **Stacking** | 5 | -10.83% | 2.61% | 0/0/5 | 0.0008 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
