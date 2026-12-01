# FM Ensemble Fusion Results (top5logreg_20260803_122649)

Models: croma, universat, prithvi, dofa, terrafm

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **croma** | 5 | 61.26% ± 16.07% | 39.19% ± 13.60% | 0.479 | SUCCESS |
| **universat** | 5 | 40.37% ± 12.71% | 27.14% ± 11.90% | 0.259 | FAILED |
| **prithvi** | 5 | 33.07% ± 12.25% | 20.46% ± 9.87% | 0.172 | FAILED |
| **dofa** | 5 | 35.34% ± 11.32% | 21.54% ± 8.01% | 0.190 | FAILED |
| **terrafm** | 5 | 31.97% ± 8.59% | 19.75% ± 7.53% | 0.147 | FAILED |
| **Best_Single** | 5 | 61.26% ± 16.07% | 39.19% ± 13.60% | 0.479 | SUCCESS |
| **Oracle_Single** | 5 | 61.26% ± 16.07% | 39.19% ± 13.60% | 0.479 | SUCCESS |
| **TopK** | 5 | 53.83% ± 18.19% | 34.97% ± 15.07% | 0.403 | FAILED |
| **Weighted** | 5 | 61.28% ± 16.33% | 39.20% ± 13.75% | 0.480 | SUCCESS |
| **SVE** | 5 | 45.48% ± 18.97% | 28.27% ± 12.46% | 0.313 | FAILED |
| **Stacking** | 5 | 56.46% ± 18.89% | 36.58% ± 15.09% | 0.434 | FAILED |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **croma** | 5 | 90.46% ± 3.44% | 77.55% ± 6.21% | 0.878 | SUCCESS |
| **universat** | 5 | 75.81% ± 3.50% | 62.18% ± 5.89% | 0.693 | SUCCESS |
| **prithvi** | 5 | 52.91% ± 3.01% | 39.24% ± 2.66% | 0.408 | FAILED |
| **dofa** | 5 | 64.70% ± 3.66% | 47.82% ± 1.96% | 0.547 | SUCCESS |
| **terrafm** | 5 | 53.67% ± 1.59% | 40.10% ± 2.46% | 0.412 | FAILED |
| **Best_Single** | 5 | 90.46% ± 3.44% | 77.55% ± 6.21% | 0.878 | SUCCESS |
| **Oracle_Single** | 5 | 90.46% ± 3.44% | 77.55% ± 6.21% | 0.878 | SUCCESS |
| **TopK** | 5 | 87.85% ± 4.22% | 75.89% ± 5.72% | 0.844 | SUCCESS |
| **Weighted** | 5 | 90.56% ± 3.49% | 77.54% ± 6.23% | 0.880 | SUCCESS |
| **SVE** | 5 | 76.62% ± 3.41% | 59.14% ± 5.06% | 0.701 | SUCCESS |
| **Stacking** | 5 | 88.92% ± 3.91% | 74.20% ± 5.42% | 0.858 | SUCCESS |

## Temporal: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | -7.43% | 2.84% | 0/0/5 | 0.0043 |
| **Weighted** | 5 | +0.02% | 0.32% | 3/0/2 | 0.9180 |
| **SVE** | 5 | -15.78% | 7.55% | 0/0/5 | 0.0095 |
| **Stacking** | 5 | -4.80% | 3.77% | 1/0/4 | 0.0465 |

## Spatial: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | -2.61% | 1.01% | 0/0/5 | 0.0044 |
| **Weighted** | 5 | +0.10% | 0.24% | 3/0/2 | 0.3949 |
| **SVE** | 5 | -13.84% | 0.82% | 0/0/5 | 0.0000 |
| **Stacking** | 5 | -1.53% | 1.10% | 0/0/5 | 0.0360 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
