# FM Ensemble Fusion Results (nocroma_20260803_113009)

Models: prithvi, dofa, universat, terrafm

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **prithvi** | 5 | 33.07% ± 12.25% | 20.46% ± 9.87% | 0.172 | FAILED |
| **dofa** | 5 | 35.34% ± 11.32% | 21.54% ± 8.01% | 0.190 | FAILED |
| **universat** | 5 | 40.37% ± 12.71% | 27.14% ± 11.90% | 0.259 | FAILED |
| **terrafm** | 5 | 31.97% ± 8.59% | 19.75% ± 7.53% | 0.147 | FAILED |
| **Best_Single** | 5 | 35.34% ± 11.32% | 21.54% ± 8.01% | 0.190 | FAILED |
| **Oracle_Single** | 5 | 41.07% ± 11.92% | 26.47% ± 11.54% | 0.246 | FAILED |
| **TopK** | 5 | 41.12% ± 15.06% | 26.60% ± 12.16% | 0.260 | FAILED |
| **Weighted** | 5 | 35.66% ± 11.39% | 21.85% ± 8.13% | 0.195 | FAILED |
| **SVE** | 5 | 34.87% ± 15.54% | 22.70% ± 10.27% | 0.202 | FAILED |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **prithvi** | 5 | 52.91% ± 3.01% | 39.24% ± 2.66% | 0.408 | FAILED |
| **dofa** | 5 | 64.70% ± 3.66% | 47.82% ± 1.96% | 0.547 | SUCCESS |
| **universat** | 5 | 75.81% ± 3.50% | 62.18% ± 5.89% | 0.693 | SUCCESS |
| **terrafm** | 5 | 53.67% ± 1.59% | 40.10% ± 2.46% | 0.412 | FAILED |
| **Best_Single** | 5 | 64.70% ± 3.66% | 47.82% ± 1.96% | 0.547 | SUCCESS |
| **Oracle_Single** | 5 | 75.81% ± 3.50% | 62.18% ± 5.89% | 0.693 | SUCCESS |
| **TopK** | 5 | 75.37% ± 3.15% | 58.76% ± 5.10% | 0.682 | SUCCESS |
| **Weighted** | 5 | 65.19% ± 3.64% | 48.15% ± 2.05% | 0.553 | SUCCESS |
| **SVE** | 5 | 65.66% ± 4.12% | 49.32% ± 5.66% | 0.563 | SUCCESS |

## Temporal: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +5.78% | 6.40% | 3/0/2 | 0.1136 |
| **Weighted** | 5 | +0.32% | 0.25% | 4/0/1 | 0.0471 |
| **SVE** | 5 | -0.47% | 6.03% | 3/0/2 | 0.8689 |

## Spatial: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +10.66% | 1.77% | 5/0/0 | 0.0002 |
| **Weighted** | 5 | +0.48% | 0.22% | 5/0/0 | 0.0077 |
| **SVE** | 5 | +0.96% | 3.80% | 3/0/2 | 0.6026 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
