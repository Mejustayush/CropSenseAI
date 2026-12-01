# FM Ensemble Fusion Results (top5mlp_20260803_121555)

Models: croma, universat, prithvi, dofa, terrafm

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **croma** | 5 | 58.93% ± 19.53% | 36.89% ± 13.25% | 0.463 | FAILED |
| **universat** | 5 | 39.13% ± 10.41% | 25.83% ± 10.98% | 0.241 | FAILED |
| **prithvi** | 5 | 38.92% ± 12.36% | 22.61% ± 9.36% | 0.220 | FAILED |
| **dofa** | 5 | 32.39% ± 10.67% | 18.86% ± 6.22% | 0.149 | FAILED |
| **terrafm** | 5 | 29.62% ± 7.85% | 17.59% ± 6.29% | 0.121 | FAILED |
| **Best_Single** | 5 | 58.93% ± 19.53% | 36.89% ± 13.25% | 0.463 | FAILED |
| **Oracle_Single** | 5 | 58.93% ± 19.53% | 36.89% ± 13.25% | 0.463 | FAILED |
| **TopK** | 5 | 50.91% ± 19.72% | 31.37% ± 13.08% | 0.368 | FAILED |
| **Weighted** | 5 | 58.78% ± 19.73% | 37.02% ± 13.54% | 0.462 | FAILED |
| **SVE** | 5 | 45.48% ± 18.97% | 28.27% ± 12.46% | 0.313 | FAILED |
| **Stacking** | 5 | 52.78% ± 18.16% | 34.30% ± 13.20% | 0.396 | FAILED |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **croma** | 5 | 92.44% ± 3.53% | 78.83% ± 6.37% | 0.903 | SUCCESS |
| **universat** | 5 | 78.78% ± 3.40% | 64.37% ± 2.78% | 0.725 | SUCCESS |
| **prithvi** | 5 | 72.38% ± 3.62% | 55.74% ± 3.80% | 0.640 | SUCCESS |
| **dofa** | 5 | 67.57% ± 3.42% | 48.92% ± 3.02% | 0.578 | SUCCESS |
| **terrafm** | 5 | 58.03% ± 4.03% | 40.18% ± 4.43% | 0.451 | FAILED |
| **Best_Single** | 5 | 92.44% ± 3.53% | 78.83% ± 6.37% | 0.903 | SUCCESS |
| **Oracle_Single** | 5 | 92.44% ± 3.53% | 78.83% ± 6.37% | 0.903 | SUCCESS |
| **TopK** | 5 | 87.23% ± 4.09% | 69.23% ± 4.45% | 0.834 | SUCCESS |
| **Weighted** | 5 | 92.38% ± 3.56% | 78.32% ± 6.31% | 0.902 | SUCCESS |
| **SVE** | 5 | 76.62% ± 3.41% | 59.14% ± 5.06% | 0.701 | SUCCESS |
| **Stacking** | 5 | 89.75% ± 3.31% | 75.14% ± 5.80% | 0.869 | SUCCESS |

## Temporal: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | -8.02% | 4.11% | 0/0/5 | 0.0120 |
| **Weighted** | 5 | -0.14% | 0.72% | 4/0/1 | 0.6783 |
| **SVE** | 5 | -13.44% | 7.44% | 0/0/5 | 0.0156 |
| **Stacking** | 5 | -6.15% | 8.32% | 1/0/4 | 0.1738 |

## Spatial: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | -5.21% | 1.06% | 0/0/5 | 0.0004 |
| **Weighted** | 5 | -0.06% | 0.15% | 1/2/2 | 0.4267 |
| **SVE** | 5 | -15.82% | 1.25% | 0/0/5 | 0.0000 |
| **Stacking** | 5 | -2.69% | 0.78% | 0/0/5 | 0.0016 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
