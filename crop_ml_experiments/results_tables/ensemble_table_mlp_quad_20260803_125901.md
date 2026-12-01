# FM Ensemble Fusion Results (mlp_quad_20260803_125901)

Models: universat, prithvi, dofa, terrafm

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **universat** | 5 | 39.13% ± 10.41% | 25.83% ± 10.98% | 0.241 | FAILED |
| **prithvi** | 5 | 38.92% ± 12.36% | 22.61% ± 9.36% | 0.220 | FAILED |
| **dofa** | 5 | 32.39% ± 10.67% | 18.86% ± 6.22% | 0.149 | FAILED |
| **terrafm** | 5 | 29.62% ± 7.85% | 17.59% ± 6.29% | 0.121 | FAILED |
| **Best_Single** | 5 | 34.68% ± 12.75% | 19.94% ± 7.44% | 0.174 | FAILED |
| **Oracle_Single** | 5 | 41.40% ± 11.37% | 25.74% ± 11.36% | 0.244 | FAILED |
| **TopK** | 5 | 40.53% ± 14.03% | 24.42% ± 10.58% | 0.246 | FAILED |
| **Weighted** | 5 | 37.99% ± 14.77% | 21.68% ± 8.63% | 0.212 | FAILED |
| **SVE** | 5 | 34.79% ± 16.46% | 22.75% ± 10.92% | 0.203 | FAILED |
| **Stacking** | 5 | 37.73% ± 12.92% | 24.21% ± 9.41% | 0.225 | FAILED |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **universat** | 5 | 78.78% ± 3.40% | 64.37% ± 2.78% | 0.725 | SUCCESS |
| **prithvi** | 5 | 72.38% ± 3.62% | 55.74% ± 3.80% | 0.640 | SUCCESS |
| **dofa** | 5 | 67.57% ± 3.42% | 48.92% ± 3.02% | 0.578 | SUCCESS |
| **terrafm** | 5 | 58.03% ± 4.03% | 40.18% ± 4.43% | 0.451 | FAILED |
| **Best_Single** | 5 | 67.57% ± 3.42% | 48.92% ± 3.02% | 0.578 | SUCCESS |
| **Oracle_Single** | 5 | 78.78% ± 3.40% | 64.37% ± 2.78% | 0.725 | SUCCESS |
| **TopK** | 5 | 80.78% ± 3.97% | 62.43% ± 3.84% | 0.749 | SUCCESS |
| **Weighted** | 5 | 75.08% ± 4.96% | 57.16% ± 5.10% | 0.673 | SUCCESS |
| **SVE** | 5 | 65.84% ± 4.62% | 49.58% ± 5.35% | 0.565 | SUCCESS |
| **Stacking** | 5 | 78.72% ± 4.10% | 61.88% ± 5.31% | 0.728 | SUCCESS |

## Temporal: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +5.85% | 6.51% | 4/0/1 | 0.1147 |
| **Weighted** | 5 | +3.31% | 4.45% | 3/0/2 | 0.1713 |
| **SVE** | 5 | +0.12% | 6.91% | 2/0/3 | 0.9719 |
| **Stacking** | 5 | +3.06% | 5.48% | 3/0/2 | 0.2801 |

## Spatial: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +13.21% | 1.36% | 5/0/0 | 0.0000 |
| **Weighted** | 5 | +7.51% | 2.60% | 5/0/0 | 0.0030 |
| **SVE** | 5 | -1.73% | 2.96% | 1/0/4 | 0.2620 |
| **Stacking** | 5 | +11.15% | 2.11% | 5/0/0 | 0.0003 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
