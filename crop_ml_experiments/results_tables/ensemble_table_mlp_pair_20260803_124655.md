# FM Ensemble Fusion Results (mlp_pair_20260803_124655)

Models: prithvi, dofa

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **prithvi** | 5 | 38.92% ± 12.36% | 22.61% ± 9.36% | 0.220 | FAILED |
| **dofa** | 5 | 32.39% ± 10.67% | 18.86% ± 6.22% | 0.149 | FAILED |
| **Best_Single** | 5 | 34.68% ± 12.75% | 19.94% ± 7.44% | 0.174 | FAILED |
| **Oracle_Single** | 5 | 38.92% ± 12.36% | 22.61% ± 9.36% | 0.220 | FAILED |
| **TopK** | 5 | 37.95% ± 14.40% | 21.99% ± 8.98% | 0.210 | FAILED |
| **Weighted** | 5 | 37.06% ± 14.15% | 21.36% ± 7.86% | 0.198 | FAILED |
| **SVE** | 5 | 35.89% ± 16.39% | 22.28% ± 9.19% | 0.200 | FAILED |
| **Stacking** | 5 | 35.61% ± 13.92% | 22.53% ± 8.48% | 0.199 | FAILED |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **prithvi** | 5 | 72.38% ± 3.62% | 55.74% ± 3.80% | 0.640 | SUCCESS |
| **dofa** | 5 | 67.57% ± 3.42% | 48.92% ± 3.02% | 0.578 | SUCCESS |
| **Best_Single** | 5 | 67.57% ± 3.42% | 48.92% ± 3.02% | 0.578 | SUCCESS |
| **Oracle_Single** | 5 | 72.38% ± 3.62% | 55.74% ± 3.80% | 0.640 | SUCCESS |
| **TopK** | 5 | 76.07% ± 3.58% | 58.58% ± 3.93% | 0.686 | SUCCESS |
| **Weighted** | 5 | 72.40% ± 4.16% | 54.56% ± 3.75% | 0.639 | SUCCESS |
| **SVE** | 5 | 63.89% ± 4.06% | 47.39% ± 2.42% | 0.539 | SUCCESS |
| **Stacking** | 5 | 74.29% ± 3.99% | 57.44% ± 4.03% | 0.672 | SUCCESS |

## Temporal: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +3.27% | 5.97% | 3/0/2 | 0.2882 |
| **Weighted** | 5 | +2.38% | 4.25% | 3/0/2 | 0.2791 |
| **SVE** | 5 | +1.21% | 7.01% | 2/0/3 | 0.7188 |
| **Stacking** | 5 | +0.94% | 6.85% | 3/0/2 | 0.7749 |

## Spatial: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +8.50% | 1.89% | 5/0/0 | 0.0006 |
| **Weighted** | 5 | +4.83% | 1.20% | 5/0/0 | 0.0008 |
| **SVE** | 5 | -3.68% | 2.20% | 0/0/5 | 0.0200 |
| **Stacking** | 5 | +6.72% | 2.06% | 5/0/0 | 0.0019 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
