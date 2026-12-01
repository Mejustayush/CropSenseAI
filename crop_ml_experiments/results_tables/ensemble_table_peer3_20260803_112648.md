# FM Ensemble Fusion Results (peer3_20260803_112648)

Models: prithvi, dofa, terrafm

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **prithvi** | 5 | 33.07% ± 12.25% | 20.46% ± 9.87% | 0.172 | FAILED |
| **dofa** | 5 | 35.34% ± 11.32% | 21.54% ± 8.01% | 0.190 | FAILED |
| **terrafm** | 5 | 31.97% ± 8.59% | 19.75% ± 7.53% | 0.147 | FAILED |
| **Best_Single** | 5 | 35.34% ± 11.32% | 21.54% ± 8.01% | 0.190 | FAILED |
| **Oracle_Single** | 5 | 38.04% ± 10.79% | 23.41% ± 8.61% | 0.214 | FAILED |
| **TopK** | 5 | 38.58% ± 13.07% | 22.87% ± 9.49% | 0.223 | FAILED |
| **Weighted** | 5 | 35.32% ± 11.34% | 21.53% ± 8.03% | 0.189 | FAILED |
| **SVE** | 5 | 36.52% ± 15.47% | 24.25% ± 11.12% | 0.210 | FAILED |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **prithvi** | 5 | 52.91% ± 3.01% | 39.24% ± 2.66% | 0.408 | FAILED |
| **dofa** | 5 | 64.70% ± 3.66% | 47.82% ± 1.96% | 0.547 | SUCCESS |
| **terrafm** | 5 | 53.67% ± 1.59% | 40.10% ± 2.46% | 0.412 | FAILED |
| **Best_Single** | 5 | 64.70% ± 3.66% | 47.82% ± 1.96% | 0.547 | SUCCESS |
| **Oracle_Single** | 5 | 64.70% ± 3.66% | 47.82% ± 1.96% | 0.547 | SUCCESS |
| **TopK** | 5 | 70.40% ± 3.99% | 53.08% ± 3.20% | 0.617 | SUCCESS |
| **Weighted** | 5 | 64.70% ± 3.66% | 47.81% ± 1.97% | 0.547 | SUCCESS |
| **SVE** | 5 | 64.84% ± 3.68% | 48.92% ± 4.02% | 0.552 | SUCCESS |

## Temporal: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +3.24% | 3.70% | 4/0/1 | 0.1223 |
| **Weighted** | 5 | -0.02% | 0.05% | 0/4/1 | 0.3739 |
| **SVE** | 5 | +1.18% | 4.90% | 3/0/2 | 0.6195 |

## Spatial: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +5.70% | 1.78% | 5/0/0 | 0.0020 |
| **Weighted** | 5 | +0.00% | 0.07% | 1/3/1 | 0.9976 |
| **SVE** | 5 | +0.14% | 2.42% | 3/0/2 | 0.9065 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
