# FM Ensemble Fusion Results (peer2_20260803_112415)

Models: prithvi, terrafm

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **prithvi** | 5 | 33.07% ± 12.25% | 20.46% ± 9.87% | 0.172 | FAILED |
| **terrafm** | 5 | 31.97% ± 8.59% | 19.75% ± 7.53% | 0.147 | FAILED |
| **Best_Single** | 5 | 33.07% ± 12.25% | 20.46% ± 9.87% | 0.172 | FAILED |
| **Oracle_Single** | 5 | 35.29% ± 9.74% | 21.53% ± 8.69% | 0.190 | FAILED |
| **TopK** | 5 | 35.17% ± 11.63% | 20.99% ± 9.27% | 0.184 | FAILED |
| **Weighted** | 5 | 33.07% ± 12.25% | 20.46% ± 9.86% | 0.172 | FAILED |
| **SVE** | 5 | 33.98% ± 13.71% | 21.37% ± 10.48% | 0.176 | FAILED |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **prithvi** | 5 | 52.91% ± 3.01% | 39.24% ± 2.66% | 0.408 | FAILED |
| **terrafm** | 5 | 53.67% ± 1.59% | 40.10% ± 2.46% | 0.412 | FAILED |
| **Best_Single** | 5 | 52.91% ± 3.01% | 39.24% ± 2.66% | 0.408 | FAILED |
| **Oracle_Single** | 5 | 54.14% ± 2.02% | 40.94% ± 1.80% | 0.421 | FAILED |
| **TopK** | 5 | 59.71% ± 2.47% | 44.21% ± 2.31% | 0.487 | FAILED |
| **Weighted** | 5 | 52.95% ± 3.02% | 39.26% ± 2.64% | 0.408 | FAILED |
| **SVE** | 5 | 56.56% ± 3.97% | 43.04% ± 3.18% | 0.456 | FAILED |

## Temporal: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +2.10% | 2.81% | 4/0/1 | 0.1690 |
| **Weighted** | 5 | +0.00% | 0.00% | 0/5/0 | n/a |
| **SVE** | 5 | +0.91% | 3.72% | 3/1/1 | 0.6139 |

## Spatial: fusion vs honest Best_Single (paired per fold, accuracy)

| Method | Folds | Mean Δ | Std Δ | Win/Tie/Loss | Paired t p |
|---|---:|---:|---:|:---:|---:|
| **TopK** | 5 | +6.81% | 0.81% | 5/0/0 | 0.0000 |
| **Weighted** | 5 | +0.04% | 0.06% | 2/3/0 | 0.1778 |
| **SVE** | 5 | +3.65% | 2.73% | 4/0/1 | 0.0405 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
