# FM Ensemble Fusion Results (rabi_5model_8class_20260804_133149)

Models: agrifm, dofa, prithvi, terrafm, terramind

Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | 23677 samples | 8 classes | probe: mlp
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
| **agrifm** | 5 | 60.08% ± 3.92% | 21.15% ± 1.83% | 0.242 | SUCCESS |
| **dofa** | 5 | 55.89% ± 4.23% | 19.12% ± 1.65% | 0.130 | FAILED |
| **prithvi** | 5 | 59.02% ± 3.18% | 24.95% ± 2.63% | 0.249 | FAILED |
| **terrafm** | 5 | 58.85% ± 3.69% | 24.10% ± 3.07% | 0.220 | FAILED |
| **terramind** | 5 | 59.34% ± 3.93% | 24.16% ± 3.60% | 0.227 | FAILED |
| **Best_Single** | 5 | 60.08% ± 3.92% | 21.15% ± 1.83% | 0.242 | SUCCESS |
| **Oracle_Single** | 5 | 60.59% ± 3.66% | 23.65% ± 3.94% | 0.243 | SUCCESS |
| **TopK** | 5 | 62.93% ± 3.75% | 24.44% ± 4.12% | 0.264 | SUCCESS |
| **Weighted** | 5 | 63.02% ± 3.29% | 23.46% ± 3.98% | 0.256 | SUCCESS |
| **SVE** | 5 | 40.84% ± 6.16% | 24.55% ± 2.15% | 0.222 | FAILED |
| **Stacking** | 5 | 51.71% ± 6.61% | 29.35% ± 3.10% | 0.302 | FAILED |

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
| **TopK** | 5 | +2.86% | 1.80% | 5/0/0 | 0.0239 |
| **Weighted** | 5 | +2.95% | 2.42% | 5/0/0 | 0.0527 |
| **SVE** | 5 | -19.23% | 3.72% | 0/0/5 | 0.0003 |
| **Stacking** | 5 | -8.37% | 4.22% | 0/0/5 | 0.0114 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
