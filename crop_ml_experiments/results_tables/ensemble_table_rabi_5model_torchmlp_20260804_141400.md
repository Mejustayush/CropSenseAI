# FM Ensemble Fusion Results (rabi_5model_torchmlp_20260804_141400)

Models: agrifm, dofa, prithvi, terrafm, terramind

Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | 23910 samples | 10 classes | probe: torchmlp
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
| **agrifm** | 5 | 35.20% ± 7.81% | 17.25% ± 2.24% | 0.162 | FAILED |
| **dofa** | 5 | 44.66% ± 4.11% | 20.94% ± 1.60% | 0.175 | FAILED |
| **prithvi** | 5 | 45.76% ± 3.21% | 23.73% ± 1.19% | 0.223 | FAILED |
| **terrafm** | 5 | 51.16% ± 4.08% | 24.73% ± 2.26% | 0.248 | FAILED |
| **terramind** | 5 | 50.47% ± 6.18% | 23.93% ± 1.81% | 0.243 | FAILED |
| **Best_Single** | 5 | 51.16% ± 4.08% | 24.73% ± 2.26% | 0.248 | FAILED |
| **Oracle_Single** | 5 | 51.79% ± 5.30% | 24.42% ± 1.92% | 0.250 | FAILED |
| **TopK** | 5 | 54.42% ± 5.41% | 27.31% ± 2.66% | 0.299 | FAILED |
| **Weighted** | 5 | 53.93% ± 5.46% | 26.31% ± 2.27% | 0.283 | FAILED |
| **SVE** | 5 | 36.34% ± 8.05% | 19.51% ± 1.59% | 0.185 | FAILED |
| **Stacking** | 5 | 42.64% ± 6.00% | 23.23% ± 1.34% | 0.229 | FAILED |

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
| **TopK** | 5 | +3.26% | 1.59% | 5/0/0 | 0.0102 |
| **Weighted** | 5 | +2.77% | 1.69% | 5/0/0 | 0.0215 |
| **SVE** | 5 | -14.82% | 6.39% | 0/0/5 | 0.0066 |
| **Stacking** | 5 | -8.52% | 5.01% | 0/0/5 | 0.0190 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
