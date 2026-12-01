# FM Ensemble Fusion Results (rabi_gse8_20260804_093907)

Models: agrifm, dofa, prithvi, satmae, scalemae, terrafm, terramind, gse

Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | 20318 samples | 10 classes | probe: mlp
Spatial folds: GroupKFold over **20 KMeans blocks** of the lon/lat centroids (whole regions held out).
Temporal CV: **not applicable** - single season, no second year to hold out.

## Temporal (leave-one-year-out)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **agrifm** | 0 | N/A | N/A | N/A | NO DATA |
| **dofa** | 0 | N/A | N/A | N/A | NO DATA |
| **prithvi** | 0 | N/A | N/A | N/A | NO DATA |
| **satmae** | 0 | N/A | N/A | N/A | NO DATA |
| **scalemae** | 0 | N/A | N/A | N/A | NO DATA |
| **terrafm** | 0 | N/A | N/A | N/A | NO DATA |
| **terramind** | 0 | N/A | N/A | N/A | NO DATA |
| **gse** | 0 | N/A | N/A | N/A | NO DATA |
| **Best_Single** | 0 | N/A | N/A | N/A | NO DATA |
| **Oracle_Single** | 0 | N/A | N/A | N/A | NO DATA |
| **TopK** | 0 | N/A | N/A | N/A | NO DATA |
| **Weighted** | 0 | N/A | N/A | N/A | NO DATA |
| **SVE** | 0 | N/A | N/A | N/A | NO DATA |
| **Stacking** | 0 | N/A | N/A | N/A | NO DATA |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **agrifm** | 5 | 57.40% ± 5.92% | 17.30% ± 3.78% | 0.180 | FAILED |
| **dofa** | 5 | 55.48% ± 4.27% | 18.11% ± 2.53% | 0.141 | FAILED |
| **prithvi** | 5 | 57.63% ± 3.48% | 22.15% ± 4.31% | 0.218 | FAILED |
| **satmae** | 5 | 55.95% ± 5.24% | 9.17% ± 0.65% | 0.009 | FAILED |
| **scalemae** | 5 | 55.39% ± 3.90% | 17.42% ± 2.86% | 0.136 | FAILED |
| **terrafm** | 5 | 58.29% ± 3.43% | 22.41% ± 2.73% | 0.226 | FAILED |
| **terramind** | 5 | 58.46% ± 4.22% | 21.74% ± 3.24% | 0.228 | FAILED |
| **gse** | 5 | 61.31% ± 4.95% | 24.02% ± 2.69% | 0.289 | SUCCESS |
| **Best_Single** | 5 | 61.31% ± 4.95% | 24.02% ± 2.69% | 0.289 | SUCCESS |
| **Oracle_Single** | 5 | 61.50% ± 4.57% | 23.85% ± 2.58% | 0.288 | SUCCESS |
| **TopK** | 5 | 61.40% ± 4.41% | 21.64% ± 4.33% | 0.238 | SUCCESS |
| **Weighted** | 5 | 62.13% ± 4.27% | 22.92% ± 3.31% | 0.254 | SUCCESS |
| **SVE** | 5 | 40.53% ± 7.16% | 23.04% ± 4.21% | 0.222 | FAILED |
| **Stacking** | 5 | 49.73% ± 5.94% | 27.92% ± 3.10% | 0.298 | FAILED |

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
| **TopK** | 5 | +0.09% | 1.80% | 4/0/1 | 0.9210 |
| **Weighted** | 5 | +0.82% | 1.60% | 4/0/1 | 0.3148 |
| **SVE** | 5 | -20.78% | 9.13% | 0/0/5 | 0.0070 |
| **Stacking** | 5 | -11.58% | 6.78% | 0/0/5 | 0.0188 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
