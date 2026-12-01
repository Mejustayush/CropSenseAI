# FM Ensemble Fusion Results (rabi_full8_20260804_153534)

Models: agrifm, dofa, prithvi, terrafm, terramind, gse, croma, universat

Dataset: **Rabi (UP India, Nov 2023 - Mar 2024)** | 20316 samples | 10 classes | probe: mlp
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
| **gse** | 0 | N/A | N/A | N/A | NO DATA |
| **croma** | 0 | N/A | N/A | N/A | NO DATA |
| **universat** | 0 | N/A | N/A | N/A | NO DATA |
| **Best_Single** | 0 | N/A | N/A | N/A | NO DATA |
| **Oracle_Single** | 0 | N/A | N/A | N/A | NO DATA |
| **TopK** | 0 | N/A | N/A | N/A | NO DATA |
| **Weighted** | 0 | N/A | N/A | N/A | NO DATA |
| **SVE** | 0 | N/A | N/A | N/A | NO DATA |
| **Stacking** | 0 | N/A | N/A | N/A | NO DATA |

## Spatial (GroupKFold)

| Method | Folds | Accuracy | Macro F1 | Kappa | Verdict |
|---|---:|---:|---:|---:|:---|
| **agrifm** | 5 | 58.77% ± 4.31% | 19.37% ± 2.96% | 0.212 | FAILED |
| **dofa** | 5 | 55.03% ± 4.88% | 18.37% ± 2.00% | 0.126 | FAILED |
| **prithvi** | 5 | 57.32% ± 4.37% | 22.62% ± 2.24% | 0.234 | FAILED |
| **terrafm** | 5 | 57.53% ± 4.78% | 22.49% ± 2.02% | 0.194 | FAILED |
| **terramind** | 5 | 58.00% ± 4.66% | 22.10% ± 1.53% | 0.214 | FAILED |
| **gse** | 5 | 62.01% ± 3.48% | 26.39% ± 5.53% | 0.301 | SUCCESS |
| **croma** | 5 | 56.28% ± 3.92% | 19.64% ± 1.78% | 0.162 | FAILED |
| **universat** | 5 | 59.25% ± 3.97% | 21.49% ± 0.61% | 0.222 | FAILED |
| **Best_Single** | 5 | 62.01% ± 3.48% | 26.39% ± 5.53% | 0.301 | SUCCESS |
| **Oracle_Single** | 5 | 62.30% ± 3.60% | 26.38% ± 5.56% | 0.290 | SUCCESS |
| **TopK** | 5 | 62.68% ± 3.83% | 22.88% ± 3.06% | 0.262 | SUCCESS |
| **Weighted** | 5 | 63.14% ± 3.85% | 23.70% ± 3.94% | 0.269 | SUCCESS |
| **SVE** | 5 | 43.28% ± 4.56% | 24.21% ± 1.48% | 0.242 | FAILED |
| **Stacking** | 5 | 51.18% ± 4.61% | 28.43% ± 2.50% | 0.307 | FAILED |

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
| **TopK** | 5 | +0.67% | 1.31% | 4/0/1 | 0.3150 |
| **Weighted** | 5 | +1.13% | 1.32% | 4/0/1 | 0.1282 |
| **SVE** | 5 | -18.74% | 3.94% | 0/0/5 | 0.0004 |
| **Stacking** | 5 | -10.84% | 3.14% | 0/0/5 | 0.0015 |

> `Best_Single` is selected by inner-CV accuracy on the TRAIN split only.
> `Oracle_Single` is selected by TEST accuracy (cheating); the gap between the
> two is the selection regret of the honest rule.
> Paired tests over ~5 folds are underpowered -- read win/loss and mean Δ first.
