# Ensemble Handicap Analysis (spatial CV)

`handicap` = mean individual error - best individual error (Krogh & Vedelsby 1995). Fusion must overcome it before it can beat the best single model, and it is computable from individual scores alone - i.e. **before** building any ensemble.

| Dataset | Models | Folds | Mean handicap | TopK Δ | Weighted Δ | SVE Δ | Stacking Δ | TopK folds won |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| dacia | prithvi, dofa | 5 | 2.40 pt | +8.50 | +4.83 | -3.68 | +6.72 | 5/5 |
| dacia | universat, prithvi, dofa | 5 | 5.87 pt | +13.21 | +7.51 | -0.29 | +10.52 | 5/5 |
| dacia | universat, prithvi, dofa, terrafm | 5 | 9.59 pt | +13.21 | +7.51 | -1.73 | +11.15 | 5/5 |
| dacia | croma, universat, prithvi, dofa, terrafm | 5 | 18.60 pt | -5.21 | -0.06 | -15.82 | -2.69 | 0/5 |
| dacia | croma, universat, prithvi, dofa, terrafm | 5 | 18.62 pt | -4.79 | +0.06 | -15.07 | -1.92 | 0/5 |

## Per-fold detail

| Run | Fold | Handicap | Best model acc | Mean model acc | TopK Δ |
|---|---|---:|---:|---:|---:|
| prit+dofa | Fold_0 | 3.64 pt | 69.13% | 65.49% | +9.51 pt |
| prit+dofa | Fold_1 | 2.91 pt | 73.39% | 70.48% | +9.84 pt |
| prit+dofa | Fold_2 | 0.61 pt | 67.61% | 67.01% | +6.09 pt |
| prit+dofa | Fold_3 | 1.26 pt | 74.02% | 72.76% | +6.85 pt |
| prit+dofa | Fold_4 | 3.59 pt | 77.73% | 74.14% | +10.22 pt |
| univ+prit+dofa | Fold_0 | 5.06 pt | 73.08% | 68.02% | +13.16 pt |
| univ+prit+dofa | Fold_1 | 6.36 pt | 80.02% | 73.66% | +14.16 pt |
| univ+prit+dofa | Fold_2 | 7.04 pt | 77.56% | 70.52% | +11.07 pt |
| univ+prit+dofa | Fold_3 | 7.08 pt | 83.38% | 76.30% | +13.09 pt |
| univ+prit+dofa | Fold_4 | 3.81 pt | 79.86% | 76.05% | +14.57 pt |
| univ+prit+dofa+terr | Fold_0 | 8.45 pt | 73.08% | 64.63% | +13.16 pt |
| univ+prit+dofa+terr | Fold_1 | 9.69 pt | 80.02% | 70.33% | +14.16 pt |
| univ+prit+dofa+terr | Fold_2 | 11.47 pt | 77.56% | 66.09% | +11.07 pt |
| univ+prit+dofa+terr | Fold_3 | 11.51 pt | 83.38% | 71.88% | +13.09 pt |
| univ+prit+dofa+terr | Fold_4 | 6.83 pt | 79.86% | 73.03% | +14.57 pt |
| crom+univ+prit+dofa+terr | Fold_0 | 18.99 pt | 88.36% | 69.37% | -6.38 pt |
| crom+univ+prit+dofa+terr | Fold_1 | 18.67 pt | 93.67% | 75.00% | -6.12 pt |
| crom+univ+prit+dofa+terr | Fold_2 | 17.62 pt | 88.12% | 70.50% | -4.87 pt |
| crom+univ+prit+dofa+terr | Fold_3 | 19.27 pt | 95.97% | 76.70% | -4.93 pt |
| crom+univ+prit+dofa+terr | Fold_4 | 18.42 pt | 96.05% | 77.63% | -3.74 pt |
| crom+univ+prit+dofa+terr | Fold_0 | 18.48 pt | 95.15% | 76.66% | -6.57 pt |
| crom+univ+prit+dofa+terr | Fold_1 | 17.98 pt | 88.69% | 70.71% | -4.44 pt |
| crom+univ+prit+dofa+terr | Fold_2 | 19.96 pt | 93.07% | 73.11% | -5.92 pt |
| crom+univ+prit+dofa+terr | Fold_3 | 16.96 pt | 90.79% | 73.83% | -2.23 pt |
| crom+univ+prit+dofa+terr | Fold_4 | 19.70 pt | 94.73% | 75.04% | -4.76 pt |

> Caveat: the ambiguity decomposition is derived under squared loss for
> regression. Applying it to classification error is a descriptive
> heuristic, not an exact identity - defensible as a diagnostic, but it
> should not be presented as proven theory.
