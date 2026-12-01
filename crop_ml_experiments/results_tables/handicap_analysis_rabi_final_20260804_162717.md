# Ensemble Handicap Analysis (spatial CV)

`handicap` = mean individual error - best individual error (Krogh & Vedelsby 1995). Fusion must overcome it before it can beat the best single model, and it is computable from individual scores alone - i.e. **before** building any ensemble.

| Dataset | Models | Folds | Mean handicap | TopK Δ | Weighted Δ | SVE Δ | Stacking Δ | TopK folds won |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| rabi | agrifm, prithvi, terramind | 5 | 1.59 pt | +1.95 | +1.92 | -22.46 | -8.60 | 5/5 |
| rabi | agrifm, dofa, prithvi, terrafm, terramind | 5 | 2.79 pt | +1.95 | +1.89 | -23.71 | -9.78 | 5/5 |
| rabi | agrifm, dofa, prithvi, terrafm, terramind, croma, universat | 5 | 3.61 pt | +1.97 | +2.03 | -19.31 | -10.83 | 4/5 |
| rabi | agrifm, dofa, prithvi, terrafm, terramind, gse, croma, universat | 5 | 4.28 pt | +0.67 | +1.13 | -18.74 | -10.84 | 4/5 |

## Per-fold detail

| Run | Fold | Handicap | Best model acc | Mean model acc | TopK Δ |
|---|---|---:|---:|---:|---:|
| agri+prit+terr | Fold_0 | 1.80 pt | 71.78% | 69.98% | +1.94 pt |
| agri+prit+terr | Fold_1 | 1.60 pt | 59.55% | 57.95% | +3.25 pt |
| agri+prit+terr | Fold_2 | 0.20 pt | 57.51% | 57.31% | +1.95 pt |
| agri+prit+terr | Fold_3 | 2.73 pt | 56.73% | 54.00% | +0.27 pt |
| agri+prit+terr | Fold_4 | 1.62 pt | 55.99% | 54.37% | +2.34 pt |
| agri+dofa+prit+terr+terr | Fold_0 | 3.62 pt | 71.78% | 68.15% | +1.94 pt |
| agri+dofa+prit+terr+terr | Fold_1 | 2.88 pt | 59.55% | 56.67% | +3.25 pt |
| agri+dofa+prit+terr+terr | Fold_2 | 0.92 pt | 57.51% | 56.60% | +1.95 pt |
| agri+dofa+prit+terr+terr | Fold_3 | 4.23 pt | 56.73% | 52.50% | +0.27 pt |
| agri+dofa+prit+terr+terr | Fold_4 | 2.28 pt | 55.99% | 53.71% | +2.34 pt |
| agri+dofa+prit+terr+terr+crom+univ | Fold_0 | 3.28 pt | 63.57% | 60.29% | +1.20 pt |
| agri+dofa+prit+terr+terr+crom+univ | Fold_1 | 4.65 pt | 64.05% | 59.40% | +4.55 pt |
| agri+dofa+prit+terr+terr+crom+univ | Fold_2 | 3.67 pt | 60.45% | 56.79% | +0.71 pt |
| agri+dofa+prit+terr+terr+crom+univ | Fold_3 | 2.86 pt | 57.69% | 54.83% | +3.81 pt |
| agri+dofa+prit+terr+terr+crom+univ | Fold_4 | 3.60 pt | 59.41% | 55.82% | -0.42 pt |
| agri+dofa+prit+terr+terr+gse+crom+univ | Fold_0 | 5.34 pt | 63.80% | 58.46% | +0.15 pt |
| agri+dofa+prit+terr+terr+gse+crom+univ | Fold_1 | 2.43 pt | 64.40% | 61.97% | +2.81 pt |
| agri+dofa+prit+terr+terr+gse+crom+univ | Fold_2 | 6.00 pt | 61.70% | 55.70% | -0.71 pt |
| agri+dofa+prit+terr+terr+gse+crom+univ | Fold_3 | 3.40 pt | 65.96% | 62.56% | +0.66 pt |
| agri+dofa+prit+terr+terr+gse+crom+univ | Fold_4 | 4.21 pt | 55.64% | 51.42% | +0.45 pt |

## Error co-occurrence

`ratio` = P(both wrong) / (P(A wrong) × P(B wrong)). **1.0 = independent errors**, the regime where averaging is guaranteed to help. Above 1.0 the backbones fail on the *same* samples. CKA cannot detect this at all, because CKA never uses the labels - which is why representational diversity does not predict ensemble gain.

Pooled over 23910 predictions, 3 pairs. **Mean ratio 1.69x** (range 1.65-1.71).

| Model A | Model B | P(A wrong) | P(B wrong) | P(both) | If independent | Ratio |
|---|---|---:|---:|---:|---:|---:|
| agrifm | prithvi | 0.401 | 0.415 | 0.284 | 0.166 | **1.71x** |
| agrifm | terramind | 0.401 | 0.426 | 0.291 | 0.171 | **1.71x** |
| prithvi | terramind | 0.415 | 0.426 | 0.291 | 0.177 | **1.65x** |

> Caveat: the ambiguity decomposition is derived under squared loss for
> regression. Applying it to classification error is a descriptive
> heuristic, not an exact identity - defensible as a diagnostic, but it
> should not be presented as proven theory.
