# Ensemble Handicap Analysis (spatial CV)

`handicap` = mean individual error - best individual error (Krogh & Vedelsby 1995). Fusion must overcome it before it can beat the best single model, and it is computable from individual scores alone - i.e. **before** building any ensemble.

| Dataset | Models | Folds | Mean handicap | TopK Δ | Weighted Δ | SVE Δ | Stacking Δ | TopK folds won |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| rabi | agrifm, prithvi, terramind | 5 | 1.59 pt | +1.95 | +1.92 | -22.46 | -8.60 | 5/5 |
| rabi | agrifm, dofa, prithvi, satmae, scalemae, terrafm, terramind | 5 | 3.41 pt | +1.95 | +1.84 | -22.99 | -10.50 | 5/5 |
| rabi | agrifm, dofa, prithvi, satmae, scalemae, terrafm, terramind, gse | 5 | 4.01 pt | +0.09 | +0.82 | -20.78 | -11.58 | 4/5 |

## Per-fold detail

| Run | Fold | Handicap | Best model acc | Mean model acc | TopK Δ |
|---|---|---:|---:|---:|---:|
| agri+prit+terr | Fold_0 | 1.80 pt | 71.78% | 69.98% | +1.94 pt |
| agri+prit+terr | Fold_1 | 1.60 pt | 59.55% | 57.95% | +3.25 pt |
| agri+prit+terr | Fold_2 | 0.20 pt | 57.51% | 57.31% | +1.95 pt |
| agri+prit+terr | Fold_3 | 2.73 pt | 56.73% | 54.00% | +0.27 pt |
| agri+prit+terr | Fold_4 | 1.62 pt | 55.99% | 54.37% | +2.34 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_0 | 4.06 pt | 71.78% | 67.72% | +1.94 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_1 | 2.83 pt | 59.55% | 56.71% | +3.25 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_2 | 1.30 pt | 57.51% | 56.22% | +1.95 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_3 | 5.53 pt | 56.73% | 51.20% | +0.27 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_4 | 3.35 pt | 55.99% | 52.64% | +2.34 pt |
| agri+dofa+prit+satm+scal+terr+terr+gse | Fold_0 | 3.44 pt | 63.39% | 59.95% | +0.48 pt |
| agri+dofa+prit+satm+scal+terr+terr+gse | Fold_1 | 3.29 pt | 63.18% | 59.89% | +1.09 pt |
| agri+dofa+prit+satm+scal+terr+terr+gse | Fold_2 | 8.38 pt | 64.07% | 55.69% | -3.03 pt |
| agri+dofa+prit+satm+scal+terr+terr+gse | Fold_3 | 2.36 pt | 52.41% | 50.05% | +1.52 pt |
| agri+dofa+prit+satm+scal+terr+terr+gse | Fold_4 | 2.60 pt | 64.47% | 61.87% | +0.36 pt |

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
