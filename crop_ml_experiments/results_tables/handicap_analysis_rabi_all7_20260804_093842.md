# Ensemble Handicap Analysis (spatial CV)

`handicap` = mean individual error - best individual error (Krogh & Vedelsby 1995). Fusion must overcome it before it can beat the best single model, and it is computable from individual scores alone - i.e. **before** building any ensemble.

| Dataset | Models | Folds | Mean handicap | TopK Δ | Weighted Δ | SVE Δ | Stacking Δ | TopK folds won |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| rabi | agrifm, dofa, prithvi, satmae, scalemae, terrafm, terramind | 5 | 3.41 pt | +1.95 | +1.84 | -22.99 | -10.50 | 5/5 |

## Per-fold detail

| Run | Fold | Handicap | Best model acc | Mean model acc | TopK Δ |
|---|---|---:|---:|---:|---:|
| agri+dofa+prit+satm+scal+terr+terr | Fold_0 | 4.06 pt | 71.78% | 67.72% | +1.94 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_1 | 2.83 pt | 59.55% | 56.71% | +3.25 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_2 | 1.30 pt | 57.51% | 56.22% | +1.95 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_3 | 5.53 pt | 56.73% | 51.20% | +0.27 pt |
| agri+dofa+prit+satm+scal+terr+terr | Fold_4 | 3.35 pt | 55.99% | 52.64% | +2.34 pt |

## Error co-occurrence

`ratio` = P(both wrong) / (P(A wrong) × P(B wrong)). **1.0 = independent errors**, the regime where averaging is guaranteed to help. Above 1.0 the backbones fail on the *same* samples. CKA cannot detect this at all, because CKA never uses the labels - which is why representational diversity does not predict ensemble gain.

Pooled over 23910 predictions, 21 pairs. **Mean ratio 1.65x** (range 1.50-1.87).

| Model A | Model B | P(A wrong) | P(B wrong) | P(both) | If independent | Ratio |
|---|---|---:|---:|---:|---:|---:|
| agrifm | satmae | 0.401 | 0.447 | 0.335 | 0.179 | **1.87x** |
| dofa | satmae | 0.451 | 0.447 | 0.368 | 0.202 | **1.82x** |
| agrifm | dofa | 0.401 | 0.451 | 0.315 | 0.181 | **1.74x** |
| prithvi | satmae | 0.415 | 0.447 | 0.321 | 0.186 | **1.73x** |
| agrifm | prithvi | 0.401 | 0.415 | 0.284 | 0.166 | **1.71x** |
| agrifm | terramind | 0.401 | 0.426 | 0.291 | 0.171 | **1.71x** |
| dofa | prithvi | 0.451 | 0.415 | 0.318 | 0.187 | **1.70x** |
| satmae | scalemae | 0.447 | 0.448 | 0.334 | 0.200 | **1.67x** |
| prithvi | terramind | 0.415 | 0.426 | 0.291 | 0.177 | **1.65x** |
| terrafm | terramind | 0.436 | 0.426 | 0.302 | 0.186 | **1.62x** |
| satmae | terramind | 0.447 | 0.426 | 0.309 | 0.190 | **1.62x** |
| prithvi | terrafm | 0.415 | 0.436 | 0.293 | 0.181 | **1.62x** |
| agrifm | terrafm | 0.401 | 0.436 | 0.281 | 0.175 | **1.61x** |
| prithvi | scalemae | 0.415 | 0.448 | 0.299 | 0.186 | **1.61x** |
| dofa | terramind | 0.451 | 0.426 | 0.308 | 0.192 | **1.60x** |
| agrifm | scalemae | 0.401 | 0.448 | 0.288 | 0.179 | **1.60x** |
| dofa | scalemae | 0.451 | 0.448 | 0.322 | 0.202 | **1.59x** |
| satmae | terrafm | 0.447 | 0.436 | 0.305 | 0.195 | **1.56x** |
| dofa | terrafm | 0.451 | 0.436 | 0.307 | 0.197 | **1.56x** |
| scalemae | terramind | 0.448 | 0.426 | 0.292 | 0.191 | **1.53x** |
| scalemae | terrafm | 0.448 | 0.436 | 0.293 | 0.195 | **1.50x** |

> Caveat: the ambiguity decomposition is derived under squared loss for
> regression. Applying it to classification error is a descriptive
> heuristic, not an exact identity - defensible as a diagnostic, but it
> should not be presented as proven theory.
