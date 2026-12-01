# Embedding Sanity Checks (rabi_sanity)

Samples 23910 | classes 10 | probe `mlp` | 5-fold blocked spatial CV

**Majority class `Wheat` = 56.84% of the data.** Every accuracy below must be read against this, not against zero.

| Model | Distinct rows | Accuracy | Lift vs majority | Balanced acc | Macro F1 | Kappa | Permuted-label acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **agrifm** | 100.0% | 59.94% | +0.03 pt | 20.32% | 23.20% | 0.225 | 56.70% |
| **dofa** | 100.0% | 54.91% | -0.02 pt | 17.23% | 18.87% | 0.110 | 54.34% |
| **prithvi** | 100.0% | 58.53% | +0.02 pt | 22.13% | 24.09% | 0.225 | 55.82% |
| **terrafm** | 100.0% | 56.39% | -0.00 pt | 21.80% | 24.12% | 0.228 | 53.94% |
| **terramind** | 100.0% | 57.42% | +0.01 pt | 24.56% | 27.34% | 0.243 | 55.03% |

Baselines under the same folds: always-majority 56.84%, stratified-random 38.23%.

**How to read this.** `Lift vs majority` is the only honest measure of whether a model learned anything from the imagery. `Kappa` and `Balanced acc` cannot be faked by guessing the majority class. `Permuted-label acc` should sit at the majority baseline - if it is meaningfully higher, the fold structure is leaking and every other number is suspect. `Distinct rows` below ~50% means the embedding is duplicate-degenerate and its score is meaningless.
