# Probe Sweep (gsefusion)

5-fold blocked spatial CV, 20 KMeans blocks. Majority-class floor: **56.84% accuracy, 0.000 kappa**.

| Model | Transform | Head | Accuracy | Balanced acc | Macro F1 | Kappa |
|---|---|---|---:|---:|---:|---:|
| universat+gse | standard | mlp | 61.99% | 31.50% | 33.74% | 0.333 |
| agrifm+gse | standard | mlp | 61.28% | 25.98% | 28.56% | 0.303 |
| croma+gse | standard | mlp | 61.05% | 29.88% | 32.82% | 0.311 |
| prithvi+gse | standard | mlp | 60.96% | 28.95% | 31.13% | 0.313 |
| terramind+gse | standard | mlp | 60.79% | 29.43% | 32.30% | 0.316 |
| prithvi+gse | standard | xgb | 60.76% | 29.59% | 31.28% | 0.335 |
| terramind+gse | standard | xgb | 60.41% | 30.39% | 32.09% | 0.332 |
| croma+gse | standard | xgb | 59.98% | 30.48% | 31.87% | 0.329 |
| universat+gse | standard | xgb | 59.97% | 30.57% | 31.97% | 0.336 |
| agrifm+gse | standard | xgb | 58.40% | 26.99% | 28.89% | 0.312 |
| prithvi+gse | standard | logreg_bal | 52.89% | 40.34% | 31.77% | 0.332 |
| universat+gse | standard | logreg_bal | 50.06% | 41.71% | 30.35% | 0.314 |
| croma+gse | standard | logreg_bal | 49.28% | 43.10% | 30.60% | 0.303 |
| terramind+gse | standard | logreg_bal | 48.13% | 40.49% | 29.79% | 0.289 |
| agrifm+gse | standard | logreg_bal | 46.21% | 41.77% | 28.63% | 0.283 |
