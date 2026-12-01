# Meta-Learning Baseline (ProtoNet)

### Temporal Domain Shift (Source 2020-2023 -> Target 2024)

| Foundation Model | Shots | ProtoNet Accuracy | Standard Deviation | 60% Threshold | Verdict |
|---|---|---|---|---|---|
| **DOFA** | 1 | 31.38% | ±5.96% | X Fail | FAILED |
| **DOFA** | 5 | 40.16% | ±6.19% | X Fail | FAILED |
| **DOFA** | 10 | 42.51% | ±7.25% | X Fail | FAILED |
| **DOFA** | 15 | 42.73% | ±7.12% | X Fail | FAILED |
| **DOFA** | 20 | 43.52% | ±6.81% | X Fail | FAILED |
| **PRITHVI** | 1 | 33.72% | ±4.43% | X Fail | FAILED |
| **PRITHVI** | 5 | 43.65% | ±6.14% | X Fail | FAILED |
| **PRITHVI** | 10 | 46.46% | ±6.20% | X Fail | FAILED |
| **PRITHVI** | 15 | 47.50% | ±6.06% | X Fail | FAILED |
| **PRITHVI** | 20 | 48.06% | ±5.72% | X Fail | FAILED |
| **CROMA** | 1 | 32.58% | ±5.98% | X Fail | FAILED |
| **CROMA** | 5 | 43.89% | ±5.84% | X Fail | FAILED |
| **CROMA** | 10 | 47.45% | ±5.69% | X Fail | FAILED |
| **CROMA** | 15 | 49.54% | ±5.19% | X Fail | FAILED |
| **CROMA** | 20 | 50.32% | ±5.34% | X Fail | FAILED |


### Spatial Domain Shift (OOD Geographic Regions)

| Foundation Model | Shots | ProtoNet Accuracy | Standard Deviation | 60% Threshold | Verdict |
|---|---|---|---|---|---|
| **DOFA** | 1 | 41.09% | ±7.89% | X Fail | FAILED |
| **DOFA** | 5 | 53.11% | ±8.38% | X Fail | FAILED |
| **DOFA** | 10 | 56.16% | ±8.29% | X Fail | FAILED |
| **DOFA** | 15 | 57.75% | ±7.94% | X Fail | FAILED |
| **DOFA** | 20 | 58.37% | ±7.79% | X Fail | FAILED |
| **PRITHVI** | 1 | 43.39% | ±5.66% | X Fail | FAILED |
| **PRITHVI** | 5 | 54.71% | ±7.05% | X Fail | FAILED |
| **PRITHVI** | 10 | 56.95% | ±7.34% | X Fail | FAILED |
| **PRITHVI** | 15 | 58.17% | ±6.80% | X Fail | FAILED |
| **PRITHVI** | 20 | 58.84% | ±6.74% | X Fail | FAILED |
| **CROMA** | 1 | 65.86% | ±8.87% | Pass | SUCCESS |
| **CROMA** | 5 | 76.40% | ±8.13% | Pass | SUCCESS |
| **CROMA** | 10 | 77.53% | ±8.06% | Pass | SUCCESS |
| **CROMA** | 15 | 77.76% | ±7.99% | Pass | SUCCESS |
| **CROMA** | 20 | 78.02% | ±7.81% | Pass | SUCCESS |


**What We Learned:** ProtoNet provides an incredibly fast, weight-update-free classification mechanism by simply measuring the distance between query features and the class prototypes in the embedding space. While this method is highly effective for spatial interpolation (reaching 78% on CROMA), it completely breaks down when faced with the 2024 temporal phenological shift. 

**Conclusion & Verdict:** Because ProtoNet strictly relies on the rigid geometry of the frozen feature extractor without any parametric adaptation, it fundamentally cannot correct for temporal covariate shift. All models failed the 60% threshold temporally. This conclusively proves that we MUST use parameter-efficient fine-tuning (like LoRA/AdaLoRA) to mathematically rotate the decision boundaries for temporal adaptation.