# Parameter-Efficient Fine-Tuning (IA³)

### Temporal Domain Shift (Leave-One-Year-Out Cross-Validation)

| Foundation Model | Shots | Baseline Acc (Frozen) | Baseline F1 | Adapted Acc (IA³) | Adapted F1 | $\Delta$ Accuracy | 60% Threshold | Verdict |
|---|---|---|---|---|---|---|---|---|
| **DOFA** | 1 | 32.45% | 20.50% | 33.28% | 20.67% | +0.83% | X Fail | FAILED |
| **DOFA** | 5 | 32.45% | 20.50% | 33.26% | 20.19% | +0.81% | X Fail | FAILED |
| **DOFA** | 10 | 32.45% | 20.50% | 33.70% | 20.09% | +1.25% | X Fail | FAILED |
| **DOFA** | 15 | 32.45% | 20.50% | 34.08% | 19.99% | +1.63% | X Fail | FAILED |
| **DOFA** | 20 | 32.45% | 20.50% | 34.62% | 19.93% | +2.17% | X Fail | FAILED |
| **PRITHVI** | 1 | 41.76% | 23.86% | 42.29% | 24.12% | +0.53% | X Fail | FAILED |
| **PRITHVI** | 5 | 41.76% | 23.86% | 42.58% | 24.09% | +0.82% | X Fail | FAILED |
| **PRITHVI** | 10 | 41.76% | 23.86% | 43.04% | 24.17% | +1.28% | X Fail | FAILED |
| **PRITHVI** | 15 | 41.76% | 23.86% | 43.41% | 24.19% | +1.65% | X Fail | FAILED |
| **PRITHVI** | 20 | 41.76% | 23.86% | 43.70% | 23.96% | +1.94% | X Fail | FAILED |
| **CROMA** | 1 | 46.35% | 27.12% | 46.84% | 27.34% | +0.49% | X Fail | FAILED |
| **CROMA** | 5 | 46.35% | 27.12% | 47.36% | 27.96% | +1.01% | X Fail | FAILED |
| **CROMA** | 10 | 46.35% | 27.12% | 48.08% | 27.92% | +1.73% | X Fail | FAILED |
| **CROMA** | 15 | 46.35% | 27.12% | 48.68% | 27.48% | +2.33% | X Fail | FAILED |
| **CROMA** | 20 | 46.35% | 27.12% | 49.26% | 27.28% | +2.91% | X Fail | FAILED |


### Spatial Domain Shift (OOD Geographic Regions)

| Foundation Model | Shots | Baseline Acc (Frozen) | Baseline F1 | Adapted Acc (IA³) | Adapted F1 | $\Delta$ Accuracy | 60% Threshold | Verdict |
|---|---|---|---|---|---|---|---|---|
| **DOFA** | 1 | 67.07% | 48.34% | 67.22% | 48.45% | +0.15% | Pass | SUCCESS |
| **DOFA** | 5 | 67.07% | 48.34% | 67.97% | 48.62% | +0.90% | Pass | SUCCESS |
| **DOFA** | 10 | 67.07% | 48.34% | 68.67% | 48.47% | +1.60% | Pass | SUCCESS |
| **DOFA** | 15 | 67.07% | 48.34% | 69.34% | 48.18% | +2.27% | Pass | SUCCESS |
| **DOFA** | 20 | 67.07% | 48.34% | 69.80% | 47.70% | +2.73% | Pass | SUCCESS |
| **PRITHVI** | 1 | 71.69% | 55.85% | 72.20% | 56.92% | +0.51% | Pass | SUCCESS |
| **PRITHVI** | 5 | 71.69% | 55.85% | 72.81% | 57.09% | +1.12% | Pass | SUCCESS |
| **PRITHVI** | 10 | 71.69% | 55.85% | 73.33% | 56.62% | +1.64% | Pass | SUCCESS |
| **PRITHVI** | 15 | 71.69% | 55.85% | 73.75% | 55.57% | +2.06% | Pass | SUCCESS |
| **PRITHVI** | 20 | 71.69% | 55.85% | 74.09% | 54.45% | +2.40% | Pass | SUCCESS |
| **CROMA** | 1 | 82.09% | 65.42% | 82.36% | 65.59% | +0.27% | Pass | SUCCESS |
| **CROMA** | 5 | 82.09% | 65.42% | 82.67% | 65.15% | +0.58% | Pass | SUCCESS |
| **CROMA** | 10 | 82.09% | 65.42% | 83.19% | 64.22% | +1.10% | Pass | SUCCESS |
| **CROMA** | 15 | 82.09% | 65.42% | 83.64% | 62.07% | +1.55% | Pass | SUCCESS |
| **CROMA** | 20 | 82.09% | 65.42% | 84.13% | 61.61% | +2.04% | Pass | SUCCESS |


**What We Learned:** IA³ (Infused Adapter by Inhibiting and Amplifying Inner Activations) attempts adaptation by merely injecting a multiplicative vector to scale the model’s internal activations. While it is extremely parameter-efficient, it fundamentally lacks the expressive capacity to reshape the representation space. The data conclusively shows that IA³ produces mathematically negligible gains (+0% to +3%) over the frozen baseline in almost every scenario.

**Conclusion & Verdict:** IA³ is strictly too weak for extreme agricultural covariate shifts. It was completely crushed by both the 2024 temporal shift and OOD spatial shifts across all Foundation Models, mostly behaving no better than a frozen model. We can conclusively discard IA³ as a viable adaptation strategy and focus exclusively on LoRA/AdaLoRA architectures.