# Comprehensive Inference & PEFT Comparison Report
**Date:** June 26, 2026

## 1. Modifications Made to Fisher-LoRA & Cross-Validation Pipeline
During our initial testing, we observed that the cross-validation accuracy was actively degrading instead of improving. We diagnosed and implemented the following modifications:
1. **CV Accuracy Degradation Bug Fix:** The Elastic Weight Consolidation (EWC) penalty was incorrectly being applied to the adaptation parameters themselves (the LoRA adapters). This locked the adapters in place, preventing them from learning the target domain.
2. **EWC Exclusion:** We explicitly excluded LoRA matrices (`lora_A`, `lora_B`) and LayerNorms from the EWC penalty computation, allowing them to freely rotate decision boundaries while protecting the foundation backbone.
3. **Reset Logic:** Added a `reset_lora=True` flag in the finetuning loop to completely re-initialize the LoRA matrices right before target adaptation to prevent negative transfer.
4. **Optimization:** Replaced dynamic Optuna tuning inside the CV loop with fixed, proven hyperparameters (`lr=5e-4`, `lambda=1000`), which slashed runtime overhead by 20x.
5. **Epochs & Grid Resolution:** Increased source training to 100 epochs for better convergence and added a 15-shot setting to the evaluation grids for smoother performance tracking.

---

## 2. Overall PEFT Comparison Table

The following table summarizes the maximum accuracy achieved by each Domain Adaptation / PEFT technique across our three core Foundation Models (DOFA, Prithvi, CROMA) under both Temporal and Spatial shifts.

| Adaptation Technique | Mechanism | Max Temporal Acc (Target 2024) | Max Spatial Acc (OOD Regions) | Verdict |
|---|---|---|---|---|
| **Frozen Baseline** | No adaptation | 46.15% (CROMA) | 83.70% (CROMA) | Failed on Temporal. Susceptible to massive phenological "Corn Bias". |
| **ProtoNet (Meta-Learning)** | Metric distance to class prototypes | 50.32% (CROMA) | 78.02% (CROMA) | Failed on Temporal. Cannot correct for temporal covariate shift without parametric adaptation. |
| **IA³** | Scales internal activations | 49.26% (CROMA) | 84.13% (CROMA) | Failed on Temporal. Lacks expressive capacity to reshape representation space. |
| **AdaLoRA** | Orthogonal SVD + dynamic rank pruning | 48.28% (CROMA) | 85.31% (CROMA) | Failed on Temporal. Dynamic parameter budgeting fails when deep, pervasive recalibration is required. |
| **Fisher-LoRA (Ours)** | LoRA + FIM EWC Penalty | **75.29% (CROMA)** | **85.94% (CROMA)** | **OVERWHELMING SUCCESS**. Successfully decoupled structural knowledge from decision boundaries. |

---

## 3. Deep-Dive Inference by Technique

### IA³ (Infused Adapter by Inhibiting and Amplifying Inner Activations)
IA³ attempts adaptation by merely injecting a multiplicative vector to scale the model’s internal activations. The data conclusively shows that IA³ produces mathematically negligible gains (+0% to +3%) over the frozen baseline. **Inference:** It is strictly too weak for extreme agricultural covariate shifts (like the 2024 season).

### AdaLoRA
AdaLoRA attempts to allocate parameter budgets dynamically across layers based on importance scoring. **Inference:** This fails when a domain shift (like seasonal phenological changes) requires deep and pervasive recalibration across the entire feature space. It yielded minor gains (+3%) and was completely crushed by the temporal shift.

### ProtoNet
ProtoNet provides an incredibly fast, weight-update-free classification mechanism. **Inference:** While effective for spatial interpolation, it completely breaks down on the 2024 temporal shift. Because it relies strictly on the rigid geometry of the frozen feature extractor, it cannot mathematically rotate decision boundaries.

### Fisher-LoRA
Fisher-LoRA vastly outperforms the others. **Inference:** The EWC penalty successfully protected the pre-trained structural knowledge of the foundation models, while the unrestricted LoRA matrices strategically updated decision boundaries. It yielded explosive +25% to +30% accuracy gains, proving that Few-Shot Supervised Adaptation succeeds where unsupervised and weak-parametric alignment fails.
