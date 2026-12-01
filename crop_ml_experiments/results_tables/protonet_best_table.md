# Meta-Learning Baseline (ProtoNet)

### Temporal Domain Shift (Source 2020-2023 -> Target 2024)

| Foundation Model | Shots | ProtoNet Accuracy | Standard Deviation | 60% Threshold | Verdict |
|---|---|---|---|---|---|
| **DOFA** | 20 | 43.52% | ±6.81% | X Fail | FAILED |
| **PRITHVI** | 20 | 48.06% | ±5.72% | X Fail | FAILED |
| **CROMA** | 20 | 50.32% | ±5.34% | X Fail | FAILED |


### Spatial Domain Shift (OOD Geographic Regions)

| Foundation Model | Shots | ProtoNet Accuracy | Standard Deviation | 60% Threshold | Verdict |
|---|---|---|---|---|---|
| **DOFA** | 20 | 58.37% | ±7.79% | X Fail | FAILED |
| **PRITHVI** | 20 | 58.84% | ±6.74% | X Fail | FAILED |
| **CROMA** | 20 | 78.02% | ±7.81% | Pass | SUCCESS |


**What We Learned:** ProtoNet provides an incredibly fast, weight-update-free classification mechanism by simply measuring the distance between query features and the class prototypes in the embedding space. While this method is highly effective for spatial interpolation (reaching 78% on CROMA), it completely breaks down when faced with the 2024 temporal phenological shift. 

**Conclusion & Verdict:** Because ProtoNet strictly relies on the rigid geometry of the frozen feature extractor without any parametric adaptation, it fundamentally cannot correct for temporal covariate shift. All models failed the 60% threshold temporally. This conclusively proves that we MUST use parameter-efficient fine-tuning (like LoRA/AdaLoRA) to mathematically rotate the decision boundaries for temporal adaptation.