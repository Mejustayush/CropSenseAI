<!-- converted from cropsense_ai_report.docx -->







CropSense AI
Adapting Frozen Remote Sensing Foundation Models
for Crop Classification under Out-of-Distribution
Temporal and Spatial Covariate Shift

Research Internship Progress Report & Draft for Remote Sensing Letter

Krishnakant Sahu
PhD Intern, Department of CSE
Indian Institute of Technology Kharagpur

Supervisor: Prof. Adway Mitra
July 2026

# Abstract
We address the problem of crop-type classification from Sentinel-2 satellite imagery under severe out-of-distribution (OOD) covariate shift, which manifests as both temporal shift (inter-annual phenological change) and spatial shift (geographic atmospheric variation). Using frozen Remote Sensing Foundation Models (RSFMs)—Prithvi-100M, DOFA, CROMA, and six additional models—as fixed feature extractors on the AI4AGRI DACIA5 dataset (Romania, 2020–2024), we systematically evaluate eleven adaptation strategies spanning unsupervised domain adaptation, few-shot Parameter-Efficient Fine-Tuning (PEFT), and meta-learning.
We make three principal contributions: (1) We provide a rigorous diagnosis of the OOD shift via MLLS correction and EDL, conclusively identifying the failure mode as covariate shift; (2) We demonstrate that unsupervised methods consistently fail on temporal shift, while OpenMatch SOCR achieves 67.41% (CROMA); (3) We show that DoRA with only 20 labelled target samples achieves 75.32% temporal and 86.21% spatial accuracy on CROMA, establishing a supervised ceiling. An oracle centroid alignment experiment confirms the temporal shift is a pure affine translation in embedding space (CROMA: 46.4% → 85.5%).
# 1. Introduction
Large-scale crop-type mapping from satellite imagery is fundamental for food security monitoring, agricultural policy, and climate adaptation. Recent advances in self-supervised pre-training have produced Remote Sensing Foundation Models (RSFMs) such as Prithvi-100M, DOFA, and CROMA, which learn rich spectral-spatial representations from petabytes of unlabelled Earth observation data. These models are typically deployed as frozen feature extractors: raw satellite patches are passed through the frozen encoder to produce compact embedding vectors (e.g., 768-dimensional), upon which lightweight classification heads are trained.
While this paradigm achieves excellent accuracy on in-distribution data (>93%), it catastrophically fails when the test data undergoes distribution shift. In agricultural remote sensing, temporal shift (inter-annual phenological change) and spatial shift (geographic atmospheric variation) are the two principal manifestations. A model trained on 2020–2023 imagery may achieve only 38–46% accuracy on 2024 imagery of the same area.
The overriding deployment constraint is: the final system must work with ZERO labelled input from end users. Supervised PEFT methods are treated as diagnostic reference ceilings, not the production solution.
# 2. Problem Statement
The core problem is Out-of-Distribution (OOD) covariate shift: P_S(Y) ≈ P_T(Y) but P_S(X|Y) ≠ P_T(X|Y). The class proportions are similar between source and target, but the conditional appearance of each crop class changes. This was confirmed via MLLS correction (all deltas < 1%) and EDL uncertainty quantification (CROMA u-ratio = 1.48×).
# 3. Datasets
## 3.1 AI4AGRI DACIA5
# 4. Foundation Models
* Tessera: 99.35% spatial baseline suggests geographic identity leakage in precomputed embeddings. Results reported separately with footnote.
# 5. Methodology
## 5.1 Phase 1: Frozen Baselines
LogisticRegression, XGBoost, KNN (k=20), and CropMLP classifiers on frozen embeddings. Prithvi XGBoost achieved 93.0% internal accuracy. All models dropped to 28–46% on 2024.
## 5.2 Phase 2: OOD Diagnosis
MLLS Label Shift Correction (BBSE):

EDL Uncertainty Quantification:
## 5.3 Phase 3: Failed Unsupervised Methods
## 5.4 Phase 4: Supervised PEFT (Reference Ceiling)
Important: These methods require 20 labelled target samples per class (160 total). They are diagnostic reference ceilings, NOT the production solution.
### Oracle Centroid Alignment — Key Discovery
This proves the temporal shift is a PURE AFFINE TRANSLATION. Crop clusters maintain perfect internal geometry across years. The entire embedding space shifts uniformly.
### DoRA Results (Best Supervised Method)
### Other PEFT Methods
## 5.5 Phase 5: Advanced Unsupervised Methods
### DISC (FiLM Modulation)
DISC uses Feature-wise Linear Modulation to condition the classifier on domain-shift statistics. Spatial champion (+52% for AgriFM) but fails on temporal shift.
### OpenMatch SOCR (Best Unsupervised Method)
# 6. Complete Method Comparison (CROMA)
# 7. Challenges and Lessons Learned
ReLU Dead Neurons: Switched to GELU everywhere (+3–7% across models).
BatchNorm Stale Stats: Switched to LayerNorm (per-sample) to avoid stale source statistics on OOD data.
Prithvi Band Bug: Corrected 0-indexed to 1-indexed band selection [1,2,3,8,10,11].
EWC-on-Adapter: Reset adapters before EWC anchor to avoid circular dependency.
Global vs Per-fold Optuna: Global tuning with locked params prevents per-fold overfitting.
12→8 Class Mismatch: Filtered train to 3,927 samples (8 classes present in 2024 test).
# 8. Future Work
- Execute Optimal Transport (Sinkhorn OT) for geometric domain alignment.
- Combine OT pre-alignment with OpenMatch SOCR for potential >70% unsupervised accuracy.
- CKA/SVCCA redundancy audit to prune redundant FMs.
- Cross-dataset validation on Rabi crop dataset (UP, India).
- AGROVOC ontology integration for zero-shot pseudo-labelling.
- Shot ablation study: Can DoRA work at 5-shot or 10-shot?
# 9. Conclusion
This report documents a systematic investigation into adapting frozen Remote Sensing Foundation Models for crop classification under severe OOD covariate shift. Three key results were established:
- (1) The temporal shift is a pure affine translation: Oracle centroid alignment proves crop clusters maintain perfect internal geometry (CROMA: 46.4% → 85.5%).
- (2) Unsupervised temporal adaptation remains extremely difficult: Only OpenMatch SOCR (67.41%) consistently provided positive transfer. The progression DISC (48%) → EviPU (58%) → OpenMatch (67%) → DoRA (75%) → Oracle (86%) reveals a steep difficulty gradient.
- (3) DoRA with 20-shot establishes the supervised ceiling at 75.32% temporal / 86.21% spatial accuracy on CROMA.
The path toward a zero-label deployable system remains open. Optimal Transport and AGROVOC-guided pseudo-labelling are the most promising unexplored avenues.
| Property | Value |
| --- | --- |
| Location | Brasov, Romania |
| Sensor | Sentinel-2 MSI (12 bands) |
| Patch size | 32 × 32 pixels, 10m resolution |
| Train years | 2020–2023 |
| Test year | 2024 |
| Total patches | 6,454 (5,431 train + 1,023 test) |
| Train (8-class) | 3,927 patches |
| Classes (test) | 8: Alfalfa, Beans, Clover, Corn, Pasture, Rapeseed, Soybean, Wheat |
| Model | Dim | Input | Status |
| --- | --- | --- | --- |
| Prithvi-100M | 768 | S2 6-band | Core |
| DOFA | 768 | 12 optical + 2 SAR | Core |
| CROMA | 768 | S1+S2 co-registered | Core |
| AgriFM | 768 | Agriculture-specific | Extended |
| TerraFM | 768 | Multi-sensor | Extended |
| TerraMind | 768 | Multimodal | Extended |
| UniverSat | 768 | 14-band fused | Extended |
| GSE | 64 | Annual composites | Excluded (κ=0) |
| Tessera | — | Dense temporal | Suspicious* |
| Model | Raw 2024 Acc | MLLS Acc | Δ | Verdict |
| --- | --- | --- | --- | --- |
| Prithvi | 36.36% | 37.05% | +0.69% | Covariate Shift |
| DOFA | 28.05% | 27.86% | −0.19% | Covariate Shift |
| CROMA | 46.24% | 45.07% | −1.17% | Covariate Shift |
| Model | Internal u | 2024 u | u-Ratio | Verdict |
| --- | --- | --- | --- | --- |
| Prithvi | 0.829 | 0.857 | 1.03× | Confidently Wrong |
| DOFA | 0.617 | 0.727 | 1.18× | Mild OOD |
| CROMA | 0.437 | 0.645 | 1.48× | Genuine OOD |
| Method | Prithvi Δ | DOFA Δ | CROMA Δ | Verdict |
| --- | --- | --- | --- | --- |
| GTCR Laplacian | −0.4% | −0.8% | −3.5% | FAILED |
| L2,1 Group Sparsity | −1.3% | +0.3% | −2.0% | FAILED |
| nnPU Realignment | −1.6% | +0.4% | −0.9% | FAILED |
| Kitchen Sink (all) | −5.2% | +0.9% | −1.9% | FAILED (worse) |
| Model | Before | After (Oracle) | Δ |
| --- | --- | --- | --- |
| Prithvi | 36.3% | 69.4% | +33.0% |
| DOFA | 28.0% | 80.4% | +52.4% |
| CROMA | 46.4% | 85.5% | +39.1% |
| Model | Rank | Shots | Frozen Acc | DoRA Acc | Δ | Spatial Acc |
| --- | --- | --- | --- | --- | --- | --- |
| CROMA | 16 | 20 | 44.78% | 75.32% | +30.54% | 86.21% |
| CROMA | 8 | 20 | 44.18% | 75.15% | +30.97% | 86.05% |
| DOFA | 16 | 20 | 34.10% | 66.85% | +32.74% | 71.99% |
| Prithvi | 4 | 20 | 39.68% | 66.02% | +26.34% | 70.83% |
| Method | CROMA Temp Acc (20s) | Δ vs Frozen | Verdict |
| --- | --- | --- | --- |
| LoRA (r=16) | 75.29% | +29.14% | SUCCESS |
| DoRA (r=16) | 75.32% | +30.54% | CHAMPION |
| IA3 | 49.26% | +2.91% | FAILED |
| AdaLoRA (r=16) | 48.28% | +2.16% | FAILED |
| ProtoNet | 50.32% | +3.97% | FAILED |
| Model | BL Temp | DISC Temp | Δ | BL Spatial | DISC Spatial | Δ |
| --- | --- | --- | --- | --- | --- | --- |
| CROMA | 63.80% | 61.24% | −2.55% | 93.30% | 93.51% | +0.21% |
| Prithvi | 38.85% | 45.23% | +6.38% | 69.70% | 82.51% | +12.81% |
| DOFA | 33.58% | 37.81% | +4.24% | 69.64% | 75.74% | +6.10% |
| Model | Baseline Acc | OpenMatch Acc | Δ | 60% Gate |
| --- | --- | --- | --- | --- |
| CROMA | 61.66% | 67.41% | +5.75% | ✓ Pass |
| AgriFM | 51.01% | 55.98% | +4.97% | ✗ Fail |
| Prithvi | 42.17% | 43.65% | +1.48% | ✗ Fail |
| DOFA | 34.86% | 35.76% | +0.90% | ✗ Fail |
| Method | Type | Temp Acc | Spatial Acc | Labels? |
| --- | --- | --- | --- | --- |
| Frozen Baseline | — | ~46% | ~83% | None |
| GTCR | Unsupervised | 42.7% | — | None |
| nnPU | Unsupervised | 44.1% | — | None |
| DISC | Unsupervised | 61.24% | 93.51% | None |
| EviPU | Unsupervised | 57.67% | 87.53% | None |
| ZeroMatch | Unsupervised | 47.22% | 93.71% | None |
| OpenMatch SOCR | Unsupervised | 67.41% | 93.55% | None |
| LoRA (r=16, 20s) | Supervised | 75.29% | 85.62% | 20/class |
| DoRA (r=16, 20s) | Supervised | 75.32% | 86.21% | 20/class |
| Oracle Centroid | Cheating | 85.5% | — | All |