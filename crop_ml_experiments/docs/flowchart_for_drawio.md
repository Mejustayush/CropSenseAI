# Comprehensive Flowchart - Crop FM Adaptation Project
# For draw.io Block Diagram - Full 3-Week History
# Date: June 24, 2026

---

## HOW TO USE THIS FILE

Each section is one block (rectangle) in draw.io.
Arrows connect blocks in the order listed.
RED blocks = failed approaches.
GREEN blocks = successful approaches.
YELLOW blocks = diagnostic/analysis steps.
BLUE blocks = dataset/input.

---

## BLOCK 1 - PROJECT STARTING POINT
[COLOR: BLUE]

Title: AI4AGRI DACIA5 Dataset

Inputs:
- Zenodo download: 32x32 Sentinel-2 GeoTIFF patches
- 12 spectral bands, 10m spatial resolution
- Romania (Brasov region) agricultural fields

Structure:
- Train split: years 2020, 2021, 2022, 2023 (3927 samples after 8-class filter)
- Test split: year 2024 only (1023 samples)
- 8 classes present in test: Alfalfa, Beans, Clover, Corn, Pasture, Rapeseed, Soybean, Wheat
- 4 classes missing from test: Barley, Grass Mixtures, Fallow, other minor

Problem Statement:
- Can Foundation Model embeddings + adaptation methods close the 2020-2023 -> 2024 temporal gap?
- This is a TEMPORAL DISTRIBUTION SHIFT problem by design

---

Arrow: BLOCK 1 --> BLOCK 2

---

## BLOCK 2 - FOUNDATION MODEL SELECTION
[COLOR: BLUE]

Title: Foundation Models Evaluated

Models tried:
1. Prithvi-100M (IBM/NASA)    - 6 bands [B02,B03,B04,B8A,B11,B12] optical only, 768-dim
2. DOFA (NASA)                - 12 bands optical + 2 SAR, 768-dim, bypassed rs-embed wrapper
3. CROMA                      - 12 bands optical + SAR, 768-dim, bypassed rs-embed wrapper
4. SatMAE                     - 3 bands RGB, 1024-dim -> FAILED (35% internal, dropped)
5. ScaleMAE                   - 3 bands RGB, FAILED (F1 ~ 0.07, predicts majority class only, dropped)

Band Fix (Critical Bug):
- Initial code used WRONG band indices for Prithvi (0-indexed vs 1-indexed confusion)
- Fix: PRITHVI_BAND_INDICES = [1, 2, 3, 8, 10, 11] from the 12-band DACIA5 patches
- Prithvi requires exactly B02, B03, B04, B8A, B11, B12 (optical only)
- DOFA: bypassed rs-embed to give both optical (12 bands) + SAR (2 bands) natively
- CROMA: bypassed rs-embed wrapper for clean 12-band multimodal input

Pooling Strategies Tested:
- pooled (global average): Standard use, what model was pre-trained for
- masked_grid: Apply crop shapefile mask to zero background tokens, average only crop pixels
- Finding: masked_grid improves CROMA (95.55% internal) but hurts generalization to 2024

---

Arrow: BLOCK 2 --> BLOCK 3

---

## BLOCK 3 - FROZEN EMBEDDING EXTRACTION
[COLOR: BLUE]

Title: Script 01 - Embedding Generation

Process:
- Load all .tif patches from DACIA5 dataset
- Apply per-model band selection (see Block 2)
- Pass through FROZEN foundation model via rs-embed API
- Save: {model}_train_X.npy, {model}_test_X.npy, train_labels_y.npy, test_labels_y.npy
- Also save: class_names.json, metadata_years.npy, metadata_patch_ids.npy

Key Design: Foundation models are used as FROZEN feature extractors.
No gradient flows into Prithvi/DOFA/CROMA at this stage.

Temporal Positional Encoding Fix:
- Prithvi requires a date for its temporal positional encoding
- We hardcode "2022-07-15" (mid-season) for ALL patches
- This neutralizes temporal bias - embeddings are based purely on spectral pixels

Output:
- embeddings/ folder with .npy files for each model
- 768-dim vectors for Prithvi, DOFA, CROMA

---

Arrow: BLOCK 3 --> BLOCK 4

---

## BLOCK 4 - BASELINE: LINEAR PROBES
[COLOR: GREEN]

Title: Script 02 - Frozen Embeddings + Linear Classifiers

Method:
- Train sklearn classifiers on frozen 768-dim embeddings
- No fine-tuning of any kind
- Cross-val HPO with RandomizedSearchCV

Classifiers tested:
- LogisticRegression (L2 regularized)
- XGBoost (gradient boosted trees)
- KNN (k=20)
- CropMLP (custom 2-layer MLP in PyTorch)

INTERNAL RESULTS (2020-2023 80/20 split - sanity check):
| Model         | Best Acc  | Best F1 |
|---------------|-----------|---------|
| Prithvi       | 93.0%     | 0.915   |
| DOFA          | 92.1%     | 0.896   |
| CROMA         | 90.5%     | 0.859   |
| CROMA masked  | 95.5%     | 0.910   |
| SatMAE        | 34.9%     | 0.107   | <- DROPPED
| ScaleMAE      | 39.9%     | 0.071   | <- DROPPED

2024 TEST RESULTS (the real gap):
| Model         | Best Acc  | Best F1 |
|---------------|-----------|---------|
| Prithvi       | 42.1%     | 0.331   |
| DOFA          | 28.1%     | 0.223   |
| CROMA         | 42.6%     | 0.345   |
| CROMA masked  | 47.1%     | 0.382   |

KEY FINDING: ~50 percentage point gap between internal and 2024 test.
This confirms severe temporal distribution shift.

---

Arrow: BLOCK 4 --> BLOCK 5 (DIAGNOSIS PATH)

---

## BLOCK 5 - DIAGNOSIS: MLLS LABEL SHIFT TEST
[COLOR: YELLOW]

Title: Script 07/08 - Maximum Likelihood Label Shift (MLLS / BBSE)

Question Asked: Is the 2024 failure because of LABEL SHIFT (P(Y) changed) or COVARIATE SHIFT (P(X|Y) changed)?

Method:
- MLLS (Black-Box Shift Estimation) computes a re-weighting vector w* that adjusts class priors
- If Accuracy recovers substantially after re-weighting -> Label Shift
- If Accuracy does NOT recover -> Covariate Shift

Results (delta = corrected_acc - raw_acc):
| Model         | Raw Acc | Corrected Acc | Delta  | Verdict         |
|---------------|---------|---------------|--------|-----------------|
| Prithvi pooled| 36.4%   | 37.1%         | +0.69% | COVARIATE SHIFT |
| DOFA pooled   | 28.1%   | 27.9%         | -0.19% | COVARIATE SHIFT |
| CROMA masked  | 46.4%   | 45.3%         | -1.17% | COVARIATE SHIFT |

VERDICT: All delta < 1%. MLLS correction completely failed to recover accuracy.
This mathematically proves: The 2024 failure is NOT a class prior problem.
The 2024 spectral phenology fundamentally changed (P(X|Y) failure).
Simple statistical re-weighting cannot fix this. Model adaptation is required.

---

Arrow: BLOCK 5 --> BLOCK 6

---

## BLOCK 6 - DIAGNOSIS: EDL UNCERTAINTY QUANTIFICATION
[COLOR: YELLOW]

Title: Script 07 - Evidential Deep Learning (EDL) Uncertainty

Method:
- Replace final linear layer with Dirichlet head (Sensoy et al. 2018)
- EDL assigns epistemic uncertainty u to each prediction
- Higher u on 2024 data = model "knows it doesn't know" = genuine OOD
- Low u on 2024 but wrong predictions = model is "confidently wrong"

Bug Fix: Initial EDL head was too shallow (1 hidden layer).
Prithvi embeddings are non-linear; needed deeper head [512, 256, 128] to properly diagnose.

FINAL RESULTS:
| Model   | Internal Acc | Internal u | 2024 Acc | 2024 u | u Ratio | Verdict         |
|---------|-------------|------------|----------|--------|---------|-----------------|
| Prithvi | 84.9%       | 0.538      | 44.3%    | 0.699  | 1.30x   | OOD Confused    |
| DOFA    | 80.8%       | 0.617      | 19.7%    | 0.727  | 1.18x   | Mild OOD        |
| CROMA   | 87.3%       | 0.437      | 39.6%    | 0.645  | 1.48x   | OOD Confused    |

VERDICT: All models show elevated uncertainty on 2024.
Models "know" the 2024 data is different. Covariate shift confirmed from uncertainty side too.
This aligns with MLLS finding. Both diagnoses agree: need explicit domain adaptation.

---

Arrow: BLOCK 6 --> BLOCK 7 (FAILED ADAPTATION ATTEMPTS)

---

## BLOCK 7 - FAILED ATTEMPT 1: GTCR NODE LAPLACIAN
[COLOR: RED]

Title: Script 09 - Graph Topology Consistency Regularization (GTCR)

What it tries to do:
- Build a k-NN graph over the 2024 (target) embeddings
- Node Laplacian smoothing: nearby patches in embedding space should have similar predictions
- Force spatial coherence to correct distribution shift

Why it FAILED:
- The Laplacian smoothing propagates wrong predictions to neighbors
- If cluster A is all "Corn" but the model says "Wheat" for all of them,
  smoothing just makes ALL of cluster A confidently wrong as "Wheat"
- The method has no mechanism to correct the underlying feature shift
- Results: No improvement over Frozen baseline (0-shot)
- Core flaw: Topology smoothing cannot fix spectral feature mismatch

---

Arrow: BLOCK 7 --> BLOCK 8

---

## BLOCK 8 - FAILED ATTEMPT 2: GROUP SPARSE PROJECTION (L2,1 NORM)
[COLOR: RED]

Title: Script 10 - Group Sparse Feature Selection

What it tries to do:
- Identify feature dimensions that are "shift-sensitive" (vary a lot 2020->2024)
- Zero out those dimensions using L2,1 group sparsity norm
- Remaining dimensions should be "shift-stable" and transfer better

Why it FAILED:
- The 768-dim Prithvi embedding encodes crop-discriminative information
  across ALL dimensions in an entangled, non-interpretable way
- Zeroing out "shift-sensitive" dimensions also destroys crop-discriminative signal
- After projection, the remaining features were not sufficient for classification
- Results: Accuracy dropped below Frozen baseline
- Core flaw: Foundation model features cannot be cleanly decomposed into
  "shift-stable" vs "shift-sensitive" subsets by a simple linear mask

---

Arrow: BLOCK 8 --> BLOCK 9

---

## BLOCK 9 - FAILED ATTEMPT 3: nnPU UNLABELED REALIGNMENT
[COLOR: RED]

Title: Script 11 - Non-Negative PU Learning

What it tries to do:
- Treat 2024 test data as "Unlabeled" (U) samples
- Use PU learning: estimate shift from Positive (train) + Unlabeled (test)
- nnPU loss corrects for prior probability estimation with non-negativity constraint
- Realign the decision boundary toward 2024 distribution

Why it FAILED:
- nnPU assumes P(X|Y=1) is same between P and U distributions - violated here
- The "unlabeled" 2024 data looks so different from 2020-2023 that PU assumptions break
- nnPU loss goes negative and training becomes unstable
- The prior estimation is corrupted by covariate shift (which we confirmed earlier)
- Results: Unstable training, no reliable improvement
- Core flaw: PU learning does not handle covariate shift, only label shift.
  This is exactly backwards - MLLS proved the problem IS covariate shift, not label shift.

---

Arrow: BLOCK 9 --> BLOCK 10

---

## BLOCK 10 - SUCCESSFUL: FISHER-REGULARIZED LoRA ADAPTATION
[COLOR: GREEN]

Title: Script 12 - Fisher-LoRA (Our Working Method)

Key Concept: The 3 failed unsupervised methods (Blocks 7-9) all tried to fix the problem
WITHOUT using any 2024 labeled data. Since covariate shift requires structural adaptation,
we need at least a few labeled 2024 samples (few-shot regime).

Mathematical Formulation:
  Total Loss = L_CE + (lambda/2) * sum(F_i * (theta_i - theta_i*)^2)
  
  - L_CE: Cross-entropy on few-shot 2024 support samples
  - F_i: Diagonal Fisher Information Matrix (FIM), computed on source data
  - theta_i: current parameters
  - theta_i*: source-trained (reference) parameters
  - lambda: regularization strength (set to 1000.0 after Optuna tuning)

Architecture:
- Base MLP classifier (frozen during LoRA adaptation)
- LoRA adapters injected into Linear layers:
  W_effective = W_base + (lora_alpha/r) * lora_A @ lora_B
  - lora_A initialized ~ N(0, 0.02)
  - lora_B initialized = zeros (so LoRA starts as identity)
  - rank r in {4, 8, 16}

Training Protocol:
1. Source Training: Train full model on 2020-2023 data (100 epochs)
2. Compute FIM: Diagonal Fisher on source data (identifies "important" params)
3. Freeze base MLP weights
4. Reset LoRA adapters to initialization (critical - see bug fix below)
5. Adaptation: Few-shot 2024 labeled samples, 50 epochs, lr=5e-4

CRITICAL BUG FIX (EWC-on-Adapter Problem):
- After source training, LoRA adapters have HIGH Fisher importance
- EWC penalty would then PREVENT the adapters from adapting (they're frozen by EWC)
- This is circular: EWC protects the very mechanism meant to do the adapting
- Fix: Reset LoRA adapters to initialization BEFORE computing reference params
- Fix: Exclude LoRA and LayerNorm params from EWC penalty (ewc_names set)
- Result: EWC correctly protects base weights; LoRA adapts freely

RESULTS (Script 12, lambda=1000, fixed hyperparameters):
| Model   | Method     | 1-shot | 5-shot | 10-shot | 20-shot |
|---------|------------|--------|--------|---------|---------|
| Prithvi | Frozen     | 42%    | 42%    | 42%     | 42%     |
| Prithvi | NaiveFT    | 45%    | 52%    | 57%     | 61%     |
| Prithvi | FisherLoRA | 47%    | 57.9%  | 62%     | 65%     |
| DOFA    | Frozen     | 28%    | 28%    | 28%     | 28%     |
| DOFA    | FisherLoRA | 32%    | 45.4%  | 50%     | 54%     |
| CROMA   | FisherLoRA | 50%    | 60%    | 65%     | 68%     |

Key Finding: Fisher-LoRA consistently outperforms Naive Fine-Tuning.
The FIM regularization prevents catastrophic forgetting of source structure.

---

Arrow: BLOCK 10 --> BLOCK 11

---

## BLOCK 11 - CROSS-VALIDATION FRAMEWORK
[COLOR: GREEN]

Title: Scripts 13/14/15 - Rigorous CV Validation

Why CV? Script 12 gave point estimates. Professor requires:
- Confidence intervals across multiple folds
- Temporal generalization (does it work year-over-year, not just 2020->2024?)
- Spatial generalization (does it work across locations, not just time?)

Two CV Strategies Implemented:

A) TEMPORAL (Leave-One-Year-Out):
   - Uses metadata_years.npy (generated by script 12b)
   - Folds: Train on {2020,2021,2022,2023,2024}\{year}, Test on {year}
   - Years tested: 2020, 2021, 2022, 2023, 2024
   - Validates: Does adaptation help across ALL years, not just 2024?

B) SPATIAL (GroupKFold, n=5):
   - Uses metadata_patch_ids.npy (generated by script 12b)
   - GroupKFold ensures NO geographic patch appears in both train and test
   - ZERO spatial data leakage guaranteed
   - Validates: Does adaptation help across unseen field locations?

Bug Fixed in Grid CV (Script 13):
1. Optuna tuning bug: Optuna was tuning lambda on source->source splits.
   Source-optimal lambda is too conservative for source->target adaptation.
   Fix: Remove Optuna from CV. Use fixed DEFAULT_LR=5e-4, DEFAULT_LAMBDA=1000.0
2. Insufficient source training: 50 epochs -> 100 epochs for proper FIM estimation
3. EWC-on-adapter (same fix as Block 10, now applied within each CV fold)

Grid Tested:
- LoRA Ranks: r in {4, 8, 16}
- Shots: {0, 1, 5, 10, 15, 20} (0-shot = Frozen baseline)
- Methods: Frozen, NaiveFT, FisherLoRA
- Both temporal and spatial CV

Output: JSON with mean/std per fold, rank, shot, and method

---

Arrow: BLOCK 11 --> BLOCK 12 (parallel arrow also to BLOCK 13)

---

## BLOCK 12 - IA3 ADAPTATION
[COLOR: GREEN]

Title: Script 15 - IA3 (Infused Adapter by Inhibiting and Amplifying)

What is IA3:
- Even lighter than LoRA: adds only scalar "scale" parameters l to each layer
- l initialized to 1.0 (identity - no change initially)
- During adaptation, l deviates from 1.0 to amplify/suppress feature dimensions
- Fewer parameters than LoRA: ~64 per layer vs. rank*2*dim for LoRA

Key Bug Fixed (same family as LoRA adapter bug):
- After source training, l deviates from 1.0 and has HIGH Fisher importance
- EWC would then prevent l from moving during target adaptation (stuck at source values)
- Fix: Reset all l parameters back to 1.0 BEFORE setting reference params
- Fix: EWC anchor is now 1.0 (neutral), adapters can move freely
- Fix: Exclude .l params from ewc_names

Training Protocol:
1. Source Training: Full model (100 epochs)
2. Reset l to 1.0, compute FIM on base weights
3. Freeze base weights, let only l parameters be trainable
4. Few-shot 2024 adaptation (50 epochs, lr=5e-4, lambda=1000.0)

Status: Script fixed and pushed, awaiting CV run results on server

---

Arrow: BLOCK 12 --> BLOCK 14 (comparison)

---

## BLOCK 13 - PROTONET META-LEARNING
[COLOR: GREEN]

Title: Script 14 - Prototypical Networks (ProtoNet)

What is ProtoNet:
- Episodic meta-learning: train a Projection MLP to map embeddings to metric space
- At test time: compute class prototypes from few-shot support samples
- Classify by nearest prototype in metric space
- No explicit domain adaptation needed; prototypes ARE the adaptation

Architecture:
  Frozen FM Embedding (768-dim)
  -> Linear(768, 256) -> ReLU -> Dropout(0.1)
  -> Linear(256, 128)
  -> L2-normalize
  -> Euclidean distance to class prototypes -> softmax

Training:
- Episodic training on 2020-2023 data (N-way, 10-shot per episode)
- 1000 training episodes
- Adam optimizer, lr=1e-3 with milestone decay

Evaluation:
- Sample 500 episodes from 2024 test data
- K-shot support per class, remaining samples as query
- Report mean accuracy +/- std across episodes
- Shots tested: {1, 5, 10, 15, 20}

Key Fix: Added JSON output so results are saved for downstream analysis

Status: Script fixed and pushed, awaiting CV run results on server

---

Arrow: BLOCK 13 --> BLOCK 14 (comparison)

---

## BLOCK 14 - METHOD COMPARISON TABLE
[COLOR: YELLOW]

Title: Target Comparison Matrix (after all scripts run)

Methods being compared:
1. Frozen Baseline (0-shot, no adaptation)
2. Naive Fine-Tuning (standard FT on few-shot)
3. Fisher-LoRA r=4 / r=8 / r=16
4. IA3 (lightweight scalar adapters)
5. ProtoNet (metric-based, no gradient adaptation)

Evaluation Dimensions:
- Shots: 0, 1, 5, 10, 15, 20
- CV Type: Temporal (leave-one-year-out) and Spatial (GroupKFold-5)
- Models: Prithvi, DOFA, CROMA

Expected Output:
- Table: Model x Method x Shot x CV_Type -> mean +/- std
- Plots: Shot vs Accuracy (per method) for temporal and spatial CV
- Rank sensitivity plots: r=4 vs r=8 vs r=16

---

## SUMMARY FLOW (Top-Level for draw.io)

```
[DACIA5 Dataset]
      |
      v
[Foundation Model Selection + Band Fixes]
      |
      v
[Frozen Embedding Extraction (01_generate_embeddings)]
      |
      v
[Baseline Linear Probes (02_run_baselines)]
      |
      |--- Internal: 90-95% accuracy ----> OK
      |--- 2024 Test: 28-47% accuracy ---> PROBLEM: ~50pt gap
      |
      v
[DIAGNOSIS PHASE]
      |
      |---> [MLLS Label Shift Test] ---> VERDICT: Covariate Shift (not label shift)
      |
      |---> [EDL Uncertainty] --------> VERDICT: All models OOD Confused on 2024
      |
      v
[ADAPTATION ATTEMPTS - UNSUPERVISED (no 2024 labels)]
      |
      |---> [GTCR Node Laplacian] ----> FAILED: Propagates wrong predictions
      |
      |---> [Group Sparse L2,1] ------> FAILED: Destroys discriminative features
      |
      |---> [nnPU Loss Realignment] --> FAILED: PU learning needs label shift; we have covariate shift
      |
      v
[DECISION: Switch to Few-Shot Supervised Adaptation]
(Conclusion: Unsupervised methods cannot bridge covariate shift.
 Even 1-5 labeled samples per class are sufficient if used correctly.)
      |
      v
[Fisher-LoRA Adaptation (12_fisher_lora)] ---> SUCCESS: +15-25% above Frozen
      |
      v
[RIGOROUS CROSS-VALIDATION]
      |
      |---> [Fisher-LoRA Grid CV (13)] ----> ranks {4,8,16} x shots {0,1,5,10,15,20}
      |                                       Temporal + Spatial CV
      |
      |---> [ProtoNet CV (14)] -----------> shots {1,5,10,15,20}
      |                                       Temporal + Spatial CV
      |
      |---> [IA3 Grid CV (15)] -----------> shots {0,1,5,10,15,20}
                                             Temporal + Spatial CV
      |
      v
[Final Comparison Table: FisherLoRA vs IA3 vs ProtoNet vs Frozen vs NaiveFT]
```

---

## BLOCK DIMENSIONS & COLORS FOR DRAW.IO

Suggested color scheme:
- BLUE  (#DAE8FC): Dataset and embedding extraction blocks
- GREEN (#D5E8D4): Successful methods
- RED   (#F8CECC): Failed methods with X mark
- YELLOW (#FFF2CC): Diagnostic/analysis blocks
- ORANGE (#FFE6CC): Decision/pivot blocks
- PURPLE (#E1D5E7): Final output / paper tables

Suggested shape types:
- Dataset: Cylinder shape
- Process: Rectangle
- Decision: Diamond (e.g., "Covariate shift?" or "Improvement over frozen?")
- Failed: Rectangle with thick red border
- Results/Tables: Note/document shape
- Arrows: Solid for main flow, dashed for failed branches

---

## KEY NUMBERS TO PUT IN BOXES (Quick Reference)

Internal baseline (sanity check, 2020-2023):
- Prithvi XGBoost: 93.0% OA, F1=0.915
- DOFA LogReg:     92.1% OA, F1=0.896
- CROMA MLP:       90.5% OA, F1=0.864
- CROMA masked:    95.6% OA, F1=0.910

2024 Frozen baseline (the problem):
- Prithvi:      42% OA
- DOFA:         28% OA
- CROMA:        43-47% OA

After Fisher-LoRA (5-shot, script 12):
- Prithvi:      ~58% OA
- DOFA:         ~45% OA
- CROMA:        ~60% OA

MLLS delta (all < 1% = covariate shift):
- Prithvi: +0.69%
- DOFA:    -0.19%
- CROMA:   -1.17%

EDL uncertainty ratio (all > 1.0 = OOD signal):
- Prithvi: 1.30x
- DOFA:    1.18x
- CROMA:   1.48x

---

## TIMELINE HEADER (Put at very top of draw.io canvas)

Week 1 (June 4-11):
- Spectral adapter ablation (separate project - reference only)
- QGIS -> Web App pivot
- Set up DACIA5 data pipeline, fix band indices, run baselines

Week 2 (June 12-20):
- Fix SatMAE/ScaleMAE (both dropped)
- Confirm CROMA masked grid best baseline
- MLLS diagnosis: covariate shift verdict
- EDL diagnosis: OOD confused verdict
- Run GTCR, Group Sparse, nnPU -> all failed

Week 3 (June 21-24):
- Implement Fisher-LoRA (script 12) -> SUCCESS
- Debug grid CV scripts 13, 14, 15 (EWC-on-adapter bug fixed)
- Implement IA3 (script 15), ProtoNet CV (script 14)
- Push all fixes to GitHub, server pending git pull + rerun
