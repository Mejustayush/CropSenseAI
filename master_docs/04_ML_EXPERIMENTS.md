# 04 — ML Experiments: Complete Methodology

> **For AI Agents**: This document covers every aspect of the ML research pipeline — the exact methodology, architecture of each model/approach, hyperparameters, and implementation details. Updated to reflect all methods through July 2026.

---

## 1. Overview: What We Are Doing

We are building a **research paper experiment pipeline** to validate that:

> Foundation Models used as **frozen feature extractors** + **lightweight adaptation heads** can achieve robust crop classification from satellite imagery even under **severe temporal distribution shifts**.

The pipeline has evolved through multiple phases:

```
Phase 1: Baselines          → Frozen FM → Linear Probe (LogReg/XGB/KNN/MLP)
Phase 2: OOD Detection      → MLLS + EDL → Confirm out-of-distribution on 2024
Phase 3: Unsupervised v1    → GTCR, L2,1 Sparsity, nnPU (ALL FAILED)
Phase 4: Supervised PEFT    → LoRA, DoRA, IA3, AdaLoRA, ProtoNet (DoRA BEST)
Phase 5: Unsupervised v2    → DISC (spatial success, temporal failure)
Phase 6: Advanced Unsupervised → EviPU, OT, SOCR, ZeroMatch (CURRENT WORK)
```

---

## 2. Foundation Models (The Feature Extractors)

All 11 models are used **FROZEN** — we never backpropagate into the FM backbone. Only lightweight heads/adapters are trained.

### Models Tested

| Model | ID | Embedding Dim | Input | Notes |
|-------|----|--------------|-------|-------|
| **Prithvi-100M** | `prithvi` | 768 | S2 6-band | IBM-NASA ViT, pretrained on Sentinel-2. Core model. |
| **DOFA** | `dofa` | 768 | S1+S2 flexible | Dynamic One-for-All — wavelength-conditioned |
| **CROMA** | `croma` | 768 | S1+S2 | Cross-modal attention, ALiBi positional bias |
| **AgriFM** | `agrifm` | 768 | S2 10-band | Agriculture-specific FM |
| **SatMAE** | `satmae` | 768 | S2 3-band | Temporal/spatial MAE (weak performance) |
| **ScaleMAE** | `scalemae` | 1024 | S2 | Scale-aware MAE (failed on pipeline) |
| **TerraFM** | `terrafm` | 768 | S2 | Newer FM |
| **TerraMind** | `terramind` | 768 | S2 | Newer FM |
| **GSE/AlphaEarth** | `gse` | variable | Precomputed | Google DeepMind annual embeddings |
| **Tessera** | `tessera` | variable | Precomputed | Cloud-based precomputed embeddings |
| **UniverSat** | `universat` | variable | S1+S2 14-band | Fused multi-modal via torch.hub |

### Embedding Extraction Routes (01_generate_embeddings_v5.py)

| Route | Models | Method |
|-------|--------|--------|
| Route A (cloud) | `gse`, `tessera` | Coordinate-based GEE precomputed fetch |
| Route B (torch_hub) | `universat` | Direct torch.hub load with 14-band fused input |
| Route C (dofa) | `dofa` | Direct wavelength-conditioned path |
| Route D (standard) | `prithvi`, `scalemae`, `satmae`, `croma`, `agrifm`, `terramind`, `terrafm` | rs-embed `backend="dummy"` path |
| Route E (direct) | `croma` | Direct loading via local `use_croma.py` |

### Storage Layout (NAS)

```
/home/priyanka/nas/crop_ml_experiments_extension/
    embeddings_dacia/
        prithvi/
            prithvi_train_X.npy
            prithvi_train_labels_y.npy
            ...
        dofa/ ... croma/ ... agrifm/ ... (per-model subdirectory)
    embeddings_rabi/
        gse/ ...
```

---

## 3. Phase 1: Baselines (LogReg / XGBoost / KNN / CropMLP)

### Architecture

```
Frozen FM Embedding (N × 768) → Linear Probe Classifier → Crop Class
```

### Key Results

| FM | Best Classifier | Internal Split (2020-2023) | 2024 Test Set |
|----|----------------|---------------------------|---------------|
| Prithvi | XGBoost | **93.0%** | 38.5% |
| DOFA | LogReg | **92.1%** | 28.0% |
| CROMA | - | ~90% | ~46% |
| SatMAE | - | ~40% | ~35% (poor) |

**Verdict**: Excellent in-distribution, catastrophic on temporal shift. Confirms the problem.

---

## 4. Phase 2: OOD Detection (MLLS + EDL)

### MLLS Correction (07_mlls_correction.py)
Maximum Likelihood Label Shift estimation. Confirmed that the 2024 data is genuinely out-of-distribution.

### EDL Uncertainty (08_edl_uncertainty.py)
Evidential Deep Learning calculates epistemic uncertainty. Confirmed all FMs register 2024 as OOD-Confused (high u-ratio). Required deeper MLP architecture (`--hidden-layers 512 256 128`) for Prithvi to correctly register as OOD.

---

## 5. Phase 3: Unsupervised Structural Realignment (ALL FAILED)

### GTCR (09_gtcr_laplacian.py)
- Graph Trace Criterion Regularization with RBF kernel + k-NN sparsity
- Attempted to smooth feature space to bridge domains
- **FAILED**: Actively hurt best models (CROMA -4.3%), centroids catastrophically misaligned

### L2,1 Group Sparsity (10_group_sparse.py)
- Drop shift-sensitive feature columns via L2,1 norm + proximal thresholding
- Required SGD+momentum (AdamW prevents exact zeros) + proximal group threshold
- **FAILED**: Even with Optuna tuning, didn't cross 60% threshold

### nnPU Realignment (11_nnpu_realignment.py)
- Anchor known reliable class (Corn) from source, treat 2024 as unlabeled
- Non-Negative PU learning risk
- **FAILED**: Plateaued at ~37-45%

### Kitchen Sink (09_domain_adaptation.py)
- Combined GTCR + L2,1 + nnPU + Fisher EWC simultaneously
- **ACTIVELY WORSE**: Over-constrained models, Prithvi dropped -5.1%

**Verdict**: Purely unsupervised structural adaptation is a dead end for this severity of agricultural temporal shift.

---

## 6. Phase 4: Supervised PEFT Methods

### 6.1 Fisher-LoRA (12_lora.py, 13_fisher_lora_grid_cv.py)

**Architecture**: Frozen FM → MLP with LoRA adapters → Crop prediction
- LoRA rank: 4, 8, 16 tested
- Shot counts: 0, 5, 10, 15, 20 per class
- EWC penalty: Applied but **mathematically evaluated to 0.0** (adapters excluded from FIM list)

**HISTORICAL NOTE**: The "Fisher-LoRA" results were actually **Standard LoRA**. This accidentally proved that LoRA's low-rank constraint naturally prevents catastrophic overfitting.

**Best Result**: CROMA + NaiveFT (20-shot) = **83.66% accuracy**

### 6.2 ProtoNet with CV (14_protonet_cv.py)

**Architecture**: Frozen FM → Projection MLP (768→256→128) → L2-normalize → Euclidean prototypes
- Evaluated with Leave-One-Year-Out Temporal CV + 5-Fold GroupKFold Spatial CV
- **Spatial**: Outstanding baseline (~78% CROMA)
- **Temporal**: Mathematically incapable of correcting shifts (no adaptation mechanism)

### 6.3 IA3 (15_ia3_cv.py)

**Architecture**: Multiplicative activation scaling via learned rank-1 vectors
- **COMPLETELY FAILED** on temporal shifts (~49% accuracy)
- Lacks expressive capacity for severe covariate shifts

### 6.4 AdaLoRA (16_adalora_cv.py)

**Architecture**: Orthogonal SVD parameterization (W = PΛQ) + L1 penalty on singular values
- Dynamically prunes adapter ranks during training
- Moderate results, not the best

### 6.5 DoRA — THE CHAMPION (17_dora_cv.py)

**Architecture**: Weight-Decomposed LoRA (Liu et al., 2024)
- Decomposes weights into **Magnitude** (scalar) + **Direction** (low-rank A×B matrix)
- `reset_dora=True`: Pre-trains on source, then wipes only DoRA adapters before target adaptation

**Best Results (CROMA, 20-shot, Rank 16)**:
- **Temporal**: 75.32%
- **Spatial**: 86.21%
- Strictly outperformed Fisher-LoRA on all backbones

### 6.6 Fisher-DoRA (17_fisher_dora_optuna_cv.py)

**Architecture**: DoRA + EWC penalty applied ONLY to directional adapters (lora_A, lora_B)
- Magnitude scalar is explicitly bypassed → free to stretch for affine translation
- Direction is anchored via EWC → prevents catastrophic forgetting of crop geometry
- Optuna tunes `mag_lr_multiplier`, `lambda_ewc`, and `base_lr`

### 6.7 Inference Latency (18_benchmark_speed.py)

Fisher-LoRA adapters add negligible latency: +0.58ms to +1.76ms per patch across all models.

---

## 7. Phase 5: DISC Domain Adaptation (10_disc_domain_adapt_cv.py)

### Architecture: Decoupled Inferred Shift Conditioning

```
Input Embedding (768-dim)
    │
    ├──→ Shift Encoder → FiLM Parameters (γ, β)
    │       (encodes domain-specific covariate information)
    │
    └──→ Base Classifier ──→ FiLM Modulation ──→ Crop Prediction
              (domain-invariant features)    (scale + shift)
```

**Key Design Choices**:
- LayerNorm instead of BatchNorm (prevents stale running stats on OOD data)
- GELU instead of ReLU (prevents dead neurons in FiLM generators)
- Differential learning rates: `lr_shift` (fine) for FiLM modulators, `lr_base` (coarse) for Base Classifier
- Global Optuna tuning (per-fold tuning overfits to specific source splits)

**Results**:
- **Spatial (within same year)**: PHENOMENAL — CROMA 89.04% (+5.36%), Prithvi 81.52% (+12.11%)
- **Temporal (2024 zero-shot)**: FAILED — peaked at 48.08% (CROMA)

**Verdict**: Atmospheric noise (spatial) is perfectly filtered by FiLM modulation. But phenological changes (temporal) are too severe for zero-shot covariate conditioning.

---

## 8. Phase 6: Advanced Unsupervised Methods (CURRENT WORK)

### 8.1 DISC + EDL + nnPU Mega-Pipeline (19_disc_edl_nnpu_cv.py)

**3-Stage Pipeline**:
1. **DISC**: Extract shift-invariant features
2. **EDL**: Calculate epistemic uncertainty on 2024 target data
3. **nnPU**: Selectively fine-tune using confident predictions as Positive, uncertain as Unlabeled

**Architecture Evolution**:
- Upgraded to OpenMatch OVA Architecture (8 independent binary heads)
- Each head runs independent binary nnPU loss (class k vs rest)
- **Status**: FAILED on temporal shift (Post-Adapt worse than zero-shot)

### 8.2 EviPU — Evidential PU Learning (20_evipu_cv.py)

- Replaces hard threshold pseudo-labels with **soft evidence**
- Fractional Evidence Accumulation + Vacuity Regularization
- Softplus instead of ReLU for evidence activation (prevents dead neurons)
- Every target sample contributes soft evidence weighted by posterior belief
- **Status**: TO BE TESTED

### 8.3 Optimal Transport Domain Adaptation (20_optimal_transport_cv.py)

- Computes Sinkhorn optimal transport plan between source and target feature spaces
- Directly projects source embeddings into target domain's probability density
- 5000-sample randomized subsetting to prevent OOM
- Uses `POT` (Python Optimal Transport) library
- **Status**: TO BE TESTED

### 8.4 OpenMatch SOCR (21_openmatch_socr_cv.py)

- **SOCR**: Two stochastic views via feature noise + dropout, OVA heads must agree (MSE penalty)
- **FreeMatch-style SAT**: EMA of model's per-class confidence → adaptive pseudo-label threshold
- No pseudo-labels needed for SOCR phase → prevents label noise injection
- **Status**: TO BE TESTED

### 8.5 ZeroMatch Self-Distillation (22_zeromatch_stub_cv.py)

- Trains independent linear probes on multiple FM embeddings (Prithvi, DOFA, CROMA)
- Averages softmax outputs → robust multi-model pseudo-label distribution ("Teacher")
- DISC-based "Student" distills via auxiliary KD head + FreeMatch-gated confident labels
- **Status**: TO BE TESTED

---

## 9. Cross-Cutting Concerns

### CKA/SVCCA Redundancy Audit (16_cka_svcca_audit.py)

Measures similarity between all 11 foundation models using Centered Kernel Alignment and Singular Vector Canonical Correlation Analysis. Models with CKA > 0.85 can be pruned to save computation.

### Spatial Leakage Prevention (remove_overlaps.py)

Removes spatially overlapping patches between train and test splits to prevent data leakage in GroupKFold Spatial CV.

### Cross-Validation Protocol

All methods use two CV strategies:
1. **Temporal CV**: Leave-One-Year-Out (train on 3 years, test on the 4th)
2. **Spatial CV**: 5-Fold GroupKFold (patches grouped by geographic location)

### Architectural Standards (Post June 21, 2026)

- **GELU** everywhere (ReLU causes dead neurons)
- **LayerNorm** everywhere (BatchNorm stores stale OOD statistics)
- **Differential LRs** for shift-sensitive vs. base parameters
- **Optuna** for hyperparameter tuning (TPE sampler)
- **Timestamped filenames** for logs, checkpoints, and results (DD-MM-YYYY)
- **setup_logging()** pattern instead of module-level `basicConfig`

---

## 10. Version History of Key Scripts

| Script | Current Version | Key Changes |
|--------|----------------|-------------|
| `01_generate_embeddings` | v5 | Master script for all 11 FMs, 4 routes, NAS per-model layout |
| `config` | v4 | 11 models, NAS paths, Rabi temporal config, OS-aware switching |
| `02_run_baselines` | v3 | Fair 12→8 class evaluation, mask_proba, training curves |
| `10_disc_domain_adapt_cv` | Latest | LayerNorm+GELU, differential LRs, global Optuna tuning |
| `19_disc_edl_nnpu_cv` | Latest | OpenMatch OVA architecture, 8 independent binary nnPU heads |
