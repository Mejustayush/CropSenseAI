# Pipeline Documentation

## Overview

This pipeline implements a **decoupled ML research methodology** for crop classification
using Foundation Models (FMs) applied to remote sensing data. The goal is to validate
that FM embeddings + meta-learning heads outperform traditional linear probes, and to
study continual learning and temporal explainability.

## Data Flow

```
AI4AGRI DACIA5 Dataset (Zenodo)
    │
    │  32×32 Sentinel-2 GeoTIFF patches
    │  12 spectral bands, 10m resolution
    │  Problem 1: train 2020–2023, test 2024
    │
    ▼
┌──────────────────────────────────────┐
│  01_generate_embeddings.py           │
│  ─────────────────────────────────── │
│  • Load .tif patches from DACIA5    │
│  • Select 6 bands for Prithvi       │
│    [B02,B03,B04,B8A,B11,B12]        │
│  • Pass through frozen FM via       │
│    rs-embed (no fine-tuning!)        │
│  • Save: {model}_X.npy (N×768)      │
└──────────────┬───────────────────────┘
               │
               ▼
        embeddings/*.npy
        (frozen feature vectors)
               │
     ┌─────────┼─────────┬─────────┐
     ▼         ▼         ▼         ▼
 ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
 │ 02:    │ │ 03:    │ │ 04:    │ │ 05:    │
 │Baseline│ │ProtoNet│ │  CL    │ │  XAI   │
 │LogReg  │ │1/5/10  │ │DER++   │ │Captum  │
 │XGBoost │ │ shot   │ │EWC     │ │IntGrad │
 │KNN     │ │        │ │NaiveFT │ │        │
 └───┬────┘ └───┬────┘ └───┬────┘ └───┬────┘
     │          │          │          │
     ▼          ▼          ▼          ▼
  Table 2    Table 4    Table 3   XAI Figs
     │          │          │          │
     └──────────┴──────────┴──────────┘
                    │
                    ▼
          06_generate_report.py
          ─────────────────────
          • CSV tables for paper
          • PNG plots (bar, line, heatmap)
          • Confusion matrices
          • Cross-method comparison
```

## Script Details

### Script 1: `01_generate_embeddings.py`

**Purpose**: Load pre-extracted 32×32 patches from the DACIA5 dataset and pass them
through Foundation Models to get frozen embeddings.

**Key Logic**:
1. Scan `sentinel2_patches_tiff/` for all `.tif` files
2. Read labels from the accompanying CSV file
3. Select 6 out of 12 bands (indices [1,2,3,8,10,11]) for Prithvi compatibility
4. For each patch: pass through `rs-embed` → get 768-dim embedding
5. Save `{model}_X.npy`, `labels_y.npy`, `class_names.json`

**Input**: `data/AI4AGRI_DACIA5/32x32_patches/.../sentinel2_patches_tiff/*.tif`
**Output**: `embeddings/*.npy`

### Script 2: `02_run_baselines.py` → Table 2

**Purpose**: Train standard ML classifiers on the frozen embeddings (Method 1).

**Classifiers**: LogisticRegression (L2), XGBoost, KNN (k=20)
**Features**:
- RandomizedSearchCV hyperparameter tuning
- Class balancing via `compute_sample_weight`
- XGBoost epoch-wise loss logging + learning curve plots
- Full classification reports + confusion matrices
- Checkpoints saved as `.pkl`

**Metrics (Table 2)**: OA, Macro F1, Kappa, Per-class F1, Training time, Inference speed

### Script 3: `03_run_protonet.py` → Table 4

**Purpose**: Meta-learning with a lightweight ProtoNet projection head (Method 2).

**Architecture**:
```
Frozen FM Embedding (768-dim)
    → Linear(768, 256) → ReLU → Dropout(0.1)
    → Linear(256, 128)
    → L2-normalize
    → Euclidean distance to class prototypes
```

**Key**: We do NOT fine-tune the foundation model. Only the MLP head (~200K params)
is trained via episodic learning.

**Evaluation**: N-way K-shot with K = {1, 5, 10}, 600 test episodes with 95% CI.

### Script 4: `04_run_continual.py` → Table 3

**Purpose**: Class-incremental continual learning ablation (Method 3.3).

**Scenario**: Split N crop classes into 3 sequential tasks. Train an MLP classifier
head on each task incrementally.

**Strategies**:
1. **Naive Fine-Tuning (FT)**: No protection against forgetting
2. **EWC (Elastic Weight Consolidation)**:
   - After each task, compute diagonal Fisher Information Matrix
   - Loss = CE + (λ/2) × Σ F_i × (θ_i − θ*_i)²
3. **DER++ (Dark Experience Replay)**:
   - Maintain a fixed-size replay buffer of (x, y, logits) tuples
   - Loss = CE(current) + α×MSE(replay_logits) + β×CE(replay_labels)
   - Reservoir sampling for buffer management

**Key Metric**: BWT (Backward Transfer)
```
BWT = (1/(T-1)) × Σ_{i=1}^{T-1} (R_{T,i} - R_{i,i})
```
- Negative BWT = forgetting
- DER++ should show least forgetting (closest to 0)

**Why custom PyTorch over mammoth?**
We only train a tiny MLP head (~200K params) on frozen embeddings. mammoth is designed
for end-to-end training of full ConvNets/ViTs — massive overkill for our use case.
Custom implementation = simpler, faster, full control over BWT calculation.

### Script 5: `05_temporal_xai.py` → XAI Figures

**Purpose**: Temporal attribution for explainability (Method 3.4).

**Approach**:
1. Split each embedding into T temporal chunks (simulating timesteps)
2. Train a 1D-CNN with attention pooling on the temporal sequence
3. Apply Captum's IntegratedGradients to attribute importance to each timestep
4. Also extract the model's learned attention weights as a complementary signal

**Output**: Temporal attribution heatmaps (class × timestep) + bar charts

### Script 6: `06_generate_report.py`

**Purpose**: Compile all results into paper-ready CSV tables and publication-quality plots.

**Generates**:
- `table2_baseline.csv` — Foundation Model × Classifier grid
- `table3_continual.csv` — BWT comparison across DER++/EWC/NaiveFT
- `table4_fewshot.csv` — 1/5/10-shot accuracy with 95% CI
- Bar charts, line plots, BWT comparison plots, confusion matrices

## Configuration

All hyperparameters are centralized in `config.py`:

| Parameter | Value | Section |
|-----------|-------|---------|
| `PATCH_SIZE` | 32 | Dataset |
| `S2_BANDS` | 12 | Dataset |
| `PRITHVI_BAND_INDICES` | [1,2,3,8,10,11] | Dataset |
| `TEST_SIZE` | 0.2 | General |
| `RANDOM_SEED` | 42 | General |
| Baseline HPO | RandomizedSearchCV, 10 iters, 3-fold CV | Method 1 |
| ProtoNet | 200 train / 600 test episodes | Method 2 |
| CL tasks | 3 class-incremental tasks | Method 3.3 |
| EWC λ | 1000.0 | Method 3.3 |
| DER++ buffer | 500 samples | Method 3.3 |
| XAI timesteps | 12 | Method 3.4 |

## Dependencies

Core: `torch`, `scikit-learn`, `xgboost`, `rs-embed`
Meta-Learning: `learn2learn`
XAI: `captum`
Geospatial: `rasterio`, `geopandas`
Visualization: `matplotlib`, `seaborn`, `tabulate`
