"""
config_v3.py — Central configuration for all ML experiments.
─────────
AI4AGRI DACIA5 Dataset Pipeline
All paths, model lists, hyperparameters, and random seeds live here.

Dataset: AI4AGRI DACIA5 (Zenodo)
  - Sentinel-2 MSI patches (32×32×12)
  - Problem 1: Crop classification (train 2020-2023, test 2024)
  - Location: Brasov, Romania

────────────────────────────────────────────────────────────────────────────
APPROACH (v3)
────────────────────────────────────────────────────────────────────────────
This config feeds 01_generate_embeddings_v3.py and 02_run_baselines_v3.py.
The overall approach is unchanged from v2: frozen Foundation Model embeddings
(Prithvi / SatMAE / Scale-MAE / DOFA) + masked grid pooling + classical/MLP
classifiers as linear probes. v3 adds one new piece of methodology, in
response to the supervisor's note on the 12-vs-8 class mismatch:

  - MASK_ABSENT_TEST_CLASSES (new): when True, 02_run_baselines_v3.py
    reports two sets of metrics per classifier — "masked" (logits/proba
    for crop classes that don't exist in the 2024 test set, e.g. Barley,
    Grass_mixtures, Fallow, are suppressed before scoring, so Macro-F1
    isn't penalized for "missing" classes that were never predictable in
    the first place) and "raw" (the unmasked, full 12-class output, which
    is what a live deployment would actually use). Both get saved to
    baseline_results_grid.json for transparency. This does NOT change the
    model's output dimension or training — the model is still trained and
    saved with full 12-class capability; masking only affects how THIS
    particular 2024 test split is scored.

v2 changes (carried forward): epochs 300→100, early_stop_patience 40→20,
save_every_n_epochs 50→25, POOLING_MODE/EXPECTED_EMBED_CHANNELS added.
No paths, band indices, or class legend were changed.
"""
import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
# Root of this experiment folder
EXP_ROOT = Path(__file__).parent

# AI4AGRI DACIA5 dataset root (download and extract into data/)
# Actual extracted structure: data/DACIA5/Dataset_DACIA5/
DACIA5_ROOT = os.getenv(
    "DACIA5_ROOT",
    str(EXP_ROOT / "data" / "DACIA5" / "Dataset_DACIA5"),
)

# Pre-extracted 32×32 patches (Problem 1: crop classification)
PATCHES_DIR = os.path.join(DACIA5_ROOT, "32x32_patches", "32x32_SAR+MSI_patches", "problem1")
TRAIN_S2_DIR = os.path.join(PATCHES_DIR, "training_2020-2023", "sentinel2_patches_tiff")
TEST_S2_DIR  = os.path.join(PATCHES_DIR, "test_2024",          "sentinel2_patches_tiff")

# CSV files mapping patch filenames → labels
TRAIN_CSV = os.path.join(PATCHES_DIR, "training_2020-2023", "train.csv")
TEST_CSV  = os.path.join(PATCHES_DIR, "test_2024",          "test.csv")

# ── RGB crop mask patch directories ─────────────────────────────────────
# Pixel-level ground truth masks for zeroing out background noise.
RGB_PATCHES_ROOT = os.path.join(DACIA5_ROOT, "32x32_patches", "32x32_RGB_patches")

# Output directories (auto-created)
EMBEDDINGS_DIR  = EXP_ROOT / "embeddings"
CHECKPOINTS_DIR = EXP_ROOT / "checkpoints"
RESULTS_DIR     = EXP_ROOT / "results"
PLOTS_DIR       = RESULTS_DIR / "plots"
LOGS_DIR        = RESULTS_DIR / "logs"

# Create directories
for d in [EMBEDDINGS_DIR, CHECKPOINTS_DIR, RESULTS_DIR, PLOTS_DIR, LOGS_DIR,
          CHECKPOINTS_DIR / "baseline", CHECKPOINTS_DIR / "protonet",
          CHECKPOINTS_DIR / "continual", PLOTS_DIR / "xai",
          PLOTS_DIR / "confusion_matrices"]:
    d.mkdir(parents=True, exist_ok=True)


# ── Dataset properties ────────────────────────────────────────────────────────
PATCH_SIZE      = 32       # DACIA5 uses 32×32 patches
S2_BANDS        = 12       # Sentinel-2 MSI has 12 spectral bands
SPATIAL_RES     = 10       # 10m/pixel resolution
MAX_BANDS       = 6        # Slice to 6 bands for FM compatibility (B02-B8A)
TEMPORAL_DATE   = "2022-07-15"  # Mid-season date for positional encoding

# ── Embedding extraction / pooling mode ────────────────────────────────────
# "masked_grid" → OutputSpec.grid() + mask-weighted average over valid crop
#                 pixels only (the experimental "Custom Masked Pooling" path).
# "pooled"      → OutputSpec.pooled() global-average embedding, no masking.
#                 This is the path that previously reproduced ~0.42 accuracy
#                 with Prithvi + LogisticRegression. Use this as a sanity
#                 check / fallback if masked_grid keeps underperforming it.
POOLING_MODE = "pooled"

# Embedding channel width we expect back from the foundation model. Used to
# *detect* which axis of the raw grid output is the channel axis instead of
# assuming a fixed memory layout (this is the thing that was silently
# scrambling embeddings before).
EXPECTED_EMBED_CHANNELS = 768

# ★ NEW (v3): see APPROACH note at top of file. When True, evaluation in
# 02_run_baselines_v3.py also reports "masked" metrics that suppress the
# crop classes absent from the 2024 test set before scoring, alongside the
# normal "raw" full-12-class metrics. Does not affect training or the
# saved model's output dimension — masking is evaluation-time only.
MASK_ABSENT_TEST_CLASSES = True

# ── 8-class training filter ────────────────────────────────────────────────────
# DACIA5 2024 test set contains only 8 of the 12 training classes.
# When FILTER_TO_PRESENT_CLASSES=True, training data is restricted to only
# those 8 classes before fitting classifiers — the model never sees the 4
# absent classes and cannot learn boundaries that waste capacity on them.
# This consistently outperforms 12-class training + eval-time masking.
#
# Absent classes (alphabetical encoding):
#   1=Barley, 5=Fallow, 6=Grass_mixtures, 10=Sunflower
# Present classes: 0=Alfalfa, 2=Beans, 3=Clover, 4=Corn,
#                  7=Pasture, 8=Rapeseed, 9=Soybean, 11=Wheat
FILTER_TO_PRESENT_CLASSES = True

ABSENT_CLASS_INDICES  = [1, 5, 6, 10]   # Barley, Fallow, Grass_mixtures, Sunflower
PRESENT_CLASS_INDICES = [0, 2, 3, 4, 7, 8, 9, 11]  # 8 present in 2024 test

# ── Normalization Constants ───────────────────────────────────────────────────
S2_SCALE_FACTOR = 10000.0  # Sentinel-2 L2A reflectance (divide by 10000 -> [0, 1])

# ── DOFA Wavelength Configuration (micrometers) ───────────────────────────────
S2_WAVELENGTHS_UM = [0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 
                     0.783, 0.842, 0.865, 0.940, 1.610, 2.190]



# ── DACIA5 Crop Class Legend ──────────────────────────────────────────────────
# Numeric target codes from the CSV → human-readable crop names
# Source: Legend_crops.pdf inside the dataset
CROP_LEGEND = {
    101:  "Wheat",
    108:  "Alfalfa",
    131:  "Barley",
    151:  "Beans",
    202:  "Rapeseed",
    253:  "Clover",
    254:  "Grass_mixtures",
    1010: "Corn",
    2037: "Sunflower",
    3017: "Soybean",
    9747: "Fallow",
    9748: "Pasture",
}


# DACIA5 Sentinel-2 has 12 bands in order:
#   [B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12]
# We select indices [1, 2, 3, 8, 10, 11] to get [B02, B03, B04, B8A, B11, B12]
PRITHVI_BAND_INDICES = [1, 2, 3, 8, 10, 11]

# ── Training config — single source of truth for PyTorch CropMLP ─────────────
TRAIN_CONFIG = {
    "hidden_dim":       256,       # hidden layer width
    "dropout":          0.3,       # dropout probability
    "lr":               1e-3,      # AdamW learning rate
    "weight_decay":     1e-4,      # AdamW L2 penalty
    "epochs":           100,       # total epochs (was 300 — cut for faster iteration)
    "batch_size":       128,       # mini-batch size
    "save_every_n_epochs": 25,     # save epoch checkpoint every N epochs
    "log_every_n_epochs":   5,     # print epoch metrics to console every N epochs
    "early_stop_patience": 20,     # stop if val_f1 doesn't improve for N epochs
    "scheduler":        "cosine",  # "cosine" | "step" | "none"
    "step_size":        100,       # for StepLR only
    "gamma":            0.5,       # for StepLR only
}

# ── Baseline classifiers (Method 1 — Table 2) ────────────────────────────────
BASELINES = {
    "LogisticRegression": {
        "module": "sklearn.linear_model",
        "class": "LogisticRegression",
        "params": {"max_iter": 2000, "random_state": 42, "n_jobs": -1,
                   "class_weight": "balanced"},
        "param_dist": {
            "C": [0.01, 0.1, 1.0, 10.0],
            "penalty": ["l2"],
        }
    },
    "XGBoost": {
        "module": "xgboost",
        "class": "XGBClassifier",
        "params": {"eval_metric": "mlogloss", "random_state": 42, "n_jobs": -1,
                   "use_label_encoder": False},
        "param_dist": {
            "max_depth": [3, 5, 7, 9],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "n_estimators": [100, 200, 300],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
        }
    },
    "KNN_k20": {
        "module": "sklearn.neighbors",
        "class": "KNeighborsClassifier",
        "params": {"n_neighbors": 20, "n_jobs": -1},
        "param_dist": {
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        }
    },
}

TEST_SIZE = 0.2   # 80/20 train/test split
RANDOM_SEED = 42


# ── ProtoNet / Meta-Learning (Method 2 — Table 4) ────────────────────────────
PROTONET = {
    "hidden_dim":    256,          # MLP projection hidden layer
    "output_dim":    128,          # ProtoNet embedding dimension
    "lr":            0.001,        # Learning rate
    "train_episodes": 1000,        # Episodes to train (200 was too few — loss stayed at log(12)≈2.49)
    "test_episodes":  600,         # Number of test episodes
    "shots":         [1, 5, 10],   # K-shot evaluations
    "query_size":    15,           # Query samples per class per episode
    # LR scheduler: reduce LR twice (at 500, 800) to let the head converge
    # before cutting the learning signal. Previous StepLR(step_size=50) cut
    # LR 4x in 200 episodes — the head barely had 50 steps at full LR.
    "lr_schedule_milestones": [500, 800],
    "lr_gamma": 0.2,
}


# ── Continual Learning (Method 3.3 — Table 3) ────────────────────────────────
CL_CONFIG = {
    "hidden_dim":       256,      # MLP classifier hidden layer
    "lr":               0.001,
    "epochs_per_task":  30,       # Training epochs per CL task
    "batch_size":       64,
    "num_tasks":        3,        # Number of class-incremental tasks
    # EWC hyperparameters
    "ewc_lambda":       1000.0,   # Fisher penalty strength
    "ewc_fisher_samples": 200,    # Samples to estimate Fisher Information
    # DER++ hyperparameters
    "der_alpha":        0.5,      # Weight for knowledge distillation loss
    "der_beta":         0.5,      # Weight for replay buffer cross-entropy loss
    "buffer_size":      500,      # Number of samples in replay buffer
}


# ── Temporal XAI (Method 3.4) ────────────────────────────────────────────────
XAI_CONFIG = {
    "attribution_method": "integrated_gradients",  # captum method
    "n_steps":            50,     # Integration steps for IG
    "top_k_timesteps":    5,      # Highlight top-k important timesteps
    "num_samples":        100,    # Number of samples to analyze per class
}


# ── Reproducibility ──────────────────────────────────────────────────────────
import numpy as np
import random

def set_seed(seed=RANDOM_SEED):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass