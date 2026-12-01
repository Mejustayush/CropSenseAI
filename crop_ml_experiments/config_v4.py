"""
config_v4.py - Central configuration for DACIA5 crop classification experiments.

v4 changes over v3:
  - MODELS_CONFIG: per-model band indices, embedding dim, pooling strategy, and
    wavelengths in one place; generate_embedding_v4.py reads from here instead of
    relying on CLI flags or ad-hoc conditionals.
  - FUSED_WAVELENGTHS_UM: S1+S2 fused 14-band wavelengths (needed for DOFA on SAR+MSI).
  - EVAL_ON_TRAIN_SPLIT: when True, run_baseline_v4.py also reports cross-val accuracy
    within the 2020-2023 training years (where 60-90%+ is expected) alongside the 2024
    test metrics - useful for confirming the pipeline is extracting meaningful features
    before attributing low 2024 accuracy purely to temporal distribution shift.
  - v4.1: Added new models (terramind, terrafm, gse, tessera, universat).
  - v4.1: Per-model NAS subdirectory layout to prevent label file collisions.
  - v4.1: S1 SAR normalisation constants.
  - v4.1: RUN_ID helper (timestamp) for unique log/result filenames.

All v3 settings are carried forward unchanged.
"""
import os
import datetime
from pathlib import Path

# ── Run ID (unique timestamp for this execution) ───────────────────────────────
# Use this in log/result filenames to avoid overwriting previous runs.
# Example: RUN_ID = "20260626_143022"
RUN_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# ── Dataset Toggle (Rabi vs DACIA) ─────────────────────────────────────────────
# "dacia" = embeddings_dacia/ (European AI4AGRI patches)
# "rabi"  = embeddings_rabi/  (UP India Shapefile patches)
#
# v4.2 (2026-08-03): this flag used to be declared but never read - EMBEDDINGS_DIR
# was hardcoded to embeddings_dacia below. It is now wired up, and overridable
# from the shell so a script can be pointed at either dataset without editing
# this file:
#     ACTIVE_DATASET=rabi python 02_run_baselines_v4.py
#
# Old unconditional line kept for reference:
#ACTIVE_DATASET = "dacia"
ACTIVE_DATASET = os.getenv("ACTIVE_DATASET", "dacia").lower()
if ACTIVE_DATASET not in ("dacia", "rabi"):
    raise ValueError(f"ACTIVE_DATASET must be 'dacia' or 'rabi', got {ACTIVE_DATASET!r}")

# ── DACIA5 Paths ───────────────────────────────────────────────────────────────
EXP_ROOT    = Path(__file__).parent
DACIA5_ROOT = os.getenv(
    "DACIA5_ROOT",
    str(EXP_ROOT / "data" / "DACIA5" / "Dataset_DACIA5"),
)

PATCHES_DIR  = os.path.join(DACIA5_ROOT, "32x32_patches", "32x32_SAR+MSI_patches", "problem1")
TRAIN_S2_DIR = os.path.join(PATCHES_DIR, "training_2020-2023", "sentinel2_patches_tiff")
TEST_S2_DIR  = os.path.join(PATCHES_DIR, "test_2024",          "sentinel2_patches_tiff")
TRAIN_S1_DIR = os.path.join(PATCHES_DIR, "training_2020-2023", "sentinel1_patches_tiff")
TEST_S1_DIR  = os.path.join(PATCHES_DIR, "test_2024",          "sentinel1_patches_tiff")
TRAIN_CSV    = os.path.join(PATCHES_DIR, "training_2020-2023", "train.csv")
TEST_CSV     = os.path.join(PATCHES_DIR, "test_2024",          "test.csv")

# ── Rabi Crop (UP India) Paths ─────────────────────────────────────────────────
# Shapefile-based extraction via GEE (01_gee_shapefile_extraction.py).
# No local .tif patches — embeddings are fetched from GEE directly.
RABI_SHAPEFILE = "/home/priyanka/UP_cm/Rabi_gt_2024_cleaned.shp"

# Rabi crop season: November 2023 → March 2024 (sowing → harvest)
# IMPORTANT: Rabi spans two calendar years. For models that accept a date range
# (e.g., Prithvi, DOFA via GEE), use the full range. For models that only accept
# a year (e.g., GSE/AlphaEarth annual embeddings), use the harvest year (2024).
RABI_TEMPORAL = {
    "start":       "2023-11-01",   # sowing start
    "end":         "2024-03-31",   # harvest end
    "year":        2024,           # for annual models (GSE, Tessera)
    "peak_start":  "2024-01-01",   # peak vegetative growth start
    "peak_end":    "2024-03-15",   # peak vegetative growth end
}

# Which temporal spec each model type needs for GEE extraction:
#   "year"  → TemporalSpec.year(RABI_TEMPORAL["year"])   — AlphaEarth/GSE, Tessera
#   "range" → TemporalSpec.range(start, end)             — Prithvi, DOFA, etc.
TEMPORAL_SPEC_TYPE = {
    "gse":       "year",
    "tessera":   "year",
    "prithvi":   "range",
    "dofa":      "range",
    "agrifm":    "range",
    "terramind": "range",
    "terrafm":   "range",
    "croma":     "range",
    "universat": "range",
}

RGB_PATCHES_ROOT = os.path.join(DACIA5_ROOT, "32x32_patches", "32x32_RGB_patches")

# ── NAS / Embeddings directory (OS-aware) ─────────────────────────────────────
# On Linux server: embeddings go to the NAS mount to avoid filling /home.
# On Windows (local dev): use the local embeddings/ folder.
# v4.2 (2026-08-03): the subdirectory now follows ACTIVE_DATASET instead of being
# pinned to embeddings_dacia. Nothing moves on disk - both datasets already live
# side by side under NAS_ROOT.
DATASET_SUBDIR = {
    "dacia": "embeddings_dacia",
    "rabi":  "embeddings_rabi",
}

if os.name == 'nt':
    EMBEDDINGS_DIR  = EXP_ROOT / "embeddings"
    NAS_ROOT = None
else:
    # User requested to use local embeddings folder instead of NAS for now
    #NAS_ROOT = None
    #EMBEDDINGS_DIR = EXP_ROOT / "embeddings"
    # Use NAS directory for Linux server
    NAS_ROOT = Path("/home/priyanka/nas/crop_ml_experiments_extension")
    # Pre-v4.2 line - hardcoded to DACIA, ignored ACTIVE_DATASET:
    #EMBEDDINGS_DIR = NAS_ROOT / "embeddings_dacia"
    EMBEDDINGS_DIR = NAS_ROOT / DATASET_SUBDIR[ACTIVE_DATASET]

def get_model_emb_dir(model_id: str) -> Path:
    """
    Returns the directory where embeddings for a specific model are stored.
    Each model gets its own subdirectory to prevent label file collisions.
    e.g., /home/priyanka/nas/.../embeddings/prithvi/
    """
    d = EMBEDDINGS_DIR / model_id
    d.mkdir(parents=True, exist_ok=True)
    return d

CHECKPOINTS_DIR  = EXP_ROOT / "checkpoints"
RESULTS_DIR      = EXP_ROOT / "results"
PLOTS_DIR        = RESULTS_DIR / "plots"
LOGS_DIR         = RESULTS_DIR / "logs"
EPOCH_LOGS_DIR   = RESULTS_DIR / "epoch_logs"      # epoch-level CSV training curves
RESULTS_JSON_DIR = RESULTS_DIR / "results_json"    # experiment result JSON files

for d in [EMBEDDINGS_DIR, CHECKPOINTS_DIR, RESULTS_DIR, PLOTS_DIR, LOGS_DIR,
          EPOCH_LOGS_DIR, RESULTS_JSON_DIR,
          CHECKPOINTS_DIR / "baseline", CHECKPOINTS_DIR / "protonet",
          CHECKPOINTS_DIR / "continual", PLOTS_DIR / "xai",
          PLOTS_DIR / "confusion_matrices"]:
    d.mkdir(parents=True, exist_ok=True)


# ── Dataset ────────────────────────────────────────────────────────────────────
PATCH_SIZE    = 32
S2_BANDS      = 12
SPATIAL_RES   = 10       # 10 m/px
TEMPORAL_DATE = "2022-07-15"

# ── Per-model configuration (v4.1 EXPANDED) ───────────────────────────────────
#
# band_indices: which of the 12 S2 bands to pass to this model.
#   DACIA5 S2 band order: [B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12]
#   Prithvi was pretrained on [B02,B03,B04,B8A,B11,B12] = indices [1,2,3,8,10,11]
#   DOFA accepts any bands as long as wavelengths_um is provided.
#   None means use all 12 bands.
#
# embed_dim: expected channel dimension of the raw embedding output.
#   Used by to_chw_grid() to locate the channel axis unambiguously.
#
# pooling: how to extract the final per-patch vector.
#   "pooled"  - use OutputSpec.pooled() (global avg, stable, recommended default)
#   "direct"  - bypass rs-embed and call model internals (DOFA only)
#   "masked_grid" - grid + mask-weighted pooling (experimental, slower)
#   "cloud"   - coordinate-based cloud fetch (AlphaEarth/Tessera)
#   "torch_hub" - custom torch.hub.load bypass (UniverSat)
#
# wavelengths_um: required only for DOFA; ignored by others.
#
# route: which embedding script path to use
#   "rs_embed_standard" - standard rs-embed path with band slicing
#   "rs_embed_dofa"     - DOFA direct path (bypasses rs-embed wrapper)
#   "rs_embed_cloud"    - precomputed cloud fetch (AlphaEarth, Tessera)
#   "torch_hub"         - PyTorch Hub direct path (UniverSat)
#
MODELS_CONFIG = {
    # ── Existing Models (Prithvi, DOFA, CROMA, SatMAE, ScaleMAE, AgriFM) ──
    "prithvi": {
        "band_indices": [1, 2, 3, 8, 10, 11],
        "n_bands":      6,
        "embed_dim":    768,
        "pooling":      "pooled",
        "wavelengths_um": None,
        "route":        "rs_embed_standard",
    },
    "dofa": {
        "band_indices": None,        # all 12 S2 bands
        "n_bands":      12,
        "embed_dim":    768,
        "pooling":      "direct",
        "wavelengths_um": [0.443, 0.490, 0.560, 0.665, 0.705, 0.740,
                           0.783, 0.842, 0.865, 0.940, 1.610, 2.190],
        "route":        "rs_embed_dofa",
    },
    "croma": {
        # CROMA: Contrastive Radar-Optical Masked Autoencoders (Hall et al. 2023)
        # Optical-only encoder, ViT-Base pretrained on all 12 Sentinel-2 bands.
        "band_indices": None,        # all 12 S2 bands
        "n_bands":      12,
        "embed_dim":    768,
        "pooling":      "pooled",
        "wavelengths_um": None,
        "hf_repo":      "antofuller/CROMA",
        "hf_filename":  "CROMA_base.pt",
        "route":        "direct_croma",
    },
    "agrifm": {
        # AgriFM strictly expects 10 S2 bands: B02-B8A, B11-12 (skipping B01 and B09)
        "band_indices": [1, 2, 3, 4, 5, 6, 7, 8, 10, 11],
        "n_bands":      10,
        "embed_dim":    1024,        # measured from the store; 768 was wrong
        "pooling":      "pooled",
        "wavelengths_um": None,
        "route":        "rs_embed_standard",
        # See the note on "input_scale" under terramind. Without it, 4,215 of
        # 5,431 DACIA training patches (77.6%) collapsed to a single vector.
        "input_scale":  10000.0,
    },

    # ── New Models (TerraMind, TerraFM) ─────────────────────────
    "terramind": {
        # TerraMind (IBM/ESA) - 12-band S2 only via rs-embed
        # IMPORTANT: requires `pip install "rs-embed[terratorch]"`
        # Input: 12-band S2 (raw DN values, normalised internally by z-score)
        "band_indices": None,        # all 12 S2 bands
        "n_bands":      12,
        "embed_dim":    384,         # TerraMind-1.0-small returns 384, not 768
        "pooling":      "pooled",
        "wavelengths_um": None,
        "route":        "rs_embed_standard",

        # input_scale (added 2026-08-09, after diagnosing the collapse below)
        # -----------------------------------------------------------------
        # `load_patches` returns reflectance in [0,1] because it applies
        # `patch / S2_SCALE_FACTOR`. TerraMind and AgriFM standardise for RAW
        # DN in the thousands, so a [0,1] input is crushed to near-zero and
        # quantises to ONE token sequence: 1,403 of 5,431 DACIA training rows
        # (25.8%) came out as a single identical 384-dim vector spanning 98
        # centroids, all 4 years and 10 different labels.
        # Measured on 40 patches from the largest collapsed group:
        #     input as-is [0,1]  -> 1  distinct embedding
        #     input x 10000 (DN) -> 40 distinct embeddings
        # The source patches were already 40/40 distinct, so the data was never
        # the problem. Multiplying by 10000 exactly undoes the loader's own
        # division, restoring the DN the GeoTIFF actually stores.
        # Models whose stores are 100% distinct (prithvi, croma, dofa) tolerate
        # [0,1] and must NOT be given this key.
        "input_scale":  10000.0,
    },
    "terrafm": {
        # TerraFM (MBZUAI) - 12-band S2 or 2-band S1 (separate modalities)
        # NOTE: rs-embed passes S2 and S1 as SEPARATE modality calls, not fused.
        # We use the S2 modality here (12 bands, normalised to [0,1]).
        "band_indices": None,        # all 12 S2 bands
        "n_bands":      12,
        "embed_dim":    768,
        "pooling":      "pooled",
        "wavelengths_um": None,
        "route":        "rs_embed_standard",
    },


    # ── Cloud-Fetched Models (AlphaEarth/GSE, Tessera) ─────────────────────
    "gse": {
        # AlphaEarth (Google DeepMind) - annual precomputed embeddings via GEE
        # Use model ID "gse" (canonical); "gse_annual" is a legacy alias.
        # Input: Lat/Lon centroid + year → fetches from Google's annual embedding layer
        # Output: 64-dimensional annual embedding
        "band_indices": None,        # N/A - no local pixel input
        "n_bands":      0,
        "embed_dim":    64,
        "pooling":      "cloud",
        "wavelengths_um": None,
        "route":        "rs_embed_cloud",
    },
    "tessera": {
        # TESSERA (Cambridge) - dense temporal S1/S2 precomputed embeddings via GEE
        # Input: Lat/Lon centroid + year → fetches from cloud
        # Output: 128-dimensional embedding
        "band_indices": None,        # N/A - no local pixel input
        "n_bands":      0,
        "embed_dim":    128,
        "pooling":      "cloud",
        "wavelengths_um": None,
        "route":        "rs_embed_cloud",
    },

    # ── Custom PyTorch Hub Model (UniverSat) ────────────────────────────────
    "universat": {
        # UniverSat (gastruc/UniverSat) - universal patch encoder via torch.hub
        # Input: 14-band FUSED tensor [S1(2) + S2(12)] in S1-first order.
        # IMPORTANT: band order must match FUSED_WAVELENGTHS_UM: S1 VV, VH FIRST then S2.
        # hub_name: "universat_b" (confirmed from gastruc/UniverSat repo Quick Start)
        "band_indices": None,        # 14-band fused handled by 01c script
        "n_bands":      14,
        "embed_dim":    768,
        "pooling":      "torch_hub",
        "wavelengths_um": None,      # uses FUSED_WAVELENGTHS_UM at inference time
        "hub_repo":     "gastruc/UniverSat",
        "hub_name":     "from_pretrained",   # Updated: repo changed from universat_b to from_pretrained
        "route":        "torch_hub",
    },
}

# Legacy aliases for backward compatibility with old model names
MODEL_ID_ALIASES = {
    "gse_annual": "gse",       # old ID used in 01b script
    "alphaearth": "gse",       # common name
}

def resolve_model_id(model_id: str) -> str:
    """Resolve legacy or alias model IDs to their canonical config key."""
    return MODEL_ID_ALIASES.get(model_id.lower(), model_id.lower())

# Fallback for any model not in MODELS_CONFIG: use all 12 bands, assume 768-dim.
DEFAULT_EMBED_DIM    = 768
DEFAULT_BAND_INDICES = None   # all 12 bands

# Legacy aliases kept for v3 compatibility
PRITHVI_BAND_INDICES    = MODELS_CONFIG["prithvi"]["band_indices"]
EXPECTED_EMBED_CHANNELS = MODELS_CONFIG["prithvi"]["embed_dim"]
POOLING_MODE            = "pooled"

# ── Wavelengths ────────────────────────────────────────────────────────────────
# 12-band S2 wavelengths (used when all bands are passed to DOFA)
S2_WAVELENGTHS_UM = [0.443, 0.490, 0.560, 0.665, 0.705, 0.740,
                     0.783, 0.842, 0.865, 0.940, 1.610, 2.190]

# 14-band S1+S2 fused wavelengths for UniverSat and DOFA-fused mode.
# CRITICAL ORDER: S1 bands (VV, VH) FIRST, then 12 S2 bands.
# This matches the concatenation order in 01c script: [patch_s1, patch_s2].
FUSED_WAVELENGTHS_UM = [0.056, 0.056,                               # S1 VV, VH (C-band ~5.4 GHz)
                        0.443, 0.490, 0.560, 0.665, 0.705, 0.740,  # S2 B01-B07
                        0.783, 0.842, 0.865, 0.940, 1.610, 2.190]  # S2 B08-B12

# ── Normalisation ──────────────────────────────────────────────────────────────
S2_SCALE_FACTOR = 10000.0   # L2A reflectance DN -> [0, 1]

# S1 SAR normalisation constants for UniverSat (linear power scale to ~[0,1])
# These are approximate global stats for C-band SAR backscatter in linear scale.
# TerraFM has its own internal normalisation; only used for UniverSat.
S1_VV_MEAN  = 0.04
S1_VV_STD   = 0.06
S1_VH_MEAN  = 0.01
S1_VH_STD   = 0.02

def normalize_s1_band(arr_chw: "np.ndarray") -> "np.ndarray":
    """
    Normalize 2-band S1 array [VV, VH] (linear power) to ~[0, 1] range.
    Clips negative values (which shouldn't exist in linear power but may arise
    from float conversion artefacts) and applies log10 scaling.
    Works in-place on a copy.
    """
    import numpy as np
    out = arr_chw.astype(np.float32).copy()
    out = np.clip(out, 1e-9, None)           # avoid log(0)
    out = 10.0 * np.log10(out)              # convert to dB
    # Normalise dB: VV typically [-25, 0] dB, VH typically [-35, -5] dB
    out[0] = (out[0] - (-18.0)) / 12.0     # VV: centre at -18 dB, scale by ±12
    out[1] = (out[1] - (-25.0)) / 12.0     # VH: centre at -25 dB, scale by ±12
    out = np.clip(out, -3.0, 3.0)          # clip extreme values
    return out

# ── Class legend ───────────────────────────────────────────────────────────────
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

# ── 8-class filter (train on same classes as test) ────────────────────────────
# DACIA ONLY. The 2024 test set contains only 8 of the 12 training classes.
# Absent: Barley(1), Fallow(5), Grass_mixtures(6), Sunflower(10)
# Rabi has no train/test class mismatch (single season, folds cut by CV), so this
# filter does not apply there - see RABI_* below for the rabi equivalent.
FILTER_TO_PRESENT_CLASSES = True
MASK_ABSENT_TEST_CLASSES  = True
ABSENT_CLASS_INDICES      = [1, 5, 6, 10]
PRESENT_CLASS_INDICES     = [0, 2, 3, 4, 7, 8, 9, 11]

# ── Rabi dataset specifics (v4.2, 2026-08-03) ─────────────────────────────────
#
# TEMPORAL CV IS NOT AVAILABLE ON RABI.
# Rabi covers one season only (Nov 2023 - Mar 2024). There is no second year to
# hold out, so leave-one-year-out CV cannot run. Spatial GroupKFold on the
# lon/lat centroids is the only protocol. Any script that assumes a `years`
# vector must skip its temporal branch when ACTIVE_DATASET == "rabi".
RABI_HAS_TEMPORAL_SPLIT = False

# Class filter. The ground truth has 45 classes with an extreme tail: Wheat
# 13,588 and Mustard 5,381 against 30-odd classes under 100 samples, several
# with 1-3. Classes below the threshold cannot appear in every CV fold, which
# breaks stratification and makes per-class metrics meaningless.
# >=100 keeps 10 classes and 23,831 of 24,501 rows (97.3%).
# Counts re-verified after each change to the aligned roster. The index shrinks
# as models join, because the core is the intersection of every model's coverage:
#   6 models  -> 24,582   (pre 2026-08-04)
#   8 models  -> 24,501   (croma, universat joined; cost 2 rows)
#   9 models  -> 24,501   (tessera joined 2026-08-10; cost 79 rows)
# Any figure quoted from an older roster is stale by construction.
RABI_MIN_SAMPLES_PER_CLASS = 100
RABI_FILTER_RARE_CLASSES   = True

# Class indices surviving the >=100 filter, as indexed by embeddings_rabi/class_names.json.
# Wheat 13588, Mustard 5381, Sugarcane 2326, Potato 1151, Pea 480,
# Pigeon pea 381, Chickpea/Lentil 231, Vegetable 137, Mango Orchard 129, Fallow 104.
RABI_PRESENT_CLASS_INDICES = [10, 15, 23, 24, 29, 30, 32, 34, 38, 42]

# Models in the aligned Rabi index as of 2026-08-10, all 9 verified at
# (24,501, d) with an identical label vector and coordinate order.
# satmae and scalemae were removed on 2026-08-10: they were in neither roster
# (the aligned index never included them, and DACIA excludes them as degenerate),
# so their embeddings were deleted to reclaim disk.
RABI_AVAILABLE_MODELS = ["agrifm", "croma", "dofa", "gse", "prithvi",
                         "terrafm", "terramind", "tessera", "universat"]
RABI_PENDING_MODELS   = []

# GSE returns non-finite embeddings for 3,698 of the 24,501 aligned rabi samples
# (15.1%) where AlphaEarth has no annual coverage. Those rows are fully NaN, not
# partially so. Excluded by default so a single NaN-bearing model does not cost
# the other eight 15% of their data; metadata_index_all_clean.npy restricts to
# rows finite in every model (20,803) for runs that need GSE. Verified 2026-08-10
# on the 9-model index: 24,501 - 3,698 = 20,803 exactly, i.e. GSE remains the
# only source of non-finite rows.
RABI_DEFAULT_MODELS = [m for m in RABI_AVAILABLE_MODELS if m != "gse"]

# Aligned-index artefacts written by build_aligned_index.py, relative to EMBEDDINGS_DIR.
# {model}_train_* is the ALIGNED view: identical length, sample order and label
# vector across every model. {model}_full_* holds the unaligned per-model rows.
RABI_META_COORDS     = "metadata_coords_lonlat.npy"
RABI_META_LABELS     = "metadata_labels_y.npy"
RABI_META_LABELS_RAW = "metadata_labels_raw.npy"
RABI_META_CLEAN_IDX  = "metadata_index_all_clean.npy"
RABI_META_MANIFEST   = "metadata_rabi_aligned.json"

# ── v4 NEW: cross-validate within training years ───────────────────────────────
EVAL_ON_TRAIN_SPLIT = True

# ── MLP training ───────────────────────────────────────────────────────────────
TRAIN_CONFIG = {
    "hidden_dim":          256,
    "dropout":             0.3,
    "lr":                  1e-3,
    "weight_decay":        1e-4,
    "epochs":              100,
    "batch_size":          128,
    "save_every_n_epochs": 25,
    "log_every_n_epochs":  5,
    "early_stop_patience": 20,
    "scheduler":           "cosine",
    "step_size":           100,
    "gamma":               0.5,
}

# ── Sklearn baseline classifiers ───────────────────────────────────────────────
BASELINES = {
    "LogisticRegression": {
        "module": "sklearn.linear_model",
        "class":  "LogisticRegression",
        "params": {"max_iter": 2000, "random_state": 42, "n_jobs": -1,
                   "class_weight": "balanced"},
        "param_dist": {
            "C":       [0.01, 0.1, 1.0, 10.0],
            "penalty": ["l2"],
        },
    },
    "XGBoost": {
        "module": "xgboost",
        "class":  "XGBClassifier",
        "params": {"eval_metric": "mlogloss", "random_state": 42, "n_jobs": -1,
                   "use_label_encoder": False},
        "param_dist": {
            "max_depth":        [3, 5, 7, 9],
            "learning_rate":    [0.01, 0.05, 0.1, 0.2],
            "n_estimators":     [100, 200, 300],
            "subsample":        [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
        },
    },
    "KNN_k20": {
        "module": "sklearn.neighbors",
        "class":  "KNeighborsClassifier",
        "params": {"n_neighbors": 20, "n_jobs": -1},
        "param_dist": {
            "weights": ["uniform", "distance"],
            "p":       [1, 2],
        },
    },
}

TEST_SIZE   = 0.2
RANDOM_SEED = 42

# ── ProtoNet ───────────────────────────────────────────────────────────────────
PROTONET = {
    "hidden_dim":              256,
    "output_dim":              128,
    "lr":                      0.001,
    "train_episodes":          1000,
    "test_episodes":           600,
    "shots":                   [1, 5, 10],
    "query_size":              15,
    "lr_schedule_milestones":  [500, 800],
    "lr_gamma":                0.2,
}

# ── Continual Learning ─────────────────────────────────────────────────────────
CL_CONFIG = {
    "hidden_dim":           256,
    "lr":                   0.001,
    "epochs_per_task":      30,
    "batch_size":           64,
    "num_tasks":            3,
    "ewc_lambda":           1000.0,
    "ewc_fisher_samples":   200,
    "der_alpha":            0.5,
    "der_beta":             0.5,
    "buffer_size":          500,
}

# ── XAI ────────────────────────────────────────────────────────────────────────
XAI_CONFIG = {
    "attribution_method": "integrated_gradients",
    "n_steps":            50,
    "top_k_timesteps":    5,
    "num_samples":        100,
}

# ── Reproducibility ────────────────────────────────────────────────────────────
import numpy as np
import random

def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    except ImportError:
        pass
