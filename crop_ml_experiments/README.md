# CropSense AI — ML Experiments

Research pipeline for the **"Remote Sensing Letter"** publication.
Uses the **AI4AGRI DACIA5** dataset (Zenodo) with pre-extracted 32×32 Sentinel-2 patches.

## Current Status: Pipeline Written ✅ | Awaiting Dataset Download ⏳

All 6 scripts are written and ready to run. Waiting for the DACIA5 dataset
to finish downloading on the `amgpus` server.

## Experiment Methods

| # | Method | Script | Paper Output | Status |
|---|--------|--------|-------------|--------|
| 1 | **Baseline** — Frozen FM embeddings → LogReg / XGBoost / KNN | `02_run_baselines.py` | Table 2 | ✅ Ready |
| 2 | **Meta-Learning** — ProtoNet projection head (1/5/10-shot) | `03_run_protonet.py` | Table 4 | ✅ Ready |
| 3.3 | **Continual Learning** — Naive FT vs EWC vs DER++ | `04_run_continual.py` | Table 3 | ✅ Ready |
| 3.4 | **Temporal XAI** — Captum IntegratedGradients | `05_temporal_xai.py` | XAI Figures | ✅ Ready |

## Quick Start (on amgpus server)

```bash
# 0. Download DACIA5 from Zenodo → extract into data/AI4AGRI_DACIA5/
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate embeddings (GPU, ~10 min)
python scripts/01_generate_embeddings.py --models prithvi

# 3. Run ALL experiments
python scripts/02_run_baselines.py      # Table 2
python scripts/03_run_protonet.py       # Table 4
python scripts/04_run_continual.py      # Table 3
python scripts/05_temporal_xai.py       # XAI figures

# 4. Generate paper-ready report
python scripts/06_generate_report.py
```

## Folder Structure

```
crop_ml_experiments/
├── config.py                          # Central config (paths, hyperparams)
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
│
├── data/
│   └── AI4AGRI_DACIA5/               # Dataset (download from Zenodo)
│       └── 32x32_patches/
│           └── 32x32_SAR+MSI_patches/
│               └── problem1/          # Crop classification
│                   ├── train/
│                   │   └── sentinel2_patches_tiff/
│                   └── test/
│                       └── sentinel2_patches_tiff/
│
├── docs/
│   ├── PIPELINE.md                    # Full pipeline documentation
│   ├── CHANGES.md                     # Changelog
│   └── DATASET.md                     # Dataset details
│
├── scripts/
│   ├── 01_generate_embeddings.py      # DACIA5 patches → FM embeddings
│   ├── 02_run_baselines.py            # Method 1 — Linear Probes
│   ├── 03_run_protonet.py             # Method 2 — ProtoNet Few-Shot
│   ├── 04_run_continual.py            # Method 3.3 — DER++ / EWC
│   ├── 05_temporal_xai.py             # Method 3.4 — Captum XAI
│   └── 06_generate_report.py          # Tables 2+3+4 + all plots
│
├── embeddings/                        # Saved .npy embeddings (auto-created)
├── checkpoints/                       # Model weights (auto-created)
│   ├── baseline/                      # sklearn .pkl files
│   ├── protonet/                      # PyTorch .pt files
│   └── continual/                     # CL model states
│
└── results/                           # Metrics + plots (auto-created)
    ├── baseline_results.json
    ├── continual_results.json
    ├── protonet_results.json
    ├── xai_results.json
    ├── table2_baseline.csv            # ← Paper Table 2
    ├── table3_continual.csv           # ← Paper Table 3
    ├── table4_fewshot.csv             # ← Paper Table 4
    ├── logs/                          # Per-script log files
    └── plots/
        ├── confusion_matrices/
        └── xai/
```

## Foundation Models (via rs-embed)

| Model | Source | Embedding Dim |
|-------|--------|--------------|
| **Prithvi** | IBM-NASA | 768 |
| **SatMAE** | Stanford | 768 |
| **DOFA** | Dynamic One-for-All | 768 |
| **ScaleMAE** | Scale-aware MAE | 768 |

## Key Design Decisions

- **Custom DER++/EWC over mammoth**: We only train a tiny MLP head on frozen embeddings. mammoth is overkill.
- **Sentinel-2 only**: SAR fusion deferred to future work (FM compatibility).
- **Problem 1**: Standard crop classification (train 2020–2023, test 2024).
- **6-band selection**: Indices [1,2,3,8,10,11] from 12-band S2 for Prithvi compatibility.
