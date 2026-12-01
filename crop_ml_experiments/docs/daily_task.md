# Daily Tasks & ML Experiment Tracker

This document serves as a living tracker for the ML experiments requested by Mam. Update the status as you complete each task.
Date : 23/06/2026
## Phase 1: Deep Dive into LoRA (Immediate Priority)
- [ ] **Shot Generalization**: Test the impact of available labels.
  - Test configurations: `0-shot`, `1-shot`, and `5-shot`.
- [ ] **Rank Variation**: Test how the adapter size impacts the geometry.
  - Test configurations: `rank = 4`, `rank = 8`, and `rank = 16`.
- [ ] **Target Matrices (Deferred)**:
  - Discuss with Mam whether we should apply PEFT to the Foundation Models' Q, K, V matrices or stick to the MLP projection head.

## Phase 2: Cross-Validation & Data Splits (Next)
- [ ] **Temporal Validation (Year-wise)**: Run the Phase 1 experiments on the standard 2023 -> 2024 temporal split.
- [ ] **Spatial Validation (Location-wise)**:
  - Modify data preprocessing to split data geographically (e.g., Train on Regions A/B/C, Test on Region D).
  - Verify that the models behave similarly without any spatial leakage.

## Phase 3: Meta-Learning / UI Fallback
- [ ] **ProtoNet / MAML Projection Head**:
  - Implement a Prototypical Network or MAML-based head.
  - Objective: Classify directly on embeddings without doing a heavy fine-tuning backward pass (to keep UI query times extremely fast).

## Phase 4: Documentation
- [ ] **Experiment Flowchart**:
  - Create a block diagram for the paper/Sir outlining the timeline:
    1. Baseline -> Failed (Why?)
    2. GTCR -> Failed (Why?)
    3. Group Sparsity -> Failed (Why?)
    4. nnPU -> Failed (Why?)
    5. LoRA -> Success.

## Date: 24/06/2026

### Foundation Model Integration & Auditing
- [ ] **Cross-Modal Auditing**: Run `16_cka_svcca_audit.py` to calculate CKA and SVCCA between Prithvi, CROMA, DOFA, and new models. Use this to prove redundant representations vs candidate fusion pairs.
- [ ] **New Foundation Models**: Integrate embeddings from AgriFM, AlphaEarth, and Tessera.
  - *Note: AlphaEarth (GSE) is a foundation model, not a specific dataset. Its embeddings are pre-computed on GEE.*

### Dataset Expansion Pipeline
**CRITICAL STRATEGY NOTE (The Order of Operations):**
1. **Apples-to-Apples Audit:** We must first generate the embeddings for the new models (AlphaEarth, AgriFM, Tessera) on the **DACIA5 data** specifically.
2. **The CKA Script:** Once we have those DACIA5 embeddings, we run the CKA script to compare the new models directly against DOFA/Prithvi/CROMA. 
3. **The Final Selection:** The CKA script will prove which models are redundant and which is the absolute "Winner" foundation model.
4. **Dataset Expansion:** ONLY after we are 100% satisfied with our chosen Winner model + AdaLoRA pipeline on DACIA5, *then* we move to the entirely new datasets (UP Rabi Crop, AgriFieldNet) and run the complete, proven pipeline end-to-end for the final paper!
- [ ] **Rabi Crop Dataset (UP)**:
  - Run the `rs-embed` script to fetch AlphaEarth embeddings directly from GEE using our cleaned shapefiles.
- [ ] **AgrifieldNet Dataset**:
  - Write a preprocessing script to remove overlapping polygons from the AgrifieldNet shapefiles.
  - Download embeddings for the cleaned AgrifieldNet dataset.

## Date: 25/06/2026

### Cross-Validation & Domain Adaptation Script Fixes
- [x] **Debug EWC Locking in CV Loop**: Identified that EWC was locking LoRA and IA³ adaptation parameters, preventing target adaptation.
- [x] **Update Fisher-LoRA Script**: Added `reset_lora=True` to exclude LoRA/LayerNorm from EWC. Removed dynamic Optuna from CV loops in favor of fixed hyperparameters (`lr=5e-4`, `lambda=1000`).
- [x] **Update IA³ Script**: Fixed KeyError for 0-shot evaluation, reset scale parameters `l` before target adaptation, and standardized evaluation grid with `15-shot`.
- [x] **Update ProtoNet Script**: Integrated JSON export for results.
- [x] **Server Troubleshooting**: Fixed file sync issues on remote `amgpus` server to ensure updated files with `reset_lora` were properly deployed and running in the correct directory.

### New Implementations & Infrastructure Fixes
- [x] **AdaLoRA Implementation**: Created `17_adalora_cv.py` featuring Orthogonal SVD ($P \Lambda Q$) parameterization and dynamic soft rank-pruning via L1 penalty.
- [x] **Exhaustive PEFT Benchmarking**: Generated comprehensive markdown tables detailing Temporal vs Spatial shifts for Fisher-LoRA, ProtoNet, and IA³. Concluded IA³ fails on temporal shifts.
- [x] **GEE Extraction Checkpointing & Disk Fix**: Rewrote `01_gee_shapefile_extraction.py` to save embeddings in 500-patch chunks. Rerouted output directory to `/tmp` to bypass the completely exhausted `/home` drive (4TB) on the remote server.

### Foundation Model Expansion & Pipeline V4
- [x] **Config V4 & NAS Routing**: Updated `config_v4.py` with OS-dependent NAS saving (`/home/priyanka/nas/embeddings/`) to permanently prevent server disk exhaustion, and configured exact 10-band indices for AgriFM (dropping Coastal Aerosol and Water Vapour).
- [x] **AgriFM Extraction**: Created `01_generate_embeddings_v4.py` to extract local patches natively using `rs-embed`.
- [x] **Cloud Models (AlphaEarth & Tessera)**: Created `01b_generate_precomputed_embeddings.py` to calculate geographic coordinates (Lat/Lon) from `.tif` files and query the precomputed embeddings from the cloud via `rs-embed`.
- [x] **UniverSat (Custom Bypass)**: Created `01c_generate_universat_embeddings.py` using `torch.hub.load` to bypass the `rs-embed` wrapper limitation and directly ingest 14-band fused S1/S2 tensors.
- [ ] **CKA Redundancy Audit**: Run `16_cka_svcca_audit.py` on all 9 models to identify and drop redundant models (CKA > 0.85).
- [ ] **Inference Benchmarking**: Run `18_benchmark_speed.py` to measure inference latency (ms/patch) and parameter counts for the final paper.
