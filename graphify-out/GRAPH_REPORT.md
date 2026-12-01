# Graph Report - .  (2026-08-03)

## Corpus Check
- 112 files · ~6,518,315 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1911 nodes · 3682 edges · 124 communities (101 shown, 23 thin omitted)
- Extraction: 79% EXTRACTED · 21% INFERRED · 0% AMBIGUOUS · INFERRED: 771 edges (avg confidence: 0.85)
- Token cost: 0 input · 711,169 output

## Community Hubs (Navigation)
- DISC Domain Adapt Bug Review
- Precomputed Embeddings Pipeline
- Dependencies & Temporal XAI
- File Reference Documentation
- EviPU Adaptation Script
- ML Experiments Methodology Doc
- ZeroMatch Distillation Script
- Continual Learning (EWC/BWT)
- AGU Abstract & Citations
- EviPU Results & Verdict
- Standing Notes & Paper Citations
- Problems & Design Decisions
- Datasets Documentation
- Results & Findings Summary
- OpenMatch SOCR Adaptation Script
- Embeddings Generation v3
- Next Steps & Metadata Extraction
- Optimal Transport Adaptation Script
- GSE/Tessera Leakage Analysis
- Fisher-LoRA Fine-tuning Script
- Timeline & Changelog
- Baselines Script v3
- DoRA Fine-tuning Script
- Group Sparse (GTCR) Script
- AdaLoRA Fine-tuning Script
- Uncertainty Mapping Ensemble
- Ensemble Fusion Bug Log
- DISC/DANN Domain Adapt (old)
- ProtoNet Few-Shot Script
- Fisher-DoRA Optuna Script
- Ensemble Fusion CV Script
- Project Overview Doc
- CROMA Transformer Implementation
- DISC+EDL+nnPU Script
- DoRA Champion & PEFT Bugs
- Domain Adaptation MLP (legacy)
- GTCR Laplacian Script
- Baselines Script v4
- Report Generation Script
- IA3 Fine-tuning Script
- CKA/SVCCA Audit Script
- System Architecture Doc
- EDL Uncertainty Script
- Embeddings Generation v5
- Embeddings Generation v2
- README Quick Start
- nnPU Realignment Script
- Fisher-LoRA Grid Search CV
- ProtoNet CV Script
- Baselines Script v2
- MLLS Label Shift Correction
- Dataset.md Reference
- Prithvi LoRA Finetune Script
- Misc Model Forward Fragments
- EDL/EviPU/nnPU Bug List
- DISC FiLM Architecture Detail
- LoRA Linear/MLP Module
- Web GIS Stack Decision
- Fisher-LoRA Backup Script (not_using)
- Fisher-LoRA Grid CV Backup (not_using)
- CKA/SVCCA Audit Script (old)
- Pipeline.md Reference
- Master Checklist & L2,1 Bugs
- Method Comparison Rationale
- Optimal Transport Bug List
- Foundation Model Benchmark Notes
- Baselines Script v1
- PEFT Comparison Report
- Embeddings Generation v4
- CKA/SVCCA Bugs & Citations
- DoRA CV Backup Script (not_using)
- DoRA Linear Module
- Early Pipeline & ProtoNet Results
- OpenMatch SOCR Bug List
- Embeddings Generation v1
- Spectral Adapter Ablation Design
- Model Redundancy & MLLS Rejection
- Training Loop & LR Schedulers
- CDSE Satellite Fetcher Script
- GEE Shapefile Extraction Script
- AdaLoRA/IA3/ProtoNet Verdict
- SSL Pseudo-Labeling Papers
- Temporal Shift Method Overview
- UniverSat Embeddings Script
- DISC Bugs & Centroid Oracle
- Extraction API Bug List
- PEFT Method Definitions
- DoRA MLP Forward Pass
- Dataset Pivot Decision
- Foundation Model Fusion Rationale
- NAS Path Config
- OlmoEarth Purge Decision
- Patch Stats Extraction Script
- Alternate Dataset Sources
- Dynamic World Early Stopping
- Embedding Pooling Strategies
- Prithvi+KNN Results
- ScaleMAE Results (Degenerate)
- Dropped Foundation Models
- TIF Coordinate Extraction Helper
- Concat Chunks Bug
- Torch.load Compatibility Bug
- F1 Dict Mapping Bug
- DOFA+KNN Results
- DOFA+LogReg Results
- DOFA+XGBoost Results
- Prithvi+LogReg Results
- Prithvi+XGBoost Results
- Logging Setup Helper
- AGROVOC Integration
- Fisher LoRA Concept
- Group Sparse Regularization
- GTCR Laplacian Adaptation
- Boundary Detection Problem
- Data Processing Module
- Uncertainty Map Problem
- Prithvi+CropMLP Result
- Prithvi+MLP Result
- UniverSat Foundation Model
- Patch Stats Script (dup)
- Precomputed Embeddings Script (dup)
- Inference Benchmark Script

## God Nodes (most connected - your core abstractions)
1. `CropSense AI - Codebase Explained` - 45 edges
2. `What We Are Doing - Complete Project Context` - 33 edges
3. `Comprehensive Flowchart - Crop FM Adaptation Project` - 26 edges
4. `22_zeromatch_stub_cv.py` - 25 edges
5. `My Understanding of the Complete CropSense AI ML Pipeline` - 24 edges
6. `AGU26 Abstract Research Backing` - 21 edges
7. `23 June 2026 Standing Notes` - 18 edges
8. `AI4AGRI DACIA5 Dataset` - 18 edges
9. `main()` - 17 edges
10. `DISC (Zero-Shot Domain Adaptation framework via patch-stat FiLM modulation, 10_disc_domain_adapt_cv.py)` - 16 edges

## Surprising Connections (you probably didn't know these)
- `train_torch_mlp()` --calls--> `make_loader()`  [INFERRED]
  crop_ml_experiments/not_using/02_run_baselines.py → crop_ml_experiments/not_using/12_fisher_lora_backup.py
- `train_torch_mlp()` --calls--> `make_loader()`  [INFERRED]
  crop_ml_experiments/not_using/02_run_baselines_v2.py → crop_ml_experiments/not_using/12_fisher_lora_backup.py
- `train_torch_mlp()` --calls--> `make_loader()`  [INFERRED]
  crop_ml_experiments/not_using/02_run_baselines_v3.py → crop_ml_experiments/not_using/12_fisher_lora_backup.py
- `finetune_dora()` --calls--> `make_loader()`  [INFERRED]
  crop_ml_experiments/not_using/17_dora_cv_backup.py → crop_ml_experiments/not_using/12_fisher_lora_backup.py
- `train_source()` --calls--> `make_loader()`  [INFERRED]
  crop_ml_experiments/not_using/17_dora_cv_backup.py → crop_ml_experiments/not_using/12_fisher_lora_backup.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Failed unsupervised adaptation attempts documented in the project flowchart** — crop_ml_experiments_docs_codebase_explained_gtcr, crop_ml_experiments_docs_codebase_explained_group_sparse_l21, crop_ml_experiments_docs_codebase_explained_nnpu [EXTRACTED 0.90]
- **Core 3 most-tested foundation models (Prithvi, DOFA, CROMA)** — crop_ml_experiments_docs_whatwearedoing_prithvi, crop_ml_experiments_docs_whatwearedoing_dofa, crop_ml_experiments_docs_whatwearedoing_croma [EXTRACTED 0.95]
- **All Prithvi-embedding classifier results (grid and non-grid)** — crop_ml_experiments_results_prithvi_cropmlp_report_result, crop_ml_experiments_results_prithvi_knn_k20_report_result, crop_ml_experiments_results_prithvi_knn_k5_report_result, crop_ml_experiments_results_prithvi_logisticregression_report_result, crop_ml_experiments_results_prithvi_mlp_report_result, crop_ml_experiments_results_prithvi_xgboost_report_result, crop_ml_experiments_results_prithvi_grid_knn_k20_report_result, crop_ml_experiments_results_prithvi_grid_logisticregression_report_result, crop_ml_experiments_results_prithvi_grid_xgboost_report_result [INFERRED 0.85]
- **All DOFA-embedding classifier results (grid and non-grid)** — crop_ml_experiments_results_dofa_knn_k20_report_result, crop_ml_experiments_results_dofa_logisticregression_report_result, crop_ml_experiments_results_dofa_xgboost_report_result, crop_ml_experiments_results_dofa_grid_knn_k20_report_result, crop_ml_experiments_results_dofa_grid_logisticregression_report_result, crop_ml_experiments_results_dofa_grid_xgboost_report_result [INFERRED 0.85]
- **Grid-search classifier comparison across DOFA, Prithvi, and ScaleMAE embeddings** — crop_ml_experiments_results_dofa_grid_knn_k20_report_result, crop_ml_experiments_results_dofa_grid_logisticregression_report_result, crop_ml_experiments_results_dofa_grid_xgboost_report_result, crop_ml_experiments_results_prithvi_grid_knn_k20_report_result, crop_ml_experiments_results_prithvi_grid_logisticregression_report_result, crop_ml_experiments_results_prithvi_grid_xgboost_report_result, crop_ml_experiments_results_scalemae_grid_knn_k20_report_result, crop_ml_experiments_results_scalemae_grid_logisticregression_report_result, crop_ml_experiments_results_scalemae_grid_xgboost_report_result [INFERRED 0.80]
- **PEFT Low-Rank Adaptation Variant Family (AdaLoRA, DoRA, Fisher-LoRA, IA3)** — crop_ml_experiments_results_tables_adalora_table_server_adalora, crop_ml_experiments_results_tables_dora_results_table_dora, crop_ml_experiments_results_tables_fisher_lora_full_table_fisher_lora, crop_ml_experiments_results_tables_ia3_results_table_ia3 [INFERRED 0.85]
- **Unsupervised Domain Adaptation Method Comparison (DISC, Optimal Transport, ZeroMatch)** — crop_ml_experiments_results_tables_disc_table_disc, crop_ml_experiments_results_tables_optimal_transport_optuna_optimal_transport, crop_ml_experiments_results_tables_zeromatch_table_optuna_zeromatch [INFERRED 0.80]
- **9-Model Foundation Model CKA/SVCCA Redundancy Audit** — crop_ml_experiments_results_tables_cka_svcca_audit_table_prithvi, crop_ml_experiments_results_tables_cka_svcca_audit_table_croma, crop_ml_experiments_results_tables_cka_svcca_audit_table_dofa, crop_ml_experiments_results_tables_cka_svcca_audit_table_agrifm, crop_ml_experiments_results_tables_cka_svcca_audit_table_gse, crop_ml_experiments_results_tables_cka_svcca_audit_table_tessera, crop_ml_experiments_results_tables_cka_svcca_audit_table_universat, crop_ml_experiments_results_tables_cka_svcca_audit_table_terramind [EXTRACTED 1.00]
- **Directional Fisher-DoRA Architectural Synthesis (EWC on direction, free magnitude)** — crop_ml_experiments_docs_daily_changes_fisher_lora_paradox_discovery, crop_ml_experiments_docs_daily_changes_dora, crop_ml_experiments_docs_daily_changes_fisher_dora [INFERRED 0.85]
- **Unsupervised domain-adaptation method progression: EviPU -> OpenMatch SOCR -> ZeroMatch -> Optimal Transport** — crop_ml_experiments_docs_daily_changes_evipu, crop_ml_experiments_docs_daily_changes_openmatch_socr, crop_ml_experiments_docs_daily_changes_zeromatch, crop_ml_experiments_docs_daily_changes_optimal_transport [EXTRACTED 1.00]
- **Foundation models dropped from the project (GSE, SatMAE, ScaleMAE, OlmoEarth)** — crop_ml_experiments_docs_daily_changes_gse_alphaearth, crop_ml_experiments_docs_daily_changes_satmae, crop_ml_experiments_docs_daily_changes_scalemae, crop_ml_experiments_docs_daily_changes_olmoearth [EXTRACTED 1.00]
- **Full-stack crop classification web pipeline: React/Leaflet draw polygon -> Turf.js validation -> FastAPI -> PostGIS/Qdrant storage -> srai/rs-embed embedding -> Dynamic World early-stop** — crop_ml_experiments_docs_google_doc_react, crop_ml_experiments_docs_google_doc_fastapi, crop_ml_experiments_docs_google_doc_leaflet, crop_ml_experiments_docs_google_doc_postgis, crop_ml_experiments_docs_google_doc_qdrant, crop_ml_experiments_docs_google_doc_srai, crop_ml_experiments_docs_google_doc_rs_embed, crop_ml_experiments_docs_google_doc_turf_js, crop_ml_experiments_docs_google_doc_google_dynamic_world [EXTRACTED 1.00]
- **PEFT / domain-adaptation techniques benchmarked head-to-head against 2024 temporal and spatial distribution shift** — crop_ml_experiments_docs_google_doc_fisher_lora, crop_ml_experiments_docs_google_doc_adalora, crop_ml_experiments_docs_google_doc_dora, crop_ml_experiments_docs_google_doc_ia3, crop_ml_experiments_docs_google_doc_protonet_maml, crop_ml_experiments_docs_google_doc_disc_framework, crop_ml_experiments_docs_google_doc_openmatch, crop_ml_experiments_docs_google_doc_evipu [EXTRACTED 1.00]
- **DISC zero-shot domain adaptation architecture: shift encoder, FiLM covariate/label branches, StandardMLP control, combined with EDL and nnPU** — crop_ml_experiments_docs_google_doc_disc_framework, crop_ml_experiments_docs_google_doc_disccropmlp, crop_ml_experiments_docs_google_doc_film_modulation, crop_ml_experiments_docs_google_doc_standardmlp, crop_ml_experiments_docs_google_doc_edl_evidential_deep_learning, crop_ml_experiments_docs_google_doc_nnpu [EXTRACTED 1.00]

## Communities (124 total, 23 thin omitted)

### Community 0 - "DISC Domain Adapt Bug Review"
Cohesion: 0.05
Nodes (47): Set all random seeds for reproducibility., set_seed(), ⚠️ Potential Issues Found (5 items), 🧠 Analysis & Key Findings, 🔬 Code Review: [10_disc_domain_adapt_cv.py](file:///c:/Desktop/ui_crop_clf/crop_ml_experiments/scripts/10_disc_domain_adapt_cv.py), ✅ Conceptually Correct, ✅ No Critical Bugs Affecting Result Validity, 📋 Recommended Exclusions for Google Doc (+39 more)

### Community 1 - "Precomputed Embeddings Pipeline"
Cohesion: 0.05
Nodes (44): extract_patch_coordinates(), fetch_precomputed(), main(), Fetches precomputed embeddings for the list of (lon, lat, label, year).     Retu, Returns a list of tuples: (lon, lat, label, year) for each valid .tif     patch, normalize_s1_band(), config_v4.py - Central configuration for DACIA5 crop classification…, # IMPORTANT: requires `pip install "rs-embed[terratorch]"` (+36 more)

### Community 2 - "Dependencies & Temporal XAI"
Cohesion: 0.06
Nodes (39): peft library (missing from requirements.txt), crop_ml_experiments requirements.txt, captum, geopandas, learn2learn, optuna, rasterio, scikit-learn (+31 more)

### Community 3 - "File Reference Documentation"
Cohesion: 0.05
Nodes (42): main(), process(), 03 — File Reference (Every File, A to Z), `01_gee_shapefile_extraction.py`, `01_generate_embeddings_v2.py`, `01_generate_embeddings_v3.py`, `02_alphaearth_extraction.py`, `02_run_baselines_v2.py` (+34 more)

### Community 4 - "EviPU Adaptation Script"
Cohesion: 0.08
Nodes (37): active_query_ranking(), adapt_evipu(), aggregate_results(), DISCEviPUModel, edl_loss_soft(), edl_mse_loss_hard(), evaluate_model(), global_tune_evipu_hyperparams() (+29 more)

### Community 5 - "ML Experiments Methodology Doc"
Cohesion: 0.05
Nodes (39): 04 — ML Experiments: Complete Methodology, 10. Version History of Key Scripts, 1. Overview: What We Are Doing, 2. Foundation Models (The Feature Extractors), 3. Phase 1: Baselines (LogReg / XGBoost / KNN / CropMLP), 4. Phase 2: OOD Detection (MLLS + EDL), 5. Phase 3: Unsupervised Structural Realignment (ALL FAILED), 6.1 Fisher-LoRA (12_fisher_lora.py, 13_fisher_lora_grid_cv.py) (+31 more)

### Community 6 - "ZeroMatch Distillation Script"
Cohesion: 0.09
Nodes (31): AdaptiveThreshold, aggregate_results(), build_teacher_probs(), DISCStudentModel, evaluate_student(), global_tune_zeromatch_hyperparams(), kd_loss(), LinearProbe (+23 more)

### Community 7 - "Continual Learning (EWC/BWT)"
Cohesion: 0.10
Nodes (30): compute_average_accuracy(), compute_bwt(), compute_fisher_information(), evaluate_task(), main(), MLPClassifier, print_table3(), ndarray (+22 more)

### Community 8 - "AGU Abstract & Citations"
Cohesion: 0.09
Nodes (35): agu26_abstract.tex, agu26_abstract.tex, AGU26 Abstract Research Backing, Chen & Guestrin 2016 (KDD) - XGBoost paper, Fuller et al. 2023 (NeurIPS) - CROMA paper, Gastruc et al. 2024 - UniverSat paper, Jakubik et al. 2023 - Prithvi foundation model paper, Sykas et al. 2024 - AI4AGRI DACIA5 dataset paper (+27 more)

### Community 9 - "EviPU Results & Verdict"
Cohesion: 0.09
Nodes (31): DISC Domain Adaptation, DOrA (Weight-Decomposed Low-Rank Adaptation), EVIPU (Evidential Positive-Unlabeled learning), OpenMatch, ZeroMatch, 1. Temporal Domain Shift (Leave-One-Year-Out CV), 2. Spatial Domain Shift (5-Fold GroupKFold CV), 3. Per-Fold Temporal Breakdown (Core 3 Models) (+23 more)

### Community 10 - "Standing Notes & Paper Citations"
Cohesion: 0.10
Nodes (35): 23 June 2026 Standing Notes, Hu et al. 2022 (ICLR) - LoRA paper, Kirkpatrick et al. 2017 (PNAS) - EWC paper, Kiryo et al. 2017 (NeurIPS) - nnPU paper, Liu et al. 2022 (NeurIPS) - IA3 paper, Liu et al. 2024 (ICML) - DoRA paper, Pedregosa et al. 2011 (JMLR) - scikit-learn / GroupKFold paper, Sensoy et al. 2018 (NeurIPS) - EDL paper (+27 more)

### Community 11 - "Problems & Design Decisions"
Cohesion: 0.06
Nodes (34): 07 — Problems, Decisions, and Pivots, CRITICAL: Read Before Making Changes, D01: Separate ML Experiments Folder, D02: Foundation Model as Frozen Encoder, D03: Custom Implementation Over Libraries, D04: LayerNorm + GELU Everywhere (Post June 21), D05: Per-Model NAS Subdirectory Layout (Post June 26), D06: Global vs Per-Fold Optuna Tuning (Post July 1) (+26 more)

### Community 12 - "Datasets Documentation"
Cohesion: 0.06
Nodes (33): 05 — Datasets, 1. AI4AGRI DACIA5 (Primary ML Dataset), 1. Download from Zenodo (search "AI4AGRI DACIA5"), 2. Extract to:, 2. UP Rabi Crop 2024 (Supervisor's Shapefile), 3. AgriFieldNet (Supervisor's Second Shapefile), 3. Verify structure:, 4. AlphaEarth (GSE) — Not a Traditional Dataset (+25 more)

### Community 13 - "Results & Findings Summary"
Cohesion: 0.06
Nodes (32): nnPU Realignment, 06 — Results and Findings, 10. Experiment Artifacts, 1. Summary: Where We Stand (July 2026), 2024 Test Set (Temporal Distribution Shift) — The Problem, 2. Baseline Results (Phase 1), 3. Oracle Centroid Alignment — THE KEY DISCOVERY, 4. Unsupervised Methods v1 — ALL FAILED (+24 more)

### Community 14 - "OpenMatch SOCR Adaptation Script"
Cohesion: 0.11
Nodes (27): adapt_openmatch(), AdaptiveThreshold, aggregate_results(), DISCOVAModel, evaluate_model(), global_tune_openmatch_hyperparams(), load_embeddings_filtered(), load_stats_filtered() (+19 more)

### Community 15 - "Embeddings Generation v3"
Cohesion: 0.10
Nodes (29): apply_masked_pooling(), generate_embeddings_for_model(), get_crop_name(), load_binary_mask(), load_patches(), main(), ndarray, Convert DACIA5 numeric target code to human-readable crop name. (+21 more)

### Community 16 - "Next Steps & Metadata Extraction"
Cohesion: 0.07
Nodes (28): main(), Bugs That Need To Be Fixed Later, remove_overlaps.py, get_metadata(), main(), 12b_extract_metadata.py, main(), 09 — Next Steps (+20 more)

### Community 17 - "Optimal Transport Adaptation Script"
Cohesion: 0.09
Nodes (29): Optimal Transport Domain Adaptation Explanation, Sinkhorn Optimal Transport Domain Adaptation, Oracle Centroid Alignment, aggregate_results(), ClassificationMLP, _create_ot_transport(), evaluate_model(), global_tune_ot_hyperparams() (+21 more)

### Community 18 - "GSE/Tessera Leakage Analysis"
Cohesion: 0.06
Nodes (30): 1. Check if embedding varies more with location than with crop type, 🔍 Code Review: [01_generate_embeddings_v5.py](file:///c:/Desktop/ui_crop_clf/crop_ml_experiments/01_generate_embeddings_v5.py), 🔴 GSE: Why It's Dead (κ=0.00, predicts single class), ✅ Overall Verdict: Code Is Correct, 📊 Summary: What's Wrong and What to Do, 🟡 Tessera: Why It Shows Suspiciously High Results (99.35% spatial), Compare with geographic clusters, How to Verify (+22 more)

### Community 19 - "Fisher-LoRA Fine-tuning Script"
Cohesion: 0.11
Nodes (21): compute_fisher_diagonal(), evaluate(), _find_file(), finetune(), load_embeddings_filtered(), LoRALinear, LoRAMLP, main() (+13 more)

### Community 20 - "Timeline & Changelog"
Cohesion: 0.07
Nodes (28): 08 — Timeline and Changelog, 2026-06-13 (Phases 1–5 of Web UI), 2026-06-15 — Major Pivot to DACIA5 Dataset, 2026-06-17 — ProtoNet & AlphaEarth, 2026-06-18 — v2/v3 Refinements & Master Docs, 2026-06-20 — Domain Adaptation Debugging, 2026-06-21 — GELU + LayerNorm Architecture Fixes, 2026-06-22 — The Breakthrough Day (+20 more)

### Community 21 - "Baselines Script v3"
Cohesion: 0.14
Nodes (24): compute_metric_pair(), CropMLP, load_embeddings(), log_knn_k_sweep(), log_logreg_training_curve(), main(), mask_proba(), masked_argmax_predict() (+16 more)

### Community 22 - "DoRA Fine-tuning Script"
Cohesion: 0.11
Nodes (19): aggregate_cv_results(), DoRALinear, DoRAMLP, finetune_dora(), main(), plot_grid_results(), print_master_table(), Linear layer with DoRA (Weight-Decomposed Low-Rank Adaptation). Forward:… (+11 more)

### Community 23 - "Group Sparse (GTCR) Script"
Cohesion: 0.12
Nodes (22): analyze_sparsity(), compute_l21_norm(), evaluate_model(), GTCRLoss, load_embeddings_filtered(), main(), plot_comparison(), ProjectionMLP (+14 more)

### Community 24 - "AdaLoRA Fine-tuning Script"
Cohesion: 0.12
Nodes (14): AdaLoRALinear, AdaLoRAMLP, aggregate_cv_results(), finetune_adalora(), main(), print_master_table(), R(P, Q) = ||P^T P - I||_F^2 + ||Q Q^T - I||_F^2, Soft rank pruning via L1 on Lambda (+6 more)

### Community 25 - "Uncertainty Mapping Ensemble"
Cohesion: 0.13
Nodes (19): area_under_risk_coverage(), compute_all_metrics(), EnsembleMLP, expected_calibration_error(), four_component_uncertainty(), main(), MCDropoutMLP, negative_log_likelihood() (+11 more)

### Community 26 - "Ensemble Fusion Bug Log"
Cohesion: 0.08
Nodes (25): Bug: Fragile Dependency on class_names.json, Bug: Ensemble Collapse to Single-Model Self-Distillation, Ensemble Fusion (Top-K / Weighted / SVE), Bug: Ensemble Teacher Label Misalignment, Bug: Ensemble Teacher Target-Side Row Mismatch Crash, Bug: Missing encoding=utf-8 on FileHandler (Windows crash), Bug: Noisy FreeMatch Threshold Updates (dropout active), GSE / AlphaEarth (+17 more)

### Community 27 - "DISC/DANN Domain Adapt (old)"
Cohesion: 0.13
Nodes (20): centroid_alignment(), DANNModel, eval_logreg(), GradientReversalLayer, lda_null_out(), load_embeddings_filtered(), main(), plot_embedding_shift() (+12 more)

### Community 28 - "ProtoNet Few-Shot Script"
Cohesion: 0.15
Nodes (21): compute_prototypes(), evaluate_protonet(), main(), print_summary_table(), ProjectionMLP, protonet_loss(), ndarray, Tensor (+13 more)

### Community 29 - "Fisher-DoRA Optuna Script"
Cohesion: 0.14
Nodes (15): aggregate_cv_results(), DoRALinear, DoRAMLP, finetune_dora_fisher(), main(), plot_confusion_matrix(), print_master_table(), Fine-tune a DoRAMLP with optional Fisher EWC on direction params. Args:… (+7 more)

### Community 30 - "Ensemble Fusion CV Script"
Cohesion: 0.12
Nodes (23): aggregate_cv_results(), evaluate_preds(), get_source_scores(), main(), per_class_report(), pool_fold_predictions(), print_master_table(), print_per_class_summary() (+15 more)

### Community 31 - "Project Overview Doc"
Cohesion: 0.08
Nodes (23): plot_param_vs_accuracy(), Path, points = list of (n_params, accuracy, label, marker, color), 01 — Project Overview, 1. What Is CropSense AI?, 2. Research Context, 3. The Core ML Problem, 4. Technology Stack (+15 more)

### Community 32 - "CROMA Transformer Implementation"
Cohesion: 0.14
Nodes (9): Attention, BaseTransformer, BaseTransformerCrossAttn, CrossAttention, FFN, get_2dalibi(), PretrainedCROMA, NOTE: image_resolution is not the spatial, spectral, or temporal resolution. It (+1 more)

### Community 33 - "DISC+EDL+nnPU Script"
Cohesion: 0.17
Nodes (20): adapt_nnpu(), aggregate_results(), compute_nnpu_loss(), DISCEDLModel, edl_mse_loss(), evaluate_model(), global_tune_disc_edl_hyperparams(), kl_divergence_dirichlet() (+12 more)

### Community 34 - "DoRA Champion & PEFT Bugs"
Cohesion: 0.13
Nodes (22): DoRA (Weight-Decomposed LoRA), DoRA Declared Champion PEFT Method, Elastic Weight Consolidation (EWC), Bug: Fisher-DoRA EWC Wipe Paradox (reset_dora=True), Fisher LoRA (Standard-LoRA Paradox), Fisher-LoRA Paradox Historical Discovery, Bug: Hardcoded NAS Path Override, IA3 (rank-1 activation scaling) (+14 more)

### Community 35 - "Domain Adaptation MLP (legacy)"
Cohesion: 0.15
Nodes (16): compute_ewc_penalty(), compute_fisher_information(), compute_gtcr_laplacian_penalty(), compute_l2_1_norm(), compute_nnpu_loss(), DomainAdaptationMLP, load_embeddings_filtered(), LoRALinear (+8 more)

### Community 36 - "GTCR Laplacian Script"
Cohesion: 0.15
Nodes (17): evaluate_model(), GTCRLoss, load_embeddings_filtered(), main(), plot_comparison(), ProjectionMLP, ndarray, no_grad (+9 more)

### Community 37 - "Baselines Script v4"
Cohesion: 0.16
Nodes (15): compute_metrics(), CropMLP, knn_k_sweep(), load_embeddings(), logreg_training_curve(), main(), masked_argmax_predict(), present_classes() (+7 more)

### Community 38 - "Report Generation Script"
Cohesion: 0.15
Nodes (19): generate_comparison(), generate_table2(), generate_table3(), generate_table4(), load_results(), main(), plot_baseline_bars(), plot_bwt_comparison() (+11 more)

### Community 39 - "IA3 Fine-tuning Script"
Cohesion: 0.20
Nodes (16): compute_fisher_diagonal(), evaluate(), finetune(), freeze_base_for_ia3(), IA3Linear, IA3MLP, main(), make_loader() (+8 more)

### Community 40 - "CKA/SVCCA Audit Script"
Cohesion: 0.18
Nodes (19): center_gram(), fusion_recommendation(), _inv_sqrt_eigh(), linear_cka(), load_all_embeddings(), load_model_accuracies(), main(), plot_heatmap() (+11 more)

### Community 41 - "System Architecture Doc"
Cohesion: 0.11
Nodes (18): Google Earth Engine, MLLS Label Correction, get_model_emb_dir(), Path, Returns the directory where embeddings for a specific model are stored. Each…, plot_accuracy_comparison(), Path, Grouped bar chart: raw vs MLLS-corrected accuracy per model. (+10 more)

### Community 42 - "EDL Uncertainty Script"
Cohesion: 0.19
Nodes (16): edl_mse_loss(), EDLHead, evaluate_edl(), kl_divergence_dirichlet(), main(), plot_all_models_summary(), plot_uncertainty_comparison(), ndarray (+8 more)

### Community 43 - "Embeddings Generation v5"
Cohesion: 0.20
Nodes (17): encode_labels(), load_fused_patches(), load_patches(), main(), ndarray, Load S2 (and optionally S1) patches from disk. Returns: X: np.ndarray [N, C,…, Load 14-band fused [S1_VV, S1_VH, S2_B01..B12] patches for UniverSat. S1 FIRST…, Direct DOFA path (wavelength-conditioned ViT). (+9 more)

### Community 44 - "Embeddings Generation v2"
Cohesion: 0.18
Nodes (16): apply_masked_pooling(), generate_embeddings_for_model(), get_crop_name(), load_binary_mask(), load_patches(), main(), ndarray, Convert DACIA5 numeric target code to human-readable crop name. (+8 more)

### Community 45 - "README Quick Start"
Cohesion: 0.11
Nodes (15): 0. Download DACIA5 from Zenodo → extract into data/AI4AGRI_DACIA5/, 1. Install dependencies, 2. Generate embeddings (GPU, ~10 min), 3. Run ALL experiments, 4. Generate paper-ready report, CropSense AI — ML Experiments, Current Status: Pipeline Written ✅ | Awaiting Dataset Download ⏳, Experiment Methods (+7 more)

### Community 46 - "nnPU Realignment Script"
Cohesion: 0.17
Nodes (15): adapt_nnpu(), ClassificationMLP, compute_nnpu_loss(), evaluate_model(), load_embeddings_filtered(), main(), plot_nnpu_results(), pretrain_source() (+7 more)

### Community 47 - "Fisher-LoRA Grid Search CV"
Cohesion: 0.20
Nodes (16): aggregate_cv_results(), main(), plot_confusion_matrix(), plot_grid_results(), plot_grid_results_by_rank(), print_master_table(), 13_fisher_lora_grid_cv.py ------------------------- Grid Search Cross-…, Runs the Rank & Shot grid for a single train/test split. (+8 more)

### Community 48 - "ProtoNet CV Script"
Cohesion: 0.25
Nodes (14): compute_prototypes(), evaluate_protonet(), load_embeddings_filtered(), main(), plot_grid_results(), print_master_table(), ProjectionMLP, protonet_loss() (+6 more)

### Community 49 - "Baselines Script v2"
Cohesion: 0.25
Nodes (14): CropMLP, load_embeddings(), log_knn_k_sweep(), log_logreg_training_curve(), main(), _plot_xgb_lc(), print_summary(), DataFrame (+6 more)

### Community 50 - "MLLS Label Shift Correction"
Cohesion: 0.21
Nodes (15): apply_prior_correction(), compute_source_confusion_matrix(), estimate_label_shift_weights(), load_embeddings_filtered(), main(), plot_label_shift(), print_summary(), ndarray (+7 more)

### Community 51 - "Dataset.md Reference"
Cohesion: 0.13
Nodes (11): Prithvi Foundation Model, Crop Classes, Dataset: AI4AGRI DACIA5, Directory Structure (What We Need), Sentinel-2 Band Order (12 bands), Source, Temporal Alignment ✅, We Use: Problem 1 — Crop Classification (+3 more)

### Community 52 - "Prithvi LoRA Finetune Script"
Cohesion: 0.17
Nodes (10): build_label_encoding(), DACIA5Dataset, evaluate(), evaluate_masked(), PrithviClassifier, Dataset, Returns (loss, acc, macro_f1, kappa)., Re-evaluates suppressing logits for classes absent from the 2024 test set, so… (+2 more)

### Community 53 - "Misc Model Forward Fragments"
Cohesion: 0.19
Nodes (8): Tensor, Tensor, ndarray, Tensor, Tensor, Tensor, Args: X_raw: (B, D_in) Frozen Foundation Model embeddings (used for adjacency)…, Tensor

### Community 54 - "EDL/EviPU/nnPU Bug List"
Cohesion: 0.16
Nodes (15): Bug: Blind Truncation in load_stats_filtered, Bug: Dataloader Starvation (Catastrophic Undersampling), EDL (Evidential Deep Learning), EviPU (Evidential PU Learning), Bug: EviPU Phase 2 Adaptation Bottlenecks, Bug: EviPU Mathematical Collapse & Zero-Gradient Pseudo-Labeling, Bug: Global Tune Data Leak (Optuna subset not removed from CV), nnPU (Non-negative PU Learning) (+7 more)

### Community 55 - "DISC FiLM Architecture Detail"
Cohesion: 0.13
Nodes (15): AdamW optimizer (split learning rates lr_base/lr_shift), DISC (Zero-Shot Domain Adaptation framework via patch-stat FiLM modulation, 10_disc_domain_adapt_cv.py), DISCCropMLP class (shift encoder, covariate/label branches, base classifier), FiLM (Feature-wise Linear Modulation, Gamma/Beta on frozen embedding), Geographic Identity Leakage finding (precomputed embeddings encode lat/lon, inflating spatial accuracy), GroupKFold spatial cross-validation (by patch_id, prevents field leakage), L2,1 Group Sparse Projection (Optuna-tuned, combined with GTCR), Optuna (TPE sampler + Median pruner hyperparameter tuning library) (+7 more)

### Community 56 - "LoRA Linear/MLP Module"
Cohesion: 0.15
Nodes (7): LoRALinear, LoRAMLP, Linear layer with Low-Rank Adapter (LoRA). Forward: y = (W_base + scaling * A @…, Freeze the base linear weights, keep LoRA trainable., Unfreeze everything (for pre-training phase)., Classification MLP with LoRA adapters in both projection and head layers., Freeze base weights, keep LoRA + LN trainable.

### Community 57 - "Web GIS Stack Decision"
Cohesion: 0.20
Nodes (14): Problem 3: AOI area limit + CRS (WGS84/EPSG:4326) validation, front-end and back-end, Deck.gl (GPU-powered large-scale geospatial visualization framework), FastAPI (Python backend framework), GeoLibre (cloud-native web GIS platform, MapLibre+React+Tauri, DuckDB Spatial SQL), Leaflet (interactive web map library for polygon drawing), MapLibre (MapLibre GL JS / Native, Martin, Maputnik mapping libraries), PostGIS (spatial database extension for PostgreSQL), PyQGIS (Python API for QGIS plugins) (+6 more)

### Community 58 - "Fisher-LoRA Backup Script (not_using)"
Cohesion: 0.29
Nodes (13): compute_fisher_diagonal(), evaluate(), finetune(), load_embeddings_filtered(), main(), make_loader(), plot_shot_comparison(), no_grad (+5 more)

### Community 59 - "Fisher-LoRA Grid CV Backup (not_using)"
Cohesion: 0.23
Nodes (13): aggregate_cv_results(), main(), plot_grid_results(), plot_grid_results_by_rank(), print_master_table(), Averages results across all folds., Prints the requested markdown-style table into the log., Sample n_shot per class from (X, y) and return ft_idx, eval_idx. (+5 more)

### Community 60 - "CKA/SVCCA Audit Script (old)"
Cohesion: 0.24
Nodes (13): center_gram(), fusion_recommendation(), linear_cka(), load_all_embeddings(), main(), plot_heatmap(), ndarray, Path (+5 more)

### Community 61 - "Pipeline.md Reference"
Cohesion: 0.15
Nodes (12): ProtoNet (Prototypical Networks), Configuration, Data Flow, Dependencies, Pipeline Documentation, Script 1: `01_generate_embeddings.py`, Script 2: `02_run_baselines.py` → Table 2, Script 3: `03_run_protonet.py` → Table 4 (+4 more)

### Community 62 - "Master Checklist & L2,1 Bugs"
Cohesion: 0.17
Nodes (13): Bug: AdamW Fights L2,1 Sparsity, 60% Discard Threshold, Bug: Inconsistent Train/Val Split Ratios, L2,1 Group Sparsity, Bug: lambda_l21 Regularization Too Weak, LayerNorm+GELU Dead-Neuron Fix, Bug: No Proximal Operator for L2,1 Sparsity, Bug: Train-Fit Accuracy Used for Model Selection (+5 more)

### Community 63 - "Method Comparison Rationale"
Cohesion: 0.22
Nodes (13): DISC (FiLM-based Unsupervised Domain Adaptation), Rationale: Zero-Shot Temporal Ceiling Requires Mega-Pipeline or Optimal Transport, DoRA (Weight-Decomposed Low-Rank Adaptation), Rationale: Few-Shot Supervised Adaptation Succeeds Where Unsupervised Alignment Fails, Fisher-LoRA + EWC (Supervised PEFT Domain Adaptation, full grid), Fisher-LoRA + EWC (Supervised PEFT Domain Adaptation, best-per-model subset), EviPU (DISC + Evidential Positive-Unlabeled learning), Rationale: Unsupervised Marginal Alignment Shards Semantic Class Clusters (+5 more)

### Community 64 - "Optimal Transport Bug List"
Cohesion: 0.18
Nodes (12): GTCR (Graph Temporal Consistency Regularization), Optimal Transport (Sinkhorn), Bug: Optuna max_samples ValueError on Small Splits, Bug: Optuna Test-Year Leakage, Bug: Baseline Epoch-Log CSV Silently Overwritten by OT Run, Bug: OT Coupling Ignored Class Structure, Optimal Transport Declared Failed, Bug: POT ys Shape Crash (reshape -1,1) (+4 more)

### Community 65 - "Foundation Model Benchmark Notes"
Cohesion: 0.21
Nodes (12): CropMLP (custom PyTorch MLP classifier: Linear/BN/ReLU/Dropout head), AI4AGRI DACIA5 dataset (Zenodo, 32x32 GeoTIFF patches, S1+S2 bands), DOFA (multimodal foundation model, dynamic band input), GEO-Bench (12-task Earth-monitoring foundation model benchmark), KNN classifier baseline (k=5/k=20), Logistic Regression classifier baseline, NeuCo-Bench (linear-probing benchmark for fixed-size EO embeddings), rs-embed (unified foundation-model embedding extraction API) (+4 more)

### Community 66 - "Baselines Script v1"
Cohesion: 0.32
Nodes (10): CropMLP, load_embeddings(), main(), _plot_xgb_lc(), print_summary(), DataFrame, ndarray, run_sklearn_classifier() (+2 more)

### Community 67 - "PEFT Comparison Report"
Cohesion: 0.18
Nodes (10): AdaLoRA (Adaptive LoRA), Croma Foundation Model, Domain Adaptation, 1. Modifications Made to Fisher-LoRA & Cross-Validation Pipeline, 2. Overall PEFT Comparison Table, 3. Deep-Dive Inference by Technique, AdaLoRA, Comprehensive Inference & PEFT Comparison Report (+2 more)

### Community 68 - "Embeddings Generation v4"
Cohesion: 0.35
Nodes (10): apply_masked_pooling(), generate_embeddings(), load_binary_mask(), load_patches(), main(), ndarray, Normalize rs-embed grid output to (C, H, W) without flattening., Returns (X_emb, y_aligned) where X_emb is (N, D) and y_aligned has failed… (+2 more)

### Community 69 - "CKA/SVCCA Bugs & Citations"
Cohesion: 0.18
Nodes (11): Kornblith et al. 2019 (ICML) - CKA paper, Raghu et al. 2017 (NeurIPS) - SVCCA paper, SVCCA (Singular Vector Canonical Correlation Analysis), CKA (Centered Kernel Alignment), Bug: CKA Matrix Asymmetric, SVCCA, Bug: SVCCA Cholesky Solve Direction (BUG 8), Bug: SVCCA lstsq Fallback Uses S^-1 not S^-1/2 (BUG 9) (+3 more)

### Community 70 - "DoRA CV Backup Script (not_using)"
Cohesion: 0.33
Nodes (10): aggregate_cv_results(), finetune_dora(), main(), plot_grid_results(), print_master_table(), Fine-tune a copy of model_init on (X_ft, y_ft) using DoRA. reset_dora=True: Re-…, run_cv_fold(), sample_shots() (+2 more)

### Community 71 - "DoRA Linear Module"
Cohesion: 0.20
Nodes (5): DoRALinear, Freeze the base linear weights, keep DoRA (magnitude + LoRA) trainable., Unfreeze everything (for pre-training phase)., Freeze base weights, keep DoRA (magnitude + LoRA) + LN trainable., Linear layer with DoRA (Weight-Decomposed Low-Rank Adaptation). Forward:…

### Community 72 - "Early Pipeline & ProtoNet Results"
Cohesion: 0.20
Nodes (10): docs/CHANGES.md, ProtoNet (few-shot meta-learning), protonet_results_table.md, 01_generate_embeddings.py, 02_run_baselines.py, 03_run_protonet.py, 04_run_continual.py, 05_temporal_xai.py (+2 more)

### Community 73 - "OpenMatch SOCR Bug List"
Cohesion: 0.24
Nodes (10): Bug: Asymmetric SOCR Loss (.detach() on weak view), Bug: Blind Truncation in load_embeddings_filtered (OpenMatch), FreeMatch Self-Adaptive Thresholding (SAT), Bug: Noisy Weak View & EMA Thresholds (dropout active), OpenMatch SOCR = Best Unsupervised Method, OpenMatch SOCR, Bug: Optuna Tuning Skips StandardScaler, Bug: Premature Early Stopping in Phase 2 Adaptation (+2 more)

### Community 74 - "Embeddings Generation v1"
Cohesion: 0.33
Nodes (9): generate_embeddings_for_model(), get_crop_name(), load_binary_mask(), load_patches(), main(), ndarray, Load pre-extracted 32×32 Sentinel-2 patches from the DACIA5 dataset. The CSV…, Pass all patches through a Foundation Model (via rs-embed) and extract frozen… (+1 more)

### Community 75 - "Spectral Adapter Ablation Design"
Cohesion: 0.22
Nodes (9): 5/6-stage spectral adapter ablation study design (Baseline, Per-Group Norm, GroupNorm+CrossAttn, GroupNorm+SE, Full Adapter, Modality Tags), ChannelCrossAttention (multi-head attention for inter-modality dependencies), ChannelwiseNormaliser (renamed per-channel Z-score normaliser in data_processing.py), config.py (ablation dispatch / supervised baseline toggles), Gemini (AI assistant consulted for GroupwiseNormaliser rationale), ModalityIdentityStem (per-group 3x3 conv, per-group SE, modality positional embeddings), spectral_adapter.py (Spectral Adapter module), SqueezeExcitation (gating mechanism to amplify discriminative bands) (+1 more)

### Community 76 - "Model Redundancy & MLLS Rejection"
Cohesion: 0.31
Nodes (9): AgriFM (foundation model, weak baseline but massive DISC adaptation lift), CKA (Centered Kernel Alignment) pairwise model redundancy metric, CROMA (multimodal S1+S2 co-registered foundation model, 768D/1024D), EDLHead class (rewritten to deep multi-layer network for non-linear feature untangling), MLLS (Maximum Likelihood Label Shift) correction (hypothesis rejected — proved covariate shift not label shift), Prithvi-100M (optical-only ViT foundation model, 768D), SVCCA (Singular Vector Canonical Correlation Analysis) pairwise model redundancy metric, SVD adjustment fix for embedding representation collapse before XGBoost (+1 more)

### Community 77 - "Training Loop & LR Schedulers"
Cohesion: 0.25
Nodes (9): CosineAnnealingLR scheduler, FocalLoss(gamma=2.0) (no class weights, used in pure supervised loop), _gpu_mem_str() VRAM logging helper, Learning-Rate-Schedulers.pdf, log_epoch_progress() / _validate() live Accuracy+F1 streaming, OneCycleLR scheduler, plot_learning_curves.py, trainer.py (training loop, VRAM logging, epoch progress) (+1 more)

### Community 78 - "CDSE Satellite Fetcher Script"
Cohesion: 0.33
Nodes (8): _evalscript(), fetch_sentinel2_patch(), _get_token(), ndarray, cdse_fetcher.py ─────────────── Standalone CDSE API fetcher for the ML…, Fallback synthetic data if CDSE fails or is not configured., Fetch a (C, H, W) float32 patch from CDSE for a given bounding box. Returns…, _synthetic_patch()

### Community 79 - "GEE Shapefile Extraction Script"
Cohesion: 0.39
Nodes (7): init_gee(), main(), process_single_polygon(), Explicitly initialise Google Earth Engine. ROOT CAUSE of the 'module geemap has…, Process a single shapefile row and return (embedding, label, coords) or None on…, _save_chunk(), setup_logging()

### Community 80 - "AdaLoRA/IA3/ProtoNet Verdict"
Cohesion: 0.32
Nodes (8): AdaLoRA (Orthogonal SVD adapter), Bug: AdaLoRA Inherited EWC Computation (evaluates to 0.0), AdaLoRA (Adaptive Low-Rank Adaptation), IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations), Rationale: IA3 Lacks Expressive Capacity for Extreme Covariate Shift, ProtoNet (Prototypical Networks Meta-Learning Baseline, 20-shot), ProtoNet (Prototypical Networks Meta-Learning Baseline, full 1-20 shot sweep), 16_adalora_cv.py

### Community 81 - "SSL Pseudo-Labeling Papers"
Cohesion: 0.25
Nodes (8): Curriculum Pseudo Labeling (CPL), FixMatch (pseudo-labeling + consistency regularization paper), FlexMatch (Curriculum Pseudo Labeling), FreeMatch (Self-Adaptive Thresholding + Self-Adaptive Fairness), Pseudo-Labeling & Confirmation Bias (soft labels, Mixup, min-labels-per-batch), Self-Adaptive Fairness (SAF), Self-Adaptive Thresholding (SAT, EMA-based), SimMatch (semantic + instance similarity pseudo-labeling)

### Community 82 - "Temporal Shift Method Overview"
Cohesion: 0.39
Nodes (8): Evidential Deep Learning (EDL) uncertainty diagnostic, EviPU (evidential + nnPU EMA-teacher pseudo-labeling adaptation) — failed to solve temporal shift, GSE / AlphaEarth (Google Satellite Embeddings, 64-dim annual precomputed embeddings, found 'dead'), GTCRLoss / Graph Trace Criterion Regularization (RBF+k-NN graph Laplacian trace penalty), nnPU (Non-Negative Positive-Unlabeled learning, class-wise OVA fix), OpenMatch (SOCR loss + FreeMatch adaptive threshold, open-set semi-supervised) — best unsupervised method, ProtoNet / MAML meta-learning projection head (weight-update-free classification), Temporal Distribution Shift / 2024 covariate shift problem (2020-2023 train vs 2024 test)

### Community 83 - "UniverSat Embeddings Script"
Cohesion: 0.38
Nodes (6): generate_universat_embeddings(), load_fused_patches(), main(), ndarray, Extract UniverSat embeddings in batches.      UniverSat forward pass returns [B,, Loads 14-band patches by fusing S1 (2 bands) and S2 (12 bands).      CRITICAL: B

### Community 84 - "DISC Bugs & Centroid Oracle"
Cohesion: 0.29
Nodes (7): Centroid Alignment (Oracle Upper Bound), DISC (Decoupled Inferred Shift Conditioning), Bug: DISC Array Length Misalignment, Bug: DISC Temporal Leakage & Dead Neurons (BatchNorm/ReLU), Optuna Hyperparameter Tuning, 10_disc_domain_adapt_cv.py, 10_disc_domain_adapt.py

### Community 85 - "Extraction API Bug List"
Cohesion: 0.29
Nodes (7): Bug: GEE ee_initialize Auth Failure, Bug: CROMA/OlmoEarth Model Registration Failures, Bug: Resume-Unsafe as_completed() Ordering, Bug: UniverSat API Signature Mismatch, 01_gee_shapefile_extraction.py, 01_generate_embeddings_v5.py, 01c_generate_universat_embeddings.py

### Community 86 - "PEFT Method Definitions"
Cohesion: 0.60
Nodes (6): AdaLoRA (orthogonal SVD W=P*Lambda*Q + dynamic rank pruning) — massive failure on temporal shift, DoRA (Magnitude_Scalar x Direction_Matrix decomposition, EWC on Direction only), Elastic Weight Consolidation (EWC) / Fisher Information Matrix penalty, Fisher-LoRA (LoRA + Fisher Information Matrix EWC penalty, 12_fisher_lora.py) — explosive success on temporal shift, IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations, scale vector l), LoRA (Low-Rank Adaptation, rank r in {4,8,16})

### Community 87 - "DoRA MLP Forward Pass"
Cohesion: 0.40
Nodes (4): DoRAMLP, Classification MLP with DoRA adapters in both projection and head layers., Phase 1: Train full DoRAMLP on source data (all weights unfrozen)., train_source()

### Community 88 - "Dataset Pivot Decision"
Cohesion: 0.40
Nodes (5): config.py, Pivot: AgriFieldNet to DACIA5, Planetary Computer Integration (Abandoned), AgriFieldNet Dataset, 04_generate_report.py

### Community 89 - "Foundation Model Fusion Rationale"
Cohesion: 0.40
Nodes (5): AgriFM (foundation model), CROMA (foundation model), DOFA (foundation model), Prithvi (foundation model), Rationale: Prithvi's Uniquely Orthogonal Representation Justifies Fusion

### Community 90 - "NAS Path Config"
Cohesion: 0.50
Nodes (4): config_v4.py, NAS Path Integration (config_v4), Results Directory Reorganization, 17_optimization_diagnostics.py

### Community 91 - "OlmoEarth Purge Decision"
Cohesion: 0.50
Nodes (4): Decision: Purge OlmoEarth, OlmoEarth, Bug: OlmoEarth patch_size & FSDP Crash, 01_olmoearth_extraction.py

### Community 92 - "Patch Stats Extraction Script"
Cohesion: 0.67
Nodes (3): extract_patch_stats(), main(), Given a CSV with patch names, load each TIFF and compute the channel-wise mean…

### Community 93 - "Alternate Dataset Sources"
Cohesion: 0.67
Nodes (3): AgriFieldNet dataset, Microsoft Planetary Computer STAC API, SSL4EO-S12 dataset

### Community 94 - "Dynamic World Early Stopping"
Cohesion: 0.67
Nodes (3): Google Dynamic World dataset (non-agricultural AOI filtering / early stopping), NDVI (Normalized Difference Vegetation Index) thresholding, Problem: classifying non-agricultural AOI selections without running the full pipeline

### Community 95 - "Embedding Pooling Strategies"
Cohesion: 1.00
Nodes (3): masked_grid pooling (mask-weighted mean over crop tokens), OutputSpec.grid() (rs-embed no-pooling token-grid mode), pooled global average pooling (foundation model's native pooling)

### Community 96 - "Prithvi+KNN Results"
Cohesion: 0.67
Nodes (3): Prithvi (Grid Search) + KNN (k=20) Result — RAW Acc 0.2102 / MASKED Acc 0.2151, F1 macro 0.1921 (masked, 8-class), Prithvi + KNN (k=20) Result — Acc 0.1544, F1 macro 0.1273, Kappa 0.0543, Prithvi + KNN (k=5) Result — Acc 0.1867, F1 macro 0.1415, Kappa 0.0895

### Community 97 - "ScaleMAE Results (Degenerate)"
Cohesion: 1.00
Nodes (3): ScaleMAE (Grid Search) + KNN (k=20) Result — Acc 0.1290, F1 macro 0.0286, Kappa 0.0000 (degenerate single-class prediction), ScaleMAE (Grid Search) + LogisticRegression Result — Acc 0.0704, F1 macro 0.0164, Kappa 0.0000 (degenerate single-class prediction), ScaleMAE (Grid Search) + XGBoost Result — Acc 0.0508, F1 macro 0.0121, Kappa 0.0000 (degenerate single-class prediction)

### Community 98 - "Dropped Foundation Models"
Cohesion: 0.67
Nodes (3): GSE (foundation model), TerraMind (foundation model), Tessera (foundation model)

## Ambiguous Edges - Review These
- `18_ensemble_fusion_cv.py` → `AGU26 Abstract Research Backing`  [AMBIGUOUS]
  crop_ml_experiments/docs/agu26_research_backing.md · relation: references
- `20_evipu_cv.py` → `Bug: Dataloader Starvation (Catastrophic Undersampling)`  [AMBIGUOUS]
  crop_ml_experiments/docs/daily_changes.md · relation: references
- `01_generate_embeddings_v5.py` → `Bug: UniverSat API Signature Mismatch`  [AMBIGUOUS]
  crop_ml_experiments/docs/daily_changes.md · relation: references

## Knowledge Gaps
- **502 isolated node(s):** `CropSense AI — ML Experiments`, `Current Status: Pipeline Written ✅ | Awaiting Dataset Download ⏳`, `Experiment Methods`, `Quick Start (on amgpus server)`, `0. Download DACIA5 from Zenodo → extract into data/AI4AGRI_DACIA5/` (+497 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **23 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `18_ensemble_fusion_cv.py` and `AGU26 Abstract Research Backing`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `20_evipu_cv.py` and `Bug: Dataloader Starvation (Catastrophic Undersampling)`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `01_generate_embeddings_v5.py` and `Bug: UniverSat API Signature Mismatch`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **Why does `What We Are Doing - Complete Project Context` connect `AGU Abstract & Citations` to `DISC Domain Adapt Bug Review`, `Precomputed Embeddings Pipeline`, `EviPU Adaptation Script`, `ZeroMatch Distillation Script`, `EviPU Results & Verdict`, `Standing Notes & Paper Citations`, `OpenMatch SOCR Adaptation Script`, `Optimal Transport Adaptation Script`, `Fisher-LoRA Fine-tuning Script`, `DoRA Fine-tuning Script`, `AdaLoRA Fine-tuning Script`, `Fisher-DoRA Optuna Script`, `DISC+EDL+nnPU Script`, `Baselines Script v4`, `IA3 Fine-tuning Script`, `Embeddings Generation v5`, `Fisher-LoRA Grid Search CV`, `ProtoNet CV Script`, `GEE Shapefile Extraction Script`?**
  _High betweenness centrality (0.065) - this node is a cross-community bridge._
- **Why does `AI4AGRI DACIA5 Dataset` connect `AGU Abstract & Citations` to `Standing Notes & Paper Citations`, `Dataset.md Reference`, `EDL/EviPU/nnPU Bug List`, `Dataset Pivot Decision`, `Ensemble Fusion Bug Log`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Why does `crop_ml_experiments requirements.txt` connect `Dependencies & Temporal XAI` to `Foundation Model Benchmark Notes`, `File Reference Documentation`, `README Quick Start`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **What connects `CropSense AI — ML Experiments`, `Current Status: Pipeline Written ✅ | Awaiting Dataset Download ⏳`, `Experiment Methods` to the rest of the system?**
  _502 weakly-connected nodes found - possible documentation gaps or missing edges._