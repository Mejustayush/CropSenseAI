# 08 — Timeline and Changelog

> **For AI Agents**: This is the day-by-day progress log. Use this to understand the exact sequence of events and decisions. For detailed daily changes, see `crop_ml_experiments/docs/daily_changes.md`.

---

## 2026-06-13 (Phases 1–5 of Web UI)

### Phase 1: FastAPI Backend
- Built FastAPI skeleton with `POST /predict` and `GET /health` endpoints
- Created `config.py`, `spatial_utils.py`, `satellite_fetcher.py`, `pipeline.py`

### Phase 2: React Frontend
- React 18 + Vite project setup, Leaflet map, polygon drawing, Turf.js validation

### Phase 3: Dashboard & Visualization
- Prediction cards, Recharts probability/similarity charts, pipeline metadata table

### Phase 4: Documentation
- `docs/PROJECT_OVERVIEW.md`, `ARCHITECTURE.md`, `PHASE_LOG.md`, `API_REFERENCE.md`

### Phase 5: Dynamic World Early Stopping ★
- `dynamic_world.py` — GEE land cover classification for early stopping before GPU processing

---

## 2026-06-15 — Major Pivot to DACIA5 Dataset

- **Morning**: Created initial ML pipeline (scripts 01-04) for AgriFieldNet shapefile
- **Afternoon**: Attempted Planetary Computer integration (abandoned per supervisor)
- **Evening**: UP Rabi NAS data lost → **Pivoted to AI4AGRI DACIA5** dataset
  - Rewrote config.py, 01_generate_embeddings.py for DACIA5 32×32 patches
  - Created scripts: 04_run_continual.py, 05_temporal_xai.py, 06_generate_report.py

---

## 2026-06-17 — ProtoNet & AlphaEarth

- Generated Prithvi embeddings for DACIA5 (6,454 × 768-dim)
- Ran ProtoNet (1-shot: 22.3%, 5-shot: 29.4%, 10-shot: 28.0%)
- Started AlphaEarth/GSE integration (50-sample test successful, full run started)
- Created LoRA fine-tuning script (03_finetune_prithvi_lora.py)

---

## 2026-06-18 — v2/v3 Refinements & Master Docs

- v2 embedding script: `to_chw_grid()` fix for spatial axis detection
- v3 baselines: `mask_proba()` for fair 12→8 class evaluation
- Multi-model baseline run (Prithvi, DOFA, ScaleMAE)
- Created `master_docs/` folder with initial documentation

---

## 2026-06-20 — Domain Adaptation Debugging

- Fixed Prithvi EDL "Confidently Wrong" false positive (deeper MLP needed)
- Fixed inconsistent train/val splits across scripts
- Added GTCR centroid clustering (per Mam's request)
- Added 60% discard threshold + Macro F1 metrics

---

## 2026-06-21 — GELU + LayerNorm Architecture Fixes

- Discovered ReLU dead neuron problem → switched to GELU everywhere
- Discovered BatchNorm stale stats problem → switched to LayerNorm everywhere
- Improved internal cluster separation (+3-7% across models)
- GTCR still failed 60% threshold despite fixes

---

## 2026-06-22 — The Breakthrough Day

### Unsupervised Failures
- L2,1 Group Sparsity: fixed AdamW→SGD, proximal thresholding. Still failed.
- GTCR Centroids: catastrophically misaligned. Removed from pipeline.

### Oracle Centroid Alignment — MAJOR DISCOVERY
- **CROMA: 46% → 85.5%** (+39.1%). Proved temporal shift is a pure affine translation.

### Unsupervised Kitchen Sink/nnPU — FAILED
- Combined all techniques → actively worse. Over-constrained models.

### Few-Shot Fisher-LoRA — SUCCESS ★
- CROMA + 20-shot LoRA: **83.66%** accuracy. Passed 60% threshold.

---

## 2026-06-23 — Spatial CV & Advanced PEFT

- Fisher-LoRA Grid Search with Optuna optimization (13_fisher_lora_grid_cv.py)
- Spatial Cross-Validation via GroupKFold with geographic centroids
- ProtoNet with rigorous Spatial CV (14_protonet_cv.py)
- IA3 Rank Adaptation (15_ia3_cv.py) — later shown to fail on temporal

---

## 2026-06-24 — PEFT Validation

- Comprehensive domain adaptation evaluation tables
- ProtoNet: 78% spatial, failed temporal
- IA3: completely failed temporal
- Fisher-LoRA: +29% temporal jumps → definitively proved supervised PEFT is needed
- AdaLoRA (16_adalora_cv.py): SVD-based rank pruning implemented

---

## 2026-06-25 — CV Accuracy Fixes & EWC Bug

- Fixed EWC locking issue: excluded adapters from EWC penalty
- Fixed CV accuracy degradation from overfitting lambda values
- Deployed fixes to server

---

## 2026-06-26 — Embedding Pipeline v5 (11-Model Expansion)

- config_v4.py v4.1: Added 6 new models (TerraFM, TerraMind, GSE, Tessera, UniverSat)
- 01_generate_embeddings_v5.py: Master script with 4 routes (cloud/torch_hub/dofa/standard)
- Per-model NAS subdirectory layout to prevent label collisions
- Bug fixes: 01b, 01c, 16_cka_svcca_audit.py (CKA asymmetry, SVD instability)
- NAS directory convention established

---

## 2026-06-27 — Inference Benchmarking & CROMA/OlmoEarth Routes

- Benchmark script (18_benchmark_speed.py): DOFA and CROMA wrappers, latency measured
- CROMA bypass via local `use_croma.py` (bypasses rs-embed registry)
- OlmoEarth standalone extraction script (separate conda env)
- Parallelized cloud embedding fetch (ThreadPoolExecutor, ordered results)
- Master results table compiled for paper

---

## 2026-06-29 — Code Audit & DoRA Implementation

- 4 critical bug fixes (01_olmoearth, use_croma, concat_chunks)
- Rabi temporal configuration in config_v4.py
- **DoRA implemented** (17_dora_cv.py) — Weight-Decomposed LoRA
- DoRA results: **75.32% temporal, 86.21% spatial** on CROMA → THE CHAMPION
- Fisher-LoRA Paradox discovered: EWC was mathematically 0.0
- Fisher-DoRA (17_fisher_dora_optuna_cv.py): EWC on direction only

---

## 2026-06-30 — DISC Implementation & Rabi Extraction

- DISC zero-shot domain adaptation (10_disc_domain_adapt_cv.py)
- LayerNorm + GELU + Differential LRs + Per-fold Optuna tuning
- **SPATIAL SUCCESS**: CROMA 89.04%, Prithvi 81.52%
- **TEMPORAL FAILURE**: Peaked at 48.08%
- Rabi GEE shapefile extraction routing to NAS
- OlmoEarth FSDP crash fix via monkey-patching

---

## 2026-07-01 — Global Optuna & Full Code Audit

- Global Optuna tuning for DISC (prevents per-fold overfitting)
- Deep bug audit of all 25+ scripts (14 bugs documented)
- Docstring headers added to 8 scripts
- concat_chunks.py Rabi workflow support
- 3 learning/reference files created (learntheseskills, script_checklist, myunderstanding)

---

## 2026-07-02 — OlmoEarth Purge & CKA Audit Fixes

- Complete OlmoEarth model removal from project
- Logging refactor: single master log file per day
- CKA audit SVD fix (NaN sanitization for GSE model)
- NAS path integration across 20 scripts (automated refactoring)
- DISC+EDL+nnPU mega-pipeline (19_disc_edl_nnpu_cv.py) — OpenMatch OVA architecture
- **Result**: Mega-pipeline FAILED on temporal shift

---

## 2026-07-03 — Advanced Domain Adaptation & Critical Bug Fixes

- **EviPU** (20_evipu_cv.py): Evidential PU learning with soft evidence
- **Optimal Transport** (20_optimal_transport_cv.py): Sinkhorn domain alignment
- **OpenMatch SOCR** (21_openmatch_socr_cv.py): Safe pseudo-labeling + adaptive thresholds
- **ZeroMatch** (22_zeromatch_stub_cv.py): Multi-FM ensemble distillation
- Critical bug fixes: EviPU stratify crash, global tune data leak, PU undersampling
- load_stats_filtered NAS path fix across scripts 19-22

---

## End-of-Day Status Table (July 7, 2026)

| Component | Status | Notes |
|-----------|--------|-------|
| Web UI prototype | ✅ Done | Phases 1-5 complete |
| DACIA5 embeddings | ✅ Done | All 11 FMs extracted |
| Baselines | ✅ Done | ~93% internal, ~38-46% temporal |
| OOD Detection (MLLS+EDL) | ✅ Done | OOD confirmed |
| Unsupervised v1 (GTCR/nnPU) | ❌ Failed | All below 60% threshold |
| Oracle Centroid Alignment | ✅ Done | Proved affine translation (85.5%) |
| Supervised PEFT (LoRA/DoRA) | ✅ Done | DoRA BEST (75.3% temporal, 86.2% spatial) |
| DISC (zero-shot FiLM) | ✅ Partial | Spatial success (89%), temporal failure |
| DISC+EDL+nnPU mega-pipeline | ❌ Failed | Worse than zero-shot on temporal |
| EviPU | ⏳ Written | Needs testing |
| Optimal Transport | ⏳ Written | Needs testing |
| OpenMatch SOCR | ⏳ Written | Needs testing |
| ZeroMatch | ⏳ Written | Needs testing |
| Rabi dataset extraction | ⏳ Partial | GEE extraction started |
| Master documentation | ✅ Updated | This session (July 7) |