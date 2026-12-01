# 07 — Problems, Decisions, and Pivots

> **For AI Agents**: This is the most important document for avoiding repeated mistakes. Every significant problem encountered, how it was solved, every key design decision, and every major pivot is documented here. Updated through July 2026.

---

## CRITICAL: Read Before Making Changes

Before touching any configuration, rs-embed API calls, model architecture, or embedding paths — read the relevant section below. Many subtle bugs were discovered and fixed, and their solutions are recorded here.

---

## Problem Log (Chronological)

---

### P01–P03: rs-embed API Breaking Changes (June 2026)

- `OutputSpec.scale_m` removed → use `OutputSpec.grid()`
- `FetchSpec` removed entirely
- `backend` and `sensor` are now required kwargs
- **Solution**: Always use `backend="gee"`, `sensor=None`, no `scale_m`

---

### P04: UP Rabi NAS Drive Lost (June 15)

- 14-band Sentinel GeoTIFFs disappeared from NAS
- **Pivot**: Switched to AI4AGRI DACIA5 dataset (pre-extracted patches, better for paper)

---

### P05–P06: AgriFieldNet & Planetary Computer (Abandoned)

- AgriFieldNet rare classes (0.00 F1) → motivated meta-learning
- Planetary Computer integration abandoned per supervisor direction

---

### P07: 12→8 Class Mismatch in DACIA5 Test Set

- 4 classes absent in 2024 test → artificially deflates Macro-F1
- **Fix**: `mask_proba()` reports both raw (12-class) and masked (8-class) metrics

---

### P08: Masked Grid Pooling Axis Bug

- `to_chw_grid()` dynamically detects channel axis → fixed silent transpose bug
- Masked pooling still underperforms global average (open issue)

---

### P09: XGBoost Pickle Crash

- Callback was local closure → moved to module level + `clf.set_params(callbacks=None)` before save

---

### P10–P11: Web UI (CORS, React Build)

- CORS: Added server IP to `ALLOWED_ORIGINS`
- React build: Upgraded Node.js from v14 to v18

---

### P12: AlphaEarth API Errors (5 iterations)

- Final fix: `TemporalSpec.year(2024)`, `backend="gee"`, `sensor=None`

---

### P15: ReLU Dead Neuron Problem (June 21) ★

**Discovery**: ReLU's hard zero gate permanently killed neurons during domain adaptation training. Negative activations got zeroed out and could never recover.
**Fix**: Replaced ALL ReLU with GELU across the entire codebase. GELU assigns smooth, non-zero weights to negative inputs via Gaussian gating.
**Impact**: Consistent +3-7% improvement across all models.

---

### P16: BatchNorm Stale Statistics on OOD Data (June 21) ★

**Discovery**: BatchNorm stores running mean/variance from 2020-2023 training data. On 2024 test data, these statistics are completely wrong → normalization mismatch → performance crash.
**Fix**: Replaced ALL BatchNorm with LayerNorm. LayerNorm normalizes per-sample (no running stats), ensuring identical train/eval behavior on OOD data.

---

### P17: Fisher-LoRA Paradox — EWC Was 0.0 (June 30) ★

**Discovery**: The `freeze_base=True` flag turned off gradients for the base model, and LoRA adapters were explicitly excluded from the EWC list. Result: Fisher Information Matrix × parameter deviation = exactly 0.0. The scripts spent GPU time computing a useless FIM.
**Implication**: All "Fisher-LoRA" results were actually **Standard LoRA**. This accidentally proved that LoRA's low-rank constraint naturally prevents overfitting without EWC.
**Resolution**: Added `[HISTORICAL NOTE]` headers to scripts 12 and 13.

---

### P18: Fisher-DoRA EWC Wipe Paradox (June 30)

**Discovery**: `reset_dora=True` wiped LoRA A/B matrices to zero BEFORE capturing `ref_params` for EWC loss. EWC would then lock adapters to random noise/zero.
**Fix**: Changed to `reset_dora=False` for Fisher-DoRA, ensuring EWC anchors to correctly trained source-domain parameters.

---

### P19: DISC Temporal Failure (June 30)

**Discovery**: DISC's FiLM modulators perfectly filter atmospheric noise (spatial shift) but cannot infer phenological changes (temporal shift) without target labels.
**Implication**: Zero-shot covariate modulation is mathematically insufficient for agricultural temporal shifts. Need active adaptation (pseudo-labeling, transport, distillation).

---

### P20: nnPU Catastrophic Forgetting in Mega-Pipeline (July 2)

**Discovery**: Applying binary nnPU loss (isolating single class logit) to an 8-class calibrated network caused catastrophic forgetting. Final `argmax(1)` evaluation was shattered because the logit scale was destroyed.
**Fix**: Upgraded to OpenMatch OVA Architecture with 8 independent binary classifiers. But even with this fix, temporal performance was still worse than zero-shot.

---

### P21: Codebase-Wide NAS Path Integration (July 2)

**Problem**: 20 downstream scripts still used hardcoded flat `config.EMBEDDINGS_DIR` paths. v5 embeddings use nested `embeddings_dacia/{model_id}/` structure on NAS.
**Fix**: Automated refactoring: `config.EMBEDDINGS_DIR` → `config.get_model_emb_dir(model_id)`, `glob()` → `rglob()`, `basicConfig` → `setup_logging()`. 20 scripts updated.

---

### P22: Server Disk Exhaustion (June 25)

- `/home` partition hit 100% (4TB/4TB)
- GEE extraction script crash with `[Errno 28]`
- **Fix**: Routed outputs to `/tmp/crop_embeddings_up/` and added 500-patch checkpoint saving

---

### P23: EviPU Stratify Crash & Data Leak (July 3)

- Global tune extracted 10% subset → redundant 80% reduction → only 99 samples → stratify crash
- Tuning subset NOT removed from CV arrays → data leakage
- PU adaptation cycle terminated when smaller dataset ran out → 75% data missed
- **Fixes**: Removed redundant reduction, added try-except stratify fallback, independent cycling of both dataloaders

---

### P24: load_stats_filtered Hardcoded Paths (July 3)

- Scripts 19-22 fixed in `main()` but `load_stats_filtered()` still had hardcoded paths
- New models like `agrifm` don't have duplicated labels in subfolders
- **Fix**: Same robust multi-candidate `next(p for p in cands if p.exists())` fallback logic

---

### P25: OlmoEarth Removal (July 2)

- OlmoEarth model officially dropped due to FSDP compatibility issues, PyTorch version conflicts
- Completely purged from config_v4.py and all scripts
- Separate standalone extraction script deleted

---

## Key Design Decisions

---

### D01: Separate ML Experiments Folder
Supervisor's explicit instruction. ML scripts have their own config, requirements, README.

### D02: Foundation Model as Frozen Encoder
We never backpropagate into the FM backbone. Only lightweight heads/adapters are trained.

### D03: Custom Implementation Over Libraries
Custom LoRA, DoRA, DISC, nnPU, EDL → simpler, faster, full control. No mammoth, no HuggingFace PEFT dependency for core experiments.

### D04: LayerNorm + GELU Everywhere (Post June 21)
After P15 and P16, all new scripts use LayerNorm (not BatchNorm) and GELU (not ReLU).

### D05: Per-Model NAS Subdirectory Layout (Post June 26)
Each FM gets its own subfolder under `embeddings_dacia/{model_id}/` to prevent label file collisions in multi-model pipelines.

### D06: Global vs Per-Fold Optuna Tuning (Post July 1)
Per-fold Optuna overfits hyperparameters to specific source splits. Global tuning runs ONCE on a held-out 20% and locks hyperparameters across all CV folds.

### D07: OpenMatch OVA Architecture for nnPU (Post July 2)
Standard nnPU on calibrated multi-class network destroys logit scale. OVA (8 independent binary classifiers) preserves calibration during adaptation.

### D08: config_v4.py as Master Configuration
- OS-aware path switching (Windows vs Linux)
- NAS path integration
- Per-model configurations (band indices, embedding dim, wavelengths)
- Rabi temporal configuration
- All scripts import `config_v4 as config`

### D09: Timestamped Everything
All log files, checkpoints, and result JSONs use DD-MM-YYYY or YYYYMMDD_HHMMSS timestamps. No overwriting.

### D10: setup_logging() Pattern
All scripts use `setup_logging(exp_name)` instead of module-level `logging.basicConfig()` to prevent root logger hijacking and duplicate logs.

---

## Lessons Learned

1. **ReLU kills neurons** — always use GELU for domain adaptation.
2. **BatchNorm stores stale OOD stats** — always use LayerNorm.
3. **EWC can be mathematically zero** — verify by printing the actual penalty value.
4. **Binary nnPU on multi-class networks = catastrophic** — use OVA architecture.
5. **Per-fold Optuna overfits** — use global tuning with held-out data.
6. **Temporal shift ≠ Spatial shift** — methods that solve one may fail on the other.
7. **AdamW prevents exact zeros** — use SGD+momentum for sparsity.
8. **as_completed() breaks ordering** — iterate futures in submission order for resume safety.
9. **Always align array lengths** — FM inference can skip patches, creating length mismatches.
10. **20 labeled samples is enough** — for affine translation shifts, minimal supervision works.

whatever script we write we must ensure:
- Epoch-wise logging (acc, F1, kappa)
- Checkpoint saving with timestamps (no overwriting)
- Results saved as JSON
- Logs routed to LOGS_DIR
- OS-aware paths via config_v4.py