# 09 — Next Steps

> **For AI Agents**: This document tells you exactly what to do next. Read this at the start of each session to know where to pick up.

---

## Priority Order (As of July 7, 2026)

```
🔴 HIGH PRIORITY (Do These First)
🟡 MEDIUM PRIORITY (Do After High Priority)
🟢 LOW PRIORITY / FUTURE
```

---

## 🔴 1. Test EviPU for Unsupervised Temporal Adaptation

**Why**: The supervised PEFT methods (DoRA/LoRA) require 20 labeled target samples. The optimal approach is fully unsupervised. EviPU uses soft evidence instead of hard pseudo-labels, which may avoid the catastrophic scale-shattering problem of standard nnPU.

**Script**: `crop_ml_experiments/scripts/20_evipu_cv.py`

**Command** (on amgpus server):
```bash
cd /home/priyanka/crop_ml_experiments
conda activate web_ui
python scripts/20_evipu_cv.py --models prithvi dofa croma
```

**What to check**: Compare Post-Adapt accuracy vs DISC zero-shot baseline. If temporal accuracy improves significantly (>55%), this is a breakthrough.

---

## 🔴 2. Test Optimal Transport Domain Adaptation

**Why**: Mathematically projects source embeddings into target domain space before any classifier is trained. Zero data leakage (transport matrix uses only unlabeled target features).

**Script**: `crop_ml_experiments/scripts/20_optimal_transport_cv.py`

**Command**:
```bash
python scripts/20_optimal_transport_cv.py --models prithvi dofa croma
```

**Dependency**: Requires `POT` library (`pip install POT`)

**What to check**: Does transforming source embeddings into target space improve downstream classifier accuracy?

---

## 🔴 3. Test OpenMatch SOCR

**Why**: Uses two stochastic views + adaptive thresholding to prevent noisy pseudo-label injection. This is much safer than the nnPU approach that failed.

**Script**: `crop_ml_experiments/scripts/21_openmatch_socr_cv.py`

**Command**:
```bash
python scripts/21_openmatch_socr_cv.py --models prithvi dofa croma
```

**What to check**: Does the adaptive FreeMatch-style thresholding allow the model to gradually learn from target data without catastrophic label noise?

---

## 🔴 4. Test ZeroMatch Self-Distillation

**Why**: Leverages collective intelligence of all available foundation models simultaneously. Multi-FM ensemble creates a much stronger adaptation signal than any single model.

**Script**: `crop_ml_experiments/scripts/22_zeromatch_stub_cv.py`

**Command**:
```bash
python scripts/22_zeromatch_stub_cv.py --models prithvi dofa croma
```

**What to check**: Does the multi-FM teacher ensemble produce reliable pseudo-labels for temporal domain adaptation?

---

## 🔴 5. Compile Results and Decide on Best Unsupervised Method

**After running scripts 20-22**, compile results into a comparison table:

| Method | Spatial Acc | Temporal Acc | Unsupervised? |
|--------|-----------|-------------|---------------|
| DISC (baseline) | 89.04% | 48.08% | ✅ |
| EviPU | ? | ? | ✅ |
| OT | ? | ? | ✅ |
| SOCR | ? | ? | ✅ |
| ZeroMatch | ? | ? | ✅ |
| DoRA (20-shot) | 86.21% | 75.32% | ❌ (supervised) |

**Decision**: If any unsupervised method achieves >65% temporal accuracy, it becomes the paper's headline method. Otherwise, DoRA with 20-shot is the primary result.

---

## 🟡 6. Test on Rabi Crop Dataset (UP India)

**Why**: DACIA5 is European data. To prove generalization, we need to test on Indian Rabi crop data.

**Steps**:
1. Complete GEE embedding extraction for Rabi shapefile (already started)
2. Run `concat_chunks.py` to merge chunk embeddings
3. Run baselines → DISC → best method on Rabi embeddings
4. Compare cross-dataset performance

**Embeddings path**: `/home/priyanka/nas/crop_ml_experiments_extension/embeddings_rabi/`

---

## 🟡 7. Run CKA/SVCCA Redundancy Audit (All 11 Models)

**Why**: With 11 foundation models extracted, we need to prune redundant ones (CKA > 0.85) to save computation.

**Script**: `crop_ml_experiments/scripts/16_cka_svcca_audit.py`

**Command**:
```bash
python scripts/16_cka_svcca_audit.py --models prithvi dofa croma agrifm scalemae satmae terramind terrafm gse tessera universat
```

---

## 🟡 8. Generate Paper-Ready Report

**When**: After all methods are tested and best method is identified.

**What to include**:
- Table 1: Foundation Model comparison (CKA redundancy)
- Table 2: Baseline frozen results (all models)
- Table 3: PEFT comparison (LoRA, DoRA, IA3, AdaLoRA)
- Table 4: Unsupervised comparison (DISC, EviPU, OT, SOCR, ZeroMatch)
- Table 5: Cross-dataset generalization (DACIA5 vs Rabi)
- Figure 1: Architecture diagram (FM → adaptation → prediction)
- Figure 2: Confusion matrices for best method
- Figure 3: Spatial vs Temporal performance comparison

---

## 🟡 9. Fix Known Bugs (from docs/bugneedtofix.txt)

Low priority since we're using v5 embeddings:
- BUG 2: `12b_extract_metadata.py` loads wrong label filename
- BUG 5: `remove_overlaps.py` has hardcoded paths
- 15_ia3_cv.py still uses ReLU (should be GELU)
- Various logging/naming inconsistencies

---

## 🟢 10. Deploy Web UI to Public Server

**Steps**:
1. Takshashila IT contact for port opening + domain mapping
2. Nginx reverse proxy configuration
3. Copy best model checkpoint to `backend/`
4. Frontend build (`npm run build`)
5. PM2/systemd for persistent FastAPI process

---

## 🟢 11. Additional Datasets for Generalization

After DACIA5 and Rabi, test on:
- Other European agricultural datasets
- US Cropland Data Layer subset
- African crop datasets (for global reach claims)

---

## Open Research Questions

1. **Can any unsupervised method solve the temporal shift?** (The central question)
2. **Is 20-shot the minimum, or can we do 5/10-shot?** (Ablation study)
3. **Which FM combination is most complementary?** (CKA audit answer)
4. **Does multi-FM ensemble (ZeroMatch) provide meaningful gains?**
5. **Do results generalize from DACIA5 (Romania) to Rabi (India)?**
6. **Can Optimal Transport pre-alignment be combined with DISC?**

---

## Success Criteria for Publication

| Criterion | Target | Current Best |
|-----------|--------|-------------|
| Temporal Accuracy (supervised) | ≥ 70% | **75.32%** (DoRA) ✅ |
| Temporal Accuracy (unsupervised) | ≥ 60% | 48.08% (DISC) ❌ |
| Spatial Accuracy | ≥ 80% | **89.04%** (DISC) ✅ |
| Macro F1 | ≥ 60% | ~65% (DoRA) ✅ |
| Cross-dataset generalization | Show improvement on Rabi | Not yet tested |
| Reproducible code | ✅ Config-driven, seeded | ✅ Done |

---

## Quick Command Reference (amgpus Server)

```bash
# Activate environment
conda activate web_ui

# Navigate to experiments
cd /home/priyanka/crop_ml_experiments

# Check GPU
nvidia-smi

# Run the 4 priority experiments:
python scripts/20_evipu_cv.py --models prithvi dofa croma
python scripts/20_optimal_transport_cv.py --models prithvi dofa croma
python scripts/21_openmatch_socr_cv.py --models prithvi dofa croma
python scripts/22_zeromatch_stub_cv.py --models prithvi dofa croma

# CKA audit (after above):
python scripts/16_cka_svcca_audit.py --models prithvi dofa croma agrifm scalemae satmae terramind terrafm gse tessera universat
```