# AGU26 Abstract — Claim Provenance & Pending Steps

> **Purpose**: Maps every claim in `agu26_abstract.tex` to its supporting research paper
> or to the exact experiment file it came from, so nothing is claimed without proof.
>
> **Scope (fixed 2026-08-03)**: the abstract covers exactly three topics —
> (1) frozen-embedding benchmark of RSFMs on DACIA5, (2) representational
> complementarity + ensembling, (3) low-rank adaptation (LoRA / DoRA).
> Everything else is deliberately out of scope.
>
> **Last Updated**: 2026-08-03

---

## Table of Contents
1. [Numeric claims — exact provenance](#1-numeric-claims--exact-provenance)
2. [Prose claims — literature backing](#2-prose-claims--literature-backing)
3. [Foundation models — citations](#3-foundation-models--citations)
4. [Methods — citations](#4-methods--citations)
5. [Deliberate omissions](#5-deliberate-omissions)
6. [Pending steps before submission](#6-pending-steps-before-submission)
7. [Known risks & caveats](#7-known-risks--caveats)

---

## 1. Numeric Claims — Exact Provenance

Every number printed in the abstract body, and where to find it on disk.

| Claim | Value | Source file | Notes |
|---|---|---|---|
| Patch count | 6,454 | DACIA5 (5,431 train + 1,023 test) | Dataset fact. Zenodo 14915950. |
| Class count | 8 | `config_v4.PRESENT_CLASS_INDICES = [0,2,3,4,7,8,9,11]` | 12 classes in train, only 8 appear in the 2024 test year. Abstract says "8 crop classes" — accurate for the evaluated label space. |
| i.i.d. accuracy | 95.6% | `results/baseline_results_v4_croma_mask_grid.json` → `croma_8cls_internal` → `CropMLP.accuracy = 0.9555` | 80/20 split *inside* 2020–2023. LogReg on the same split gives 0.9402. |
| Spatial accuracy | 82.5% | `results_tables/dora_results_table.md`, Spatial section, CROMA rank 4, "Baseline Acc (Frozen)" = 82.48% | Frozen linear probe under 5-fold GroupKFold. CROMA rank 8/16 give 82.02 / 82.38. |
| Temporal accuracy | 44.8% | `results_tables/dora_results_table.md`, Temporal section, CROMA rank 16, "Baseline Acc (Frozen)" = 44.78% | Leave-one-year-out. CROMA rank 4/8 give 44.46 / 44.18. |
| 38-point collapse | 37.7 → 38 | 82.48 − 44.78 | Derived. |
| 14-point spread | 14.2 | Spatial frozen: CROMA 82.48% vs Prithvi 68.34% (same table) | Derived. DOFA sits at 69.58%, so CROMA–Prithvi is the true extreme. |
| Max CKA pair | 0.674 | `results_tables/cka_svcca_audit_table.md`, row "Prithvi vs CROMA" | Highest of all 36 pairs. |
| Prithvi SVCCA range | 0.011–0.057 | Same table, all 8 Prithvi rows (min: vs GSE 0.011; max: vs AgriFM 0.057) | Verified across every Prithvi pair. |
| Redundancy threshold | 0.70 | Project convention, motivated by Kornblith et al. (2019) | Not a value from the CKA paper itself — it is our chosen cut-off. State it as *our* threshold, never as a published one. |
| LoRA/DoRA on CROMA | 75.3% | LoRA 75.29% (`fisher_lora_full_table.md`, CROMA r16 20-shot); DoRA 75.32% (`dora_results_table.md`, CROMA r16 20-shot) | The two are within 0.03 pt — the abstract correctly says "LoRA and DoRA … recover to 75.3%" rather than claiming a winner on CROMA. |
| DoRA gain on DOFA | 63.5% → 66.9% | LoRA 63.52% vs DoRA 66.85%, both r16 20-shot | +3.33 pt. Largest LoRA→DoRA gain in the tables, consistent with `whatwearedoing.txt` ("DoRA strictly outperformed on weaker backbones"). |

### ✅ Superseded by the 2026-08-03 cross-validated run

The frozen-baseline numbers above were read off the LoRA/DoRA grid tables, whose "Baseline
Acc (Frozen)" column uses that script's own fold construction. `18_ensemble_fusion_cv.py`
now produces the same quantities from a single, uniform 5+5-fold run, and **the abstract
uses those instead**. One file backs every frozen number:
`results/results_json/ensemble_results_fm7_20260803_104559.json`.

| Model | Spatial (`spatial_agg`) | Temporal (`temporal_agg`) | Drop |
|---|---:|---:|---:|
| CROMA | 90.46% ± 3.44 | 61.26% ± 16.07 | −29.2 |
| UniverSat | 75.81% ± 3.50 | 40.37% ± 12.71 | −35.4 |
| DOFA | 64.70% ± 3.66 | 35.34% ± 11.32 | −29.4 |
| TerraFM | 53.67% ± 1.59 | 31.97% ± 8.59 | −21.7 |
| Prithvi | 52.91% ± 3.01 | 33.07% ± 12.25 | −19.8 |
| TerraMind | 28.69% ± 5.63 | 11.61% ± 3.43 | −17.1 |
| AgriFM | 7.37% ± 1.91 | 4.44% ± 4.30 | −2.9 |

**Two traps in this table.** (1) The "20–35 point loss" claim holds for the four core
models only — AgriFM drops 2.9 points purely because it is already at chance (κ = −0.007),
so restating the range over all seven is false. (2) The "38-point spread" is CROMA vs
Prithvi, the weakest **of the four**; against AgriFM it would be 83 points. Both caveats
are written into the abstract's editorial table; do not drop them.

**Do not mix the two sources.** The grid tables' CROMA frozen baseline (82.5% spatial /
44.8% temporal) is not comparable to 90.5%/61.3% — different fold construction. The
abstract keeps the frozen numbers from the ensemble run and the PEFT numbers from the grid
tables, and never places them in the same sentence.

### ⚠️ Numbers that were WRONG in the previous draft

| Old claim | Problem | Replacement |
|---|---|---|
| "~93% (spatial CV)" | 93.31% is CROMA's spatial number from the **Optimal Transport** run (`daily_changes.md`, 2026-07-30), not from the frozen baseline. The frozen spatial probe is 82.5%. Mixing the two inflated the claim. | 82.5%, from the frozen baseline table. |
| "~39% (temporal holdout)" | 39% is Prithvi's temporal number, not CROMA's. Pairing Prithvi's temporal with CROMA's spatial is a cross-model comparison presented as one model's collapse. | 44.8%, CROMA, so both endpoints are the same model. |
| "93% → 39% collapse exceeding any model-to-model difference" | Arithmetically 54 points, but only because it mixed two models and two protocols. | 38 points, single model (CROMA), single pair of protocols. |

---

## 2. Prose Claims — Literature Backing

| Claim in abstract | Supporting evidence | Status |
|---|---|---|
| "Crop-type mapping … underpins food-security monitoring and climate adaptation." | FAO (2023), *The State of Food Security and Nutrition in the World*. | ✅ Uncontroversial; cite on the poster, not needed in the abstract. |
| "RSFMs promise transferable spectral-temporal representations" | Jakubik et al. (2023, Prithvi); Fuller et al. (2023, CROMA); Xiong et al. (2024, DOFA) each demonstrate frozen-embedding transfer. | ✅ Standard claim, backed by all three FM papers. |
| "almost always evaluated on i.i.d. splits" | GEO-Bench (Lacoste et al. 2023) and SSL4EO-S12 (Wang et al. 2024) both evaluate on random splits. Softened from the previous draft's absolute "no systematic benchmark exists". | ✅ Defensible as written. **Re-verify before submitting** (see Risk 3). |
| "the crop year, not the backbone, dominates deployed error" | Our own result: 38-pt protocol gap > 14-pt model gap. | ✅ Directly supported by the numbers in §1. |
| "no target-year label informs the ensemble" | `18_ensemble_fusion_cv.py::get_source_scores` runs inner stratified K-fold **on the train split only**; StandardScaler and TruncatedSVD are also fit on train only. | ✅ Verified by code inspection 2026-08-03. |
| "complementarity is measurable *a priori*" | CKA/SVCCA are computed from embeddings alone, no labels required. Kornblith et al. (2019); Raghu et al. (2017). | ✅ |
| "20-shot low-rank adaptation restores usable accuracy without retraining" | LoRA/DoRA update <1% of parameters (Hu et al. 2022; Liu et al. 2024) and reach 75.3% vs 44.8% frozen. | ✅ |

---

## 3. Foundation Models — Citations

| Model | Paper | Year | Key detail |
|---|---|---|---|
| **Prithvi-100M** | Jakubik, J., et al. *Foundation Models for Generalist Geospatial Artificial Intelligence*. arXiv:2310.18660 | 2023 | NASA/IBM. ViT, 6 S2 bands (indices `[1,2,3,8,10,11]`), 768-dim. |
| **CROMA** | Fuller, A., et al. *CROMA: Remote Sensing Representations with Contrastive Radar-Optical Masked Autoencoders*. NeurIPS | 2023 | Optical ViT-B, all 12 S2 bands, contrastive with SAR. Best model in our benchmark. |
| **DOFA** | Xiong, Z., et al. *Neural Plasticity-Inspired Foundation Model for Observing the Earth Crossing Modalities*. arXiv:2403.15356 | 2024 | Dynamic wavelength adaptation; accepts any spectral configuration. |
| **UniverSat** | Gastruc, A., et al. *UniverSat: A Universal Patch Encoder for Any Satellite Imagery* | 2024 | 14-band fused S1+S2. Present in the frozen benchmark and CKA audit; **not yet run under LoRA/DoRA**. |

The CKA/SVCCA audit covers nine models (the four above plus AgriFM, TerraMind, TerraFM, GSE/AlphaEarth, Tessera) — hence the abstract says "across nine RSFMs" for that sentence only, and "four" everywhere else. This distinction is deliberate; do not homogenise it.

---

## 4. Methods — Citations

| Method | Paper | BibTeX key |
|---|---|---|
| **LoRA** | Hu, E., et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022 | hu2022lora |
| **DoRA** | Liu, S.-Y., et al. *DoRA: Weight-Decomposed Low-Rank Adaptation*. ICML 2024 | liu2024dora |
| **CKA** | Kornblith, S., et al. *Similarity of Neural Network Representations Revisited*. ICML 2019 | kornblith2019cka |
| **SVCCA** | Raghu, M., et al. *SVCCA: Singular Vector Canonical Correlation Analysis*. NeurIPS 2017 | raghu2017svcca |
| **Truncated SVD / GroupKFold / LogReg** | Pedregosa, F., et al. *Scikit-learn: Machine Learning in Python*. JMLR 2011 | pedregosa2011sklearn |
| **XGBoost** | Chen, T. & Guestrin, C. *XGBoost: A Scalable Tree Boosting System*. KDD 2016 | chen2016xgboost |
| **DACIA5 dataset** | Sykas, D., et al. *AI4AGRI: A benchmark for crop mapping using Sentinel-2 time series*. Zenodo 14915950 | sykas2024dacia |

**Note on "Singular Value Ensembling"**: this is our own name for concatenating embeddings
and compressing with TruncatedSVD before classification. It is a straightforward early-fusion
baseline, not a method from a specific paper. Do **not** cite it to a third party. If a
reviewer asks, describe it plainly as "SVD-compressed early fusion".

---

## 5. Deliberate Omissions

| Item | Why it is not in the abstract |
|---|---|
| **ScaleMAE, SatMAE** | Removed from `config_v4.py` on 2026-07-16 after failing to discriminate classes (~35–40% F1, majority-class collapse). No results exist, so they cannot be listed as benchmarked. |
| **UP Rabi crop dataset (India)** | Path/config infrastructure exists in `config_v4.py`, but **no experiment has ever been run on it**. All Rabi mentions removed from the abstract; DACIA5 only. |
| **Fisher-LoRA / Fisher-DoRA** | See the note below — the measured results are plain LoRA. Reported as LoRA/DoRA. |
| **ProtoNet, DISC, OpenMatch SOCR, ZeroMatch, Optimal Transport, EviPU, IA³, AdaLoRA** | Outside the agreed three-topic scope. Several also failed (OT caused −22.8% on CROMA temporal; ZeroMatch −14.4%). |

### The EWC = 0 question, answered precisely

The recurring question is whether zeroing the EWC penalty turns "Fisher-LoRA" into DoRA.
It does not. Three distinct cases, from the audit in `daily_changes.md` (2026-08-01):

| File | Configuration | What it actually is |
|---|---|---|
| `12_fisher_lora.py` | `freeze_base=True`; base weights have `requires_grad=False`, so no parameter is eligible for the Fisher/EWC term | **Standard LoRA.** λ_EWC is effectively 0. LoRA ≠ DoRA — there is no magnitude–direction decomposition anywhere in this file. |
| `13_fisher_lora_grid_cv.py` (before 2026-08-01) | `freeze_base=True, reset_lora=True`; LoRA params filtered out of `ewc_names` | **Standard LoRA** by a second, different route. This is the run that produced `fisher_lora_full_table.md`. |
| `13_fisher_lora_grid_cv.py` (after the fix) | `freeze_base=False` — base trainable and Fisher-protected, LoRA free to adapt | Genuine **Fisher-LoRA**. Not yet finished; no results to cite. |
| `17_fisher_dora_optuna_cv.py` | λ_EWC tuned by Optuna over [10, 10000] — cannot reach 0 | Genuine **Fisher-DoRA**. No EWC bypass. Out of scope for this abstract. |

**Consequence for the abstract**: `fisher_lora_full_table.md` is a table of *standard LoRA*
results, and the abstract labels it LoRA. That is the honest reading, and it also removes
the "Fisher-LoRA may not beat standard LoRA" risk from the previous draft entirely.

---

## 6. Pending Steps Before Submission

**Deadline: 5 August 2026, 23:59 EDT**

### 🔴 Blocking

| Step | Where | What's needed |
|---|---|---|
| ✅ **Run the ensemble script** | amgpus | DONE 2026-08-03, three configurations. See Risk 2. |
| ✅ **Resolve the ensemble Pending box** | `agu26_abstract.tex` | DONE — box deleted, section rewritten as a negative result. |
| **Delete the editorial section** | `agu26_abstract.tex`, everything below the "DELETE EVERYTHING BELOW THIS RULE" marker | Still to do at submission time. It is internal notes. |
| **Verify character count** | — | Body currently ≈2,173 characters *with* the eyebrow headers, ≈1,983 without. AGU's limit is 2,000, so **paste the body without the section headings**. Re-measure after any edit with `scratchpad/count.py`. |
| **Decide: is a negative headline what you want?** | — | The abstract now says ensembling *fails*. That is what the data shows and it is defensible, but it is a different pitch than the one originally planned. Confirm with Prof. Mitra / Prof. Priyanka before submitting. |

### 🟡 Strengthening, not blocking

| Step | What's needed |
|---|---|
| **UniverSat under LoRA/DoRA** | `python scripts/17_dora_cv.py --models universat`. The abstract currently benchmarks UniverSat frozen only; the PEFT sentence names CROMA and DOFA, so this is consistent as written — but running it would let UniverSat appear throughout. |
| **Literature re-check** | See Risk 3. |

---

## 7. Known Risks & Caveats

### ✅ Risk 1 — RESOLVED. Ensemble results exist.
Three configurations run on amgpus 2026-08-03, ~5 min each:

| Run | Config | Table |
|---|---|---|
| `fm4_20260803_103422` | prithvi croma dofa universat, K=3 | `results_tables/ensemble_table_fm4_*.md` |
| `fm4k2_20260803_104115` | same four, K=2 | `..._fm4k2_*.md` |
| `fm7_20260803_104559` | + agrifm terramind terrafm, K=3 | `..._fm7_*.md` |

### ✅ Risk 2 — MATERIALISED. Ensembling loses. This is now a finding, not a risk.

Paired per-fold deltas vs the honestly selected `Best_Single` (accuracy):

| Method | Temporal Δ | W/T/L | Spatial Δ | W/T/L |
|---|---:|:---:|---:|:---:|
| Top-K (K=3, 7 models) | **−7.43%** | 0/0/5 | **−2.61%** | 0/0/5 |
| Top-K (K=2, 4 models) | **−6.58%** | 0/0/5 | **−4.14%** | 0/0/5 |
| SVE (7 models) | **−17.34%** | 0/0/5 | **−14.28%** | 0/0/5 |
| Weighted | +0.02% | 3/0/2 | +0.10% | 3/0/2 |

**Top-K and SVE lose every single fold, in every configuration.** Not a bad choice of K —
K=2 and K=3, four models and seven, all reproduce it. SVE gets *worse* as models are added
(−13.3% → −17.3% temporal), consistent with weak backbones injecting noise into the
shared singular subspace.

**Weighted is a non-result, not a win.** +0.02% / +0.10% with 3W/2L and p = 0.92 / 0.39.
The mechanism is visible in the logged weights: at `--weight-temp 0.02` the softmax puts
~92% of the mass on CROMA, so "Weighted" is CROMA with a rounding error. Do **not** report
it as an ensemble gain.

**`Oracle_Single` equals `Best_Single` in all 10 folds — selection regret exactly 0.0000.**
The inner-CV rule picks CROMA every time, and CROMA genuinely is best every time. So the
failure is not bad model selection; there is simply nothing for fusion to add.

**Why it fails**: the roster is too unequal. Spatially CROMA is at 90.5% while AgriFM is at
7.4% and TerraMind at 28.7%. Averaging probabilities across that spread drags the leader
down. CKA/SVCCA measure *representational* diversity, which is necessary but not sufficient
— fusion gains additionally require roughly *comparable competence*, which this roster
lacks. That is the honest, publishable framing, and it strengthens rather than weakens the
abstract's headline.

**If a reviewer asks "did you try X?"** — the fair unrun variants are stacking (a learned
meta-classifier over per-model probabilities, which can learn to ignore weak models) and
restricting fusion to models within a few points of each other. Neither is in scope for
this abstract; say so plainly rather than implying they were tested.

### Risk 3 — The novelty framing
The previous draft asserted "no systematic benchmark compares RSFMs" under temporal shift.
That absolute is now softened to "almost always evaluated on i.i.d. splits". Before
submitting, search arXiv/Scholar for *foundation model benchmark temporal shift remote
sensing* (check GEO-Bench, PhilEO, PANGAEA, and any 2025–2026 crop-mapping benchmark). If a
concurrent benchmark exists, cite it and reposition ours as the agricultural-specific case.

### Risk 4 — Character limit
See §6. Verify after every edit; the count above was measured on the 2026-08-03 text.

### Risk 5 — 8 vs 12 classes
The abstract says "8 crop classes". DACIA5 ships 12; four (Barley, Fallow, Grass_mixtures,
Sunflower) are absent from the 2024 test year and are filtered out
(`FILTER_TO_PRESENT_CLASSES = True`). If a reviewer asks why 8 and not 12, the answer is
that the four absent classes cannot be scored under temporal holdout. Be ready to say this;
do not let it look like cherry-picking.
