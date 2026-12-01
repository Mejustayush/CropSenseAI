# Suspicious Findings Register

**Purpose.** A single place recording every result, file, or claim in this project that is
known-wrong, superseded, unexplained, or resting on an assumption that has not been checked.
Compiled 2026-08-05 while assembling the detailed project report.

**How to read the status column**

| Status | Meaning |
|---|---|
| `RETIRED` | Number is wrong. Cause identified. Do not quote under any circumstances. |
| `PENDING` | Fix is in the code; the corrected number does not exist yet because the run is in flight or not launched. |
| `UNEXPLAINED` | Observed, reproducible, cause not established. Needs investigation. |
| `UNVERIFIED` | Believed correct but never tested. A latent risk, not a known error. |
| `DECISION` | Not a bug - an open methodological choice that changes what the paper claims. |

Severity is about the effect on a publishable claim, not about how hard it is to fix.

---

## A. Numbers that must not be quoted

### A1. All pre-2026-08-04 DoRA and Fisher-DoRA numbers - test-set model selection
**Status** RETIRED · **Severity** critical · **Where** `17_dora_cv.py`, `17_fisher_dora_optuna_cv.py`

Both scripts passed the held-out split into `finetune(..., X_eval=...)`, which both early-stopped
on it *and* reported on it. The returned model was best-of-50-epochs measured on the test set.

Quantified by controlled experiment (identical args, folds, seeds; only the selection set
changed): **mean +1.47 points of inflation**, worst case +3.04 (prithvi spatial).

- DoRA's headline temporal gain (+21 to +30 pt) **survives** - 1.5 pt is irrelevant at that scale.
- The Fisher-vs-DoRA comparison **does not survive**. The claimed edges were +0.41 and +0.65,
  both below the mean leak.
- `12_fisher_lora.py` never had this bug, so the DoRA-vs-LoRA comparison was *unfair in one
  direction* - DoRA was tuned on test, LoRA was not.

**Affected published figures**: "DoRA is the champion: 75.32% temporal / 86.21% spatial".

---

### A2. CROMA 75.32% / 86.21% - unknown embedding provenance
**Status** RETIRED · **Severity** critical · **Where** June runs of `17_dora_cv.py`, `12_fisher_lora.py`

Two different CROMA extractions exist on the server with the same shape and different contents:

```
/home/priyanka/crop_ml_experiments/embeddings/croma_train_X.npy        <- LOCAL, June
/home/priyanka/nas/.../embeddings_dacia/croma/croma_train_X.npy       <- NAS, August
np.array_equal(local, nas) == False        both (5431, 768)
```

A stale-config workaround injected `config.EMBEDDINGS_DIR = EXP_ROOT/"embeddings"` into those
scripts. Frozen-baseline comparison isolates it: prithvi and dofa agree old-vs-new to 0.05 pt,
CROMA differs by **+17.6 pt temporal / +11.1 pt spatial**. `metadata_years.npy` and
`metadata_patch_ids.npy` are byte-identical between directories, ruling out fold differences.

It is not known which extraction produced the June CROMA numbers, so they are unusable -
separately from the A1 leak.

**Guard now in place**: `23_peft_comparison_cv.py` exits if `EMBEDDINGS_DIR` resolves to the
local copy, and records the resolved path in every results JSON.

---

### A3. "Fisher adds +7.97 (LoRA) / +9.57 (DoRA)" - attribution disproved
**Status** RETIRED · **Severity** critical · **Where** `results_tables/PEFT_4METHOD_REPORT_20260804.md` §6

`fisher_lora` differs from `lora` in **two** ways at once: base weights become trainable *and*
an EWC penalty is applied. The report credited the whole gap to Fisher.

The `unfrozen_*` ablation (trainable base, λ=0) added 2026-08-05 separates them. Measured,
rank 8, 20-shot, mean over croma/dofa/prithvi:

| Protocol | frozen | `lora` | `unfrozen_lora` | `fisher_lora` | trainable base | Fisher |
|---|---:|---:|---:|---:|---:|---:|
| Temporal | 46.45% | 69.78% | **80.60%** | 79.40% | **+10.82** | **−1.20** |
| Spatial | 77.59% | 75.86% | 79.75% | **80.61%** | +3.89 | **+0.86** |

On DACIA temporal the Fisher penalty is **negative**. The +7.97 was a trainable base.

The finding is not destroyed, it is relocated: Fisher pays where adaptation would otherwise
overfit (spatial 5-shot: `unfrozen_lora` 67.35 vs `fisher_lora` 72.23, **+4.88**) and costs where
the source no longer applies. Report it as damage limitation, not as a booster.

---

### A4. Every number in `PEFT_4METHOD_REPORT_20260804.md` - scaler fitted across the domain gap
**Status** PENDING · **Severity** high · **Where** `23_peft_comparison_cv.py` (fixed 2026-08-05)

```python
X = StandardScaler().fit_transform(X_dict[model_id])   # ALL rows, before folds were cut
```

The source model was trained on features centred and scaled using **target-domain** statistics -
transductive preprocessing in an experiment whose entire claim is adapting *across* a gap. It
flatters the frozen baseline most, which is exactly the quantity the "adapt / don't adapt"
verdict turns on.

All five columns received identical treatment, so the *ordering*
`fisher_dora > fisher_lora > dora > lora` and the 6/6 win count are expected to survive. The
absolute numbers are not quotable until the re-run lands.

**Fix**: scaler now fitted per fold on the source split alone. JSON records
`scaler_fit: "source_split_only"`.

---

### A5. Rabi collapse mechanism - the stated cause is not the whole cause
**Status** RETIRED (explanation) / PENDING (numbers) · **Severity** high

`PEFT_4METHOD_REPORT_20260804.md` §5 attributes the 20-24 point Rabi collapse to balanced
`n_shot`-per-class support against a 57%-Wheat test distribution. A pure prior mismatch **raises**
macro F1 while lowering accuracy. Measured (prithvi, Rabi spatial, rank 8):

| | Accuracy | Macro F1 | Kappa |
|---|---:|---:|---:|
| 0-shot | 0.579 | 0.244 | 0.241 |
| 20-shot `fisher_lora` | 0.391 | **0.209** | **0.207** |

All three fall - source knowledge is being destroyed, not re-priored.

**Actual mechanism**: `batch_size = min(32, n)` at a fixed 50 epochs means 1-shot = 50 gradient
steps and 20-shot = **350**, and `select_frac=0.0` meant no checkpoint selection at all. "More
shots" also silently meant "7× further from the source model".

Confirmed by the fix: with `--adapt-steps 200` the monotonic decline disappears and the curve
becomes a fixed adaptation cost plus a positive marginal return (gse 34.9 → 35.2 → 38.4).

**Also**: my own hypothesis that `--balanced-source-loss` would fix this was **wrong**. It bought
0.013 macro F1 for 8.6 accuracy points. Recommend running Rabi without it.

---

### A6. DACIA `patch_id` is not a geographic group key - but the inflation claim is NOT supported
**Status** UNEXPLAINED / claim overstated · **Severity** medium (downgraded from critical)
**Where** scripts 13-22 default

`metadata_patch_ids.npy` comes from `parts[4]` of `S2_patch_20200218_101_1.tif`, documented as
"patch_id (geographic group)". It is not one: `parts[3]` is the crop code and `parts[4]` is a
running index within a (date, crop) group.

Measured: 52 distinct patch_ids against **116 distinct GeoTIFF centroids**, with 89 of 116
centroids appearing under more than one patch_id. Simulating the exact
`GroupKFold(n_splits=5, groups=patch_ids)` the scripts use, the share of test rows whose centroid
also appears in the training fold is **76.8 / 83.5 / 92.2 / 85.4 / 83.5 %** - 5,439 of 6,454 rows.

The group key is genuinely wrong, and the overlap measurement above is genuinely alarming.

**But the consequence that was inferred from it does not hold.** The changelog entry of
2026-08-04 states "the absolute spatial accuracies (CROMA 92.4%) are inflated and the reported
28-40 point spatial-to-temporal drop is correspondingly exaggerated." That was an inference, not
a measurement. The measurement exists and was never compared:

`ensemble_results_top5mlp_20260803_121555.json` (52 groups, `patch_id`) against
`ensemble_results_top5mlp_centroid_20260803_202539.json` (**116 groups, `centroid`** - confirmed
in the log line `Spatial group key: centroid (metadata_centroid_ids.npy)`), identical models,
probe, seed and folds count:

| Model | `patch_id` | `centroid` | Δ |
|---|---:|---:|---:|
| croma | 92.44% | 92.49% | **+0.05** |
| universat | 78.78% | 78.40% | −0.38 |
| prithvi | 72.38% | 72.00% | −0.38 |
| dofa | 67.57% | 67.76% | +0.19 |
| terrafm | 58.03% | 58.69% | +0.66 |

**Correcting the group key moves DACIA spatial accuracy by at most 0.66 points, and moves CROMA
by 0.05.** So the 92.4% was never resting on the field overlap, and the spatial-to-temporal drop
is not exaggerated by it.

The defensible reading: within a single year, crop spectra are consistent enough across *different*
fields that field-level held-out generalisation is genuinely easy. DACIA spatial is an easy task
because there is no temporal shift in it - not because the folds leak.

**Still open**: why is a protocol with 77-92% field overlap indistinguishable from one with none?
Worth one experiment, because either the overlap metric or the grouping fix is measuring something
other than what it claims. Until that is resolved, do not cite either the inflation claim or its
refutation as settled.

**Partial fix in place**: `12c_extract_centroid_metadata.py` produces the correct key and
`18_ensemble_fusion_cv.py` gained `--spatial-group {patch_id,centroid}`. **Default is still
`patch_id`** for reproducibility, and **the flag was never propagated to scripts 13-17, 19-22.**

**Provenance gap**: `spatial_group_key` is `null` in both JSONs above - the field was added after
those runs, so which key was used is recoverable only from the logs.

---

### A7. Tessera 99.35% spatial / 100.00% under PEFT - duplicate-row leakage
**Status** RETIRED · **Severity** high · Corrected **twice**

Originally attributed to "geographic identity leakage - the model memorises absolute GPS
coordinates". Not supported: exact train/test vector overlap is **0/1023 (0.0%)**.

Real cause: DACIA5's 5,431 training patches come from only **~108 distinct field centroids** ≈
373 distinct (centroid, year) pairs. Tessera is coordinate-keyed, so it returns exactly 373
distinct vectors (6.9%). With label-pure duplicate groups, bit-identical rows land in both folds.
Under 20-shot PEFT the support set contains rows *bit-identical* to test rows, giving a clean
100.00% - lookup, not classification.

---

### A8. "GSE/AlphaEarth is dead - mathematically incapable of crop classification"
**Status** RETIRED · **Severity** high · Corrected **twice**, both times confidently wrong

Claimed (2026-07-13) that Google's 64-dim annual compression "permanently destroys phenology".
Actual cause was the same 373-distinct-vector geometry as A7 - GSE had 330 distinct vectors (6.1%)
for 5,431 patches.

On Rabi, where all 24,580 centroids are distinct, GSE is **100% unique rows and the best model of
eight on all three metrics** (62.01% acc, 26.39% macro F1, 0.301 kappa) - on 64 dimensions against
768- and 1024-dim backbones.

**Lesson for the report**: before concluding "model X cannot do task Y", count how many distinct
input vectors X actually received.

---

### A9. The 8-model Rabi PEFT mean averages across two sample indices
**Status** RETIRED (comparability) / PENDING (numbers) · **Severity** medium

The 2026-08-04 Rabi groups passed `--rabi-clean-index` to `r3` (agrifm, gse) but **not** to
`r1` (croma, universat, prithvi) or `r2` (dofa, terrafm, terramind):

```
r1 croma universat prithvi   clean=None  -> core,      23,908 rows
r2 dofa terrafm terramind    clean=None  -> core,      23,908 rows
r3 agrifm gse                clean=True  -> all_clean, 20,316 rows
```

Counts re-verified against the store on 2026-08-09. The line above previously read 20,874, which
mixed two different quantities: 20,874 was the believed *unfiltered* all_clean size, compared
against a *class-filtered* 23,908. Both figures in this block are now post-class-filter and so
directly comparable. For the record, the unfiltered sizes are core 24,580 and all_clean 20,872.

So AgriFM and AlphaEarth were scored on 15% fewer rows than the other six. The 8-model mean in the
Rabi PEFT table is not a mean over one dataset, and AlphaEarth's frozen 61.32% is not directly
comparable with UniverSat's 59.63%. Per-model rows remain valid within their own index.

Found 2026-08-05 while relaunching. **Fix**: the relaunch (`rabi_gpu_full`) passes
`--rabi-clean-index` for all eight models.

**Consequence for the CODS draft (2026-08-09).** `paper/cods2026/main.tex` describes Rabi as
"20,316 field polygons" in both the abstract and the dataset table. 20,316 is exactly the
class-filtered all_clean index, i.e. the `r3` subset. It is the right number only if every
reported Rabi run used `--rabi-clean-index`; for the pre-relaunch numbers, six of the eight
models were scored on 23,908 rows. Before submission, confirm the Rabi table is sourced wholly
from the relaunch, or state both indices explicitly.

---

### A10. ROCm wheels were installed into `web_ui`, breaking it
**Status** resolved · **Severity** operational - no effect on any reported number

On external advice that the hostname `amgpus` implied AMD hardware, `torch 2.5.1+cu121` was
uninstalled and a ROCm 6.1 build installed. The machine is an **NVIDIA A40** (driver 550.163.01,
CUDA 12.4, no `rocm-smi`/`rocminfo`), so ROCm would have set
`torch.cuda.is_available() == False` permanently. The install also died at `[Errno 28]` mid-unpack,
leaving a 5.4 GB half-written `site-packages/torch` whose `torch._C` would not import.

Three facts worth keeping:

- **The premise was wrong from the start.** The in-flight Rabi run had been on the GPU the whole
  time, visible in the `nvidia-smi` process list at 362 MiB. **100-150% CPU in `top` is normal for
  a GPU job here** - one core feeds the device. Only >1000% means CPU-bound. `top` alone cannot
  establish CPU residency.
- **A running job survives `pip uninstall torch`.** Linux keeps deleted-but-open inodes alive;
  `lsof -u priyanka +L1` showed the run still holding `~orch/lib/libtorch_cuda.so`. That space is
  charged by `df` and invisible to `du`, and is released only when the last holder exits.
- Restoring the *same* version is what saved the in-flight run - the next lazy import would have
  hit the broken ROCm tree.

**Restored with**
`pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121`,
`TMPDIR` on `/dev/sda4`. Verified `torch.cuda.is_available() == True`, A40, capability (8,6), live
matmul. `/home` recovered from 7.4 MB to 7.3 GB free (pip cache 3.06 GB, anaconda installer
1.05 GB, broken torch 5.4 GB) and inodes from 100% to 40% used.

---

### A11. DACIA embedding integrity - four stores are degenerate, one is borderline
**Status** open · **Severity** high for anything quoting these backbones on DACIA

A full read-only sweep of every DACIA store on 2026-08-09 measured *distinct row count* on the
finite rows. A store whose rows are largely non-distinct cannot support a claim about the
backbone, only about the duplicate-row geometry of A7.

| store | condition | usable? |
|---|---|---|
| `scalemae` | **1 distinct vector** across the whole store | no |
| `agrifm` | test set constant; train 13.2% distinct | no |
| `gse` | 628 all-NaN train rows; 6.8% distinct | no |
| `tessera` | 6.9% distinct - the 373 (centroid, year) pairs of A7 | no, and see A7 |
| `terramind` | 74.4% distinct | **borderline - it IS in the reported DACIA roster** |

The first four are already excluded from the DACIA roster, so no reported number moves. TerraMind
is quoted in the DACIA tables and is the live risk.

**Corrected diagnosis (same day).** The first version of this entry said TerraMind "leaks in the
A7 manner". That is wrong, and the direction of the bias is the opposite. Forensics:

- The 1,391 non-distinct train rows fall into just **12 groups, the largest 967 rows**, and every
  group has essentially **the same vector** (norms 19.0509-19.0550, identical leading dims). This
  is one near-constant output, not many small duplicate clusters.
- That collapsed vector spans **98 distinct centroids, all four years, and 10 different labels**.
  The duplicate groups are **not label-pure**, unlike Tessera's.
- 239 of 1,023 test rows (23.4%) are bit-identical to a train row, through only 4 distinct vectors.
- No rows are all-zero, and `_run_rs_embed_standard` *drops* failures rather than substituting a
  fallback. The store has the full 5,431 rows, so nothing failed. **The model emitted the constant.**

A7 inflation requires label-*pure* duplicates, so that a duplicate acts as a lookup of the right
answer. TerraMind's duplicates are label-*impure*: identical inputs carry 10 different labels, so
the classifier can do no better than the group majority on 23.4% of the test set. **The effect is
to depress TerraMind's DACIA score, not inflate it.** Its reported DACIA number is a lower bound.

**ROOT CAUSE FOUND AND FIXED IN CODE (2026-08-09).** It is an input-scaling bug in our pipeline,
not a property of the models. `load_patches` returns `np.clip(patch / S2_SCALE_FACTOR, 0, 1)`, i.e.
reflectance in [0,1]. TerraMind and AgriFM standardise for **raw Sentinel-2 DN in the thousands**,
which `MODELS_CONFIG` even documents for TerraMind ("raw DN values, normalised internally by
z-score"). Given a [0,1] input the signal is crushed to near-zero and quantises to one token
sequence. Measured on 40 patches drawn from the largest collapsed group:

| input | distinct embeddings / 40 collapsed | / 40 control |
|---|---|---|
| as-is, [0,1] | **1** | 40 |
| x 10000 (DN) | **40** | 40 |
| per-patch z-score | 40 | 40 |

The 40 *source patches* were already 40/40 distinct, so the data was never at fault. `grid()`
pooling does **not** help; only rescaling does. Multiplying by 10000 exactly undoes the loader's
own division.

**The same bug explains AgriFM**, which shares the `rs_embed_standard` path: 4,215 of 5,431 train
rows (77.6%) collapse to one vector at [0,1], and separate 40/40 at DN scale. So one root cause
covers two of the four degenerate stores. GSE and Tessera are unrelated (they are coordinate-keyed
cloud models, A7/A8).

**Fixed** by an `input_scale` key in `MODELS_CONFIG`, applied in `_run_rs_embed_standard`, set for
`terramind` and `agrifm` only. Models already at 100% distinct (prithvi, croma, dofa) must not get
it. Also corrected: TerraMind's declared `embed_dim` was 768 but TerraMind-1.0-small returns
**384**, which the store confirms.

**Re-extracted and verified the same day**, into `/tmp/dacia_fixed/` (a new directory; the old
stores were not touched):

| store | distinct before | distinct after |
|---|---|---|
| terramind train | 4,040/5,431 (74.4%) | **5,431/5,431 (100%)** |
| terramind test | 786/1,023 (76.8%) | **1,023/1,023 (100%)** |
| agrifm train | 715/5,431 (13.2%) | **5,431/5,431 (100%)** |
| agrifm test | **1/1,023 (0.1%)** | **1,023/1,023 (100%)** |

Zero extraction failures. Row counts, row order and label vectors are identical to the existing
stores and to CROMA's, and all values are finite, so these are drop-in replacements.

**AgriFM's old DACIA test set was one vector repeated 1,023 times.** Any DACIA AgriFM test metric
computed from it is meaningless, not merely depressed. AgriFM is not in the DACIA roster, so no
reported number moves, but nothing from that store may ever be quoted.

Also corrected: AgriFM's declared `embed_dim` was 768 while the store is **1024**.

**Open decision**: whether to re-run the DACIA experiments with the corrected TerraMind and AgriFM
embeddings. Until that happens the existing DACIA TerraMind figure stands as a lower bound and
must carry the caveat.

Rabi is unaffected: all 24,580 centroids are distinct and every Rabi store is 100% distinct rows,
TerraMind included.

---

### A12. The DACIA "internal 80/20" split was a random split over ~116 fields
**Status** fixed in code 2026-08-10 · **Severity** high for any internal-split number

`02_run_baselines_v4.py` evaluated an "INTERNAL split (2020-2023 80/20)" built with a stratified
`train_test_split`. DACIA5's 5,431 training patches come from only **116 distinct field
centroids**, so a random split puts patches of the *same field* on both sides. Neighbouring
patches of one field in one year are near-duplicates, so the classifier recognises the field, not
the crop.

**Fix**: the internal split now uses `GroupShuffleSplit` keyed on
`metadata_centroid_ids.npy`, so every patch of a field stays on one side, and the run logs the
count of fields shared between the two sides, which must be 0. If the field ids are missing the
script falls back to the random split but logs a loud warning.

**MEASURED, and it disproves the obvious hypothesis.** TerraMind on corrected embeddings:

| protocol | accuracy | fields shared |
|---|---|---|
| internal 80/20, random rows | 0.9949 | many |
| internal 80/20, **grouped by field** | **0.9888** | **0** (86 train / 22 test fields) |
| held-out year 2024 | **0.7009** | n/a |

Field leakage was worth **0.6 points, not 29**. An earlier version of this entry asserted the
0.9949 was "memorising the field" and "meaningless" - that was wrong, and is corrected here.
With fields provably disjoint the score stays at 0.9888, so the 2020-2023 pool really is close to
linearly separable in these embeddings, and **the collapse to 0.7009 on 2024 is genuine temporal
domain shift, not an artefact of the split.** That is a result the project should claim, not
explain away: it is direct evidence for the shift the adaptation work exists to address.

The grouped split is still the right protocol and stays - a row-level split is indefensible on a
dataset with 116 fields behind 5,431 rows regardless of how little it changes the number here.

Relationship to A6: A6 found the *spatial* protocol leaking 77-92% of test rows' fields into
training. Both entries share the root condition (far fewer independent fields than rows), but the
measured consequence differs sharply between protocols, so leakage must be *measured* per
protocol rather than assumed from the row/field ratio.

---

## B. Claims that do not replicate

### B1. "Prithvi is uniquely orthogonal"
**Status** RETIRED as a general claim · **Severity** medium

DACIA: Prithvi SVCCA 0.011-0.057 against all others - an order of magnitude below any other pair.
Rabi: Prithvi SVCCA **0.404-0.689**, entirely unremarkable within the roster.

DACIA-specific, and plausibly another symptom of the A7/A8 duplicate-row geometry rather than a
property of Prithvi. Must not be stated generally.

### B2. "CROMA is the strongest backbone"
**Status** DECISION / dataset-specific · **Severity** medium

CROMA is 1st of 7 on DACIA by 34 points (92.4%) and **7th of 8 on Rabi** (56.28%). Backbone
dominance does not transfer. Choosing a foundation model on published reputation is unsafe.

This also killed the experiment most wanted: the plan was for CROMA to dominate Rabi, push the
handicap past 4.28 and flip the fusion sign *within* one dataset. Rabi never crosses its own
threshold, so the handicap threshold is located on DACIA only.

### B3. "CKA/SVCCA identify fusion candidates"
**Status** RETIRED as stated · **Severity** medium · **Where** `16_cka_svcca_audit.py` output string

The script prints `STRONG FUSION candidate` from diversity alone. Measured: error co-occurrence is
**2.15× chance on DACIA, 1.65× on Rabi**, and even the lowest-CKA pair still fails together 1.45×
more than chance. CKA never uses labels, so it cannot see error correlation.
Correlation between CKA and error-correlation across pairs is +0.613 - real but far too weak to
use as a proxy. The recommendation string should require a handicap check.

### B4. "Shift dominates architecture"
**Status** RETIRED · **Severity** low

Held under the old mixed numbers (38-pt collapse vs 14-pt spread); fails under the uniform MLP-probe
run, where the CROMA-Prithvi spatial spread (37.6 pt) *exceeds* CROMA's temporal drop (29.2 pt).

---

## C. Unexplained observations

### C1. `scalemae` returns ONE distinct vector for all 5,431 DACIA patches
**Status** UNEXPLAINED / genuine extraction failure · **Severity** medium

Unlike GSE and Tessera, this is not dataset geometry - a pixel model should return 5,431 distinct
vectors. Never diagnosed; the model was dropped instead. Worth one hour to find, because the same
failure mode could be silently affecting a model still in the roster.

### C2. `agrifm` has 13.2% distinct rows on DACIA
**Status** UNEXPLAINED · **Severity** medium

Recorded in `DACIA_EXCLUDED` as "unexpected for a pixel model, needs investigation". Still not
investigated. AgriFM is 1024-dim and is *in* the Rabi roster, where it looked fine.

### C3. AgriFM at 7.09% (LogReg) vs 32.89% (XGBoost) on the same fold
**Status** partially explained · **Severity** medium

The probe sweep showed the linear probe understates non-linearly-encoded backbones badly
(AgriFM +25.81, Prithvi +22.98). That explains the gap but not why AgriFM sits at chance
(κ = −0.007) under LogReg on DACIA while reaching 60.04% on Rabi. Interacts with C2.

### C4. `Stacking_L1` does not converge on some folds
**Status** explained, unresolved · **Severity** low

Structural, not a budget problem: each model's block of probability columns sums to 1, so the
meta-features are exactly collinear and the L1 optimum is a flat ridge. 20,000 saga steps fixed
zero folds and doubled runtime. Accuracy is unaffected; the printed **per-model meta-weights are
not trustworthy** on flagged folds. A warning now names them.

---

## D. Latent risks - believed correct, never tested

### D0. "Baseline" means three different things across the UDA scripts
**Status** RETIRED (comparability) · **Severity** high

- `19_disc_cv.py`, `20_evipu_cv.py`, `21_openmatch_socr_cv.py`: baseline = the student's own frozen
  **DISC head** trained on source. CROMA temporal 58.90-61.66%.
- `22_zeromatch_stub_cv.py`: baseline = **argmax of the ensemble teacher**, i.e. the averaged
  probabilities of six *other* models' linear probes. CROMA temporal **25.12%**.
- Frozen benchmark chapter: baseline = frozen `WeightedMLPProbe`. CROMA temporal 58.93%.

ZeroMatch's headline "+22.10% for CROMA" is a gain over a 25% ensemble vote, not over CROMA's own
61.66% frozen head. Measured against the correct anchor, **ZeroMatch loses 14.44 points**. The
+22.10% figure must not be quoted, and the same caution applies to its spatial "+58.83%".

**Consequence**: absolute numbers are not comparable across UDA method rows. Report each delta
within its own script's baseline only, and compare methods on the *adapted* value against one
stated anchor.

---

### D1. `reset_dora` is nested inside `if freeze_base:`
**Status** UNVERIFIED · **Severity** medium · **Where** `17_dora_cv.py`

`reset_dora=True` is silently ignored whenever `freeze_base=False`. Harmless with current call
sites (which always pass `freeze_base=True`) but it is exactly the trap true Fisher-DoRA falls
into, since that needs `freeze_base=False` **plus** fresh adapters. Script 12 deliberately keeps
`reset_lora` independent for this reason. **Noted 2026-08-04, still not fixed.**

### D2. `01d` resume logic loses data after a partial chunk
**Status** UNVERIFIED / dangerous by design · **Severity** high if re-used

`cid = max(existing_chunk)+1; start_idx = cid * CHUNK_SIZE`. Correct only if every chunk is full.
A `--limit 20` smoke test wrote a 20-row chunk, after which the next run would have started at
polygon **500**, silently skipping 20-499. The smoke chunks were deleted before the real run, so
no data was lost - but the trap is still in the code.

### D3. `sys.path` double-insert not propagated
**Status** UNVERIFIED · **Severity** low

`18_ensemble_fusion_cv.py` was fixed to insert both `parent` and `parent.parent` so the
`config_v4` import works under both the local `scripts/` layout and the flat server layout.
The same latent issue remains in `17_dora_cv.py` and siblings; it currently works only because
Python happens to put the script's own directory on `sys.path` first.

### D4. `config_v4.py` - `RABI_PENDING_MODELS` is stale
**Status** documentation error · **Severity** low but actively misleading

Lists `croma`, `tessera`, `universat` as unextracted. CROMA and UniverSat were extracted
2026-08-04 and appear in the Rabi results tables. I acted on this stale list during this session
and gave the user incorrect advice about which models were available.

### D5. `config_v4.py` - the "NAS mount" comment is false
**Status** documentation error · **Severity** medium (operational)

`"On Linux server: embeddings go to the NAS mount to avoid filling /home"` - `/home/priyanka/nas`
is a **plain directory on the same `/dev/sda5`**:

```
$ stat -c '%d  %n' /home /home/priyanka/nas /tmp
2053  /home
2053  /home/priyanka/nas     <- same device
2052  /tmp                   <- /dev/sda4, genuinely separate
```

Writing embeddings there is exactly as dangerous as writing to `/home`. Only `/dev/sda4` has real
headroom. This assumption caused a mid-run `[Errno 28]` failure.

### D6. `embeddings_dir` is `null` in three DACIA PEFT JSONs
**Status** provenance gap · **Severity** low

`peft_comparison_dacia_g{1,2,3}_20260804_195556.json` - the provenance guard was added after those
groups launched. All three logs verifiably show the NAS path, so the numbers are traceable, but
only via the logs.

---

## E. Open methodological decisions

### E1. Which metric does the Rabi result commit to?
**Status** DECISION · **Severity** high - changes which method "wins"

On the full 8-model Rabi roster, Top-K and Weighted **raise accuracy** (+0.67, +1.13) while
**lowering kappa** (0.301 → 0.262, 0.269) and macro F1 (26.39% → 22.88%). They gain accuracy by
shifting predictions toward Wheat. Stacking is the mirror image: −10.8 accuracy points but the
**best macro F1 (28.43%) and best kappa (0.307) of any method**, beating the best single model.

Ranked by kappa, stacking wins. Ranked by accuracy, it is second-worst. Any claim that "fusion
helps on Rabi" is accuracy-specific and does not survive a switch to kappa. This must be a
deliberate, stated choice.

### E2. Rabi accuracy is only +3.2 points over always-guessing-Wheat
**Status** DECISION · **Severity** high - framing

Wheat is 56.84% of the filtered Rabi data; the best model scores 60.04%. Macro F1 19-24%, kappa
0.20-0.29. Measured baselines under identical folds: always-majority 56.84% acc / 10.00% balanced
acc / 7.25% macro F1 / **0.000 kappa**; stratified-random 38.23%.

The pipeline is sound - the label-permutation test collapses to **−0.14% excess over majority**,
which is exactly what a leak-free pipeline must do. But the headline number must be reported
against the majority baseline, not alone.

### E3. λ = 1000 was asserted, never tuned
**Status** DECISION / PENDING · **Severity** high for a Fisher-centred claim

Every Fisher result uses λ=1000, chosen once by Optuna on source validation data. Given A3 shows
the penalty is **negative on temporal and positive on spatial** at this λ, that is the signature
of a mis-set regularisation strength. `--lambda-ewc` now exists; the sweep has not been run.

### E4. The handicap threshold is located on one dataset only
**Status** DECISION · **Severity** medium

The rule's *direction* replicates on both datasets and decays monotonically across eight rosters.
But Rabi's handicaps span only 1.59-4.28 pt against DACIA's 2.4-18.6, so **Rabi confirms the "win"
side and never locates its own sign flip.** Stating that the threshold transfers would overclaim.

### E5. Paired t-tests over 5 folds are underpowered
**Status** DECISION · **Severity** medium

With the larger Rabi rosters Top-K's paired p rises to 0.11-0.32 while win counts stay 4/5. The
5-model run's p=0.0156 is the strongest evidence available. Mean delta and win/loss are the
defensible claim; p-values are not, and the scripts log a warning saying so.

---

## F. Superseded artifacts still on disk

| Artifact | Why superseded | Action |
|---|---|---|
| `results_tables/ensemble_master_table.md` | Headlined LogReg-probe numbers | Already deleted (shows as `D` in git status) |
| All Rabi tables produced before the satmae/scalemae drop | Include dropped models | Superseded by the 5-model re-run |
| `15_ia3_cv.py`, `16_adalora_cv.py` results | Old protocol with the A1 selection leak | **Not comparable** to the current PEFT table. Do not place side by side. |
| `fisher_lora_full_table.md` | Produced with `freeze_base=True`, where EWC is provably 0 | Is standard LoRA. Relabelled, not deleted. |
| June MLLS / EDL / GTCR / nnPU numbers | Predate the probe fix, the metadata-alignment fix, and A6 | Directionally valid as negative results; absolute values stale |
| Duplicate `top5mlp_v2` ensemble runs (2026-08-05) | Same script launched twice, 7 min apart | One killed; keep the surviving RUN_ID only |

---

## G. Work not started that the report will list as pending

- Propagate `--spatial-group centroid` to scripts 13-17, 19-22 (A6).
- Re-run the CKA/SVCCA audit without `gse`/`tessera`: "no pair above 0.70" currently rests partly
  on embeddings with ~6% distinct rows. The headline max (0.674, Prithvi-CROMA) is between two
  clean models and stands.
- λ sweep (E3). **Still the highest-value remaining experiment**, and not covered by the 2026-08-05
  relaunch, which fixes λ at 1000.
- Port AdaLoRA into `peft_methods.py`; its rank-allocation schedule does not fit the shared
  `finetune()` signature. IA³ no longer belongs on this list - all three of its arms are in the
  2026-08-05 relaunch.
- Prior-matched support sampling on Rabi (A5). Not covered by the relaunch either.
- Multi-temporal re-extraction for the non-AlphaEarth models. AlphaEarth wins on Rabi partly
  because it is the only model receiving a **time series** while every other model receives a
  single median composite. Part of what is being called "model quality" is an input difference,
  and this is the largest known headroom.
- DISC applied to Rabi as a *method row*, not a baseline. It succeeded on DACIA spatial (+5.36%)
  and Rabi's protocol is purely spatial, so it is better matched to Rabi than it ever was to
  DACIA's headline problem. Feasible because `/tmp/rabi_patch_backup` retains the spectral patch
  statistics DISC needs.
- Investigate C1 and C2.
- Fix D1, D2, D3; correct D4, D5.

---

## H. What is well supported and should be stated confidently

Recorded here so the register is not read as "nothing works".

- **Neither CKA nor SVCCA predicts ensemble benefit.** Errors co-occur 1.65-2.15× more than
  chance. Two datasets, 49 pairs.
- **The competence handicap predicts the sign of the fusion result in advance**, from individual
  scores alone, on two datasets and eight rosters, monotonically.
- **SVE (SVD early fusion) reliably fails**: 0 of 5 folds in *every* configuration on *both*
  datasets, −15.8 to −23.0 points, despite retaining ~89% explained variance.
- **Stacking's learned weights do not transfer under shift**: CROMA received ~30% meta-weight
  influence where it deserved ~90%, because the meta-learner is fitted on the pre-shift regime.
- **Backbone dominance does not transfer across datasets** (B2).
- **Few-shot PEFT helps only under genuine distribution shift** and actively harms without one.
- **The Rabi pipeline is leak-free**, established by label permutation, not by assertion.
- **PEFT cannot rescue degenerate embeddings** - all four methods return identical numbers when
  inputs are duplicated, which is a clean negative control.
