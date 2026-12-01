# Clean Sweep Report - 2026-08-10

Every number below comes from one consistent, verified configuration. This run
replaces **all** earlier PEFT results, which are archived under
`results/superseded_pre_20260810/`.

**Configuration**: 9 adapter configurations x ranks {4, 8, 16} x shots {0, 1, 5, 10, 20}
x 3 seeds, `--adapt-steps 200`, scaler fitted on the source split only.
DACIA5 = 6 backbones, field-blocked spatial CV (KMeans over 116 field centroids).
UP Rabi = 9 backbones on the all-clean index (20,803 rows; 20,249 after the >=100
class filter).

**What changed since the previous run, and why the old numbers were wrong**

| Defect | Effect |
|---|---|
| TerraMind + AgriFM fed reflectance [0,1] where the model expects raw DN | 25.8% and 77.6% of DACIA training rows collapsed to a single vector |
| MLLS/Table 2 read a stale local embedding store | CROMA raw 2024 accuracy wrong by 17 points |
| DACIA spatial CV grouped by `patch_id` | 89 of 116 fields split across folds; ~5 points of leakage |
| Rabi aligned index lacked Tessera | core index changed 24,580 -> 24,501 |

---

## 1. DACIA5 - Temporal Shift (leave-one-year-out, 5 folds, averaged)

**Correction (this heading previously read "source 2020-2023 -> target 2024",
which was wrong).** The PEFT temporal protocol is **leave-one-year-out**: each of
the five years 2020, 2021, 2022, 2023, 2024 is held out in turn and the numbers
below are the mean over those five folds. The fixed "train 2020-23, test 2024"
split is used by two *other* experiments - the frozen baselines and the MLLS
label-shift test in section 6 - so those are not directly comparable to this table.

Two consequences worth stating in the paper:

- Only the Year_2024 fold is forward in time. In the other four folds the training
  set contains years *later* than the test year, which is not a deployment
  scenario. The leave-one-year-out mean therefore measures "robustness to an unseen
  year", not "predicting the future".
- Per-fold spread is large and the mean hides it. Prithvi's 0-shot accuracy runs
  0.2534 (2020), 0.2620 (2021), 0.4735 (2022), 0.5965 (2023), 0.3881 (2024).

Best configuration per backbone at 20 shots, rank 4.

| Foundation Model | 0-shot (frozen) | Best config @20 | Adapted Acc | $\Delta$ Accuracy | Verdict |
|---|---|---|---|---|---|
| **TERRAMIND** | 72.48% | unfrozen_lora | **94.95%** | +22.47% | SUCCESS |
| **CROMA** | 62.22% | fisher_dora | **90.52%** | +28.30% | SUCCESS |
| **AGRIFM** | 59.52% | fisher_ia3 | **86.74%** | +27.22% | SUCCESS |
| **PRITHVI** | 39.47% | unfrozen_dora | 77.02% | +37.55% | SUCCESS |
| **DOFA** | 34.72% | unfrozen_dora | 76.78% | +42.06% | SUCCESS |
| **TERRAFM** | 32.13% | unfrozen_dora | 54.94% | +22.81% | PARTIAL |

Adaptation gains are large everywhere: **+22 to +42 accuracy points**. Five of six
backbones clear 75%; TerraFM does not clear 60% and is the one genuine failure.

## 2. DACIA5 - Spatial Shift (field-blocked CV, 0 fields shared between folds)

| Foundation Model | 0-shot (frozen) | Best config @20 | Adapted Acc | $\Delta$ Accuracy | Verdict |
|---|---|---|---|---|---|
| **TERRAMIND** | 88.01% | fisher_ia3 | **94.72%** | +6.70% | SUCCESS |
| **CROMA** | 84.46% | fisher_dora | **90.47%** | +6.01% | SUCCESS |
| **AGRIFM** | 84.59% | fisher_ia3 | 86.85% | +2.26% | SUCCESS |
| **PRITHVI** | 62.03% | unfrozen_ia3 | 73.24% | +11.21% | SUCCESS |
| **DOFA** | 58.81% | fisher_ia3 | 72.35% | +13.54% | SUCCESS |
| **TERRAFM** | 52.58% | unfrozen_ia3 | 58.76% | +6.18% | PARTIAL |

The frozen baseline is already 84-88% for the three strongest backbones, so there is
far less to gain than under temporal shift. **This is the signature of a small shift.**

## 3. UP Rabi - Spatial Shift (blocked CV, all-clean index)

| Foundation Model | 0-shot (frozen) | Best config @20 | Adapted Acc | $\Delta$ Accuracy | Verdict |
|---|---|---|---|---|---|
| **TESSERA** | 62.90% | ia3 | **64.21%** | +1.31% | MARGINAL |
| **GSE** | 62.03% | ia3 | 63.50% | +1.47% | MARGINAL |
| **AGRIFM** | 60.86% | ia3 | 61.36% | +0.51% | MARGINAL |
| **UNIVERSAT** | 59.41% | ia3 | 61.19% | +1.78% | MARGINAL |
| **TERRAFM** | 57.36% | ia3 | 58.65% | +1.29% | MARGINAL |
| **TERRAMIND** | 59.19% | ia3 | 58.43% | **-0.75%** | DO NOT ADAPT |
| **PRITHVI** | 57.95% | ia3 | 57.46% | **-0.50%** | DO NOT ADAPT |
| **CROMA** | 56.55% | ia3 | 57.33% | +0.79% | MARGINAL |
| **DOFA** | 54.29% | ia3 | 55.67% | +1.38% | MARGINAL |

Adaptation gains at most **+1.78 points**, and **negative for two of nine backbones**.
IA<sup>3</sup>, the lowest-capacity adapter in the set, is the best configuration for
**all nine** backbones without exception. The majority-class floor on this index is
55.4% (Wheat), so several backbones sit only 1-3 points above the trivial baseline.

## 4. The decomposition: where does the gain actually come from?

For each family, `capacity = unfrozen_X - X` (the value of unfreezing the backbone)
and `penalty = fisher_X - unfrozen_X` (the value of the EWC/Fisher term on top).
Accuracy points at 20 shots, rank 4.

| Dataset / protocol | family | capacity | penalty |
|---|---|---|---|
| DACIA temporal | lora | **+0.034 to +0.137** | -0.016 to +0.000 |
| DACIA temporal | dora | **+0.030 to +0.137** | -0.009 to +0.000 |
| DACIA temporal | ia3 | **+0.195 to +0.399** | -0.070 to +0.000 |
| DACIA spatial | lora | +0.018 to +0.098 | -0.018 to +0.003 |
| DACIA spatial | ia3 | -0.003 to +0.109 | -0.004 to +0.016 |
| **Rabi spatial** | lora | -0.008 to +0.042 | **+0.000 to +0.018** |
| **Rabi spatial** | dora | -0.014 to +0.023 | **+0.008 to +0.024** |
| **Rabi spatial** | ia3 | **-0.160 to -0.251** | **+0.049 to +0.153** |

**This table is the central result.** The two datasets invert:

- **DACIA under real temporal shift**: capacity is worth +3 to +40 points, and the
  Fisher penalty is worth approximately **zero or slightly negative**. The gain comes
  from letting the backbone move, not from constraining it.
- **Rabi under little shift**: capacity is worth **nothing or is actively harmful**
  (unfreezing IA<sup>3</sup> costs 16-25 points), while the Fisher penalty is
  consistently **positive**, up to +15.3 points. Here the constraint is what earns
  the accuracy.

## 5. Rank sensitivity

Across every backbone and both datasets, moving from rank 4 to rank 16 changes
accuracy by **0.2 to 0.6 points**, against per-cell standard deviations of 2-5 points.
IA<sup>3</sup> is bit-identical across ranks, correctly, since it has no rank
parameter. **Rank is not a meaningful factor in this problem**, which matters because
it means the capacity effect in section 4 is not simply "more parameters".

## 6. Label shift is not the mechanism (MLLS, DACIA 2024)

| Model | Raw acc | MLLS-corrected | $\Delta$ acc | $\Delta$ F1 |
|---|---|---|---|---|
| TERRAMIND | 69.31% | 72.53% | +3.22% | +0.0230 |
| CROMA | 63.73% | 65.00% | +1.27% | -0.0169 |
| AGRIFM | 49.95% | 51.12% | +1.17% | -0.0135 |
| PRITHVI | 36.46% | 36.66% | +0.20% | -0.0132 |
| DOFA | 27.66% | 27.86% | +0.20% | +0.0039 |
| TERRAFM | 26.78% | 26.98% | +0.20% | -0.0108 |

Maximum-likelihood label-shift correction recovers **0.20 to 3.22 points against
deficits of 25 to 43 points**. The estimator converges; the assumption it rests on is
false. The 2024 collapse is **covariate shift**, not prior shift, so no reweighting
scheme can fix it and representation-level adaptation is required. This single cheap
experiment eliminates the entire family of prior-correction methods.

## 7. How much of the spatial score is spatial leakage?

Blocked CV guarantees no field is shared between folds, but blocks touch, so a test
field can lie metres from a training field. Buffered CV removes training rows within
X metres of any test field. Because that also shrinks the training set, each buffer is
paired with a control that drops the **same number** of rows at random.

TerraMind, spatial, 20 shots, rank 4:

| Condition | lora | fisher_dora |
|---|---|---|
| no buffer | 92.72% | 94.53% |
| 200 m buffer | 92.21% | 93.68% |
| 200 m random control | 93.19% | 94.58% |
| **leakage at 200 m** | **-0.98%** | **-0.90%** |
| 500 m buffer | 85.48% | 91.13% |
| 500 m random control | 92.74% | 94.13% |
| **leakage at 500 m** | **-7.26%** | **-3.00%** |

Random removal is flat (92.74-93.19%), so the decline is **not** loss of training
data. Fields within 500 m of a test field carry real predictive information about it.

Two things follow. First, the reported spatial numbers estimate *"a new field in an
already-surveyed region"*; for *"a new region with no local labels"* they are
optimistic by up to 7 points, and that must be stated. Second, **fisher_dora loses
only 3.0 points where plain lora loses 7.3** - the regularised adapter depends less on
spatial proximity and so degrades more gracefully when the deployment region changes.

---

## What Improved

Correcting the input scaling turned TerraMind from the weakest DACIA backbone into the
strongest: its temporal 20-shot accuracy moved from 41.57% to 94.88% in the paired
comparison, and every cell of its table moved between +45 and +71 points. AgriFM
became usable at all - its previous DACIA test store was one vector repeated 1,023
times. Replacing the `patch_id` spatial grouping removed a leak that had 89 of 116
fields split across folds. Adding Tessera to the Rabi index gave a ninth backbone, and
it is the **best** frozen model on that dataset at 62.90%.

## Conclusion & Verdict

The two datasets do not merely differ in difficulty; they **invert the correct
choice of adapter**, and that inversion is the contribution.

Under genuine temporal shift on DACIA5, the deficit is 25-43 points, label-shift
correction recovers under 3.3 of them, and the winning move is **capacity**: unfreeze
the backbone and adapt hard, for +22 to +42 points. The Fisher penalty contributes
approximately nothing here, which retires the earlier claim that it was worth +7.97
and +9.57 points.

Under the near-absence of shift on UP Rabi, the same code with the same settings gains
at most +1.78 points and **loses** accuracy on two of nine backbones. Capacity becomes
a liability - unfreezing IA<sup>3</sup> costs 16-25 points - while the Fisher penalty
becomes worth up to +15.3. The lowest-capacity adapter in the set wins for all nine
backbones.

The applied conclusion is therefore a decision rule rather than a leaderboard:
**measure the shift before choosing the adapter.** Cheap diagnostics computable from
source labels plus unlabelled target features alone - the MLLS residual, a
domain-classifier AUC, and target prior skew - decide between "adapt hard", "adapt with
the lowest-capacity regularised adapter", and "do not adapt at all". Reporting a
single best PEFT method across datasets, which is what the literature generally does,
is the one conclusion this data does not support.
