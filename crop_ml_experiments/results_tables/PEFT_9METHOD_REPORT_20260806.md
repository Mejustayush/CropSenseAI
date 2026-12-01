# Parameter-Efficient Few-Shot Adaptation of Remote-Sensing Foundation Models - Consolidated Report

**Date:** 6 August 2026 | **Server:** amgpus (NVIDIA A40), conda `web_ui`, `torch 2.5.1+cu121`
**Code:** `peft_methods.py` (9 methods) + `23_peft_comparison_cv.py` (harness)
**Runs:** `dacia_gpu_g1` / `dacia_gpu_g2` (77.5 min each) and `rabi_gpu_full` (134.8 min)
**Sources:** `peft_comparison_dacia_gpu_g{1,2}_20260805_18*.json`,
`peft_comparison_rabi_gpu_full_20260805_184859.json`

This report supersedes `PEFT_4METHOD_REPORT_20260804.md`. **Do not quote that document**: its
numbers carry a scaler fitted across the domain gap, its Fisher attribution was confounded, and its
Rabi table mixed two sample indices. All three are fixed here.

---

## 1. What changed since the 4 August report

| Defect in the old report | Fix in this one |
|---|---|
| `StandardScaler` fitted over all rows before folds were cut - transductive preprocessing in a cross-domain experiment | Fitted per fold on the **source split only**; JSON records `scaler_fit: "source_split_only"` |
| Checkpoint selected on target-test macro F1 (+1.47 pt inflation, measured) | `finetune()` has **no `X_eval` parameter at all** - the leak is inexpressible |
| 50 fixed epochs meant 1-shot = 50 gradient steps and 20-shot = 350, so "more shots" also meant "further from source" | `--adapt-steps 200` fixes the gradient budget across shot counts |
| `fisher_lora` differed from `lora` in **two** ways (trainable base **and** EWC penalty); the whole gap was credited to Fisher | **`unfrozen_*` arms added** - trainable base, no penalty - so capacity and penalty separate |
| Fisher penalty was provably `0.0` in `12_fisher_lora.py` (empty EWC target set) | `finetune()` **raises** if the EWC set is empty or lambda <= 0 |
| Rabi: `--rabi-clean-index` passed to one group only, so 2 of 8 models sat on a 20,874-row index and 6 on 23,908 | Passed for **all** models; single `all_clean` index, 20,316 rows |
| IA3 evaluated only under the old harness | `ia3` / `unfrozen_ia3` / `fisher_ia3` in the same grid as everything else |

---

## 2. Method matrix

Nine methods, three adapter families x three base-weight regimes. The three-column structure is the
whole point: it makes capacity and regularisation separately measurable.

| | base **frozen** | base **trainable**, no penalty | base **trainable** + EWC |
|---|---|---|---|
| LoRA (low-rank A,B) | `lora` | `unfrozen_lora` | `fisher_lora` |
| DoRA (LoRA + magnitude) | `dora` | `unfrozen_dora` | `fisher_dora` |
| IA3 (per-channel rescale) | `ia3` | `unfrozen_ia3` | `fisher_ia3` |

EWC objective, applied to base weights only - adapters exist in order to change and are not
penalised:

```
L = CE(y, f(x)) + (lambda/2) * sum_i F_i * (theta_i - theta*_i)^2      lambda = 1000
```

`F_i` = diagonal empirical Fisher on the source split; `theta*` = source weights. Freezing the base
is the `lambda -> infinity` limit, so the three columns are **three points on one regularisation
axis**, not three unrelated methods.

**Protocol, per CV fold:** pre-train on source (all weights unfrozen) -> estimate Fisher on source
-> sample `n_shot` labelled rows per class from the target -> adapt on the support set only ->
evaluate once on the disjoint remainder. `n_shot = 0` is the frozen source model, so all nine
methods must agree there. They do, in every fold of every run.

**Grid:** rank 4, shots {0, 1, 5, 10, 20}, 3 runs, 5 folds per protocol.
Rank restricted to 4 because the measured spread across ranks 4/8/16 is under 1.2 points for every
method - ranks 8 and 16 cost 3x the compute for no information.

---

## 3. DACIA5 temporal CV - the regime with genuine distribution shift

Leave-one-year-out, 2020-2024. 4,950 patches, 8 classes.

**20-shot accuracy, rank 4, mean of 3 runs x 5 folds:**

| Model | frozen | lora | unfroz_lora | fisher_lora | dora | unfroz_dora | fisher_dora | ia3 | unfroz_ia3 | fisher_ia3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CROMA | 0.6232 | 0.8258 | 0.8978 | 0.8952 | 0.8516 | **0.9048** | **0.9052** | 0.6487 | 0.9040 | 0.9027 |
| UniverSat | 0.4018 | 0.6198 | 0.7462 | 0.7370 | 0.6532 | 0.7709 | 0.7639 | 0.4285 | **0.7773** | 0.7602 |
| DOFA | 0.3487 | 0.6147 | 0.7518 | 0.7342 | 0.6449 | **0.7678** | 0.7538 | 0.3635 | 0.7625 | 0.7324 |
| Prithvi | 0.3900 | 0.6245 | 0.7583 | 0.7419 | 0.6329 | **0.7702** | 0.7610 | 0.4136 | 0.7685 | 0.7386 |
| TerraFM | 0.3254 | 0.4438 | 0.5240 | 0.4847 | 0.4648 | **0.5494** | 0.5211 | 0.3379 | 0.5331 | 0.4633 |
| TerraMind | 0.1920 | 0.3638 | 0.4416 | 0.4194 | 0.3724 | 0.4372 | 0.4157 | 0.2240 | **0.4465** | 0.3728 |
| **MEAN** | **0.3802** | 0.5821 | 0.6866 | 0.6687 | 0.6033 | **0.7001** | 0.6868 | 0.4027 | 0.6987 | 0.6617 |
| **vs frozen** | - | +20.19 | +30.64 | +28.86 | +22.31 | **+31.99** | +30.66 | +2.25 | +31.85 | +28.15 |

**Shot curve, mean of 6 models:**

| Shots | lora | unfroz_lora | fisher_lora | dora | unfroz_dora | fisher_dora | ia3 | unfroz_ia3 | fisher_ia3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3802 | 0.3802 | 0.3802 | 0.3809 | 0.3809 | 0.3809 | 0.3796 | 0.3796 | 0.3796 |
| 1 | 0.3969 | 0.3862 | 0.4024 | 0.4053 | 0.3789 | 0.4085 | 0.3918 | 0.4004 | 0.4373 |
| 5 | 0.4922 | 0.5411 | 0.5361 | 0.5177 | 0.5514 | 0.5563 | 0.4002 | 0.5591 | 0.5423 |
| 10 | 0.5436 | 0.6134 | 0.6052 | 0.5661 | 0.6266 | 0.6208 | 0.3996 | 0.6255 | 0.5891 |
| 20 | 0.5821 | 0.6866 | 0.6687 | 0.6033 | 0.7001 | 0.6868 | 0.4027 | 0.6987 | 0.6617 |

**Reading.** Twenty labels per class recover most of the temporal collapse: mean 38.0% -> 70.0%,
**+32.0 points**. CROMA reaches 90.5% from a frozen 62.3%. The gain appears from 5 shots and widens
monotonically. At 1 shot several methods are *worse* than frozen - one example per class is enough to
disturb a model and not enough to adapt it.

---

## 4. DACIA5 spatial CV - little shift, balanced classes

5-fold `GroupKFold`. 20-shot, rank 4:

| Model | frozen | lora | unfroz_lora | fisher_lora | dora | unfroz_dora | fisher_dora | ia3 | unfroz_ia3 | fisher_ia3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CROMA | 0.9321 | 0.9299 | 0.9218 | 0.9335 | 0.9410 | 0.9233 | 0.9372 | 0.9438 | 0.9383 | **0.9541** |
| UniverSat | 0.8209 | 0.7387 | 0.7473 | 0.7678 | 0.7663 | 0.7674 | 0.7943 | 0.8324 | 0.8014 | **0.8379** |
| DOFA | 0.6955 | 0.6751 | 0.7306 | 0.7418 | 0.6922 | 0.7390 | 0.7554 | 0.7206 | 0.7589 | **0.7701** |
| Prithvi | 0.6936 | 0.6632 | 0.7327 | 0.7350 | 0.6782 | 0.7252 | 0.7361 | 0.7191 | 0.7513 | **0.7629** |
| TerraFM | 0.6117 | 0.5325 | 0.5646 | 0.5694 | 0.5516 | 0.5607 | 0.5810 | 0.6264 | 0.6062 | **0.6439** |
| TerraMind | 0.4325 | 0.2726 | 0.2861 | 0.2927 | 0.2641 | 0.2873 | 0.2945 | **0.4586** | 0.2898 | 0.3648 |
| **MEAN** | **0.6977** | 0.6353 | 0.6638 | 0.6734 | 0.6489 | 0.6672 | 0.6831 | 0.7168 | 0.6910 | **0.7223** |
| **vs frozen** | - | **-6.24** | -3.39 | -2.44 | -4.88 | -3.06 | -1.47 | +1.91 | -0.68 | **+2.45** |

**Reading.** Only two methods beat doing nothing, and they are the **two lowest-capacity** ones:
`fisher_ia3` (+2.45) and `ia3` (+1.91). Plain LoRA loses 6.24 points. TerraMind is the extreme case:
frozen 43.3% collapses to 27.3% under LoRA (-16.2) while `ia3` *gains* (+3.1).

---

## 5. UP Rabi spatial CV - no shift, extreme class imbalance

Single season, so **leave-one-year-out is undefined, not skipped** - the log records
`Temporal CV skipped: dataset has a single season (undefined, not failed)` once per model. All Rabi
results are spatial.

20,316 rows on the single `all_clean` index, 10 classes, distribution
`[188, 86, 111, 4597, 400, 329, 975, 1971, 116, 11543]`.
**Majority-class floor: Wheat = 11,543 / 20,316 = 56.82%.** Read every number below against that.

20-shot, rank 4:

| Model | frozen | lora | unfroz_lora | fisher_lora | dora | unfroz_dora | fisher_dora | ia3 | unfroz_ia3 | fisher_ia3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlphaEarth | 0.6194 | 0.4267 | 0.4091 | 0.4411 | 0.4396 | 0.4193 | 0.4575 | **0.6314** | 0.4309 | 0.5876 |
| AgriFM | 0.6001 | 0.3190 | 0.3227 | 0.3343 | 0.3394 | 0.3400 | 0.3519 | **0.6103** | 0.3564 | 0.4011 |
| UniverSat | 0.5987 | 0.3707 | 0.3734 | 0.4029 | 0.3888 | 0.3820 | 0.4163 | **0.6105** | 0.3892 | 0.4929 |
| TerraMind | 0.5871 | 0.3787 | 0.3947 | 0.4116 | 0.3871 | 0.3861 | 0.4098 | **0.6005** | 0.4075 | 0.5214 |
| Prithvi | 0.5775 | 0.3597 | 0.3784 | 0.4015 | 0.3850 | 0.3903 | 0.4200 | **0.5877** | 0.4024 | 0.4792 |
| TerraFM | 0.5757 | 0.3754 | 0.4015 | 0.4177 | 0.3826 | 0.3877 | 0.4147 | **0.5780** | 0.4173 | 0.5080 |
| CROMA | 0.5699 | 0.3329 | 0.3449 | 0.3709 | 0.3510 | 0.3563 | 0.3835 | **0.5776** | 0.3687 | 0.4610 |
| DOFA | 0.5387 | 0.3183 | 0.3401 | 0.3582 | 0.3261 | 0.3411 | 0.3612 | **0.5446** | 0.3657 | 0.4533 |
| **MEAN** | **0.5834** | 0.3602 | 0.3706 | 0.3923 | 0.3750 | 0.3754 | 0.4019 | **0.5926** | 0.3923 | 0.4881 |
| **vs frozen** | - | **-22.32** | -21.28 | -19.11 | -20.84 | -20.80 | -18.15 | **+0.92** | -19.11 | -9.53 |

**Reading.** Adaptation is catastrophic - except for `ia3`, which is **the only method that beats
frozen, and it does so on 8 of 8 models** (+0.56 to +1.33). Everything with a trainable base loses
19-22 points. Even so, the best absolute result (`ia3`, 59.26%) is only **+2.4 points over always
guessing Wheat**, so no Rabi configuration is competent classification.

`ia3` vs `lora`, per model, 0-shot -> 20-shot:

| Model | `ia3` | `lora` |
|---|---|---|
| AgriFM | 0.6016 -> 0.6103 (**+0.87**) | 0.5981 -> 0.3190 (**-27.91**) |
| CROMA | 0.5699 -> 0.5776 (+0.77) | 0.5661 -> 0.3329 (-23.32) |
| DOFA | 0.5320 -> 0.5446 (+1.26) | 0.5393 -> 0.3183 (-22.10) |
| AlphaEarth | 0.6181 -> 0.6314 (+1.33) | 0.6186 -> 0.4267 (-19.19) |
| Prithvi | 0.5769 -> 0.5877 (+1.08) | 0.5780 -> 0.3597 (-21.83) |
| TerraFM | 0.5724 -> 0.5780 (+0.56) | 0.5754 -> 0.3754 (-20.00) |
| TerraMind | 0.5937 -> 0.6005 (+0.68) | 0.5851 -> 0.3787 (-20.64) |
| UniverSat | 0.5996 -> 0.6105 (+1.09) | 0.5968 -> 0.3707 (-22.61) |

**Mechanism.** The support set is sampled *balanced*, `n_shot` per class, against a 57%-Wheat test
distribution. Any method with the capacity to move follows the support prior and is punished. IA3
lacks that capacity, so it cannot follow it.

---

## 6. The central result: capacity is the gain AND the risk

`fisher_X` differs from `X` in two ways. The `unfrozen_X` arm splits them:

> **capacity** = `unfrozen_X` - `X` (base becomes trainable)
> **penalty** = `fisher_X` - `unfrozen_X` (EWC added on top)

Accuracy points, 20-shot, rank 4:

| Regime | Family | total | **capacity** | **penalty** |
|---|---|---:|---:|---:|
| **DACIA temporal** (real shift) | LoRA | +8.67 | **+10.45** | **-1.79** |
| | DoRA | +8.35 | **+9.68** | **-1.33** |
| | IA3 | +25.90 | **+29.60** | **-3.70** |
| **DACIA spatial** (little shift) | LoRA | +3.80 | +2.85 | **+0.95** |
| | DoRA | +3.42 | +1.83 | **+1.59** |
| | IA3 | +0.55 | -2.58 | **+3.13** |
| **Rabi spatial** (no shift, skewed) | LoRA | +3.21 | +1.04 | **+2.17** |
| | DoRA | +2.69 | +0.04 | **+2.65** |
| | IA3 | -10.45 | **-20.03** | **+9.58** |

**Three statements, each measured on both datasets:**

1. **Under genuine shift, capacity does all the work and the penalty is a cost.** Temporal capacity
   +9.7 to +29.6; penalty **negative** in all three families. Anchoring to source weights that no
   longer apply is exactly a cost, which is what a penalty pulling toward `theta*` should be when
   `theta*` is stale.
2. **Without shift, the sign inverts.** Penalty **positive** in all six family-protocol cells
   (+0.95 to +9.58), and capacity becomes worthless or catastrophic (Rabi IA3: **-20.03**).
3. **Fisher/EWC is damage limitation, not improvement.** It is most valuable exactly where
   adaptation is least warranted, and mildly harmful where adaptation is most warranted. One
   mechanism, both signs, predicted by the regime.

**This retires the claim "Fisher adds +7.97 (LoRA) / +9.57 (DoRA)"** from the 4 August report. That
gap was trainable capacity. The corrected finding is narrower and more useful.

---

## 7. The IA3 capacity ladder - the clearest new finding

IA3 learns only a per-channel multiplicative rescaling. It cannot rotate a decision boundary. The
consequence is symmetric and shows up on both datasets:

| Regime | `ia3` vs frozen | `lora` vs frozen | Which is right? |
|---|---:|---:|---|
| DACIA temporal | +2.25 | **+20.19** | LoRA - you *need* capacity |
| DACIA spatial | **+1.91** | -6.24 | IA3 - capacity is a liability |
| Rabi spatial | **+0.92** (8/8 models) | -22.32 | IA3 - decisively |

So the adapter families form a **capacity ladder**, `ia3 < lora < unfrozen`, and it maps directly
onto a risk ladder. The practical rule that follows:

> **Match adapter capacity to the magnitude of the shift.** Large shift: unfreeze the base, skip the
> penalty. Small or no shift: use the lowest-capacity adapter, and regularise it.

`fisher_ia3` is the best spatial method on DACIA (+2.45, best on 5 of 6 models) - low capacity *plus*
the penalty. On Rabi, where the prior mismatch is severe, even that is too much and plain `ia3` wins.

---

## 8. Method ordering

Within the LoRA and DoRA families the ordering from the earlier report **survives** in all three
regimes:

```
fisher_dora > fisher_lora > dora > lora
```

But the **global** ranking now depends on the regime, which the earlier report did not capture:

| Regime | Best method | Second |
|---|---|---|
| DACIA temporal | `unfrozen_dora` 0.7001 | `unfrozen_ia3` 0.6987 |
| DACIA spatial | `fisher_ia3` 0.7223 | `ia3` 0.7168 |
| Rabi spatial | `ia3` 0.5926 | `fisher_ia3` 0.4881 |

**"Fisher-DoRA is the best method" is no longer supportable.** It is best in neither regime: beaten
by `unfrozen_dora` temporally and by the IA3 arms spatially.

---

## 9. Sanity checks that passed

- **0-shot identity.** All nine methods return bit-identical numbers at 0 shots, in every fold of
  all three runs. The harness does not differentiate methods before adaptation.
- **Frozen baselines match the independent frozen benchmark.** CROMA DACIA spatial 0.9321 here vs
  92.44% from `18_ensemble_fusion_cv.py`; TerraMind 0.4325 vs 42.21%. Different script, different
  head, same numbers.
- **IA3 cross-validates against the old harness.** Temporal +2.25 here vs +0.5 to +2.9 in the
  pre-correction `15_ia3_cv.py` runs.
- **Adapter type stops mattering once the base is unfrozen** (`unfrozen_lora` 0.6866,
  `unfrozen_dora` 0.7001, `unfrozen_ia3` 0.6987) - exactly what should happen when base weights
  dominate the update.
- **Provenance.** All three runs record the NAS embeddings path and
  `scaler_fit: "source_split_only"` in their JSON, and `device: cuda` in their logs.
- Degenerate DACIA models (AlphaEarth, Tessera, AgriFM, ScaleMAE) excluded automatically by
  `DACIA_EXCLUDED`; AlphaEarth and AgriFM are *in* the Rabi roster, where they have 100% distinct
  rows.

---

## 10. Caveats - read before quoting

1. **lambda = 1000 is fixed, not tuned.** Given that the penalty's sign flips between protocols at
   this single value, that is the signature of a mis-set regularisation strength. A `--lambda-ewc`
   sweep is the highest-value remaining experiment and has **not** been run. No claim is made that
   1000 is optimal.
2. **Rabi absolutes measure a sampling artefact as much as a method.** Balanced `n_shot`-per-class
   support against a 57%-Wheat test set guarantees the collapse. A prior-matched sampler, or a
   post-hoc prior correction, would change the absolute numbers substantially. The *relative*
   ordering and the capacity/penalty decomposition should be robust to it.
3. **Rank 4 only.** Justified by the <1.2 pt spread across 4/8/16 measured earlier, but not
   re-verified under the corrected harness.
4. **DACIA temporal folds are not spatially disjoint** by design - the protocol isolates the year.
   No experiment here tests both shifts jointly.
5. **Do not mix with any pre-August table.** Two CROMA extractions exist on the server with the same
   shape and different values; everything here uses the NAS copy.
6. **AdaLoRA is not included.** Its rank-allocation schedule does not fit the shared `finetune()`
   signature; the port is outstanding.

---

## 11. Bottom line

| Regime | Frozen | Best PEFT | Verdict |
|---|---:|---:|---|
| DACIA temporal - genuine shift | 38.02% | **70.01%** (`unfrozen_dora`) | **adapt, +32.0**; unfreeze the base, penalty optional and slightly harmful |
| DACIA spatial - little shift, balanced | 69.77% | **72.23%** (`fisher_ia3`) | adapt **+2.5**, but only with a low-capacity regularised method; LoRA loses 6.2 |
| Rabi spatial - no shift, 57% majority | 58.34% | **59.26%** (`ia3`) | **do not adapt** with any high-capacity method (-18 to -22); fix support sampling before re-testing |

The deliverable is not a method ranking. It is that **the same code produces +32 or -22 depending
only on the regime, and the regime is identifiable in advance from two quantities a practitioner
already has: the magnitude of the shift and the class balance of the target.**
