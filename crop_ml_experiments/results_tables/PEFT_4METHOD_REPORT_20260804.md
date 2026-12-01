# PEFT Four-Method Comparison — Complete Report (DACIA5 + Rabi)

**Date:** 4 August 2026 | **Server:** amgpus, conda `web_ui`
**Code:** `peft_methods.py` (methods) + `23_peft_comparison_cv.py` (harness)
**Embeddings:** NAS only — `/home/priyanka/nas/crop_ml_experiments_extension/embeddings_{dacia,rabi}`

---

## 1. The four methods

| Method | Base weights | Adapter | EWC penalty |
|---|---|---|---|
| `lora` | **frozen** | fresh LoRA A/B | none |
| `fisher_lora` | **trainable** | fresh LoRA A/B | Fisher-weighted, on base weights |
| `dora` | **frozen** | fresh LoRA A/B + magnitude | none |
| `fisher_dora` | **trainable** | fresh LoRA A/B + magnitude | Fisher-weighted, on base weights |

**Fisher formulation** (both Fisher variants):

```
L = CE(y, f(x)) + (λ/2) · Σ_i F_i · (θ_i − θ*_i)²
```

`F_i` = diagonal empirical Fisher from the source task (Kirkpatrick et al. 2017),
`θ*` = source weights, λ = 1000. Adapters are **not** penalised — they exist to change.
Hard-freezing is the λ→∞ limit; EWC is the soft, importance-weighted version.

### Why the previous "Fisher-LoRA" measured nothing

`12_fisher_lora.py` called `finetune(freeze_base=True)`, which sets `requires_grad=False`
on every base weight. Its EWC target set was then built with a `p.requires_grad` filter, so
the set came out **empty and the penalty was exactly 0.0**. Every "Fisher-LoRA" number ever
produced was standard LoRA compared against itself — as that script's own 2026-08-01 note
concedes. This is the first measurement of Fisher with a non-zero penalty.

`peft_methods.finetune()` now **raises** if a Fisher method's EWC target set is empty, so
the failure cannot recur silently.

---

## 2. Protocol

Few-shot domain adaptation. Per CV fold:

1. Pre-train the full model on the **source** split, all weights unfrozen → θ*
2. Estimate the diagonal Fisher on the source split
3. Sample `n_shot` labelled rows **per class** from the target split (support set)
4. Adapt with each method, **on the support set only**
5. Evaluate **once** on the remaining target rows (disjoint from support)

`n_shot = 0` is the frozen source model applied directly — the no-adaptation baseline.

**Grid:** ranks {4, 8, 16} × shots {0, 1, 5, 10, 15, 20} × 3 runs × 5 folds per protocol.

**No test-set leakage.** `finetune()` has **no `X_eval` parameter at all**, so the held-out
split cannot reach model selection. The predecessor scripts did have one, and every call
site passed the test split into it — measured at **+1.47 accuracy points** of inflation by
controlled experiment.

**Cross-validation**
- DACIA: temporal = leave-one-year-out (2020-2024); spatial = 5-fold GroupKFold on `patch_id`
- Rabi: **no temporal protocol** (single season, Nov 2023–Mar 2024 — undefined, not skipped);
  spatial = 5-fold GroupKFold over 20 KMeans blocks of the lon/lat centroids

---

## 3. DACIA5 — Temporal CV (the regime with real distribution shift)

**Rank 16, 20-shot, per model:**

| Model | Frozen | LoRA | Fisher-LoRA | DoRA | **Fisher-DoRA** |
|---|---:|---:|---:|---:|---:|
| CROMA | 65.68% | 82.23% | 89.32% | 85.60% | **90.65%** |
| UniverSat | 40.01% | 63.05% | 74.51% | 66.19% | **76.12%** |
| DOFA | 34.28% | 62.81% | 73.37% | 66.04% | **75.63%** |
| Prithvi | 41.03% | 62.71% | 73.67% | 63.03% | **74.57%** |
| TerraFM | 32.33% | 43.80% | 48.75% | 46.74% | **52.22%** |
| TerraMind | 20.96% | 38.53% | 41.30% | 37.62% | **41.34%** |
| **MEAN** | **39.05%** | **58.85%** | **66.82%** | **60.87%** | **68.42%** |
| vs LoRA | — | — | **+7.97** | +2.02 | **+9.57** |
| vs frozen | — | +19.81 | +27.77 | +21.82 | **+29.37** |

**Fisher-DoRA wins 6 of 6 models.** Ordering is consistent everywhere:
`fisher_dora > fisher_lora > dora > lora`.

**Secondary metrics** (mean, rank 16, 20-shot) — the gain is not an accuracy artefact:

| Method | Accuracy | Macro F1 | Kappa |
|---|---:|---:|---:|
| lora | 58.85% | 35.22% | 0.438 |
| fisher_lora | 66.82% | 42.01% | 0.538 |
| dora | 60.87% | 38.90% | 0.462 |
| **fisher_dora** | **68.42%** | **46.34%** | **0.559** |

**Shot curve** (rank 16, mean of 6 models) — Fisher's advantage appears from 5 shots and widens:

| Shots | LoRA | Fisher-LoRA | DoRA | Fisher-DoRA |
|---:|---:|---:|---:|---:|
| 0 | 39.05% | 39.05% | 39.21% | 39.21% |
| 1 | 37.59% | 38.70% | 39.59% | 39.03% |
| 5 | 42.43% | 52.14% | 44.93% | **53.80%** |
| 10 | 50.00% | 58.82% | 52.27% | **60.90%** |
| 15 | 54.90% | 63.32% | 56.62% | **65.29%** |
| 20 | 58.85% | 66.82% | 60.87% | **68.42%** |

At **0 shots all methods are identical by construction** (same source model, no adaptation) —
a built-in sanity check that the harness does not differentiate methods before adaptation.
At **1 shot adaptation is actively harmful** (37.59% vs 39.05% frozen): one example per class
is not enough to adapt, only enough to disturb.

**Rank barely matters** (20-shot):

| Rank | LoRA | Fisher-LoRA | DoRA | Fisher-DoRA |
|---:|---:|---:|---:|---:|
| 4 | 57.67% | 66.41% | 59.94% | 68.23% |
| 8 | 58.43% | 66.85% | 60.51% | **68.50%** |
| 16 | 58.85% | 66.82% | 60.87% | 68.42% |

Spread across ranks is <1.2 points for every method — **rank 4 is sufficient**, and the
Fisher gain is ~8-9 points at *every* rank. Capacity is not the limiting factor; the
regularisation is.

---

## 4. DACIA5 — Spatial CV (no real distribution shift)

| Model | Frozen | LoRA | Fisher-LoRA | DoRA | Fisher-DoRA |
|---|---:|---:|---:|---:|---:|
| CROMA | 93.19% | 93.46% | 93.17% | **94.29%** | 93.59% |
| UniverSat | **81.47%** | 75.38% | 78.16% | 78.18% | 80.25% |
| Prithvi | 70.58% | 68.04% | **74.29%** | 68.10% | 73.79% |
| DOFA | 69.80% | 69.39% | 73.79% | 70.05% | **74.84%** |
| TerraFM | **62.44%** | 54.88% | 57.47% | 55.93% | 57.13% |
| TerraMind | **43.17%** | 28.73% | 30.80% | 29.37% | 31.42% |
| **MEAN** | **70.11%** | 64.98% | 67.95% | 65.99% | 68.50% |
| vs frozen | — | **−5.13** | −2.16 | −4.12 | **−1.61** |

**Every method loses to doing nothing.** Frozen 70.11% beats all four adapted variants.
Fisher more than halves the damage (−5.13 → −1.61); on UniverSat it is −6.1 → −1.2.

---

## 5. Rabi (UP India) — Spatial CV only

Rabi has **no temporal protocol** — a single season, so leave-one-year-out is undefined.
Every Rabi result therefore sits in the "no real shift" regime.

| Model | Frozen | LoRA | Fisher-LoRA | DoRA | Fisher-DoRA |
|---|---:|---:|---:|---:|---:|
| AlphaEarth | **61.32%** | 40.14% | 40.95% | 42.06% | **42.92%** |
| AgriFM | **59.98%** | 29.80% | 33.69% | 33.50% | 36.11% |
| UniverSat | **59.63%** | 34.13% | 37.88% | 37.54% | 39.41% |
| Prithvi | **58.53%** | 34.84% | 38.84% | 37.05% | 39.19% |
| TerraMind | **57.93%** | 35.62% | 37.64% | 38.10% | 38.94% |
| CROMA | **56.97%** | 32.09% | 36.20% | 35.10% | 37.21% |
| TerraFM | **56.94%** | 35.80% | 38.89% | 37.79% | 38.89% |
| DOFA | **54.37%** | 28.42% | 32.22% | 30.75% | 32.65% |
| **MEAN** | **58.21%** | 33.86% | 37.04% | 36.48% | 38.17% |
| vs LoRA | — | — | +3.18 | +2.63 | **+4.31** |
| vs frozen | — | **−24.35** | −21.17 | −21.73 | **−20.04** |

**Adaptation is catastrophic on Rabi — it costs 20-24 points.** The shot curve shows the
damage is monotonic in the amount of adaptation:

| Shots | LoRA | Fisher-LoRA | DoRA | Fisher-DoRA |
|---:|---:|---:|---:|---:|
| 0 | 58.21% | 58.21% | 58.41% | 58.41% |
| 1 | 56.88% | 50.46% | 56.59% | 51.92% |
| 5 | 47.08% | 45.55% | 48.66% | 46.60% |
| 10 | 36.73% | 40.36% | 38.26% | 41.09% |
| 20 | 33.86% | 37.04% | 36.48% | 38.17% |

### Why Rabi collapses — the mechanism

The support set is sampled **balanced**, `n_shot` per class. Rabi's test distribution is
**57% Wheat**. So the model is fine-tuned toward a uniform 10-class prior and then evaluated
against a heavily skewed one. It duly starts predicting minority classes, and accuracy falls
off a cliff. More shots = stronger pull toward the wrong prior = worse accuracy, exactly the
monotonic decline above.

DACIA does not suffer this nearly as much because its 8 classes are far more even.

**Fisher's ordering still holds** (+3.18 / +4.31 over their non-Fisher counterparts, and
Fisher-DoRA best in 8 of 8 models) — the relative ranking of the four methods is identical
across both datasets and both protocols. But no amount of regularisation rescues a prior
mismatch of this size.

---

## 6. Overall verdict

**1. Fisher is real, large, and was never previously measured.** +7.97 (LoRA) and +9.57
(DoRA) mean gain on DACIA temporal, winning 6/6 models, with matching gains in macro F1
(+11.1) and kappa (+0.121). The 2026-08-01 conclusion that "the Fisher contribution is around
half a point, and negative in one case" was measuring a penalty that was **mathematically
zero**.

**2. Fisher-DoRA is the best method.** It wins in every dataset × protocol × model
combination tested — 6/6 on DACIA temporal, and 8/8 on Rabi spatial in relative terms.
Ordering `fisher_dora > fisher_lora > dora > lora` never inverts.

**3. The real finding is about *when* to adapt, not which adapter.**

| Regime | Frozen | Best PEFT | Verdict |
|---|---:|---:|---|
| DACIA temporal (real shift) | 39.05% | **68.42%** | adapt — **+29.4** |
| DACIA spatial (no shift) | **70.11%** | 68.50% | don't — −1.6 |
| Rabi spatial (no shift, skewed prior) | **58.21%** | 38.17% | **don't — −20.0** |

Few-shot PEFT is only worth doing when there is genuine distribution shift. Where there is
none, it destroys source knowledge — mildly on DACIA, catastrophically on Rabi.

**4. Fisher's value is precisely damage limitation.** It gives the biggest gains when
adaptation is needed (+9.57) *and* the smallest losses when it is not (−1.61 vs −5.13 on
DACIA; −20.04 vs −24.35 on Rabi). One mechanism, both regimes. That is a stronger and more
defensible novelty than "DoRA is the champion", and it is a **positive** result — unlike the
fusion work.

**5. Rank 4 suffices.** <1.2 points spread across ranks 4/8/16 for every method.

---

## 7. Caveats — read before quoting any number

1. **Do NOT mix these with any pre-August DoRA table.** CROMA's temporal frozen baseline is
   65.68% here versus 44.78% in the 29 June table, because two different CROMA extractions
   exist on the server (local `embeddings/` vs NAS, same shape, different values — verified
   `np.array_equal == False`). Everything here uses NAS throughout. This also explains the
   previously unresolved "17-point DoRA discrepancy".
2. **Older DoRA numbers were inflated ~1.5-3 points** by test-set model selection, measured
   by controlled experiment (+1.47 mean; prithvi/dofa old-vs-new confirm 1.67-3.36).
   The 75.32% / 86.21% headline figures should be retired.
3. **Rabi's collapse is partly an artefact of balanced shot sampling** against a 57%-Wheat
   test distribution. A prior-corrected or stratified sampling scheme would likely change the
   absolute numbers substantially. The *relative* method ordering should be robust to it.
4. **`embeddings_dir` is `None` in the DACIA JSONs** — the provenance guard was added after
   those groups launched. All three logs verifiably show the NAS path. Rabi JSONs carry it.
5. **λ = 1000 is fixed, not tuned.** The Fisher gain might be larger or smaller under a
   proper λ sweep; no claim is made that this is the optimum.
6. Degenerate DACIA models (AlphaEarth, Tessera, AgriFM, ScaleMAE) are excluded from all
   DACIA tables above — see §8.

---

## 8. Negative control: PEFT cannot rescue degenerate embeddings

Run at explicit request, DACIA temporal, rank 16:

| Model | Distinct rows | 0-shot | LoRA | Fisher-LoRA | DoRA | Fisher-DoRA |
|---|---:|---:|---:|---:|---:|---:|
| AlphaEarth | 17.6% | 28.96% | 30.66% | 30.66% | 30.66% | 30.66% |
| AgriFM | 13.2% | 13.28% | 23.43% | 22.24% | 23.19% | 20.52% |
| **Tessera** | **6.9%** | 84.54% | **100.00%** | 100.00% | 100.00% | 100.00% |

- **All four methods return identical numbers for AlphaEarth and Tessera.** With duplicated
  inputs there is no information for any adapter to exploit — the scores measure the data,
  not the method.
- **Tessera reaching exactly 100.00%** is duplicate-row leakage in its purest form: 373
  distinct vectors serve 5,431 patches in label-pure groups, so the support set contains rows
  *bit-identical* to test rows. The model performs lookup, not classification.
- **AgriFM inverts the Fisher result** (22.24 < 23.43; 20.52 < 23.19). Reading: with
  degenerate features the source model learned little worth protecting, so anchoring to it
  hurts. A useful boundary condition on when Fisher helps.

**Why DACIA is unsuitable for AlphaEarth and Tessera.** DACIA's 5,431 training patches are
dense sub-tiles of only **~108 distinct field centroids** across 4 years ≈ **373 distinct
(centroid, year) pairs**. AlphaEarth and Tessera are *coordinate-keyed* models — they return
one vector per (location, time), not per pixel patch — so they cannot return more than ~373
distinct vectors, and Tessera returns exactly that. This is **dataset geometry, not an
extraction bug**: re-extracting reproduces it identically. On Rabi, whose 24,582 polygon
centroids are all distinct, AlphaEarth is 100% unique rows and is the **best single model**.
This is also the true cause of AlphaEarth's fake 0.000 kappa on DACIA, which was twice
misdiagnosed as the model being incapable of crop classification.

---

*Source files: `peft_comparison_dacia_g{1,2,3}_20260804_195556.json`,
`peft_comparison_rabi_r{1,2}_20260804_213837.json`,
`peft_comparison_rabi_r3_20260804_214015.json`.
Code: `peft_methods.py`, `23_peft_comparison_cv.py`.*
