# Foundation Model Ensembling on DACIA5 — Report for Review

**Author:** Krishnkant Sahu | **Date:** 3 August 2026
**Supervisors:** Prof. Priyanka Goyal, Prof. Adway Mitra
**Compute:** amgpus server (10.71.9.15), conda env `web_ui`
**Script:** `18_ensemble_fusion_cv.py` | **Data:** AI4AGRI DACIA5, Sentinel-2, Romania 2020–2024

---

## Executive Summary

We set out to do three things: (1) measure each foundation model individually, (2) measure how
different their representations are using CKA/SVCCA, and (3) combine them into an ensemble
expecting an accuracy gain.

**Parts 1 and 2 succeeded. Part 3 did not — ensembling made accuracy worse, not better.**

We investigated why, and the answer turned out to be more interesting than the original plan:

> **Ensemble gain is governed by how *equal in quality* the models are, not by how
> *different* their representations are.**

When we fuse models of similar strength, ensembling wins **every single fold** (+8.5 to +13.2
accuracy points). When we add CROMA — which is far stronger than the rest — the same method
**loses every single fold** (−5.2 points). The sign flips purely because of the quality gap.

This means our CKA/SVCCA analysis, though correctly computed, does **not** support the
conclusion we drew from it. That is a genuine scientific finding and we believe it is
publishable, but it changes what the abstract should claim. **Decision required — see §8.**

---

## 1. Background Theory — Why We Expected Ensembling to Work

An ensemble combines several models by averaging their predictions. The classical argument
for why this helps:

Suppose three models each have 30% error. If their mistakes are **independent** — model A is
wrong on different images than models B and C — then majority voting fixes most errors,
because it is unlikely that two models are wrong on the *same* image simultaneously. The
ensemble error falls well below 30%.

This is the standard bias–variance argument: averaging independent errors cancels the random
component while keeping the shared correct signal.

**The argument has two requirements, and this is the crux of this report:**

| Requirement | What it means | How we tested it |
|---|---|---|
| **(a) Diversity** | Models must make *different* mistakes | CKA / SVCCA analysis (§3) |
| **(b) Comparable competence** | Models must be *roughly equally good* | We did not check this initially — this is the omission |

Requirement (b) matters because averaging is a *democratic* rule: every model gets an equal
vote. If one model is right 92% of the time and another 58%, giving them equal votes means
the weaker one actively out-votes the stronger one on the cases where they disagree. The
average is dragged *down* toward the weaker model, not up.

**We verified requirement (a) carefully and assumed requirement (b) held. It did not.**

---

## 2. Individual Results (Goal 1)

Each foundation model's weights are frozen. Only a small classifier ("probe") is trained on
top of its embeddings. Two evaluation protocols:

- **Spatial CV** — train and test on different *fields*, same years (GroupKFold, 5 folds)
- **Temporal CV** — train on four years, test on the held-out year (Leave-One-Year-Out, 5 folds)

### Table 2.1 — Individual model performance (MLP probe)

| Foundation Model | Spatial Acc | Spatial F1 | Temporal Acc | Temporal F1 | Temporal Kappa | Spatial→Temporal Drop |
|---|---|---|---|---|---|---|
| **CROMA** | **92.44% ± 3.53%** | 78.83% | **58.93% ± 19.53%** | 36.89% | 0.463 | −33.5 |
| **UniverSat** | 78.78% ± 3.40% | 64.37% | 39.13% ± 10.41% | 25.83% | 0.241 | −39.7 |
| **Prithvi** | 72.38% ± 3.62% | 55.74% | 38.92% ± 12.36% | 22.61% | 0.220 | −33.5 |
| **DOFA** | 67.57% ± 3.42% | 48.92% | 32.39% ± 10.67% | 18.86% | 0.149 | −35.2 |
| **TerraFM** | 58.03% ± 4.03% | 40.18% | 29.62% ± 7.85% | 17.59% | 0.121 | −28.4 |

**Two observations:**

1. **CROMA dominates.** It leads the second-best model by 13.7 points spatially and 19.8
   points temporally.
2. **Every model collapses under temporal shift.** Losing 28–40 points when the test year
   changes confirms that year-to-year variation (weather, planting dates, crop phenology) is
   the hardest problem in this task — much harder than moving to a new field.

### 2.1 An important correction — the probe choice changed the numbers

Our first version of this experiment used **logistic regression** (a *linear* classifier) as
the probe. That understated some models badly:

| Model | Linear probe | MLP probe | Difference |
|---|---|---|---|
| **Prithvi** | 52.91% | **72.38%** | **+19.5** |
| TerraFM | 53.67% | 58.03% | +4.4 |
| UniverSat | 75.81% | 78.78% | +3.0 |
| DOFA | 64.70% | 67.57% | +2.9 |
| CROMA | 90.46% | 92.44% | +2.0 |

**Prithvi's embeddings are not linearly separable.** A straight line cannot separate the crop
classes in its feature space, but a small neural network can. Reporting Prithvi at 52.9% would
have been a factual error in the paper. All results in this report now use the MLP probe,
applied identically to every model.

Two models were **excluded** from the final analysis for the same reason plus worse performance:

- **AgriFM** — 7.09% (linear) → 32.89% (non-linear). More seriously, its embeddings are
  **near-degenerate**: 92.3% of all variance lies along a *single* direction, and the
  effective rank is 2 out of 1024 dimensions. This strongly suggests the extraction is
  broken. **Recommend re-extracting before any future use.**
- **TerraMind** — 31.88% → 42.21%. Usable but weakest; excluded to reduce runtime.

---

## 3. Complementarity (Goal 2)

CKA (Centred Kernel Alignment) and SVCCA (Singular Vector CCA) both answer: *do two models
encode the same information?* A score near 1 means redundant; near 0 means they capture
different things.

### Table 3.1 — Key findings from the 9-model, 36-pair audit

| Finding | Value | Interpretation |
|---|---|---|
| Highest CKA of any pair | Prithvi–CROMA, **0.674** | Below our 0.70 redundancy threshold — no two models are duplicates |
| Prithvi's SVCCA vs all others | **0.011 – 0.057** | Prithvi's linear subspaces are almost perfectly orthogonal to every other model |
| Pairs above redundancy threshold | **none** | Every model contributes some unique representation |

**The audit concluded: all models are complementary; none should be pruned; fusion is
recommended for every pair.**

### 3.1 Is the CKA/SVCCA code correct? — Yes, we checked

Because the ensemble later failed, we re-examined `16_cka_svcca_audit.py` for errors:

- Ten bugs had already been found and fixed in earlier sessions.
- The SVCCA formula was verified numerically against an independent reference implementation
  (agreement to ~3×10⁻¹⁵).
- We tested one specific hypothesis — that Prithvi's near-zero SVCCA might be an artifact of
  it retaining more principal components than its partners. **This was disproved.** Prithvi
  retains 21 components; UniverSat retains 20. The orthogonality is genuine.

**The complementarity measurements are sound and stand as reported.** The problem is not the
measurement — it is the inference we drew from it (§5.2).

---

## 4. Ensemble Results (Goal 3)

Four fusion strategies were tested. Model selection and weighting use **only training data** —
no test label ever influences the ensemble.

| Method | How it works, in plain terms |
|---|---|
| **Top-K** | Pick the K best models, average their predicted probabilities equally |
| **Weighted** | Average all models, weighting each by its training-set score |
| **SVE** | Join all embeddings into one long vector, compress with SVD, train one classifier |
| **Stacking** | Train a second classifier that *learns* how much to trust each model |

### Table 4.1 — Spatial CV (GroupKFold)

| Method | Accuracy | Macro F1 | Kappa | Δ vs best single model | Folds won | p-value | Verdict |
|---|---|---|---|---|---|---|---|
| **Best single (CROMA)** | **92.44%** | 78.83% | 0.903 | — | — | — | **reference** |
| Weighted | 92.38% | 78.32% | 0.902 | **−0.06%** | 1 of 5 | 0.43 | no effect |
| Stacking | 89.75% | 75.14% | 0.869 | **−2.69%** | 0 of 5 | 0.0016 | loses |
| Top-K | 87.23% | 69.23% | 0.834 | **−5.21%** | 0 of 5 | 0.0004 | loses |
| SVE | 76.62% | 59.14% | 0.701 | **−15.82%** | 0 of 5 | <0.0001 | fails badly |

### Table 4.2 — Temporal CV (Leave-One-Year-Out)

| Method | Accuracy | Macro F1 | Kappa | Δ vs best single model | Folds won | p-value | Verdict |
|---|---|---|---|---|---|---|---|
| **Best single (CROMA)** | **58.93%** | 36.89% | 0.463 | — | — | — | **reference** |
| Weighted | 58.78% | 37.02% | 0.462 | **−0.14%** | 4 of 5 | 0.68 | no effect |
| Stacking | 52.78% | 34.30% | 0.396 | **−6.15%** | 1 of 5 | 0.17 | loses |
| Top-K | 50.91% | 31.37% | 0.368 | **−8.02%** | 0 of 5 | 0.012 | loses |
| SVE | 45.48% | 28.27% | 0.313 | **−13.44%** | 0 of 5 | 0.016 | fails badly |

> **No ensemble method beat simply using CROMA alone.** Top-K and SVE lost *every fold*.
> This was reproduced across 10 different configurations (K = 2 and 3; 2, 3, 4, 5 and 7
> models; linear and MLP probes).

**Note on "Weighted":** its −0.06% is not a genuine tie. The weighting formula places roughly
92% of the total weight on CROMA, so this method effectively *is* CROMA with a small rounding
error. It should not be reported as an ensemble that "matched" the baseline.

---

## 5. Diagnosis — Why Ensembling Failed

### 5.1 The decisive experiment: fusion works when models are equal

To test whether the quality gap was the cause, we re-ran the identical method on groups of
**similarly-strong** models, progressively widening the quality gap.

### Table 5.1 — Ensemble gain versus quality spread (MLP probe, spatial CV)

| Models fused | Quality spread (best − worst) | Top-K Δ | Folds won | p-value |
|---|---|---|---|---|
| Prithvi + DOFA | 4.8 points | **+8.50%** | **5 of 5** | 0.0006 |
| UniverSat + Prithvi + DOFA | 11.2 points | **+13.21%** | **5 of 5** | <0.0001 |
| UniverSat + Prithvi + DOFA + TerraFM | 20.7 points | **+13.21%** | **5 of 5** | <0.0001 |
| **All five, including CROMA** | **34.4 points** | **−5.21%** | **0 of 5** | 0.0004 |

*(Rows 2 and 3 are identical because Top-K with K=3 selects the same three models in both.)*

**This is the central result of the report.** The identical algorithm, on the identical data,
with the identical protocol, produces a **+13.2% gain** or a **−5.2% loss** depending only on
whether the models being fused are comparable in quality.

The same pattern was independently reproduced with the linear probe (+6.8%, +5.7%, +10.7%
for peer groups; −2.6% with CROMA included), so it is not an artifact of the probe choice.

**Important caveat:** the best peer ensemble reaches ≈86.5% spatial accuracy. CROMA alone
reaches 92.4%. **Fusion lifts weaker models toward the leader but never past it.** So even the
successful ensembles are not practically useful here — the correct action remains "use CROMA".

### 5.2 Resolving the apparent contradiction: CKA said "fuse", fusion lost

This looks like a contradiction and is the obvious question to ask. It is not one — CKA and
ensemble benefit measure **different quantities**. We measured both directly.

#### 5.2a CKA measures similarity of *representations*, not of *errors*

Ensembling works by cancelling errors, so what matters is whether two models get **different
samples wrong**. CKA never looks at labels; it compares internal feature geometry. Those can
diverge.

**Table 5.2 — Do representationally-different models actually make different mistakes?**

| Pair | CKA | Both wrong | Error correlation | Overlap vs. independent errors |
|---|---|---|---|---|
| CROMA + UniverSat | 0.490 | 5.4% | 0.355 | **3.39×** |
| CROMA + Prithvi | 0.674 | 5.9% | 0.324 | **2.84×** |
| CROMA + DOFA | 0.314 | 6.1% | 0.295 | **2.49×** |
| CROMA + TerraFM | 0.113 | 6.0% | 0.220 | **1.91×** |
| UniverSat + Prithvi | 0.401 | 13.2% | 0.400 | **2.25×** |
| Prithvi + DOFA | 0.373 | 16.0% | 0.339 | **1.79×** |
| Prithvi + TerraFM | 0.096 | 18.8% | 0.325 | **1.62×** |
| DOFA + TerraFM | 0.061 | 19.7% | 0.265 | **1.45×** |

The theory behind ensembling assumes errors are **independent**, which would show as
**1.00×**. Across all ten pairs the mean overlap is **2.15×**. Even the pair with the lowest
CKA (DOFA + TerraFM, 0.061 — almost completely different representations) still fails on the
same samples **1.45× more often than chance**.

**Why:** every model fails on the same *intrinsically hard* fields — mixed pixels, field
boundaries, cloud contamination, and crop pairs that are genuinely near-identical in
Sentinel-2 reflectance. A hard field is hard regardless of which features a model computes.
CKA cannot detect this because it never sees the labels.

The correlation between CKA and error-correlation across the ten pairs is **+0.613** — real,
but far from the ~1.0 that would be needed for CKA to serve as a proxy for error diversity.

#### 5.2b The quality handicap — a number that predicts the outcome in advance

There is a classical decomposition (Krogh & Vedelsby, NeurIPS 1995):

```
ensemble_error  =  mean_individual_error  −  diversity
```

An ensemble beats the *average* member automatically. To beat the **best** member — the only
comparison that matters in practice — diversity must exceed what we call the **handicap**:

```
handicap  =  mean_individual_error  −  best_individual_error
```

The handicap grows as the roster becomes more unequal. Computed on our data:

**Table 5.3 — Handicap predicts the sign of the ensemble effect**

| Fused set | Mean error | Best error | **Handicap** | Observed Top-K Δ | Outcome |
|---|---|---|---|---|---|
| Prithvi + DOFA | 30.0% | 27.6% | **2.4 pts** | **+8.50%** | WINS |
| UniverSat + Prithvi + DOFA | 27.1% | 21.2% | **5.9 pts** | **+13.21%** | WINS |
| UniverSat + Prithvi + DOFA + TerraFM | 30.8% | 21.2% | **9.6 pts** | **+13.21%** | WINS |
| CROMA + UniverSat + Prithvi | 18.8% | 7.6% | **11.2 pts** | **−5.21%** | LOSES |
| All five (incl. CROMA) | 26.2% | 7.6% | **18.6 pts** | **−5.21%** | LOSES |

The ordering is **perfectly monotonic**, and the sign flips between a handicap of 9.6 and
11.2 points. In other words, the diversity actually available in these foundation models is
worth roughly **10 accuracy points**. Below that handicap fusion wins; above it, fusion loses.

**This turns the negative result into a quantitative, predictive rule** — the handicap can be
computed from individual model scores *before* running any fusion.

#### 5.2c The resolution, stated plainly

CKA correctly told us the models are **different**. It never claimed they are **equally good**,
and that is the condition that failed.

An analogy: two students solve problems by completely different methods (genuinely low CKA).
One scores 92%, the other 58%. Averaging their answer sheets produces something worse than
simply taking the stronger student's paper. They *are* different — being different was never
the issue.

Our error was therefore not a miscalculation but an **incomplete inference**: the audit
emitted "STRONG FUSION candidate" from a diversity measure alone, when the decision requires
diversity **and** the handicap together. This is worth stating explicitly in the paper, since
the same inference is readily made by anyone using representational-similarity metrics to plan
a fusion strategy.

### 5.3 Why even Stacking failed — the most technically interesting finding

Stacking should have solved this. Unlike averaging, it *learns* how much to trust each model
and can assign near-zero weight to weak ones. It still lost (−2.69% spatial).

Examining what it actually learned — each model's share of the total learned weight:

| Fold | CROMA | UniverSat | Prithvi | DOFA | TerraFM |
|---|---|---|---|---|---|
| 0 | 0.304 | 0.156 | 0.205 | 0.196 | 0.139 |
| 2 | 0.314 | 0.170 | 0.208 | 0.195 | 0.113 |
| 4 | 0.297 | 0.187 | 0.176 | 0.219 | 0.121 |

**CROMA received only ~30% of the weight, when it deserved ~90%.** An equal split would be
20%, so the meta-learner barely preferred CROMA over TerraFM.

**The reason:** the meta-classifier is trained on predictions made on the *training*
distribution — the same fields and years the models were fitted on. In that regime, all five
models look respectable, so it distributes trust roughly evenly. It has no way to know that
CROMA is the only model that still works on a *different field* or a *different year*.

> **Second finding: under distribution shift, learned fusion weights do not transfer either.**
> The meta-learner is fitted on precisely the conditions that are about to change.

### 5.4 Why SVE failed worst

SVE concatenates all embeddings and compresses them with SVD. SVD selects the directions of
greatest **variance** — but variance is not the same as **class-discriminative information**.
Weak models contribute high-variance noise that consumes the retained components, crowding out
CROMA's useful but lower-variance directions. Consistent with this, SVE degraded further as
more models were added (−13.3% → −17.3% temporal going from 4 to 7 models).

---

## 6. Is the Implementation Correct? — Verified

A negative result from buggy code is worthless, so we validated the fusion code before drawing
any conclusion. We fed **synthetic data with known ground truth** through the *same* function
the real experiment uses.

### Table 6.1 — Correctness tests

| Test | Setup | Expected outcome | Observed | Result |
|---|---|---|---|---|
| 1 | 3 equally-strong models, independent errors | ensembling **must** win | Top-K **+8.50%**, SVE **+9.00%** | **PASS** |
| 2 | 1 strong + 2 weak models (mirrors DACIA5) | ensembling should lose | Top-K **−1.67%** | **PASS** |
| 3 | a class missing from a training fold | predictions stay correctly labelled | exact match | **PASS** |

**Test 1 is the important one:** it proves our code *does* produce ensemble gains when the
statistical conditions hold. Test 2 reproduces the DACIA5 failure from first principles.

### Table 6.2 — Bugs found and fixed before these runs

| Severity | Bug | Consequence if unfixed |
|---|---|---|
| **Critical** | `argmax(predict_proba)` returned a column index rather than a class label whenever a class was absent from a training fold | Every ensemble prediction silently mislabelled — 180 of 200 rows wrong in the test case |
| **Critical** | Metadata silently left unfiltered on a length mismatch | Wrong samples assigned to CV folds |
| **High** | Invalid SVD component count | Fold crash |
| **Method** | Weighted fusion used near-uniform weights | "Weighted" was secretly a plain average |

Full detail in `docs/daily_changes.md` (entry dated 2026-08-03).

We also confirmed the correct embeddings were used:
`/home/priyanka/nas/crop_ml_experiments_extension/embeddings_dacia` (the NAS copy, not the
older local folder), verified by printing the resolved path from `config_v4.py` on the server.

---

## 7. Verdict

### What worked
1. **Individual results** — clean, cross-validated, 5 models, 2 protocols, correct probe.
2. **Complementarity analysis** — mathematically verified; measurements stand.
3. **Fusion code** — verified correct against synthetic positive controls.
4. **Fusion among comparable models** — +8.5 to +13.2 points, winning 5 of 5 folds.

### What failed
1. **All four fusion methods against CROMA** — Top-K −5.2, Stacking −2.7, SVE −15.8, Weighted ±0.
2. **The inference from complementarity to fusion benefit** — does not hold.

### The finding, stated precisely

> Ensemble gain over frozen remote-sensing foundation model embeddings is governed by the
> **competence spread** of the fused set, not by their representational complementarity.
> Fusing models within a narrow quality band yields consistent gains (+8.5 to +13.2 points,
> 5/5 folds). Introducing a single dominant backbone reverses the sign (−5.2 points, 0/5
> folds). CKA/SVCCA diversity — verified genuine — does not predict either outcome.
>
> The governing quantity is the **handicap** (mean individual error − best individual error).
> On DACIA5 the sign flips between a handicap of 9.6 and 11.2 points, i.e. the usable
> diversity among these models is worth ≈10 accuracy points. Because the handicap is
> computable from individual scores alone, it predicts whether fusion will pay **before** any
> ensemble is built.
>
> Two independent mechanisms explain why representational diversity does not deliver: (i)
> model errors are **not independent** — they overlap 2.15× more than chance, because all
> models fail on the same intrinsically hard fields; and (ii) even a *learned* combiner
> (stacking) cannot recover, because its weights are fitted on the pre-shift distribution.

---

## 8. Decision Required

### Is this publishable?

**Our assessment: yes, but only in the reframed form.**

- A pure negative result — *"we tried ensembling and it did not work"* — is weak and would
  likely be criticised as an incomplete experiment.
- The reframed result — *"we identify the variable that governs whether ensembling helps, and
  show it is not the one the literature's similarity metrics measure"* — is a genuine
  contribution with a clear mechanism, a controlled experiment demonstrating both signs of the
  effect, and an actionable rule for practitioners.

The reframing is honest: it is what the data shows, and we have the controlled experiment
(Table 5.1) to support it rather than merely asserting it.

**Risks to weigh:**
1. The claim rests on 5 folds per protocol; statistical power is limited. We report win/loss
   counts alongside p-values for this reason.
2. Only one dataset (DACIA5). The finding may not generalise to a roster where no model
   dominates.
3. A reviewer may ask why we did not simply report CROMA and stop. The answer — that the
   negative fusion result is itself informative — needs to be made confidently.

### Options for the abstract

| Option | Content | Assessment |
|---|---|---|
| **A** | Individual results + complementarity + **the competence-spread finding** | **Recommended.** Keeps all three original parts, ends with a real contribution. |
| **B** | Individual results + complementarity only; drop ensembling | Safe but thin, and discards a week of work with a genuine result in it. |
| **C** | Individual results + complementarity + ensembling framed as future work | Weakest. Reviewers dislike promised-but-unmeasured results. |

### Specific questions for the supervisors

1. **Do you approve reframing the abstract around the competence-spread finding (Option A)?**
   This changes the message from "ensembling improves accuracy" to "ensembling helps only
   under a condition we identify, and that condition fails here".
2. **Should we test confidence-gated fusion before submission?** This is the one remaining
   untested variant — use the ensemble only on samples where CROMA is uncertain. It is the
   only approach not ruled out by the §5.3 diagnosis. Roughly 30 minutes of compute.
3. **Should AgriFM be re-extracted?** Effective rank 2 of 1024 indicates a broken extraction
   rather than a weak model. It is excluded from current results either way.
4. **Is a second dataset needed** before claiming the competence-spread result, or is
   single-dataset evidence acceptable for a conference abstract with the poster to follow?

---

## Appendix A — Result Files

**Primary (use these):**

| File | Contents |
|---|---|
| `ensemble_table_top5mlp_20260803_121555.md` | **Main result** — 5 models, MLP probe, all 4 fusion methods |
| `ensemble_table_mlp_pair/trio/quad_*.md` | Peer-group experiments (Table 5.1) |
| `ensemble_fusion_report.md` | Technical version of this report |

**Supporting evidence (keep, do not send):**

| File | Purpose |
|---|---|
| `ensemble_table_top5logreg_20260803_122649.md` | Linear-probe contrast (§2.1) |
| `ensemble_table_fm4_*`, `fm4k2_*`, `fm7_*` | Early linear-probe runs; K and model-count sensitivity |
| `ensemble_table_peer2_*`, `peer3_*`, `nocroma_*` | Linear-probe peer groups; independent replication of Table 5.1 |

All raw JSON in `results/results_json/ensemble_results_*.json`; logs in `results/logs/`.

## Appendix B — Reproduction

```bash
ssh priyanka@10.71.9.15
source /home/priyanka/anaconda3/etc/profile.d/conda.sh && conda activate web_ui
cd /home/priyanka/crop_ml_experiments
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16

# Main result
python 18_ensemble_fusion_cv.py --models croma universat prithvi dofa terrafm \
    --top-k 3 --probe mlp --exp-name top5mlp

# Peer-group control (Table 5.1)
python 18_ensemble_fusion_cv.py --models universat prithvi dofa \
    --top-k 3 --probe mlp --exp-name mlp_trio
```

Runtime ≈ 11 min per 5-model run. CPU only — no GPU required. Thread limits are set so the
job does not monopolise the shared server.
