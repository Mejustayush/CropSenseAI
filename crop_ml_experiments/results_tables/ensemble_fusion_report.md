# Foundation Model Ensembling on DACIA5 — Full Report

> **Run IDs:** `top5mlp_20260803_121555`, `top5logreg_20260803_122649` (+ 5 supporting runs)
> **Script:** `18_ensemble_fusion_cv.py` | **Date:** 2026-08-03 | **Server:** amgpus
> **Method:** Late fusion (Top-K, Weighted, Stacking) + early fusion (SVE) over frozen FM embeddings.
> **Probe:** 256-unit MLP head, applied identically to every model. LogReg reported alongside for contrast.
> **CV:** 5-fold Temporal (Leave-One-Year-Out) + 5-fold Spatial (GroupKFold)
> **Models:** Top 5 by frozen-probe score — CROMA, UniverSat, Prithvi, DOFA, TerraFM
> **Embeddings:** `/home/priyanka/nas/crop_ml_experiments_extension/embeddings_dacia` (NAS — verified)
> **Execution:** Clean | **Runtime:** ~11 min (MLP) + ~5 min (LogReg)

---

## 0. How to Read This Report

Three things were asked of this experiment, and they map to sections 1–3:

1. **Individual results** — how good is each foundation model on its own? (§1)
2. **Complementarity** — do the models encode *different* information? (§2)
3. **Ensemble** — can we combine them to do better? Top-K, SVE, Weighted, Others. (§3)

The short version: **1 and 2 worked. 3 did not, and §4 explains exactly why.**

---

## 1. Individual Results — Frozen Foundation Models

Each model's embeddings are frozen; only a small classification head is trained on top.

### 1a. With the MLP probe (primary)

| Foundation Model | Spatial Acc | Spatial F1 | Temporal Acc | Temporal F1 | Temporal Kappa | Drop | 60% Gate |
|---|---|---|---|---|---|---|---|
| **CROMA** | **92.44% ± 3.53%** | 78.83% | **58.93% ± 19.53%** | 36.89% | 0.463 | −33.5 | Spatial Pass |
| **UniverSat** | 78.78% ± 3.40% | 64.37% | 39.13% ± 10.41% | 25.83% | 0.241 | −39.7 | Spatial Pass |
| **Prithvi** | 72.38% ± 3.62% | 55.74% | 38.92% ± 12.36% | 22.61% | 0.220 | −33.5 | Spatial Pass |
| **DOFA** | 67.57% ± 3.42% | 48.92% | 32.39% ± 10.67% | 18.86% | 0.149 | −35.2 | Spatial Pass |
| **TerraFM** | 58.03% ± 4.03% | 40.18% | 29.62% ± 7.85% | 17.59% | 0.121 | −28.4 | Fail |

**CROMA is the clear winner on both protocols.** Every model loses 28–40 points moving from spatial to temporal holdout — the crop year hurts far more than the field location.

### 1b. Why the earlier numbers looked too low — the probe matters enormously

The first version of this experiment used a **linear** probe (logistic regression). That badly understated some models:

| Model | LogReg Spatial | MLP Spatial | Gain |
|---|---|---|---|
| **Prithvi** | 52.91% | **72.38%** | **+19.5** |
| TerraFM | 53.67% | 58.03% | +4.4 |
| UniverSat | 75.81% | 78.78% | +3.0 |
| DOFA | 64.70% | 67.57% | +2.9 |
| CROMA | 90.46% | 92.44% | +2.0 |

**Prithvi's embeddings are not linearly separable.** A linear probe reads them as a weak model (52.9%); a small MLP reads them as a strong one (72.4%). Two models dropped from this report entirely for the same reason plus worse:

- **AgriFM**: 7.09% (LogReg) → 32.89% (XGBoost). Also near-degenerate — 92.3% of its variance sits in a *single* direction, effective rank 2 out of 1024 dims. Something is wrong with this extraction.
- **TerraMind**: 31.88% → 42.21%. Weakest usable model; excluded to save runtime.

> **Lesson:** always check a non-linear probe before declaring a foundation model weak. Reporting Prithvi at 52.9% would have been a real error in the paper.

---

## 2. Complementarity — CKA and SVCCA

From `16_cka_svcca_audit.py` (9 models, 36 pairs). This asks: do two models encode the *same* information?

| Finding | Value | Meaning |
|---|---|---|
| Highest CKA pair | Prithvi–CROMA, **0.674** | No pair crosses the 0.70 redundancy line — nothing is a duplicate |
| Prithvi SVCCA vs all others | **0.011 – 0.057** | Prithvi's linear subspaces are near-orthogonal to every other model |
| CKA/SVCCA discordance | many pairs | CKA says "different", SVCCA says "shared top subspace" |

**The audit's conclusion was: all 9 models are complementary, none should be pruned, fuse them all.**

### Is the CKA script buggy?

**Checked — no bug found.** Ten bugs were already fixed in it, and the SVCCA formula was numerically verified against a reference implementation (max error ~3e-15). One hypothesis was tested and **disproved**: that Prithvi's near-zero SVCCA is an artifact of it retaining more components. It retains 21 — about the same as UniverSat's 20. **The orthogonality is real.**

So the complementarity measurement is sound. The problem, as §4 shows, is what we *concluded* from it.

---

## 3. Ensemble Results

All four methods, MLP probe, top-5 models. Δ is the **per-fold paired** difference against the best single model, where "best" is chosen using training data only (no peeking at test labels).

### 3a. Spatial CV (GroupKFold)

| Method | Accuracy | Macro F1 | Kappa | Δ vs Best Single | Win/Tie/Loss | p | Verdict |
|---|---|---|---|---|---|---|---|
| **Best_Single (CROMA)** | **92.44%** | 78.83% | 0.903 | — | — | — | baseline |
| **Weighted** | 92.38% | 78.32% | 0.902 | **−0.06%** | 1/2/2 | 0.43 | NO EFFECT |
| **Stacking** | 89.75% | 75.14% | 0.869 | **−2.69%** | 0/0/5 | 0.0016 | LOSES |
| **Top-K** | 87.23% | 69.23% | 0.834 | **−5.21%** | 0/0/5 | 0.0004 | LOSES |
| **SVE** | 76.62% | 59.14% | 0.701 | **−15.82%** | 0/0/5 | 0.0000 | CATASTROPHIC |

### 3b. Temporal CV (Leave-One-Year-Out)

| Method | Accuracy | Macro F1 | Kappa | Δ vs Best Single | Win/Tie/Loss | p | Verdict |
|---|---|---|---|---|---|---|---|
| **Best_Single (CROMA)** | **58.93%** | 36.89% | 0.463 | — | — | — | baseline |
| **Weighted** | 58.78% | 37.02% | 0.462 | **−0.14%** | 4/0/1 | 0.68 | NO EFFECT |
| **Stacking** | 52.78% | 34.30% | 0.396 | **−6.15%** | 1/0/4 | 0.17 | LOSES |
| **Top-K** | 50.91% | 31.37% | 0.368 | **−8.02%** | 0/0/5 | 0.012 | LOSES |
| **SVE** | 45.48% | 28.27% | 0.313 | **−13.44%** | 0/0/5 | 0.016 | CATASTROPHIC |

> **Every fusion method loses to simply using CROMA on its own.** Top-K and SVE lose *every single fold*. This held across 7 different configurations (K=2 and K=3; 2, 3, 4, 5 and 7 models; LogReg and MLP probes).

### 3c. What each method actually does, in plain terms

| Method | How it combines models | Result |
|---|---|---|
| **Top-K** | Picks the K best-scoring models, averages their predicted probabilities equally. | Loses. Averaging CROMA with weaker models drags CROMA down. |
| **Weighted** | Averages *all* models, weighting each by its training-set score. | No effect. The weighting is so sharp it puts ~92% of the weight on CROMA — it *is* CROMA, with rounding. |
| **SVE** | Glues all embeddings into one long vector, compresses with SVD, trains one classifier. | Worst by far. SVD picks the directions with the most *variance*, which are not the directions that separate crops. Weak models inject high-variance noise that eats the components. |
| **Stacking** ("Others") | Trains a meta-classifier on each model's out-of-fold probabilities, so it *can* learn to ignore weak models. | Still loses, but least badly (−2.69%). See §4.3 — it never learned to trust CROMA. |

---

## 4. Root Cause — Why Ensembling Failed

### 4.1 The models are too unequal in quality

CROMA is at 92.4% spatial. TerraFM is at 58.0%. When you average probabilities, the weak models get an equal vote and pull the answer away from the model that was already right.

We proved this is the cause by running fusion on **groups of similarly-strong models**, with CROMA excluded:

| Fused set | Spread (best−worst) | Spatial Top-K Δ | Win/Loss | p |
|---|---|---|---|---|
| Prithvi + TerraFM | 0.8 pts | **+6.81%** | 5/0 | 0.0000 |
| Prithvi + DOFA + TerraFM | 11.8 pts | **+5.70%** | 5/0 | 0.0020 |
| Prithvi + DOFA + UniverSat + TerraFM | 22.9 pts | **+10.66%** | 5/0 | 0.0002 |
| **…the same set + CROMA** | 37.5 pts | **−2.61%** | 0/5 | 0.0044 |

**Fusion works — until CROMA joins. Then the sign flips.** This is the single most important finding in the report.

**But note the ceiling:** the best peer ensemble reaches ~86.5% spatial. CROMA alone is 92.4%. Fusion lifts weak models *toward* the leader; it never gets past it.

### 4.2 Complementarity is necessary but NOT sufficient

CKA and SVCCA measure whether two models encode **different** information. They cannot tell you whether the second model's information is **useful**.

The audit correctly found Prithvi is near-orthogonal to everything. Prithvi *is* genuinely different. But different-and-worse still drags the average down. **We drew a fusion recommendation from a similarity metric, and that inference does not hold.**

This is a genuine, reportable insight — not a mistake to hide.

### 4.3 Why even Stacking failed

Stacking should have fixed this: it learns its own weights and can zero out bad models. Looking at what it actually learned (share of meta-weight per model, spatial folds):

| Fold | CROMA | UniverSat | Prithvi | DOFA | TerraFM |
|---|---|---|---|---|---|
| 0 | 0.304 | 0.156 | 0.205 | 0.196 | 0.139 |
| 2 | 0.314 | 0.170 | 0.208 | 0.195 | 0.113 |
| 4 | 0.297 | 0.187 | 0.176 | 0.219 | 0.121 |

**CROMA received only ~30% of the weight — not the ~90% it deserved.** Equal shares would be 20%, so the meta-learner barely preferred CROMA over TerraFM.

Why? The meta-classifier is trained on out-of-fold predictions from the **training** distribution, where all five models look respectable. It has no way to know that CROMA is the one that still works on a *different year* or a *different field*. It optimises for in-distribution agreement, and those weights do not survive the distribution shift.

> This is a second finding worth stating: **under distribution shift, learned fusion weights do not transfer either.** The meta-learner is fitted on exactly the regime that is about to change.

### 4.4 Is the implementation correct? — Verified

Before accepting a negative result, the code was validated by feeding synthetic data with known ground truth through **the same `run_cv_fold()`** the real experiment uses:

| Test | Setup | Expected | Observed | Result |
|---|---|---|---|---|
| 1 | 3 equally-strong models, independent errors | must win | Top-K **+8.50%**, SVE **+9.00%** | PASS |
| 2 | 1 strong + 2 weak (mirrors DACIA5) | should lose | Top-K **−1.67%** | PASS |
| 3 | class missing from a training fold | argmax == predict | exact match | PASS |

Test 1 proves the fusion code **does** produce gains when the statistical conditions hold. Test 2 reproduces the DACIA5 failure from first principles. **The negative result is real.**

Bugs found and fixed *before* these runs (full detail in `docs/daily_changes.md`, 2026-08-03):

| Severity | Bug | Impact |
|---|---|---|
| CRITICAL | `np.argmax(predict_proba)` returned a column index, not a class label, whenever a class was missing from a fold's training split | Every ensemble prediction silently mislabelled — 180/200 rows wrong in the test case |
| CRITICAL | Metadata silently left unfiltered on a length mismatch | Wrong rows assigned to CV folds |
| HIGH | Invalid `TruncatedSVD` component count | Fold crash |
| METHOD | Weighted fusion used near-uniform weights | "Weighted" was secretly a plain average |

---

## 5. Verdict

### Ensembling foundation models does NOT help on DACIA5 — because one model dominates

**What worked**
1. **Individual results** — clean, cross-validated, 5 models, both protocols.
2. **Complementarity** — CKA/SVCCA audit is sound and its measurements stand.
3. **The fusion code** — verified correct on synthetic positive controls.
4. **Fusion among peers** — +6.8 to +10.7 points, winning 5 of 5 folds.

**What failed**
1. **Every fusion method against CROMA** — Top-K −5.2, Stacking −2.7, SVE −15.8, Weighted ±0.
2. **The inference from complementarity to fusion benefit** — does not hold.

### Ranking of fusion strategies (spatial, top-5 models)

| Rank | Method | Spatial Acc | Δ vs CROMA alone | Status |
|---|---|---|---|---|
| 🥇 | **CROMA alone** | **92.44%** | — | **Best overall** |
| 🥈 | Weighted | 92.38% | −0.06% | Tied (it *is* CROMA) |
| 🥉 | Stacking | 89.75% | −2.69% | Best true ensemble |
| 4th | Top-K | 87.23% | −5.21% | Loses every fold |
| 5th | SVE | 76.62% | −15.82% | Catastrophic |

### Recommendations

1. **Report the negative result — it is publishable.** "We measured complementarity, followed where it pointed, and found it does not transfer to accuracy" is a real contribution. The CKA audit recommended fusing every pair; that recommendation is wrong, and we can show why.
2. **Pair it with the positive half.** Fusion *does* win 5/5 folds among comparable models. The finding is not "ensembling fails" but "**ensemble gain is governed by the competence spread of the fused set, not by their representational complementarity**".
3. **Practical rule for the paper:** rank models by individual score before fusing. If the best leads the worst by more than ~15 points, expect naive averaging to hurt — spend the effort on backbone selection instead.
4. **Do not re-add AgriFM** without re-extracting it. Effective rank 2 out of 1024 dimensions is a broken extraction, not a weak model.

### Honest limitations

- 5 folds per protocol means paired tests are underpowered; read win/loss counts before p-values.
- Only linear meta-learners were tried for stacking. A non-linear meta-learner might do better, though the §4.3 diagnosis (weights fitted pre-shift) suggests it would not.
- Confidence-gated fusion (use the ensemble only where CROMA is uncertain) was **not** tested and is the most promising remaining variant.
