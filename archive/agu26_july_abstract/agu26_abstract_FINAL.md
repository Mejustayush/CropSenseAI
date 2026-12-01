# AGU26 Abstract — Submission-Ready

**Prepared:** 3 August 2026 | **Deadline:** 5 August 2026, 23:59 EDT
**Authors:** Krishnkant Sahu, Priyanka Goyal, Adway Mitra — Indian Institute of Technology Kharagpur

> **Status: DRAFT — not yet approved by Prof. Priyanka Goyal / Prof. Adway Mitra.**
> The abstract reports a partly negative result (ensembling does not help) reframed around a
> new positive finding (the handicap rule). This is a different message from the one
> originally planned and needs supervisor sign-off before submission.

---

## Character limits (verified against AGU26 guidance)

| Field | Limit | Our draft |
|---|---|---|
| Title | 300 characters | **147** ✅ |
| Abstract body | 2,000 characters *excluding spaces, including punctuation* | **1,853** ✅ |

⚠️ **The two AGU pages disagree.** The [AGU26 requirements page](https://www.agu.org/meetings/first-timers-guide/abstract-knowledge-center/articles/abstract-requirements)
says 2,000 **excluding** spaces; the older [Eos guide](https://eos.org/agu-news/a-guide-to-writing-an-agu-abstract)
says **including** spaces. Version A fits the official (excluding-spaces) rule. **Version B
below fits under either reading** — use it if the Confex form rejects Version A.

---

## TITLE (147 characters)

```
When Does Fusing Remote Sensing Foundation Models Help? Representational Diversity Fails to Predict Ensemble Gain in Multi-Year Crop Classification
```

---

## VERSION A — full (1,853 excl. spaces / 2,152 incl. spaces)

```
Satellite crop-type mapping underpins food-security monitoring, and remote sensing foundation models (RSFMs) are increasingly combined in ensembles on the assumption that representationally diverse backbones contribute complementary information. Whether that assumption predicts real accuracy gains has not been tested under realistic distribution shift. We benchmark seven open-weight RSFMs on AI4AGRI DACIA5 (Sentinel-2, Romania, 2020-2024; 6,454 patches; 8 crop classes), probing frozen embeddings with an identical MLP head under 5-fold spatial GroupKFold and leave-one-year-out temporal cross-validation. We quantify representational similarity using CKA and SVCCA, then evaluate four fusion strategies (Top-K averaging, score-weighted fusion, SVD-compressed early fusion, and stacking), selecting and weighting models from training data only. Accuracy falls 28-40 points from spatial to temporal holdout (CROMA 92.4% to 58.9%), identifying crop year as the dominant error source. CKA finds no redundant pair (maximum 0.674) and Prithvi is near-orthogonal to every other model (SVCCA 0.011-0.057). Despite this diversity, every fusion strategy loses to the best single model in all five folds of both protocols (Top-K -5.2, stacking -2.7, SVD fusion -15.8 points spatially). Restricting fusion to models of comparable accuracy reverses the result: the identical algorithm gains +8.5 to +13.2 points, winning 5 of 5 folds. Two mechanisms explain this. Errors are not independent, co-occurring 2.15 times more than chance because all backbones fail on the same spectrally ambiguous fields; CKA cannot detect this because it never uses labels. Second, ambiguity decomposition requires fusion to overcome a handicap equal to mean minus best individual error, and the sign flips between handicaps of 9.6 and 11.2 points. Stacking does not rescue this: its weights are fitted before the shift and give the strongest backbone only 30% influence. Ensemble benefit is therefore governed by the competence handicap, computable from individual scores alone, rather than by representational similarity, providing a pre-flight test for foundation model fusion.
```

---

## VERSION B — safe (1,712 excl. spaces / 1,988 incl. spaces)

Use if the form counts spaces. Same findings, tighter wording.

```
Satellite crop-type mapping underpins food-security monitoring, and remote sensing foundation models (RSFMs) are increasingly ensembled on the assumption that representationally diverse backbones contribute complementary information. That assumption is untested under realistic distribution shift. We benchmark seven open-weight RSFMs on AI4AGRI DACIA5 (Sentinel-2, Romania, 2020-2024; 6,454 patches; 8 crop classes), probing frozen embeddings with an identical MLP head under 5-fold spatial GroupKFold and leave-one-year-out temporal CV. We quantify similarity using CKA and SVCCA, then evaluate four fusion strategies (Top-K averaging, score-weighted fusion, SVD early fusion, stacking), selecting and weighting models from training data only. Accuracy falls 28-40 points from spatial to temporal holdout (CROMA 92.4% to 58.9%), identifying crop year as the dominant error source. CKA finds no redundant pair (maximum 0.674) and Prithvi is near-orthogonal to all others (SVCCA 0.011-0.057). Despite this diversity, every fusion strategy loses to the best single model in all five folds of both protocols (Top-K -5.2, stacking -2.7, SVD fusion -15.8 points spatially). Restricting fusion to models of comparable accuracy reverses the result: the identical algorithm gains +8.5 to +13.2 points, winning 5 of 5 folds. Two mechanisms explain this. Errors are not independent, co-occurring 2.15x more than chance because all backbones fail on the same ambiguous fields; CKA cannot detect this, never using labels. Second, ambiguity decomposition requires fusion to overcome a handicap equal to mean minus best individual error, and the sign flips between handicaps of 9.6 and 11.2 points. Stacking does not rescue this: its weights are fitted before the shift and give the strongest backbone only 30% influence. Ensemble benefit is therefore governed by the competence handicap, computable from individual scores alone, not by representational similarity, giving a pre-flight test for FM fusion.
```

---

## PLAIN-LANGUAGE SUMMARY (optional AGU field)

```
Satellites can identify which crop is growing in a field, which matters for tracking food supplies. Large "foundation model" AI systems do this well, and researchers often combine several of them expecting better accuracy. We tested seven such models on five years of European farm data and found that combining them made results worse, not better. The reason is simple but easily missed: combining works only when the models are roughly equally accurate. One model was far better than the rest, so averaging it with weaker models pulled the answer away from the correct one. We show that a simple calculation using each model's individual score predicts in advance whether combining will help, and that the popular similarity measures used to justify combining do not.
```

---

## How this maps to your three goals

| Goal | Where it appears | Result reported |
|---|---|---|
| **Individual results** | Sentence 5 | 28–40 point spatial→temporal drop; CROMA 92.4% → 58.9% |
| **Complementarity** | Sentence 6 | CKA max 0.674, no redundant pair; Prithvi SVCCA 0.011–0.057 |
| **Ensemble** (Top-K, SVE, Weighted, Others) | Sentences 7–8, 11 | All four methods; Top-K −5.2, stacking −2.7, SVE −15.8; peer-group +8.5 to +13.2 |

All four fusion methods you planned are covered: Top-K, SVE (as "SVD-compressed early fusion"),
Weighted (as "score-weighted fusion"), and Others (as "stacking").

---

## Section choice

You indicated **GC** and **ESSI**. AGU permits **two contributed abstracts per first author,
provided they go to different sections** — so both is allowed. Note each carries a separate
processing fee ($45 student / $80 regular).

| Section | Fit | If you submit here |
|---|---|---|
| **ESSI** — Earth & Space Science Informatics | **Best fit.** This is a methods contribution: a benchmark, a negative result, and a predictive rule. This audience values that most and is least likely to reject a negative finding. | Submit as-is. |
| **GC** — Global Environmental Change | Workable but the ML methodology is the core, not the Earth-science outcome. | Consider strengthening the food-security framing in the opening and closing sentences. |

**Recommendation: ESSI as the primary submission.** If submitting to both, tell me and I will
rewrite the GC version with an agricultural-impact emphasis rather than sending the same text
twice — identical text in two sections reads poorly.

---

## Before you submit — checklist

- [ ] **Supervisor approval of the negative-result framing** (the blocking item)
- [ ] First author must be a current 2026 AGU member (or request a waiver)
- [ ] Paste into the Confex form and **check the live character counter** — switch to Version B if A is rejected
- [ ] Confirm co-author names, affiliations, emails
- [ ] Choose the session within the section
- [ ] Pay the processing fee — submission is not complete without it
- [ ] Optional: attach one figure. **Recommended:** the handicap plot (handicap on x-axis vs
      Top-K delta on y-axis, 5 points, sign flipping between 9.6 and 11.2). It conveys the
      whole finding in one image. Not yet made — ask if you want it.

---

## Claims audit — every number is traceable

| Claim | Source |
|---|---|
| 7 RSFMs, 6,454 patches, 8 classes | `config_v4.py`; DACIA5 (Zenodo 14915950) |
| CROMA 92.4% → 58.9% | `ensemble_results_top5mlp_20260803_121555.json` |
| 28–40 point drop | Same file, all 5 models (four core + TerraFM) |
| CKA max 0.674; SVCCA 0.011–0.057 | `results_tables/cka_svcca_audit_table.md` |
| Top-K −5.2, stacking −2.7, SVE −15.8 | `top5mlp` JSON, `spatial_fusion_stats` |
| 5 of 5 folds, both protocols | Same, `wins`/`losses` fields |
| Peer-group +8.5 to +13.2 | `mlp_pair`, `mlp_trio`, `mlp_quad` JSONs |
| Errors co-occur 2.15× | `scratchpad/why_contradiction.py`, 10 pairs pooled over 5 spatial folds |
| Handicap flips between 9.6 and 11.2 | Same script, ambiguity decomposition |
| Stacking gives CROMA 30% influence | `top5mlp` JSON, `stacking_influence` |

Full detail: `crop_ml_experiments/results_tables/ensemble_supervisor_report.md`

---

## Known weaknesses a reviewer may raise

1. **Single dataset.** The handicap rule is demonstrated on DACIA5 only. The threshold
   (≈10 points) is likely dataset-specific even if the mechanism generalises.
2. **Five folds per protocol.** Statistical power is limited; we report win/loss counts
   alongside p-values for this reason.
3. **Ambiguity decomposition is for regression.** Krogh & Vedelsby (1995) derive it under
   squared loss; we apply it descriptively to classification error. Defensible as a heuristic,
   but do not overstate it as exact theory.
4. **Only linear meta-learners were tried for stacking.** A non-linear combiner might do
   better, though the diagnosis in §5.3 of the supervisor report suggests otherwise.
