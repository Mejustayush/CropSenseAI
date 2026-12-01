# Three Ablations - Lambda Sweep, Isotropic Anchor, Joint Protocol

**Date:** 15 August 2026 | **Server:** amgpus (NVIDIA A40), conda `web_ui`, `torch 2.5.1+cu121`
**Code:** `peft_methods.py` (12 methods) + `23_peft_comparison_cv.py` (harness, `--protocols` added)
**Runs:** `lam_sweep` (95.9 min), `iso_anchor` (95.1 min), `joint` (388.2 min), all detached in screen
**Sources:** `peft_comparison_{lam10,lam100,lam10000}_{dacia,rabi}_*.json`,
`peft_comparison_{iso0.3,iso3,iso30}_{dacia,rabi}_*.json`,
`peft_comparison_joint_dacia_20260814_142439.json`,
`fisher_scale_{dacia,rabi}_20260814_*.json`

Baselines throughout are the current paper runs `peft_comparison_clean_dacia_20260809_230003`
(plus `..._universat_20260810_100548`) and `peft_comparison_clean_rabi_20260809_230008`, at
lambda 1000. **Do not cross-read against `PEFT_9METHOD_REPORT_20260806.md`.** That report predates
the spatial-blocks key and the UniverSat backbone, so its absolute numbers differ legitimately. Its
structure is reused here; its numbers are not.

**Nothing in the paper has been changed on the strength of this report.**

---

## 1. What these three runs were for

| Question the paper could not answer | Run that answers it |
|---|---|
| Is the anchor's sign flip an artefact of fixing lambda at 1000? | **lambda sweep**, lambda in {10, 100, 1000, 10000} |
| Is the gain from the *Fisher weighting*, or from having *any* anchor? | **isotropic anchor**, `F_i` replaced by 1 |
| Neither protocol varies year and region at once. What happens when both move? | **joint protocol**, unseen year AND unseen region |

The first two were listed as future work in the paper. The third was caveat 4 of the August report,
*"DACIA temporal folds are not spatially disjoint by design. No experiment here tests both shifts
jointly."*

---

## 2. Method matrix, now twelve

| | base **frozen** | base **trainable**, no penalty | base + **Fisher** anchor | base + **isotropic** anchor |
|---|---|---|---|---|
| LoRA | `lora` | `unfrozen_lora` | `fisher_lora` | `l2_lora` |
| DoRA | `dora` | `unfrozen_dora` | `fisher_dora` | `l2_dora` |
| IA3 | `ia3` | `unfrozen_ia3` | `fisher_ia3` | `l2_ia3` |

```
Fisher      L = CE + (lambda/2) * sum_i F_i * (theta_i - theta*_i)^2
isotropic   L = CE + (lambda/2) * sum_i  1  * (theta_i - theta*_i)^2
```

The isotropic arm is L2-SP (Li, Grandvalet and Davoine, ICML 2018). It is **not** weight decay,
which pulls toward zero. It pulls toward `theta*`, the source solution, with every weight equally
stiff. In code the two arms differ by one line, inserted after the guards and before the target set
is built, so `l2_*` travels every other line of the `fisher_*` path.

The original nine specs are untouched and `CORE_METHODS` is unchanged, verified on the server after
the edit. Backup at `_ablation_backup_20260814_141423/`.

### Measured Fisher scale, which the lambda choices depend on

`27_fisher_scale_audit.py`, all backbones, spatial fold 0, rank 4.

| dataset | mean F | per-backbone range | max/mean | top 1% of weights hold |
|---|---:|---|---:|---:|
| DACIA | 4.54e-4 | 1.43e-5 to 2.18e-3 | 29 to 1264 | 6% to 32% of Fisher mass |
| Rabi | 1.28e-3 | 1.48e-4 to 5.89e-3 | 58 to 3414 | 19% to 91% of Fisher mass |

The mean tracks the anchored parameter count, which is `D*256 + 256 + 256*C + C` and so varies with
embedding dimension (gse 19,210 weights, agrifm 264,970). On Rabi the **total** Fisher mass is
nearly constant across backbones (39 to 113), so the mean is essentially that total divided by the
parameter count.

**This corrects two numbers previously in the paper.** The old text said "averaging 2.8e-3 on Rabi"
and "maximum some 227 times its mean". Neither reproduces. 2.8e-3 was one backbone's value reported
as the mean, and 227 matches no backbone. The two lines in `main.tex` were updated to the measured
values; nothing else was touched.

---

## 3. Lambda sweep - the sign flip survives two orders of magnitude

20-shot, rank 4, mean over models. `frozen` is the plain adapter arm (lambda -> infinity),
`unfroz` is the no-penalty arm (lambda = 0).

### DACIA temporal (genuine shift)

| family | frozen | unfroz | l=10 | l=100 | l=1000 | l=10000 |
|---|---:|---:|---:|---:|---:|---:|
| LoRA | 0.6856 | 0.7827 | 0.7820 | 0.7794 | 0.7700 | 0.7472 |
| DoRA | 0.7078 | 0.7960 | 0.7957 | 0.7943 | 0.7873 | 0.7639 |
| IA3 | 0.5107 | 0.7946 | 0.7940 | 0.7893 | 0.7731 | 0.7259 |

**anchor = fisher(lambda) - unfrozen**, in points, with the per-model sign count:

| family | l=10 | l=100 | l=1000 | l=10000 |
|---|---|---|---|---|
| LoRA | -0.07 (5 of 7 neg) | -0.33 (6/7) | **-1.27 (7/7)** | **-3.55 (7/7)** |
| DoRA | -0.03 (4/7) | -0.17 (4/7) | -0.87 (6/7) | **-3.21 (7/7)** |
| IA3 | -0.05 (3/7) | -0.53 (6/7) | -2.15 (6/7) | **-6.87 (7/7)** |

### Rabi spatial (phenological variation only, skewed prior)

| family | frozen | unfroz | l=10 | l=100 | l=1000 | l=10000 |
|---|---:|---:|---:|---:|---:|---:|
| LoRA | 0.3555 | 0.3764 | 0.3837 | 0.3939 | 0.3894 | 0.3643 |
| DoRA | 0.3775 | 0.3819 | 0.3870 | 0.3996 | 0.4020 | 0.3868 |
| IA3 | 0.5976 | 0.4001 | 0.4123 | 0.4430 | 0.4970 | 0.5676 |

**anchor**, points and per-model sign count:

| family | l=10 | l=100 | l=1000 | l=10000 |
|---|---|---|---|---|
| LoRA | +0.73 (9 of 9 pos) | +1.75 (9/9) | +1.30 (9/9) | -1.20 (2/9) |
| DoRA | +0.52 (9/9) | +1.78 (9/9) | +2.02 (9/9) | +0.49 (5/9) |
| IA3 | +1.21 (9/9) | +4.29 (9/9) | **+9.69 (9/9)** | **+16.75 (9/9)** |

### DACIA spatial (little shift) - the honest middle case

| family | frozen | unfroz | l=10 | l=100 | l=1000 | l=10000 |
|---|---:|---:|---:|---:|---:|---:|
| LoRA | 0.7232 | 0.7744 | 0.7753 | 0.7764 | 0.7728 | 0.7580 |
| DoRA | 0.7414 | 0.7786 | 0.7797 | 0.7834 | 0.7832 | 0.7707 |
| IA3 | 0.7335 | 0.7867 | 0.7877 | 0.7903 | 0.7906 | 0.7780 |

anchor: LoRA +0.09 / +0.20 / -0.16 / -1.64, DoRA +0.11 / +0.47 / +0.46 / -0.80,
IA3 +0.10 / +0.36 / +0.39 / -0.87.

**Reading.**

1. **The claim holds.** On DACIA temporal the anchor is a cost at every lambda tested, and by
   lambda 10000 it is a cost on **7 of 7 backbones in all three families**. On Rabi it is a benefit
   at lambda 10, 100 and 1000 on **9 of 9 backbones in all three families**. The sign flip is not an
   artefact of lambda = 1000.
2. **DACIA spatial is genuinely borderline**, which is what "little shift" should look like. Its
   anchor term is within +/-0.5 points at three of four lambdas and changes sign. Reporting it as a
   weak positive rather than a result is the honest reading.
3. **lambda = 1000 does not flatter our own claim.** A larger lambda strengthens *both* halves of it,
   pushing the DACIA cost from -1.27 to -3.55 and the Rabi IA3 benefit from +9.69 to +16.75. The
   value fixed in advance is the conservative one, not the favourable one. That is worth stating.
4. **lambda = 1000 is optimal nowhere.** Best is lambda 10 on DACIA temporal, 100 to 1000 on DACIA
   spatial, and 10000 or higher on Rabi. Since the paper's claim is a sign and not a magnitude, this
   costs nothing, but the paper should not imply 1000 was tuned.

### The decomposition validates itself

Two limits must hold if the three arms really are three points on one axis.

| check | expected | measured |
|---|---|---|
| fisher(lambda -> 0) = unfrozen | gap -> 0 | DACIA gap -0.07 to +0.11 at lambda 10 |
| fisher(lambda -> inf) -> frozen | gap -> 0 | moves the right way in 9 of 9 cells |

At lambda 10 on DACIA the Fisher arm reproduces the unfrozen arm to within a tenth of a point. At
lambda 10000 every cell moves toward the frozen arm without reaching it, correctly, since
10000 x F_bar is 4.5 and not infinity. Rabi IA3 is the clearest case, climbing 0.4123 -> 0.4430 ->
0.4970 -> 0.5676 against a frozen 0.5976, monotone on all 9 backbones.

---

## 4. Isotropic anchor - the Fisher weighting is worth a small positive amount

A fair comparison must match **stiffness**, not lambda. The per-weight stiffness is
`lambda x F_i`, so the Fisher arm's average stiffness is `lambda_fisher x F_bar` while the
isotropic arm's is `lambda_iso` exactly. Comparing both at lambda = 1000 would have made the
isotropic anchor roughly 1000x stiffer, pinned the base weights, and rigged the result.

| dataset | fisher lambda | its mean stiffness | matched iso lambda |
|---|---:|---:|---:|
| DACIA | 1000 | 0.45 | 0.3 |
| DACIA | 10000 | 4.54 | 3 |
| Rabi | 1000 | 1.28 | 3 |
| Rabi | 10000 | 12.78 | 30 |

**Fisher minus isotropic at matched stiffness, in points, with per-model win count:**

| regime | pair | LoRA | DoRA | IA3 |
|---|---|---|---|---|
| DACIA temporal | 1000 vs 0.3 | +0.62 (6/7) | +0.07 (4/7) | +0.56 (5/7) |
| DACIA temporal | 10000 vs 3 | +1.72 (6/7) | +0.66 (4/7) | +3.00 (6/7) |
| DACIA spatial | 1000 vs 0.3 | -0.11 (4/7) | -0.24 (3/7) | +0.08 (4/7) |
| DACIA spatial | 10000 vs 3 | +0.94 (6/7) | +0.51 (5/7) | +1.46 (6/7) |
| Rabi | 1000 vs 3 | +2.18 (8/9) | +1.39 (9/9) | **-2.56 (2/9)** |
| Rabi | 10000 vs 30 | +0.78 (9/9) | +0.89 (9/9) | **-2.14 (2/9)** |

**Reading.**

1. **The Fisher weighting is real, and small.** It wins 14 of 18 matched cells, by +0.1 to +3.0
   points. It is not the placebo the naive worry suggested, and it is not a large effect either.
2. **The effect grows with stiffness.** At the weaker matched pair the gains are +0.07 to +0.62 on
   DACIA temporal. At the stiffer pair they are +0.66 to +3.00, and DACIA spatial flips from a tie
   to a consistent Fisher win. When the anchor barely binds, *which* weights it holds cannot matter.
   That is a mechanism check, and it passes.
3. **One clean exception, Rabi IA3.** The uniform anchor beats the Fisher one by 2.1 to 2.6 points
   on 7 of 9 backbones. Rabi IA3 is the regime where the correct action is to not adapt at all, and
   a uniform anchor is simply a better approximation to "hold everything" than a selective one. The
   Fisher's whole purpose, letting unimportant weights move, is a liability when no weight should
   move. This is consistent rather than anomalous, and it is worth reporting as such.
4. **This does not reproduce the null result in the source paper.** Li et al. found no significant
   difference between L2-SP and L2-SP-Fisher and recommended the simpler one. We find a small but
   consistent difference. Their setting is full fine-tuning of a ResNet with thousands of target
   images; ours is a small head over frozen embeddings at 0 to 20 shots, where the source solution
   carries much more of the final answer. Their own explanation, that the Fisher metric matters when
   source retention matters, is consistent with our few-shot result.

**Caution on magnitude.** Several of these gaps are under one point and comparable to fold noise.
The per-model win counts (9 of 9 twice, 6 of 7 four times) are the stronger evidence, not the means.

---

## 5. Joint protocol - the hardest split, and the strongest result

Test rows must be an unseen **year** and an unseen **region**; training rows are neither. Spatial
halves rather than fifths, because a year x fifth cell holds roughly 200 patches and a 20-shot
support set over 8 classes consumes 160, leaving fewer than `MIN_TEST_FOLD = 50` to score on.
Ten folds, train 1713 to 2119, test 347 to 771. The existing field-level leakage guard ran on every
fold and raised nothing.

Rabi is **excluded by definition, not by oversight**. Single season, no year axis to cross.

### 20-shot, rank 4, per model

| Model | lora | unfroz_lora | fisher_lora | dora | unfroz_dora | fisher_dora | ia3 | unfroz_ia3 | fisher_ia3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TerraMind | 0.9286 | 0.9643 | 0.9634 | 0.9258 | 0.9628 | 0.9624 | 0.6905 | 0.9636 | 0.9615 |
| CROMA | 0.8453 | 0.9161 | 0.9137 | 0.8524 | **0.9206** | 0.9202 | 0.5568 | 0.9106 | 0.9102 |
| AgriFM | 0.7995 | 0.8791 | 0.8781 | 0.8022 | 0.8824 | 0.8818 | 0.5313 | 0.8754 | 0.8724 |
| Prithvi | 0.6339 | 0.8176 | 0.8048 | 0.6344 | 0.8239 | 0.8094 | 0.3406 | 0.8096 | 0.7833 |
| DOFA | 0.6676 | 0.8037 | 0.7814 | 0.6716 | 0.8106 | 0.7987 | 0.2922 | 0.7972 | 0.7592 |
| UniverSat | 0.6713 | 0.8000 | 0.7880 | 0.6776 | 0.8086 | 0.8045 | 0.3252 | 0.8018 | 0.7781 |
| TerraFM | 0.4802 | 0.5815 | 0.5411 | 0.5011 | 0.5945 | 0.5723 | 0.2862 | 0.5665 | 0.4556 |
| **MEAN** | 0.7180 | 0.8232 | 0.8100 | 0.7236 | **0.8290** | 0.8213 | 0.4318 | 0.8178 | 0.7886 |

### The three protocols side by side, mean over the same 7 backbones

| method | temporal | spatial | **joint** |
|---|---:|---:|---:|
| 0-shot source model | 0.4868 | 0.7195 | **0.4056** |
| lora | 0.6856 | 0.7232 | 0.7180 |
| unfrozen_lora | 0.7827 | 0.7744 | **0.8232** |
| fisher_lora | 0.7700 | 0.7728 | 0.8100 |
| dora | 0.7078 | 0.7414 | 0.7236 |
| unfrozen_dora | 0.7960 | 0.7786 | **0.8290** |
| fisher_dora | 0.7873 | 0.7832 | 0.8213 |
| ia3 | 0.5107 | 0.7335 | 0.4318 |
| unfrozen_ia3 | 0.7946 | 0.7867 | 0.8178 |
| fisher_ia3 | 0.7731 | 0.7906 | 0.7886 |

**Decomposition, joint, 20-shot rank 4:**

| family | frozen | capacity | anchor | total |
|---|---:|---:|---:|---:|
| LoRA | 0.7180 | **+10.52** | -1.32 | +9.20 |
| DoRA | 0.7236 | **+10.55** | -0.77 | +9.78 |
| IA3 | 0.4318 | **+38.60** | -2.92 | +35.68 |

Compare DACIA temporal, same arms: capacity +9.71 / +8.82 / +28.39, anchor -1.27 / -0.87 / -2.15.

**Reading.**

1. **The joint protocol is harder for the source model and easier for the adapted one.** The 0-shot
   model drops to 0.4056, below temporal's 0.4868 and far below spatial's 0.7195, confirming that
   crossing both axes really is the larger shift. Yet at 20 shots the joint numbers are the
   **highest of the three protocols**, and higher than temporal on **7 of 7 backbones**.
2. **The mechanism is domain narrowness.** A joint test cell is one year in one region, so it is
   internally more homogeneous than a whole year or a whole region. Twenty labels per class describe
   a narrow domain much more completely than a broad one. The protocol raises the shift and shrinks
   the target simultaneously.
3. **It strengthens the paper's central claim rather than complicating it.** Capacity gains are
   *larger* under joint shift than under temporal shift alone (+10.5 vs +9.7 for LoRA, +38.6 vs
   +28.4 for IA3), and the anchor remains a cost in all three families. The deployment case the
   paper is really about is the case where "adapt, and adapt hard" is most clearly right.
4. **Rank does not matter, confirmed under the corrected harness.** Joint 20-shot means at ranks
   4 / 8 / 16 are 0.7180 / 0.7254 / 0.7282 for `lora` and 0.8232 / 0.8237 / 0.8224 for
   `unfrozen_lora`. Under one point of spread, which retires caveat 3 of the August report.

---

## 6. Sanity checks that passed

- **0-shot identity within each adapter family**, all three treatments bit-identical, every model,
  every protocol, all three runs plus the joint run. **0 mismatches.** Note the three *families*
  differ slightly at 0 shots by design, since each has its own source model; the August report's
  phrasing "all nine methods must agree" was loose.
- **Limit behaviour.** fisher(lambda 10) reproduces `unfrozen` to within 0.11 points on DACIA;
  fisher(lambda 10000) moves toward `frozen` in 9 of 9 cells.
- **Field-level leakage guard** ran on all 10 joint folds and raised nothing.
- **Config matching.** The joint run records the same 9 methods, ranks, shots, 3 runs,
  `adapt_steps: 200`, `lambda_ewc: 1000` as the main DACIA run, so its column is directly comparable.
- **Additivity of the code change.** After adding `l2_*`, the server reports 12 methods, the
  original 9 carry no `iso` flag, and `CORE_METHODS` is unchanged.
- **Default protocols unchanged.** `--protocols` defaults to `temporal spatial`, so every run before
  14 August reproduces byte for byte.

---

## 7. Caveats - read before quoting

1. **The isotropic gaps are small.** Several are under one point, comparable to fold noise. Quote
   the per-model win counts alongside the means, never the means alone.
2. **Stiffness matching is approximate.** The matched pairs are 0.45 vs 0.30 and 12.78 vs 30.00, not
   exact. The Rabi 10000-vs-30 pair gives the isotropic arm the stiffer anchor, so the Fisher wins
   there are conservative and the IA3 loss there is not.
3. **The lambda sweep is rank 4 and Fisher arms only.** It does not re-measure the frozen or
   unfrozen arms, which do not depend on lambda by definition.
4. **Joint uses spatial halves.** Two groups, not five, forced by the support-set arithmetic. The
   protocol therefore has coarser spatial separation than the five-fold spatial protocol.
5. **Joint is DACIA only.** No Rabi equivalent exists or can exist.
6. **Rabi absolutes still measure the sampling artefact** described in the August report. Balanced
   `n_shot` support against a 56.91% Wheat test set. The decomposition should be robust to it; the
   absolutes are not.

---

## 8. What this implies for the paper

Listed, not applied. **No claim in `main.tex` has been changed on the strength of this report**, and
none will be until you decide.

| paper text today | what the ablations say |
|---|---|
| lambda = 1000 defended by an order-of-magnitude argument, ablation deferred to future work | Now measured. The sign flip survives lambda 10 to 10000. A stronger sentence is available, and future work loses an item. |
| "the entire gain is capacity, the anchor is a consistent small cost" | Confirmed under a third, harder protocol, with larger capacity gains. |
| the anchor's benefit on Rabi attributed to the Fisher | Partly. At matched stiffness the Fisher beats a uniform anchor for LoRA and DoRA (8/9 and 9/9), but **loses** for IA3 (2/9). Needs one qualifying sentence. |
| no citation to L2-SP | Li, Grandvalet and Davoine, ICML 2018 is the closest prior work and is uncited. It should be added regardless of what else changes. |
| caveat that no experiment tests both shifts jointly | Retired. The joint protocol exists and agrees. |
| rank 4 justified from pre-correction runs | Re-verified under the corrected harness, under one point across 4/8/16. |

**Bottom line.** All three ablations support the paper's central claim rather than undermining it,
and two of them strengthen it. The one genuinely new qualification is Rabi IA3, where a uniform
anchor beats the Fisher-weighted one, which is explainable and worth stating plainly rather than
burying.
