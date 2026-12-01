# AGU26 Abstract - Few-Shot Parameter-Efficient Adaptation

**Target session:** GC076 - Intelligent Agriculture: Integrating Remote Sensing, AI, and Machine
Learning for Sustainable Food Systems (Section: GC, Global Environmental Change)
**Format:** title 5-300 characters; body <= 2,000 characters including spaces; <= 1 image
(JPEG/PNG/GIF); optional plain-language summary.
**Deadline:** 5 August 2026, 23:59 EDT / 03:59 UTC 6 August.

---

## TITLE (135 characters)

How Much Should You Fine-Tune? Matching Adapter Capacity to Distribution-Shift Magnitude in Few-Shot Satellite Crop-Type Classification

---

## AUTHORS

Krishnkant Sahu, Dr. Priyanka Goyal, Prof. Adway Mitra

Department of Artificial Intelligence, Indian Institute of Technology Kharagpur

---

## ABSTRACT BODY

Crop-type maps from satellite imagery underpin food-security monitoring, but classifiers trained in
one season or region degrade sharply elsewhere. Remote-sensing foundation models promise transferable
features, yet how much of one to fine-tune when only a handful of target labels exist is unresolved.
We benchmark nine parameter-efficient fine-tuning configurations on two contrasting datasets: AI4AGRI
DACIA5 (Sentinel-1/2, Romania, 2020-2024; 4,950 patches; 8 classes) under leave-one-year-out
cross-validation, and an Uttar Pradesh Rabi set (India, 2023-24; 20,316 polygons; 10 classes) under
blocked spatial cross-validation. Across six to eight frozen backbones we cross three adapter families
(LoRA, DoRA, IA3) with three base-weight regimes: frozen, trainable, and trainable plus a
Fisher-weighted elastic weight consolidation penalty, using 1-20 labels per class at a fixed gradient
budget.

Frozen embeddings lose 28-40 accuracy points from spatial to temporal holdout, identifying crop year
rather than location as the dominant error source. Twenty labels per class recover most of it:
temporal accuracy rises from 38.0% to 70.0% on average and from 62.3% to 90.5% for the strongest
backbone. The same code costs 22 points on the Indian spatial task. Adding a
trainable-base-without-penalty arm separates the two things a Fisher variant changes at once, showing
the gain belongs to trainable capacity (+9.7 to +29.6 points) while the penalty is negative under
strong shift (-1.3 to -3.7) and positive without it (+0.9 to +9.6). Accordingly IA3, the
lowest-capacity adapter, never harms, improving on all eight Indian backbones where LoRA loses up to
28 points.

Adapter capacity is thus both the source of the gain and the source of the risk. We propose matching
capacity to shift magnitude, a rule computable before adapting from shift size and target class
balance, and report the deployment-relevant result that few-shot fine-tuning should be withheld where
shift is absent.

---

## PLAIN-LANGUAGE SUMMARY (optional, 646 characters)

Satellite maps of which crop grows in which field help governments track food supply. Computer models
that make these maps work well on the data they were trained on, but often fail on a new year or a
new district. We tested nine ways of retraining a large pre-trained model using only a handful of
newly labelled fields. Retraining helped enormously where conditions had genuinely changed, raising
accuracy from 38% to 70%. On a dataset where conditions had not changed, the same retraining made
results 22 points worse. We show how to tell the two situations apart beforehand, and that the safest
method is the one that changes the model least.

---

## INDEX TERMS / KEYWORDS

crop-type classification; remote-sensing foundation models; domain shift; few-shot learning;
parameter-efficient fine-tuning; LoRA; DoRA; elastic weight consolidation

---

## OPTIONAL FIGURE (one image allowed, not required)

Not planned - the numbers in the text carry the argument on their own. If a figure is wanted, we may
submit the capacity-versus-penalty decomposition as a grouped bar chart: three regimes on the x-axis
(DACIA temporal, DACIA spatial, Rabi spatial), two bars per adapter family (capacity and penalty),
signed accuracy points on the y-axis, so the capacity bars stand large and positive on the left while
the penalty bars visibly flip sign across the panel. Source data: Section 6 of
`results_tables/PEFT_9METHOD_REPORT_20260806.md`.

---

## NOTES ON WHAT IS AND IS NOT CLAIMED

Deliberately kept out of the abstract, and worth being ready for in questions:

- **Rabi absolute accuracy is only +2.4 points over always guessing Wheat** (56.82% majority floor).
  The abstract states the 22-point *loss* rather than any Rabi accuracy, which is the honest framing.
- **lambda = 1000 is untuned.** The penalty's sign flipping between protocols at a single lambda is
  the signature of a mis-set regularisation strength. A reviewer may ask; the answer is that the
  *direction* replicates across three adapter families and two datasets, and the sweep is outstanding.
- **The Rabi collapse is partly a sampling artefact**: balanced n-shot support against a 57%-Wheat
  test distribution. Relative orderings are robust to it; absolutes are not.
- **"Fisher-DoRA is the best method" is not claimed** and is no longer supportable. It is beaten by
  `unfrozen_dora` temporally and by the IA3 arms spatially.
- No claim that these accuracies compare with published smallholder figures of 85-97%, which come
  from random cross-validation with fewer classes over smaller areas.
