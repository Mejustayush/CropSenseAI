# Citation audit — verified against source PDFs

Date: 2026-08-12. Every entry in `references.bib` was checked against the actual
paper in `reference_papers/`, not against a search snippet. A claim counts as
verified only when the cited paper's own text supports the assertion `main.tex`
attaches to it.

Method: `scratchpad/verify_refs.py` extracts the first 14 pages of each PDF and
searches for the strings that would have to be present for our claim to hold, then
prints the surrounding context. 27 of 28 entries have a PDF; the 28th (Amari) was
checked against the publisher record.

## Verified with quoted evidence

| # | key | our claim | evidence found in the paper |
|---|-----|-----------|------------------------------|
| 1 | amari1998natural | Fisher is the natural metric on a statistical model | Neural Computation 10(2) 251–276; establishes the Fisher matrix as the Riemannian metric on parameter space (checked against publisher record, no PDF) |
| 2 | bendavid2010theory | discriminator error bounds target risk | "bounding a classifier's target error in terms of its source error and the divergence between the two domains" |
| 3 | cao2025crossearthgate | Fisher *selects* which modules to activate | "RS module toolbox … Fisher-guided adaptive selection" |
| 4 | chang2025generalizability | ~100 images for accuracy, ~900 for imbalance | "only 100 labeled images are sufficient for achieving high overall accuracy, 900 images are required to mitigate class imbalance" |
| 5 | fuller2023croma | joint radar + optical, contrastive | title: "Contrastive Radar-Optical Masked Autoencoders" |
| 6 | gretton2012mmd | kernel two-sample statistic (MMD) | "We call this statistic the Maximum Mean Discrepancy (MMD)" |
| 7 | houlsby2019adapters | within 0.4% of full FT at 3.6% params on GLUE | "On GLUE, we attain within 0.4% of the performance of full fine-tuning, adding only 3.6% parameters per task" |
| 8 | hu2022lora | freezes weights, injects low-rank | "freezes the pre-trained model weights and injects trainable rank decomposition matrices" |
| 9 | jakubik2023prithvi | MAE ViT over HLS | "pre-trained on more than 1TB … from the Harmonized Landsat-Sentinel 2 (HLS) dataset" |
| 10 | kirkpatrick2017ewc | quadratic pull weighted by diagonal Fisher | "diagonal precision given by the diagonal of the Fisher information matrix"; "implemented as a quadratic penalty … a spring anchoring the parameters" |
| 11 | kunstner2019fisher | empirical Fisher does NOT capture 2nd-order info | "the empirical Fisher—unlike the Fisher—does not generally capture second-order information"; conditions "unlikely to be met in practice" |
| 12 | lipton2018bbse | post-hoc label-shift correction via confusion matrix | "requiring only that the expected confusion matrix is invertible" |
| 13 | liu2022ia3 | THREE rescaling vectors per block | "we introduce three learned vectors l_k, l_v, l_ff … rescale (via element-wise multiplication) the keys and values … and the inner activations in position-wise feed-forward networks" |
| 14 | liu2024dora | magnitude/direction split, LoRA on direction | "decomposes the pre-trained weight into two components, magnitude and direction … employing LoRA for directional updates" |
| 15 | xiao2024rsfmsurvey | RSFM survey | arXiv:2410.16602v3, IEEE GRSM header, Xiao/Xuan/Wang/Huang/Tao/Lu/Yokoya |
| 16 | ploton2020spatial | forest biomass; non-spatial validation is optimistic | "ignore spatial autocorrelation (SAC) in data, leading to overoptimistic assessment of model predictive power" |
| 17 | pontius2011kappa | argues kappa should be ABANDONED | "we recommend that the profession abandon the use of Kappa indices for purposes of accuracy assessment" |
| 18 | roberts2017cv | block CV wherever dependence exists | "blocked cross-validation methods should be used"; "dependence structures in the model residuals, which violates the critical assumption of independence" |
| 19 | russwurm2020breizhcrops | Brittany, 7 architectures vs random forest | "region of Brittany … We compare seven recently proposed deep neural networks along with a Random Forest baseline" |
| 20 | saerens2002mlls | adjust outputs to new priors, no retraining | title: "Adjusting the Outputs of a Classifier to New a Priori Probabilities" |
| 21 | sensoy2018edl | evidential uncertainty via Dirichlet | "placing a Dirichlet distribution on the class probabilities" |
| 22 | shang2026benchmark | splits by US state; all degrade to common crops | "four U.S. states … assigning each train, validation, and test split to a separate region … All three degrade sharply … predicting only the most common crops while missing rare ones" |
| 23 | shimodaira2000covariate | covariate shift, weighted log-likelihood | title: "Improving predictive inference under covariate shift by weighting the log-likelihood function" |
| 24 | song2025forgetting | element-wise + layer-wise regularization | title: "Hierarchical Layer-Wise and Element-Wise Regularization" |
| 25 | turkoglu2021zuericrop | 116,000 fields, 48 classes, hierarchy | "116,000 individual agricultural fields"; "48 crop classes"; "multi-scale label hierarchies" |
| 26 | xiong2025oplora | orthogonal projection prevents forgetting | title: "Orthogonal Projection LoRA Prevents Catastrophic Forgetting" |
| 27 | zhang2023adalora | budget allocated by importance via SVD | "adaptively allocates the parameter budget … according to their importance score … in the form of singular value decomposition" |
| 28 | zhao2025fishertune | DR-FIM *selects* which params to update | "DR-FIM measures parameter sensitivity across tasks and domains, enabling selective updates" |

## Errors found and corrected during the audit

1. **`lu2024rsfmsurvey` was a hybrid of two different 2024 surveys.** The title and
   arXiv id (2410.16602) belong to Xiao et al.; the author list belonged to
   arXiv:2408.03464, "Vision Foundation Models in Remote Sensing" by Lu et al.
   Corrected to `xiao2024rsfmsurvey` with the verified author list.
2. Four earlier corrections, all re-confirmed here against the PDFs: `kunstner2019fisher`
   (had been cited for the opposite of its finding), `pontius2011kappa` (had been cited
   in support of kappa), `roberts2017cv` (had been credited with a control that is ours),
   `ploton2020spatial` (had been cited for crop-mapping figures; it is forest biomass).
3. `liu2022ia3` had been described as learning "a single per-channel scaling vector";
   the paper introduces three vectors per transformer block.
4. `zhang2023adalora` had been described as redistributing rank "across layers"; the
   paper allocates budget across weight matrices by importance score.

## Notes, no action required

- **Gretton.** The PDF supplied is the earlier "A Kernel Method for the Two-Sample
  Problem". Our entry cites the canonical journal version, "A Kernel Two-Sample
  Test", JMLR 13:723–773 (2012). The entry is correct as it stands.
- **Survey venue.** The supplied PDF carries an IEEE Geoscience and Remote Sensing
  Magazine header, so a journal version exists. We cite the arXiv record because the
  PDF does not carry volume, issue or DOI, and inventing them would be worse than
  citing the preprint.
- **CCS concepts.** The ACM template's own placeholder reads "Do Not Use This Code →
  Generate the Correct Terms for Your Paper". Ours are three generated concepts
  (Machine learning; Neural networks; Earth and atmospheric sciences), not the
  placeholder.
- **Template compliance.** `\Description` is present on the one figure, as the
  template requires for any non-decorative image. No `\vspace` is used anywhere, which
  the template states would cause the paper to be returned. No acknowledgements are
  present, as required before camera-ready.
