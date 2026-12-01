# CropSense AI - Codebase Explained

> **A permanent, standalone reference document for the DACIA5 Crop Classification ML Pipeline**

This document explains every script in the project, step by step, with theoretical background and code-level logic. It is designed so that anyone with basic ML knowledge can understand the complete architecture, implementation logic, and the "why" behind every decision, from top to bottom.

---

## Table of Contents
1. [Project Overview & Glossary](#1-project-overview--glossary)
2. [Pipeline Map](#2-pipeline-map)
3. [The Central Brain: config_v4.py](#3-the-central-brain-config_v4py)
4. [Phase A: Feature Extraction (01 - 01b)](#4-phase-a-feature-extraction-01---01b)
5. [Phase B: Baseline Classifiers (02)](#5-phase-b-baseline-classifiers-02)
6. [Phase C: Initial Solutions & Explorations (03 - 05)](#6-phase-c-initial-solutions--explorations-03---05)
7. [Phase D: Advanced Feature Sculpting (09 - 11)](#7-phase-d-advanced-feature-sculpting-09---11)
8. [Phase E: The Grand Domain Adaptation & CV Suite (10, 12 - 22)](#8-phase-e-the-grand-domain-adaptation--cv-suite-10-12---22)
9. [Checklist Cross-Reference](#9-checklist-cross-reference)
10. [Lessons-Learned Digest & Caveats](#10-lessons-learned-digest--caveats)

---

## 1. Project Overview & Glossary

We are building a system that classifies crops from satellite imagery. The core challenge we are solving is **Domain Shift (Temporal and Spatial)**. 
A model trained on 2020-2023 satellite data from Europe fails catastrophically when tested on 2024 data because the weather, lighting, sensor calibration, soil moisture, and crop proportions differ every year. Our entire pipeline is built to combat this shift using **Foundation Models (FMs)** and **Parameter-Efficient Fine-Tuning (PEFT)**.

### Glossary
- **BWT (Backward Transfer)**: A metric in Continual Learning. It measures the average accuracy drop on old tasks after learning new ones. Negative BWT means the model is forgetting.
- **CKA (Centered Kernel Alignment)**: A mathematical method used to measure the similarity between the representations (hidden layers) of two different neural networks.
- **Continual Learning**: Training a model on a sequence of tasks (e.g., Year 1, then Year 2) without it catastrophically forgetting the earlier tasks.
- **DER++ (Dark Experience Replay)**: A continual learning technique. It stores a small buffer of old data and replays it while learning new data, using MSE distillation to match past predictions.
- **DISC (Domain Shift Compensation)**: Our custom method. It extracts raw pixel statistics (mean/std) and uses them to dynamically modulate the model's predictions via FiLM layers.
- **EDL (Evidential Deep Learning)**: A framework that treats classification as evidence collection. Instead of outputting standard probabilities (softmax), it outputs parameters for a Dirichlet distribution, allowing us to explicitly quantify Epistemic Uncertainty (how unsure the model is because it hasn't seen this kind of data before).
- **EWC (Elastic Weight Consolidation)**: A continual learning technique. It computes a Fisher Information Matrix on source data to penalize the model from changing weights that were important for the source domain when learning the target domain.
- **Foundation Models (FMs)**: Massive pre-trained models like Prithvi, DOFA, CROMA, and UniverSat. We keep these **frozen** and extract their embeddings (numerical vectors representing patches).
- **GroupKFold**: A cross-validation splitting strategy. It ensures that samples from the same "group" (in our case, the same farm/geographic patch_id) are not split across both the training and test sets, preventing spatial data leakage.
- **nnPU (Non-Negative Positive-Unlabeled learning)**: A technique to learn decision boundaries when you only have a few reliable "Positive" labels and a massive pool of "Unlabeled" data.
- **OOD (Out-of-Distribution)**: Data that does not match the distribution of the training data (e.g., the 2024 test data compared to the 2020-2023 training data).
- **PEFT (Parameter-Efficient Fine-Tuning)**: Adapting massive models by only training a tiny subset of parameters (e.g., LoRA, DoRA, IA3).
- **Sinkhorn Optimal Transport**: A mathematical technique to align two different probability distributions (point clouds) by finding the "cheapest" way to move mass from the source to the target.
- **Stratification**: Ensuring that random train/test splits maintain the exact same proportion of crop classes as the original dataset.

---

## 2. Pipeline Map

The end-to-end script execution order and dependency chain:

1. **Config Initialization**: `config_v4.py` (Defines paths, constants, and the RUN_ID).
2. **Phase A (Embeddings)**: 
   - `01_generate_embeddings_v5.py` -> Extracts frozen embeddings for all FMs.
   - `01b_extract_patch_stats.py` -> Extracts raw mean/std stats for DISC.
3. **Phase B (Baselines)**: 
   - `02_run_baselines_v4.py` -> Verifies embeddings using Logistic Regression, XGBoost, KNN, and MLP on the Source domain.
4. **Phase C (Initial Solutions)**: 
   - `03_run_protonet.py` (Few-shot meta-learning)
   - `04_run_continual.py` (EWC / DER++)
   - `05_temporal_xai.py` (Feature importance over time)
5. **Phase D (Advanced Feature Sculpting)**: 
   - `09_gtcr_laplacian.py` (Graph regularization)
   - `10_group_sparse.py` (L2,1 sparsity)
   - `11_nnpu_realignment.py` (PU learning on unlabeled target data)
6. **Phase E (Domain Adaptation & CV Suite)**: 
   - `10_disc_domain_adapt_cv.py` (DISC Custom Modulation)
   - `12_fisher_lora.py` (Standard LoRA Baseline)
   - `13_fisher_lora_grid_cv.py` (True Fisher LoRA)
   - `14_protonet_cv.py` (ProtoNet with CV)
   - `15_ia3_cv.py` (IA3 Adapter)
   - `16_adalora_cv.py` (AdaLoRA)
   - `17_dora_cv.py` (Standard DoRA)
   - `17_fisher_dora_optuna_cv.py` (Fisher-DoRA with Optuna)
   - `19_disc_edl_nnpu_cv.py` (Mega-Pipeline: DISC + EDL + nnPU)
   - `20_evipu_cv.py` (Evidential PU CV)
   - `21_openmatch_socr_cv.py` (OpenMatch SOCR)

---

## 3. The Central Brain: config_v4.py

### 1. What this is
This file is the single source of truth for the entire pipeline. Every script imports it. It defines all file paths, model configurations, hyperparameter defaults, and the global 8-class filter.

### 2. Concepts you need first
- **Run ID timestamping**: In machine learning pipelines, you often run the same script multiple times to tune parameters. If the script always saves to `results/metrics.json`, the 2nd run destroys the 1st run's data. Generating a unique timestamp (`20260626_143022`) at the moment the script is imported ensures every output file is uniquely named.
- **SAR vs Optical (S1 vs S2)**: Sentinel-2 (S2) is an optical satellite (like a normal camera with extra infrared bands). Sentinel-1 (S1) is a Synthetic Aperture Radar (SAR) satellite that bounces radio waves off the earth, seeing through clouds but measuring physical structure rather than color. 

### 3. Inputs & outputs
- **Reads**: Environment variables (`DACIA5_ROOT`).
- **Writes**: Creates all necessary output directories (`embeddings/`, `results/`, `checkpoints/`, `logs/`, etc.) automatically when imported.

### 4. Function-by-function reference
- `get_model_emb_dir(model_id)`: 
  - *Takes*: A string representing the model name (e.g., "prithvi").
  - *Returns*: A `Path` object to that model's specific embedding directory.
  - *Why*: In earlier versions, all models dumped their `train_labels_y.npy` into the same folder, causing the models to overwrite each other's labels. This function guarantees every model gets its own isolated sandbox.
- `resolve_model_id(model_id)`: 
  - *Takes*: A string (e.g., "alphaearth").
  - *Returns*: The canonical config key ("gse").
  - *Why*: Names change over time (AlphaEarth was renamed to GSE). This allows backwards compatibility with old CLI commands.
- `normalize_s1_band(arr_chw)`: 
  - *Takes*: A 2-channel numpy array of SAR backscatter in linear power.
  - *Returns*: A normalized array roughly in the range `[-3, 3]`.
  - *Why*: SAR data naturally follows an exponential distribution (most values tiny, a few extremely huge). Neural networks hate this. This function converts the power to a logarithmic scale (Decibels/dB), clips the infinite bounds, and shifts it so it's centered around 0 with a standard deviation near 1.
- `set_seed(seed)`: 
  - *Takes*: An integer seed (default 42).
  - *Returns*: None.
  - *Why*: Sets the seed for Python, Numpy, and PyTorch (including forcing deterministic CUDA algorithms) so that if we run the script twice, the random initializations and splits are identical.

### 5. Tricky / non-obvious parts
- **The 8-Class Filter (`PRESENT_CLASS_INDICES`)**: The training data has 12 crop classes. But nature is unpredictable, and in the 2024 test region, farmers simply didn't plant Barley, Grass_mixtures, Sunflower, or Fallow. If we evaluate the model on all 12 classes, those 4 classes will have a true count of 0, resulting in an F1 score of 0.0, which drags the overall Macro F1 score down artificially. The config sets `MASK_ABSENT_TEST_CLASSES = True` so all downstream scripts know to evaluate only the 8 overlapping classes.
- **`EVAL_ON_TRAIN_SPLIT`**: When True, baselines will split the 2020-2023 data 80/20 and test the model on the 20% holdout *before* testing it on 2024. Why? If the model fails on 2024, we need to know if the embeddings themselves are garbage, or if it's just domain shift. If the internal 80/20 split scores 90%, the embeddings are great, and domain shift is the sole culprit.
- **FUSED_WAVELENGTHS_UM**: The order is `S1 VV, S1 VH`, then the 12 `S2` bands. This EXACT order is non-negotiable because the `UniverSat` model relies on these exact wavelengths in this exact index sequence to interpret the 14-channel tensor.

### 6. How it connects
It is imported at the top of every other script (`import config_v4 as config`). Nothing else runs until this file establishes the rules of the road.

---

## 4. Phase A: Feature Extraction (01 - 01b)

### `01_generate_embeddings_v5.py`

#### 1. What this is
The master embedding script. It takes raw 32x32 satellite image patches and passes them through various Foundation Models (like Prithvi or DOFA) to convert them into dense numerical vectors (embeddings), which are much easier for downstream classifiers to process.

#### 2. Concepts you need first
- **Embeddings**: Think of an embedding as a summary. Instead of looking at 1,024 individual pixels of a field, the foundation model outputs a single 768-number vector that mathematically represents "this is a green, leafy crop planted in straight rows".
- **Mean Pooling (`OutputSpec.pooled()`)**: Foundation models output a feature vector for every single pixel (e.g., 32x32 vectors). We average (mean-pool) all these vectors together to get one single vector for the entire image patch.
- **Google Earth Engine (GEE) precomputation**: Some models (GSE/AlphaEarth) don't need us to feed them local `.tif` images. Google already ran the model on the entire planet. We just give Google the latitude, longitude, and year, and it hands us back the precomputed embedding.

#### 3. Inputs & outputs
- **Reads**: `train.csv` and `test.csv`, and all `.tif` patches in `config.TRAIN_S2_DIR` and `config.TEST_S2_DIR`.
- **Writes**: `embeddings/{model}/{model}_train_X.npy` (embeddings) and `{model}_train_labels_y.npy` (labels). It also saves `class_names.json`.

#### 4. Function-by-function reference
- `load_patches(patches_dir, csv_path, ...)`: 
  - *Takes*: Paths to the images and the CSV mapping.
  - *Returns*: A loaded numpy array of images `X`, an array of string labels `y`, and the filenames.
  - *Why*: It physically opens the `.tif` files. It strictly normalizes them by `S2_SCALE_FACTOR` (10,000) to keep pixel values between 0 and 1, and pads them to exactly 32x32 if they are smaller. It also slices out specific bands if the model (like Prithvi) only needs 6 out of the 12 bands.
- `load_fused_patches(...)`: 
  - *Why*: Specific to UniverSat, which needs both Optical and SAR data. It opens both folders, normalizes them differently, and forcefully stacks them together into a 14-channel array.
- `extract_coords_from_tifs(...)`: 
  - *Why*: For cloud models (GEE). It opens the `.tif` purely to read the metadata (Coordinate Reference System bounds) to calculate the exact Latitude and Longitude centroid of the patch.
- `_run_dofa()`, `_run_croma()`, `_run_universat()`: 
  - *Why*: These are direct "bypass" routes. Instead of using the generic `rs-embed` library wrapper, they load the model weights directly from PyTorch Hub or HuggingFace, convert the numpy arrays to PyTorch tensors, and push them through the model's forward pass.
- `_run_rs_embed_standard()`: 
  - *Why*: The generic wrapper path for models that adhere perfectly to the `rs-embed` API (Prithvi, AgriFM, TerraMind, TerraFM).
- `_run_cloud(...)`: 
  - *Why*: The GEE fetching route. It spins up 16 parallel threads (`ThreadPoolExecutor`) to ask Google's API for the embeddings based on the lat/lon extracted earlier.
- `main()`: 
  - *Why*: Orchestrates the flow. It parses CLI arguments, builds a shared class label list, and loops through the requested models, saving incremental metadata JSON files along the way so that if one model crashes, the successful ones aren't lost.

#### 5. Tricky / non-obvious parts
- **The Dummy Provider**: In `_run_rs_embed_standard`, we dynamically define a `DummyProvider`. Why? Because the `rs-embed` library was built to automatically pull satellite images from the internet. We are passing it pre-loaded numpy arrays (`input_chw`). If we don't register this dummy provider, the library crashes complaining that we didn't give it Google Earth Engine credentials, even though it doesn't need them.
- **DOFA Wavelength truncation**: DOFA expects 12 wavelengths. If we pass it an image with only 10 bands, it crashes. We have a check `if len(wv) != X_patches.shape[1]` to truncate the wavelengths list to match the image depth.
- **Thread Pooling in Cloud Fetch**: `_run_cloud` uses `concurrent.futures.ThreadPoolExecutor(max_workers=16)`. Without this, fetching 10,000 embeddings from GEE sequentially over HTTP would take hours. Parallelizing it drops the time to minutes.
- **UniverSat Batch Sizing**: Unlike other models which are processed 1-by-1 in a loop or via `rs-embed` internals, UniverSat uses explicit batched tensor operations (`batch = torch.from_numpy(...)`) to prevent GPU Out-Of-Memory (OOM) errors on 14-band patches.

#### 6. How it connects
This script is the absolute prerequisite for everything else. All downstream scripts in Phases B, C, D, and E load the `.npy` files produced here.

---

### `01b_extract_patch_stats.py`

#### 1. What this is
This script extracts raw "environmental fingerprints" for every image patch, which are later used by the DISC model to correct for weather and lighting.

#### 2. Concepts you need first
- **Summary Statistics as Proxies**: If you want a neural network to know it's a cloudy day, you don't need a weather API. You just calculate the mean (average brightness) and standard deviation (contrast) of the Blue band (B01) across the image. High mean + low std = hazy/cloudy. Low mean + high std = clear day. 

#### 3. Inputs & outputs
- **Reads**: The exact same `.tif` patches and CSVs as `01_generate_embeddings_v5.py`.
- **Writes**: `embeddings/train_patch_stats.npy` and `test_patch_stats.npy` (shape: `N x 24`).

#### 4. Function-by-function reference
- `extract_patch_stats(csv_path, patches_dir)`:
  - *Takes*: The CSV and image directory.
  - *Returns*: N/A (saves to disk).
  - *Why*: It loops through every image. Instead of pushing it through a foundation model, it flattens the 32x32 grid into 1,024 pixels. It calculates the `mean(axis=1)` and `std(axis=1)` for all 12 bands. It concatenates these into a 24-number vector and saves it.

#### 5. Tricky / non-obvious parts
- **Strict Row Alignment**: The most critical part of this script is that it reads the `labels_map` and filters `tiff_files` *in the exact same programmatic order* as `01_generate_embeddings_v5.py`. If row 500 in the embeddings file is Farm A, row 500 in the stats file MUST be Farm A. If this alignment breaks, the DISC model will try to apply Farm B's weather correction to Farm A's embedding, destroying performance.

#### 6. How it connects
The output `patch_stats.npy` arrays are loaded exclusively by `10_disc_domain_adapt_cv.py` and `19_disc_edl_nnpu_cv.py` as the input to the Shift Encoder.


---

## 5. Phase B: Baseline Classifiers (02)

### `02_run_baselines_v4.py`

#### 1. What this is
This script tests how well the raw, frozen foundation model embeddings perform on simple downstream classifiers before we attempt any advanced domain adaptation. It establishes the baseline "floor" performance.

#### 2. Concepts you need first
- **Linear Probing**: Taking a massive pre-trained model, freezing all its layers so they can't change, and slapping a single, simple, trainable layer (like Logistic Regression or a tiny MLP) on top. 
- **Cohen's Kappa**: Accuracy can lie. If 90% of your data is Wheat, a dumb model that guesses "Wheat" every single time will score 90% accuracy. Cohen's Kappa measures how much better the model is than random guessing, taking class imbalance into account.
- **XGBoost**: A classic machine learning algorithm that builds a sequence of decision trees, where each tree tries to correct the errors of the previous one. It's not a neural network, but it's incredibly powerful on tabular/vector data.

#### 3. Inputs & outputs
- **Reads**: `embeddings/{model}/{model}_train_X.npy` and labels.
- **Writes**: `results/results_json/baselines_v4_{RUN_ID}.json`, `results/plots/confusion_matrices/`, and `results/epoch_logs/`.

#### 4. Function-by-function reference
- `evaluate_classifier(...)`:
  - *Why*: A generic wrapper. Instead of writing evaluation code 4 times for 4 different algorithms, this function takes a trained model (`clf`), tests it on `X_te`, generates predictions, filters them to the 8 valid classes, and computes Accuracy, F1, and Kappa. It also saves the confusion matrix plot.
- `train_sklearn_baseline(...)`:
  - *Why*: Handles Logistic Regression, XGBoost, and KNN. It uses `RandomizedSearchCV` to automatically test different hyperparameters (like trying different learning rates) and picks the best one using 3-fold cross-validation on the training set.
- `train_mlp(...)`:
  - *Why*: Trains a custom PyTorch Neural Network (MLP). It sets up a `DataLoader`, uses the AdamW optimizer, and implements Early Stopping (if the validation score doesn't improve for 20 epochs, it stops training early to prevent overfitting).
- `main()`:
  - *Why*: Loops over all foundation models. For each model, it runs all 4 classifiers. Crucially, it runs them on TWO different splits: the internal `EVAL_ON_TRAIN_SPLIT` (80/20 on 2020-2023 data) and the external 2024 test set.

#### 5. Tricky / non-obvious parts
- **StandardScaler Fitting**: Before training, the embeddings are standardized (mean=0, variance=1). The scaler is `fit` ONLY on the training data, and then `transform` is applied to both train and test. If we `fit` on the test data, the model would "cheat" by learning the statistical distribution of the test set (Data Leakage).
- **`class_weight="balanced"`**: Passed to Logistic Regression. Since we have way more Corn than Beans, the model would normally just ignore Beans. This tells the algorithm to penalize errors on minority classes heavily, forcing it to care about rare crops.

#### 6. How it connects
This script is a diagnostic terminus. Its output goes into the final paper/report as "Table 2: Baselines". It proves whether the embeddings generated in Phase A are mathematically sound before we move to Phase C.

---

## 6. Phase C: Initial Solutions & Explorations (03 - 05)

### `03_run_protonet.py` (Meta-Learning)

#### 1. What this is
Prototypical Networks (ProtoNet) implement Few-Shot Learning. Instead of needing 1,000 labeled examples of a crop to learn a decision boundary, it learns a metric space where it can classify crops using just 1, 5, or 10 labeled examples (shots).

#### 2. Concepts you need first
- **Few-Shot Episodic Training**: Instead of training on massive batches of data, we train in "episodes". In each episode, we randomly pick $N$ classes. For each class, we pick $K$ "Support" examples and 15 "Query" examples. The model must classify the queries using ONLY the support examples.
- **Prototypes**: The mean (average) vector of the $K$ support examples for a class. If you have 5 images of Wheat, the "Wheat Prototype" is just the center point of those 5 embeddings in 128-dimensional space.

#### 3. Inputs & outputs
- **Reads**: Standard embeddings (`_train_X.npy`).
- **Writes**: Terminal output (Accuracy and 95% Confidence Intervals at 1-shot, 5-shot, and 10-shot).

#### 4. Function-by-function reference
- `EpisodicBatchSampler`:
  - *Why*: Standard PyTorch `DataLoader` just grabs random rows. This custom sampler forces the loader to grab exactly $N$ classes and exactly $K + 15$ samples per class to build an episode.
- `ProtoNet` class:
  - *Why*: A small 2-layer neural network (Linear -> ReLU -> Linear). Crucially, the output is $L_2$-normalized (forced to have a length of 1). This projects the 768-dim embeddings into a 128-dim hypersphere where Euclidean distance is mathematically equivalent to Cosine Similarity.
- `train_protonet()` and `test_protonet()`:
  - *Why*: Computes the prototypes by taking the `mean()` of the support set, then calculates the negative Euclidean distance between the queries and prototypes. The network learns to pull queries closer to their correct prototype and push them away from wrong ones.

#### 5. Tricky / non-obvious parts
- **Frozen FM**: The massive foundation model is completely frozen. The ProtoNet is just training a tiny 230K parameter projection head on top of the frozen embeddings.

#### 6. How it connects
This is an exploratory script to measure the few-shot clusterability of the embeddings. It is not currently part of the main 2024 target pipeline.

### `04_run_continual.py` (Continual Learning)

#### 1. What this is
Simulates a scenario where the model is deployed sequentially to different regions (or years) learning new crops over time without forgetting the old ones (Catastrophic Forgetting).

#### 2. Concepts you need first
- **Catastrophic Forgetting**: When a neural network learns Task B, the gradient updates overwrite the weights that were perfectly tuned for Task A. The model completely "forgets" Task A.
- **EWC (Elastic Weight Consolidation)**: Imagine weights are springs. After learning Task A, EWC measures how "stiff" each spring should be based on its importance to Task A (using the Fisher Information Matrix). When learning Task B, important springs are heavily penalized if they stretch, forcing the model to learn Task B using only the "loose" unimportant springs.
- **DER++ (Dark Experience Replay)**: A brute-force but highly effective method. Keep a small memory buffer (e.g., 500 images) of Task A. When training on Task B, occasionally pull images from the buffer and force the model to output the *exact same logits* (raw predictions) it did back when it learned Task A.

#### 3. Inputs & outputs
- **Reads**: Standard embeddings.
- **Writes**: Backward Transfer (BWT) metrics to the terminal.

#### 4. Function-by-function reference
- `compute_fisher_diagonal(...)`:
  - *Why*: The core math of EWC. It passes data through the model, computes the gradients, squares them, and averages them to form the diagonal of the Fisher Information Matrix.
- `ewc_penalty(...)`:
  - *Why*: Calculates $\sum F_i \times (\theta_i - \theta^*_{i})^2$, penalizing the current weights $\theta$ for drifting away from the anchored source weights $\theta^*$, weighted by their Fisher importance $F$.
- `train_task(...)`:
  - *Why*: Orchestrates the sequential learning. If strategy is Naive, it just trains. If EWC, it adds `ewc_penalty` to the loss. If DER++, it samples from the `buffer` and adds MSE distillation loss.

#### 5. Tricky / non-obvious parts
- **Task Splitting**: The 12 crops are artificially split into 3 tasks of 4 crops each. The model is forced to learn them sequentially.
- **BWT Metric**: Backward transfer is the absolute indicator of success. If BWT is near zero, the model didn't forget. If BWT is highly negative, it forgot everything.

#### 6. How it connects
EWC is a critical concept that is later resurrected in Phase E (Fisher LoRA and Fisher DoRA) to protect source-domain knowledge while adapting to the target domain.

### `05_temporal_xai.py` (Explainable AI)

#### 1. What this is
Explains *which months* drive the classification decision (e.g., why did it guess "Corn"? Was it the July data?).

#### 2. Concepts you need first
- **Integrated Gradients**: A technique to figure out which input features a neural network used to make its decision. It creates a "blank" baseline image, slowly blends it into the real image, and tracks the gradients at every step. If a specific pixel (or month) causes the model's confidence to spike rapidly, it gets a high "attribution score".

#### 3. Inputs & outputs
- **Reads**: Standard embeddings.
- **Writes**: Heatmaps to `results/plots/xai/`.

#### 4. Function-by-function reference
- `TemporalAttention1D`:
  - *Why*: Since embeddings are 768-dim vectors, this script artificially splits them into 12 chunks (simulating 12 monthly timesteps) and runs a 1D-CNN over them to simulate temporal sequence processing.
- `run_xai()`:
  - *Why*: Wraps the trained model in Captum's `IntegratedGradients`, computes the attributions for the test set, averages them per-class, and plots a heatmap showing importance across the 12 "months".

#### 5. Tricky / non-obvious parts
- **Fake Temporal Splitting**: The embeddings from Prithvi/DOFA are already temporally pooled. Splitting a 768-dim vector into 12 chunks of 64 is a purely synthetic exercise to test the XAI pipeline mechanics, not a true biological temporal attribution.

#### 6. How it connects
This is an exploratory diagnostic tool.

---

## 7. Phase D: Advanced Feature Sculpting (09 - 11)

### `09_gtcr_laplacian.py` (Graph-based Trace Constraint Regularization)

#### 1. What this is
An adaptation step that forces the neural network's internal hidden representations to respect the geometric structure of the original foundation model embeddings.

#### 2. Concepts you need first
- **Graph Laplacian ($L = D - W$)**: Imagine all image patches are nodes in a graph. If two patches look identical to the foundation model, they have a strong connecting edge ($W_{ij}$ is high). The Laplacian is a mathematical matrix that describes this entire web of connections.
- **Trace Constraint**: A penalty term added to the loss function. It says: "If patch A and patch B have a strong edge connecting them in the foundation model graph, but your neural network maps them to totally different places in its hidden layer, you get penalized."

#### 3. Inputs & outputs
- **Reads**: `embeddings/{model}_train_X.npy`
- **Writes**: Terminal output comparing Baseline MLP vs GTCR MLP.

#### 4. Function-by-function reference
- `build_laplacian(X)`:
  - *Why*: Computes the pairwise cosine similarity between all embeddings in the batch to build the adjacency matrix $W$. It computes the Degree matrix $D$ (sum of rows) and returns $L = D - W$.
- `GTCRMLP` class:
  - *Why*: A standard MLP, but its `forward()` method returns BOTH the final logits (for cross-entropy loss) AND the intermediate hidden state $Z$ (for the trace penalty).
- `train_gtcr(...)`:
  - *Why*: The training loop. Calculates the standard CrossEntropy loss, builds the Laplacian from the raw batch $X$, calculates $Tr(Z^T L Z)$, and adds them together: `Total Loss = CE + lambda * GTCR`.

#### 5. Tricky / non-obvious parts
- **Dropped Centroid Approach**: The script comments note that an earlier attempt to use GTCR to find "nearest class centroids" failed catastrophically (accuracy dropped from 39% to 15%). Because the 2024 domain shift is so severe, the 2023 centroids were floating in empty space relative to the 2024 data. The fix was to use GTCR strictly as a structural regularizer, not a classifier.

#### 6. How it connects
GTCR proved that maintaining structural geometry helps. This concept is immediately carried into script `10_group_sparse.py`.

### `10_group_sparse.py`

#### 1. What this is
Building on GTCR, this script adds a mathematical penalty that forces the model to completely ignore (zero out) groups of features that are highly sensitive to domain shift, forcing it to rely only on robust features.

#### 2. Concepts you need first
- **$L_{2,1}$ Group Sparse Norm**: Regular $L_2$ regularization just keeps weights small. $L_{2,1}$ is special. It groups weights together (in our case, the entire column of weights corresponding to a single input feature). It applies $L_2$ within the column, and then $L_1$ *across* the columns. Because $L_1$ drives things exactly to zero, this formula forces the model to completely shut off certain features globally if they aren't useful enough.

#### 3. Inputs & outputs
- **Reads**: `embeddings/{model}_train_X.npy`
- **Writes**: Terminal output (Baseline vs GTCR vs GTCR+L2,1).

#### 4. Function-by-function reference
- `l21_norm(weight_matrix)`:
  - *Why*: Computes the math: `torch.norm(weight_matrix, p=2, dim=0).sum()`. This is the exact implementation of the $L_{2,1}$ penalty.
- `train_model(...)`:
  - *Why*: Identical to GTCR, but adds a third term to the loss function: `Total = CE + lambda_gtcr * GTCR + lambda_l21 * L21`. 

#### 5. Tricky / non-obvious parts
- **Feature Selection vs Weight Decay**: Normally, you use weight decay (L2) to prevent overfitting. Here, we use $L_{2,1}$ specifically as an *automatic feature selector* to combat domain shift. If the optical B04 (Red) band changed drastically in 2024 due to drought, the $L_{2,1}$ norm will figure that out and simply set the entire column of weights connected to B04 features to 0.0.

#### 6. How it connects
This cleans the feature space, leading perfectly into `11_nnpu_realignment.py` which adjusts the decision boundary itself.

### `11_nnpu_realignment.py`

#### 1. What this is
After smoothing the features (GTCR) and pruning the bad ones (Group Sparse), the model's decision boundary is still calibrated for 2023 data. This script uses PU learning to "slide" the decision boundary to fit the 2024 data, even though we have absolutely no labels for 2024.

#### 2. Concepts you need first
- **Positive-Unlabeled (PU) Learning**: Imagine you have a massive basket of fruit (Unlabeled 2024 data) and exactly 5 Apples (Positive Source data). How do you train a classifier for Apples vs Not-Apples? You can't just assume everything in the basket is Not-Apple. PU learning is a mathematical trick to train a binary classifier using only Positive and Unlabeled data.
- **nnPU (Non-Negative PU)**: Kiryo et al. (2017) discovered that standard PU learning can cause the estimated risk for the negative class to go below zero (which is mathematically impossible and causes catastrophic overfitting). nnPU adds a `max(0, ...)` constraint to prevent this.

#### 3. Inputs & outputs
- **Reads**: `embeddings/{model}_X.npy`.
- **Writes**: Terminal output.

#### 4. Function-by-function reference
- `NNPULoss` class:
  - *Why*: The heart of the script. It calculates the expected loss on the Positive samples (`loss_pos`), the expected loss on the Unlabeled samples (`loss_unl`), and the expected negative loss on the Positives (`loss_pos_neg`). It combines them using the class prior (`pi`) and applies the `max(0, ...)` bounding.
- `train_nnpu(...)`:
  - *Why*: 
    1. Pre-trains a standard MLP on the full 2020-2023 data.
    2. Takes a highly reliable "Anchor" class (e.g., Corn, 1010) from the Source data and labels it `1` (Positive).
    3. Takes the entire Target data (2024) and labels it `0` (Unlabeled).
    4. Fine-tunes the network using `NNPULoss` with a very low learning rate for a few epochs.

#### 5. Tricky / non-obvious parts
- **The Anchor Class**: Why Corn? PU learning requires a strong Positive class. We pick a class that is volumetrically dominant and spectrally distinct in the Source data to act as a solid anchor point. The model uses this anchor to align itself to the rest of the unlabeled target space.

#### 6. How it connects
This is the final script in Phase D. The concepts of nnPU and EDL are later combined with DISC in the Mega-Pipeline (Script 19).



---

## 8. Phase E: The Grand Domain Adaptation & CV Suite (10, 12 - 22)

This phase contains the true solutions to the 2024 Domain Shift problem. Every script here employs rigorous Spatial CV (GroupKFold) and Temporal CV (Leave-One-Year-Out).

### `10_disc_domain_adapt_cv.py` (DISC)

#### 1. What this is
DISC (Domain Shift Compensation) dynamically alters the model's internal processing on a per-image basis depending on the weather and lighting conditions of that specific image. 

#### 2. Concepts you need first
- **FiLM (Feature-wise Linear Modulation)**: A method to condition a neural network based on some external information. It generates two parameters, $\gamma$ (gamma, for scaling) and $\beta$ (beta, for shifting). It takes the features $X$ and applies: $X_{new} = X \times \gamma + \beta$. Think of it as a dynamic contrast/brightness knob controlled by an AI.

#### 3. Inputs & outputs
- **Reads**: `_train_X.npy` and `patch_stats.npy`.
- **Writes**: `results/results_json/disc_cv_...json`.

#### 4. Function-by-function reference
- `DISCCropMLP`:
  - *Why*: The core architecture. 
    1. **Shift Encoder**: Compresses the 24-dim weather stats into a 64-dim vector $Z$. 
    2. **Decoupling**: It splits $Z$ strictly in half using `torch.chunk`. $Z_{cov}$ (Covariate/Weather shift) and $Z_{lab}$ (Label shift). We do this because fixing weather and fixing crop distributions are two totally different math problems, and if they share weights, they interfere with each other.
    3. **Covariate Branch**: Takes $Z_{cov}$ and outputs $\gamma$ and $\beta$ to modulate the foundation model embedding via FiLM.
    4. **Label Branch**: Takes $Z_{lab}$ and outputs logit deltas (boosts/penalties to specific crops).
- `train_disc(...)`:
  - *Why*: Trains the DISC network using TWO learning rates. The Shift Encoder gets a tiny learning rate because it's fragile, while the Base Classifier gets a normal learning rate. 

#### 5. Tricky / non-obvious parts
- **Initialization trick**: In the Covariate Branch, the final layer's weights are initialized to 0, and the bias for $\gamma$ is initialized to 1.0. Why? Because $X \times 1.0 + 0.0 = X$. This ensures the network starts by doing absolutely nothing (Identity transformation) and only learns to intervene when it strictly improves the loss. 

#### 6. How it connects
DISC is extremely powerful and becomes the Feature Extraction backbone for the Mega-Pipeline (Script 19).

### `12_fisher_lora.py` & `13_fisher_lora_grid_cv.py`

#### 1. What this is
`12_fisher_lora.py` is the baseline Standard LoRA implementation (originally misnamed Fisher LoRA due to a bug). `13_fisher_lora_grid_cv.py` is the True Fisher LoRA implementation that combines EWC with LoRA.

#### 2. Concepts you need first
- **LoRA (Low-Rank Adaptation)**: Instead of updating a massive weight matrix $W$ (e.g., $1000 \times 1000$ = 1 million weights), LoRA freezes $W$ and learns two tiny matrices $A$ ($1000 \times 8$) and $B$ ($8 \times 1000$). The new weight is $W + A \times B$. You only train 16,000 weights instead of 1,000,000, preventing overfitting on small target datasets.

#### 3. Inputs & outputs
- **Reads**: Standard embeddings.
- **Writes**: JSON results.

#### 4. Function-by-function reference
- `ProjectionMLP`:
  - *Why*: In `12_fisher_lora.py`, this implements the LoRA logic: `W_base + (lora_B @ lora_A) * scale`.
- `finetune()` (in 12):
  - *Why*: The shared training loop. It conditionally applies the EWC penalty based on `freeze_base` and `reset_lora`.

#### 5. Tricky / non-obvious parts
- **The EWC Bypass Bug (CRITICAL)**: As documented heavily in `daily_changes.md`, `12_fisher_lora.py` originally tried to apply Fisher EWC to the LoRA adapters themselves while freezing the base model. This caused the adapters to lock up and refuse to learn the 2024 target data. 
- **The Fix**: `13_fisher_lora_grid_cv.py` implements the correct math. It unfreezes the base model and applies Fisher EWC *strictly to the base model* to protect the source knowledge. It then adds fresh, unconstrained LoRA adapters to map to the 2024 target data. 

#### 6. How it connects
`12_fisher_lora.py` acts as a shared utility library imported by almost all downstream CV scripts. `13` runs the actual Fisher LoRA CV sweep.

### `15_ia3_cv.py` & `16_adalora_cv.py` & `17_dora_cv.py`

#### 1. What this is
A suite of alternative PEFT (Parameter-Efficient Fine-Tuning) methods tested against Standard LoRA.

#### 2. Concepts you need first
- **IA3**: The absolute lightest adapter possible. Instead of matrices $A \times B$, it just learns a single scaling vector (multiplying inner activations).
- **AdaLoRA**: Uses SVD (Singular Value Decomposition) to dynamically decide the LoRA rank. Instead of forcing rank=8 everywhere, it might give rank=12 to an important layer and rank=2 to a useless layer, pruning the rest.
- **DoRA (Weight-Decomposed LoRA)**: Standard LoRA changes the weight matrix in a single step. DoRA decomposes the weight into a **Magnitude** (a scalar vector saying "how big") and a **Direction** (handled by LoRA matrices). This gives finer geometric control, allowing the model to shift the decision boundary without stretching it.

#### 3. Inputs & outputs
- **Reads**: Standard embeddings.
- **Writes**: JSON CV results.

#### 4. Function-by-function reference
- *Each script implements a custom `nn.Module` subclass replacing the standard `Linear` layer with the respective IA3, AdaLoRA, or DoRA math formulation.*

#### 5. Tricky / non-obvious parts
- **SVD in AdaLoRA**: AdaLoRA relies on SVD during the forward pass, which is notoriously unstable in PyTorch (`torch.linalg.svd`). The implementation includes gradient clipping and numerical stabilization (`eps=1e-8`) to prevent `NaN` crashes.

### `17_fisher_dora_optuna_cv.py`

#### 1. What this is
Combines the source-protecting power of Fisher EWC with the target-adapting geometric precision of DoRA, and wraps it in Optuna for hyperparameter search.

#### 2. Concepts you need first
- **Optuna**: An automatic hyperparameter tuning framework. Instead of grid-searching `[0.01, 0.1, 1.0]`, Optuna uses Bayesian probability to intelligently guess the best learning rate and EWC lambda to maximize the validation F1 score.

#### 3. Inputs & outputs
- **Reads**: Standard embeddings.
- **Writes**: `results_json/fisher_dora_optuna_cv...json`.

#### 4. Function-by-function reference
- `objective(trial)`:
  - *Why*: Defines the search space for Optuna (e.g., `trial.suggest_float("lr", 1e-4, 5e-3, log=True)`). Trains the model and returns the validation F1 score for Optuna to maximize.
- `main()`:
  - *Why*: Executes the GroupKFold and Temporal splits. Critically, it wraps the Optuna search in a `try/except` block so if one trial diverges to `NaN`, the script falls back to safe defaults rather than crashing the entire 7-model run.

#### 5. Tricky / non-obvious parts
- **Incremental Saving**: Early versions only saved the JSON at the very end of the 20-hour run. If it crashed at hour 19, all data was lost. The script now incrementally updates the JSON file after every single model completes.
- **Label Path Resolution Bug**: A major bug was fixed where the script hardcoded `prithvi_train_y.npy`. The fix was a multi-path search `for cand_tr, cand_te in [...]` that dynamically finds the label files regardless of how the NAS directory was structured.

### `19_disc_edl_nnpu_cv.py` (The Mega-Pipeline)

#### 1. What this is
The ultimate culmination of the project. It chains DISC (for feature extraction), Evidential Deep Learning (for uncertainty), and nnPU (for target realignment) into a single pipeline.

#### 2. Concepts you need first
- **Dirichlet Distribution**: Instead of a single probability (e.g., "I am 80% sure this is Corn"), a Dirichlet distribution is a "distribution over distributions". It outputs Evidence. High Evidence = Sharp peak (Very Certain). Low Evidence = Flat line (I have no idea, this is OOD).

#### 3. Inputs & outputs
- **Reads**: `_train_X.npy`, `patch_stats.npy`.
- **Writes**: `results_json/disc_edl_nnpu...json`.

#### 4. Function-by-function reference
- `edl_loss(...)`:
  - *Why*: Replaces Cross-Entropy. Computes Evidence `E = F.relu(logits)`, then `Alpha = E + 1`. Calculates the Sum of Squares error against the one-hot labels, plus a KL-Divergence penalty that forces the model to have zero evidence (flat distribution) if it's guessing wrong.
- `pseudo_label_target_data(...)`:
  - *Why*: Runs the 2024 target data through the EDL model. It calculates Epistemic Uncertainty `u = K / sum(Alpha)`. It takes the top 20% most certain samples as "Confident" and the rest as "Uncertain".
- `run_mega_pipeline()`:
  - *Why*: 
    1. Trains DISC + EDL on Source (2020-2023).
    2. Runs `pseudo_label_target_data` on Target (2024).
    3. Builds an nnPU Dataloader using Source Anchor (Corn) + Target Confident as "Positives", and Target Uncertain as "Unlabeled".
    4. Fine-tunes the DISC label branch using nnPU risk.

#### 5. Tricky / non-obvious parts
- **Two-Stage Training**: You cannot train EDL and nnPU at the same time. EDL requires ground-truth labels. nnPU explicitly ignores them. The pipeline strictly enforces a freeze on the DISC feature extractor before nnPU starts, only allowing the final classifier weights to slide.

### `20_optimal_transport_cv.py` (Failed Approach)

#### 1. What this is
An attempt to solve Domain Shift using pure geometry without any neural network adaptation, by literally moving the source data points into the target distribution.

#### 2. Concepts you need first
- **Entropic Regularization**: Exact Optimal Transport (Monge's problem of moving dirt to fill holes cheaply) is $O(N^3)$, which is impossible to compute for 5,000 vectors in 768 dimensions. Entropic regularization "blurs" the dirt slightly, which makes the math solvable in $O(N^2)$ using Sinkhorn's iterative row/column normalization algorithm.

#### 3. Inputs & outputs
- **Reads**: Standard embeddings.
- **Writes**: OT results JSON.

#### 4. Function-by-function reference
- `_create_ot_transport()`:
  - *Why*: Instantiates the POT (`Python Optimal Transport`) solver, passing `reg_e` (entropic blur) and `reg_cl` (class structure preservation).

#### 5. Tricky / non-obvious parts
- **The Fatal Flaw (Why it failed)**: As documented in `daily_changes.md`, this script ran perfectly but destroyed accuracy (e.g., CROMA dropped from 93% to 50%). Why? Unsupervised Sinkhorn only matches the *marginal* distributions (the overall shape of the point cloud). It has no idea what the classes are in the target data. It happily dragged the "Corn" cluster from the source data and dumped it straight into the "Soybean" region of the target data, causing massive semantic collapse. It was abandoned in favor of PEFT methods.

---

## 9. Checklist Cross-Reference

| Checklist Item | Description | Implemented In |
| --- | --- | --- |
| #1 | Use `config_v4.py` for all paths/constants | All Scripts (01-22) |
| #2 | Filter out absent 2024 classes (8-class mask) | 02, 10, 13, 17, 19, 20, 21, 22 |
| #3 | StandardScaler fit strictly on train | All Scripts |
| #4 | GroupKFold for Spatial CV | 10, 13, 17, 19, 20, 21, 22 |
| #5 | Leave-One-Year-Out for Temporal CV | 10, 13, 17, 19, 20, 21, 22 |
| #6 | Optuna `try/except` safety net | 17, 20, 21, 22 |
| #14 | Epoch-level `.csv` logging | 02, 10, 13, 17, 19, 20 |
| #17 | Confusion Matrix plot generation | 02, 10, 13, 17, 19, 20 |

---

## 10. Lessons-Learned Digest & Caveats

Mined from the extensive `daily_changes.md` logs, grouped by theme.

### Domain Adaptation Gotchas
- **Optimal Transport Fails on High-Dim Latents**: Unsupervised geometric alignment (Sinkhorn OT) causes negative transfer/semantic collapse because it blindly matches marginal distributions without preserving class boundaries.
- **Fisher EWC requires Trainable Base**: If you freeze the base model and apply Fisher EWC to LoRA adapters, they lock up entirely. The correct formulation is: Unfreeze Base + EWC on Base + Free LoRA.
- **DoRA Magnitude is Crucial**: Standard LoRA struggled with the affine translations of the 2024 shift. DoRA's magnitude scalar allowed the decision boundary to stretch without breaking, solving the translation problem.

### Reproducibility & Pipeline Gotchas
- **Silent File Overwrites**: Earlier OT scripts overwrote baseline CSV logs because they shared the same `run_id`. The fix was appending explicit `_baseline` and `_ot` suffixes.
- **Label Path Fragility**: Hardcoding `{model_id}_train_y.npy` breaks when cloud models (like GSE) save their labels globally. Robust multi-path `Path.exists()` checks are mandatory.
- **Optuna Leakage**: Optuna tuning splits must simulate the true test conditions. Tuning on a random 70/30 split of 2020-2023 optimizes for *zero domain shift*, making the hyperparameters useless for 2024. The fix was forcing Optuna to use Leave-One-Year-Out internally.

### Known Caveats & Open Questions
1. **UniverSat VRAM limits**: UniverSat processes 14-band fused tensors. The batch size is hardcoded to 16 to prevent CUDA OOM on standard GPUs. Do not increase this without checking VRAM.
2. **GSE/AlphaEarth Dead End**: The precomputed annual embeddings from Google lacked sufficient temporal resolution to distinguish between early/late season crops, resulting in poor performance compared to Prithvi/DOFA.
3. **AdaLoRA SVD Instability**: `torch.linalg.svd` can occasionally throw NaN gradients. Gradient clipping mitigates this, but extreme learning rates during tuning may still crash specific Optuna trials.

