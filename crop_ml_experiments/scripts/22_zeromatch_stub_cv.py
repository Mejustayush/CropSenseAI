#!/usr/bin/env python3
"""
22_zeromatch_stub_cv.py
------------------------
ZeroMatch-style adaptation (PRACTICAL STUB -- read this docstring before using).

True ZeroMatch (per your notes) needs a large, already-strong zero-shot "Teacher"
(e.g. a multimodal foundation model or a giant remote-sensing VLM) to generate
pseudo-labels for the 2024 target set, which a small "Student" then distills.
We do not currently have such a teacher wired into this pipeline.

PRACTICAL SUBSTITUTION USED HERE: we treat the *ensemble agreement* across your
already-extracted foundation model embeddings (Prithvi, DOFA, CROMA, ...) as a
weak "Teacher" signal. Each available model gets its own frozen-embedding linear
probe trained on Source only; on Target, we average their softmax outputs
(logit-space ensembling) to get a single, more-robust-than-any-single-model
pseudo-label distribution. This is NOT a real zero-shot foundation model
teacher -- it is a multi-view self-ensembling distillation, which is the
closest honest approximation available without adding a new dependency.
If/when you get access to a genuine large RS-VLM (e.g. via an API), swap
`build_teacher_probs()` below for a real zero-shot call and nothing else in
this script needs to change.

Architecture: same DISC shift-encoder backbone as scripts 19-21, plus a small
auxiliary "KD head" that is trained ONLY to match the teacher's soft
distribution (temperature-scaled KL), while the main head is trained on
source labels + FreeMatch-gated confident target pseudo-labels (reusing the
AdaptiveThreshold class introduced in script 21, since it's demonstrably safer
than a fixed/median threshold).

MULTI-STUDENT REFACTOR (this version):
  Previously this script trained exactly ONE student per invocation
  (`student_model_id = args.student_model or args.models[0]`), so testing
  every foundation model as the student required re-running the whole script
  N times, re-loading and re-processing shared embeddings/metadata on every
  invocation. This version:
    1. Loads all shared data (embeddings, metadata, patch stats) exactly ONCE.
    2. Loops over every usable model as the student in turn (`--student-model`
       still works to restrict this to a single model).
    3. For each student, dynamically builds its teacher ensemble as EVERY
       OTHER usable model (excluding the student itself, so it never votes on
       its own pseudo-labels) -- falling back to single-model self-distillation
       only if no other model is available.
    4. Saves results incrementally to the SAME output JSON after every student
       completes, so a crash partway through doesn't lose already-finished work.
    5. Prints a final Baseline-vs-ZeroMatch summary table across all students
       tested. "Baseline" here is the zero-shot ensemble teacher's OWN accuracy
       (argmax of build_teacher_probs' output, no student training at all) --
       this is the same quantity the ZeroMatch paper reports as "Zero-shot" in
       its tables, and it's already computed as a side effect of building the
       teacher, so it costs nothing extra to report per fold.

Requires: embeddings already extracted for >= 2 models for the SAME dataset
split (uses whichever of --models are available; falls back to a single model
"self-ensemble" via 2 stochastic views if only one model is given, in which
case this degenerates into a weaker version of script 21 -- flagged in logs).

Input: embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy for each
       model in --models, embeddings/{model}_train_patch_stats.npy etc.
Output: results/zeromatch_stub_{RUN_ID}.json (updated after every student)

Usage:
    cd crop_ml_experiments

    # Test EVERY model in --models as the student, one after another:
    python scripts/22_zeromatch_stub_cv.py --models prithvi dofa croma agrifm terramind terrafm tessera universat --tune --n-trials 10

    # Test only ONE specific student model (old single-student behavior):
    python scripts/22_zeromatch_stub_cv.py --student-model dofa --tune --n-trials 10
"""
from __future__ import annotations
import sys, json, time, logging, argparse, copy
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import optuna

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config


def load_embeddings_filtered(model_id: str):
    """Load train/test embeddings and labels, filtering to present classes.

    Ported from 21_openmatch_socr_cv.py to avoid the unsafe importlib hack
    that previously imported this from 12_lora.py (which may lack the
    strict alignment guards added in the July 2026 audit).
    """
    local_emb = config.EMBEDDINGS_DIR
    local_mdl = local_emb / model_id

    def get_candidates(filename_no_prefix):
        return [
            local_mdl / f"{model_id}_{filename_no_prefix}",
            local_mdl / filename_no_prefix,
            local_emb / f"{model_id}_{filename_no_prefix}",
            local_emb / filename_no_prefix
        ]

    def _find_file(candidates):
        for p in candidates:
            if p and Path(p).exists(): return Path(p)
        raise FileNotFoundError(f"Could not find file in any of: {[str(c) for c in candidates]}")

    X_tr_raw = np.load(_find_file(get_candidates("train_X.npy")))
    X_te_raw = np.load(_find_file(get_candidates("test_X.npy")))
    y_tr_raw = np.load(_find_file(get_candidates("train_labels_y.npy")))
    y_te_raw = np.load(_find_file(get_candidates("test_labels_y.npy")))

    try:
        with open(_find_file(get_candidates("class_names.json"))) as f:
            class_names_all = json.load(f)
    except FileNotFoundError:
        class_names_all = list(config.CROP_LEGEND.values())
        log.warning(f"class_names.json not found for '{model_id}'; falling back to config.CROP_LEGEND ({len(class_names_all)} classes).")

    # Alignment guard — refuse silent truncation (daily_changes.md 2026-06-30 rule)
    if len(X_tr_raw) != len(y_tr_raw):
        raise ValueError(
            f"[ALIGNMENT ERROR] {model_id}: train embeddings have {len(X_tr_raw)} rows "
            f"but train labels have {len(y_tr_raw)} rows. These must come from the same "
            f"extraction run. Re-run the embedding pipeline for this model."
        )
    if len(X_te_raw) != len(y_te_raw):
        raise ValueError(
            f"[ALIGNMENT ERROR] {model_id}: test embeddings have {len(X_te_raw)} rows "
            f"but test labels have {len(y_te_raw)} rows. These must come from the same "
            f"extraction run. Re-run the embedding pipeline for this model."
        )

    if config.FILTER_TO_PRESENT_CLASSES:
        present = np.array(sorted(config.PRESENT_CLASS_INDICES))
        old2new = {int(o): n for n, o in enumerate(present)}
        tr_mask, te_mask = np.isin(y_tr_raw, present), np.isin(y_te_raw, present)
        X_tr, y_tr = X_tr_raw[tr_mask], np.array([old2new[l] for l in y_tr_raw[tr_mask]])
        X_te, y_te = X_te_raw[te_mask], np.array([old2new[l] for l in y_te_raw[te_mask]])
        class_names = [class_names_all[i] for i in present]
    else:
        X_tr, y_tr, X_te, y_te, class_names = X_tr_raw, y_tr_raw, X_te_raw, y_te_raw, class_names_all

    return X_tr, y_tr, X_te, y_te, class_names

log = logging.getLogger(__name__)


def setup_logging(run_id):
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers = []
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    log_file = config.LOGS_DIR / f"22_zeromatch_stub_{run_id}.log"
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    log.addHandler(fh)
    return log_file


# set_seed: use config.set_seed() which also sets cudnn.deterministic=True
# and cudnn.benchmark=False (checklist #8).
set_seed = config.set_seed


DISCARD_THRESHOLD = 0.60  # checklist #19 -- flag any run below this as non-viable


class LinearProbe(nn.Module):
    """Simple per-model probe used only to build the ensemble teacher signal."""
    def __init__(self, embed_dim, n_classes, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, n_classes)
        )

    def forward(self, x):
        return self.net(x)


def train_probe(X_tr, y_tr, n_classes, device, epochs=40, lr=1e-3):
    """Train a linear probe on frozen features for a single ensemble model."""
    model = LinearProbe(X_tr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    ld = DataLoader(TensorDataset(Xt, yt), batch_size=128, shuffle=True)
    model.train()
    for ep in range(epochs):
        for xb, yb in ld:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def probe_predict_proba(model, X, device, batch_size=256):
    """Generate probability predictions from a trained linear probe."""
    Xt = torch.tensor(X, dtype=torch.float32)
    ld = DataLoader(TensorDataset(Xt), batch_size=batch_size, shuffle=False)
    out = []
    for (xb,) in ld:
        out.append(F.softmax(model(xb.to(device)), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def build_teacher_probs(ensemble_pairs, model_labels_train, model_patches_target, n_classes, device,
                         student_model_id):
    """Ensemble-agreement teacher. Returns (teacher_probs, valid_mask).
    Swap this function out for a real zero-shot VLM call when available --
    everything downstream only depends on the returned probability matrix.

    CRITICAL BUG FIX (patch-ID alignment): previously gated purely on len(X_te_m) != ref_te_len,
    which dropped models with different extraction success rates. Now uses patch IDs for
    each model's fold-target rows to map predictions to the student's target array,
    falling back to a uniform distribution + valid_mask=False for unrepresented patches.

    MULTI-STUDENT REFACTOR: `student_model_id` no longer needs to be a KEY of
    `ensemble_pairs`. The per-student dynamic ensemble construction in main()
    deliberately excludes the student from voting on its own pseudo-labels, so
    `ensemble_pairs` may legitimately omit the student entirely. We still need
    the student's own patch-ID array purely as the reference/index space every
    vote gets aligned against, so `model_patches_target` (built for every model
    with metadata, not just voting members) must still contain an entry for
    student_model_id -- that's the only thing this function now requires of it.
    """
    if student_model_id not in model_patches_target:
        raise RuntimeError(
            f"[Teacher] Student model '{student_model_id}' has no patch-ID metadata in "
            f"model_patches_target; cannot determine the reference alignment array. "
            f"(Note: student_model_id no longer needs to be a *voting* member of "
            f"ensemble_pairs -- it just needs its patch IDs supplied for alignment.)"
        )

    student_patches = model_patches_target[student_model_id]
    ref_te_len = len(student_patches)

    prob_sums = np.zeros((ref_te_len, n_classes), dtype=np.float32)
    model_counts = np.zeros(ref_te_len, dtype=np.float32)
    student_patch_to_idxs = {}
    for i, pid in enumerate(student_patches):
        if pid == -1:
            continue
        student_patch_to_idxs.setdefault(pid, []).append(i)

    used_models = []
    for model_id, (X_tr, X_te) in ensemble_pairs.items():
        y_tr_m = model_labels_train[model_id]
        if len(X_tr) != len(y_tr_m):
            raise ValueError(
                f"[ALIGNMENT ERROR] Teacher probe for '{model_id}': {len(X_tr)} embedding rows "
                f"vs {len(y_tr_m)} label rows. Refusing to train on misaligned data."
            )

        patches_te_m = model_patches_target[model_id]
        if len(X_te) != len(patches_te_m):
            log.error(
                f"    [Teacher] DROPPING '{model_id}' from ensemble: target embeddings have "
                f"{len(X_te)} rows but target patches have {len(patches_te_m)}. Misaligned metadata."
            )
            continue

        log.info(f"    [Teacher] training probe on '{model_id}' embeddings for ensemble vote...")
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        probe = train_probe(X_tr_s, y_tr_m, n_classes, device)
        probs = probe_predict_proba(probe, X_te_s, device)

        # BUG FIX (NaN probe guard): if a model's embeddings are corrupt (e.g.
        # GSE/AlphaEarth with its 64-dim compressed annual summary), the probe
        # may output NaN probabilities.  A single NaN model poisons prob_sums
        # via +=, making the ENTIRE teacher signal NaN for every student and
        # causing catastrophic majority-class collapse (run 20260717_063919).
        # Detect and drop such models loudly before any accumulation.
        if np.isnan(probs).any():
            nan_frac = np.isnan(probs).mean() * 100
            log.error(
                f"    [Teacher] DROPPING '{model_id}' from ensemble: probe output "
                f"contains {nan_frac:.1f}% NaN values. This model's embeddings "
                f"are likely corrupt or degenerate."
            )
            continue

        # BUG FIX (intra-model duplicate averaging): a model's own target rows can
        # legitimately contain the SAME patch_id more than once (e.g. multi-year
        # history of one physical patch surviving into a single fold's target
        # set). Without collapsing these first, a model with more duplicate rows
        # for a patch would silently get more "votes" than a model with fewer --
        # inflating model_counts and skewing the average toward whichever model
        # happened to have repeated rows. Average this model's own predictions
        # per patch_id FIRST, so each model contributes exactly ONE vote per
        # patch_id no matter how many raw rows it had for that location.
        matched = 0
        pid_to_probs = {}
        for i, pid in enumerate(patches_te_m):
            if pid == -1:
                continue
            pid_to_probs.setdefault(pid, []).append(probs[i])

        for pid, p_list in pid_to_probs.items():
            if pid in student_patch_to_idxs:
                avg_prob = np.nanmean(p_list, axis=0)
                # BUG FIX (NaN patch guard): if ALL of this model's predictions
                # for a patch are NaN, nanmean still returns NaN.  Adding NaN to
                # prob_sums permanently corrupts that row (NaN + anything = NaN).
                # Skip these patches so the remaining clean models can still
                # contribute a valid teacher signal for this location.
                if np.isnan(avg_prob).any():
                    continue
                for idx in student_patch_to_idxs[pid]:
                    prob_sums[idx] += avg_prob
                    model_counts[idx] += 1
                matched += len(p_list)

        log.info(f"    [Teacher] probe '{model_id}' covered {matched}/{ref_te_len} student target patches.")
        used_models.append(model_id)

    if not used_models:
        raise RuntimeError(
            f"[Teacher] No ensemble models successfully contributed to the student model "
            f"'{student_model_id}'. Cannot build a teacher signal."
        )

    valid_mask = model_counts > 0
    teacher_probs = np.ones((ref_te_len, n_classes), dtype=np.float32) / n_classes
    if valid_mask.any():
        teacher_probs[valid_mask] = prob_sums[valid_mask] / model_counts[valid_mask][:, None]

    if len(used_models) == 1:
        log.warning("    [Teacher] Only one model contributed to the ensemble "
                     f"({used_models}) -- this is a single-model self-distillation, not "
                     "a true ensemble teacher. Provide >=2 row-aligned --models for a meaningful "
                     "ZeroMatch-style signal.")
    else:
        log.info(f"    [Teacher] ensemble built from {len(used_models)} aligned model(s): {used_models}")

    return teacher_probs, valid_mask


# ── Student model (DISC backbone) ────────────────────────────────────────────

class DISCStudentModel(nn.Module):
    def __init__(self, embed_dim, stats_dim, num_classes, hidden_dim=256, z_dim=64, dropout=0.3):
        super().__init__()
        self.shift_encoder = nn.Sequential(nn.Linear(stats_dim, 64), nn.GELU(), nn.Linear(64, z_dim))
        half_z = z_dim // 2
        self.covariate_branch = nn.Sequential(nn.Linear(half_z, 128), nn.GELU(), nn.Linear(128, embed_dim * 2))
        nn.init.constant_(self.covariate_branch[-1].weight, 0)
        nn.init.constant_(self.covariate_branch[-1].bias[:embed_dim], 1.0)
        nn.init.constant_(self.covariate_branch[-1].bias[embed_dim:], 0.0)

        self.base_classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes)
        )
        self.kd_head = nn.Linear(hidden_dim, num_classes)  # auxiliary KD-only head
        self.label_branch = nn.Linear(half_z, num_classes)
        nn.init.constant_(self.label_branch.weight, 0)
        nn.init.constant_(self.label_branch.bias, 0)

        self._features_hook = nn.Sequential(*list(self.base_classifier.children())[:-1])

    def forward(self, embedding, spectral_stats, feature_noise_std=0.0, feature_dropout_p=0.0):
        Z = self.shift_encoder(spectral_stats)
        Z_cov, Z_lab = torch.chunk(Z, 2, dim=1)
        film_params = self.covariate_branch(Z_cov)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        modulated = (gamma * embedding) + beta

        # Same feature-level noise/dropout substitute for augmentation used in
        # 21_openmatch_socr_cv.py -- lets the caller request a "clean" (all
        # zero) view for generating pseudo-labels and a separate stochastic
        # view for the gradient-carrying forward pass, so self-training never
        # trains a tensor against a label derived from that SAME tensor.
        if feature_noise_std > 0:
            modulated = modulated + torch.randn_like(modulated) * feature_noise_std
        if feature_dropout_p > 0:
            modulated = F.dropout(modulated, p=feature_dropout_p, training=True)

        feats = self._features_hook(modulated)
        main_logits = self.base_classifier[-1](feats)
        kd_logits = self.kd_head(feats)
        delta = self.label_branch(Z_lab)
        final_logits = main_logits + delta
        return final_logits, kd_logits


def kd_loss(student_kd_logits, teacher_probs, T=2.0):
    """KL-divergence KD loss between student logits and teacher soft probabilities.

    Temperature scaling for a probability vector without access to the original
    logits: if p = softmax(z) at T=1, then softmax(z/T)_i = p_i^(1/T) / Σ_k p_k^(1/T)
    (the partition function cancels during renormalization). So p^(1/T) + renorm
    is the EXACT way to apply temperature scaling to probabilities.

    With T=2: p^0.5 + renorm SOFTENS the distribution (pushes peaks down, lifts
    tails up), matching what the student's softmax(logits/T) sees. Both sides of
    the KL divergence are now at the same effective temperature, and the T^2
    gradient-scaling factor from Hinton et al. 2015 is correctly calibrated.
    """
    student_log_probs = F.log_softmax(student_kd_logits / T, dim=1)
    teacher_soft = teacher_probs ** (1.0 / T)
    teacher_soft = teacher_soft / teacher_soft.sum(dim=1, keepdim=True)
    return F.kl_div(student_log_probs, teacher_soft, reduction="batchmean") * (T ** 2)


class AdaptiveThreshold:
    def __init__(self, n_classes, momentum=0.999, device="cpu"):
        self.n_classes = n_classes
        self.m = momentum
        self.global_ema = torch.tensor(1.0 / n_classes, device=device)
        self.class_ema = torch.full((n_classes,), 1.0 / n_classes, device=device)

    @torch.no_grad()
    def update(self, probs):
        max_probs, max_idx = probs.max(dim=1)
        self.global_ema = self.m * self.global_ema + (1 - self.m) * max_probs.mean()
        for c in range(self.n_classes):
            mask = max_idx == c
            if mask.any():
                self.class_ema[c] = self.m * self.class_ema[c] + (1 - self.m) * max_probs[mask].mean()

    def per_sample_threshold(self, max_idx):
        ratio = self.class_ema / self.class_ema.max().clamp(min=1e-6)
        return self.global_ema * ratio[max_idx]


def train_zeromatch_student(X_tr_emb, X_tr_stats, y_tr, X_te_emb, X_te_stats, teacher_probs, teacher_mask,
                             n_classes, device, epochs=50, lr=1e-3, lr_shift=None,
                             weight_decay=1e-4, lambda_kd=1.0, lambda_ssl=1.0,
                             lambda_em=0.1, anneal_kd=True, patience=15, run_id="", model_id=""):
    """
    BUG FIXES applied (see docstring/changelog for full detail):

      CRITICAL FIX -- self-referential pseudo-label loss: the original code computed
      max_idx = argmax(softmax(main_logits_t)) and then trained CE(main_logits_t, max_idx)
      on the SAME logits tensor. Wrapping max_idx's computation in torch.no_grad() does
      NOT detach main_logits_t itself -- it still carries a grad_fn from the line above,
      so this was literally training the model to sharpen its own current prediction with
      no external signal at all (entropy minimization in disguise, with none of FixMatch's
      weak/strong asymmetry that makes self-training safe). Fixed by generating pseudo-labels
      from a separate model.eval()+no_grad() "clean" forward pass (as in 21's BUG-3 fix), and
      computing the trained CE loss on a SEPARATE stochastic ("strong") forward pass.

      KD annealing: paper's Stage-2 loss is Ls + Lu + alpha_t * lambda_p * L_KD2, with alpha_t
      linearly ramping 0->1 over training. This was previously a constant lambda_kd from step 1.

      Optimizer grouping: FiLM/label-shift params (zero/identity-initialized, per DISC
      convention) now get a reduced LR vs the base classifier, matching every other script
      in this pipeline instead of training everything at one flat LR.

      Early stopping + checkpoint/CSV logging: added a 15% source hold-out for early
      stopping (checklist #10) and epoch-log CSV / model checkpoint output (checklist #12/#14),
      which this stub previously skipped entirely.

      Device fix: teacher_p/teacher_m are now moved to `device` alongside xb_e/xb_s before
      being used to index kd_logits_t (previously crashed on any real GPU run since
      kd_logits_t lives on `device` but the DataLoader-sourced masks stayed on CPU).

      loss_em gradient fix: entropy-minimization is now computed from the differentiable
      stochastic pass (main_logits_t), not the detached torch.no_grad() clean pass -- the
      old version silently contributed zero gradient despite looking active in the logs.
    """
    try:
        X_tr_e, X_va_e, X_tr_s, X_va_s, y_tr_split, y_va = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=0.15, random_state=config.RANDOM_SEED, stratify=y_tr)
    except ValueError:
        X_tr_e, X_va_e, X_tr_s, X_va_s, y_tr_split, y_va = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=0.15, random_state=config.RANDOM_SEED)

    model = DISCStudentModel(X_tr_emb.shape[1], X_tr_stats.shape[1], n_classes).to(device)

    film_params = (list(model.shift_encoder.parameters()) + list(model.covariate_branch.parameters())
                   + list(model.label_branch.parameters()))
    base_params = list(model.base_classifier.parameters()) + list(model.kd_head.parameters())
    lr_shift_actual = lr_shift if lr_shift is not None else lr * 0.1
    opt = torch.optim.AdamW([
        {"params": film_params, "lr": lr_shift_actual},
        {"params": base_params, "lr": lr},
    ], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    thresholder = AdaptiveThreshold(n_classes, device=device)

    Xtr_e = torch.tensor(X_tr_e, dtype=torch.float32)
    Xtr_s = torch.tensor(X_tr_s, dtype=torch.float32)
    ytr = torch.tensor(y_tr_split, dtype=torch.long)
    src_ld = DataLoader(TensorDataset(Xtr_e, Xtr_s, ytr), batch_size=64, shuffle=True)

    Xva_e = torch.tensor(X_va_e, dtype=torch.float32)
    Xva_s = torch.tensor(X_va_s, dtype=torch.float32)
    yva = torch.tensor(y_va, dtype=torch.long)
    val_ld = DataLoader(TensorDataset(Xva_e, Xva_s, yva), batch_size=256, shuffle=False)

    Xte_e = torch.tensor(X_te_emb, dtype=torch.float32)
    Xte_s = torch.tensor(X_te_stats, dtype=torch.float32)
    Tt = torch.tensor(teacher_probs, dtype=torch.float32)
    Tm = torch.tensor(teacher_mask, dtype=torch.bool)
    tgt_ld = DataLoader(TensorDataset(Xte_e, Xte_s, Tt, Tm), batch_size=64, shuffle=True)

    n_batches_per_epoch = max(len(src_ld), len(tgt_ld))
    total_steps = epochs * max(n_batches_per_epoch, 1)
    global_step = 0
    best_val_f1, best_state, no_imp = -1.0, None, 0
    epoch_logs = []

    start_time = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        n_batches = n_batches_per_epoch
        src_iter = iter(src_ld)
        tgt_iter = iter(tgt_ld)
        ep_loss_src, ep_loss_kd, ep_loss_ssl, ep_loss_em, ep_steps, n_trusted, n_total = 0.0, 0.0, 0.0, 0.0, 0, 0, 0

        for _step in range(n_batches):
            try:
                xb_e, xb_s, teacher_p, teacher_m = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_ld)
                xb_e, xb_s, teacher_p, teacher_m = next(tgt_iter)
            try:
                xs_e, xs_s, ys = next(src_iter)
            except StopIteration:
                src_iter = iter(src_ld)
                xs_e, xs_s, ys = next(src_iter)

            opt.zero_grad()
            main_logits_s, _ = model(xs_e.to(device), xs_s.to(device))
            loss_src = F.cross_entropy(main_logits_s, ys.to(device))

            xb_e, xb_s = xb_e.to(device), xb_s.to(device)
            teacher_p, teacher_m = teacher_p.to(device), teacher_m.to(device)

            # ── Clean pass: deterministic pseudo-labels / threshold, no grad ──
            model.eval()
            with torch.no_grad():
                main_logits_clean, _ = model(xb_e, xb_s)
                probs_clean = F.softmax(main_logits_clean, dim=1)
                max_probs, max_idx = probs_clean.max(dim=1)
                thresholder.update(probs_clean)
                thresh = thresholder.per_sample_threshold(max_idx)
                trust_mask = max_probs >= thresh
            model.train()

            # ── Stochastic pass: the tensor that actually receives gradient ──
            main_logits_t, kd_logits_t = model(xb_e, xb_s, feature_noise_std=0.1, feature_dropout_p=0.3)
            if teacher_m.any():
                loss_kd = kd_loss(kd_logits_t[teacher_m], teacher_p[teacher_m])
            else:
                loss_kd = torch.tensor(0.0, device=device)

            n_trusted += trust_mask.sum().item()
            n_total += trust_mask.numel()
            if trust_mask.any():
                loss_ssl = F.cross_entropy(main_logits_t[trust_mask], max_idx[trust_mask])
                probs_t = F.softmax(main_logits_t, dim=1)
                probs_trusted = probs_t[trust_mask]
                loss_em = -(probs_trusted * torch.log(probs_trusted.clamp(min=1e-8))).sum(dim=1).mean()
            else:
                loss_ssl = torch.tensor(0.0, device=device)
                loss_em = torch.tensor(0.0, device=device)

            alpha_t = min(1.0, global_step / max(total_steps, 1)) if anneal_kd else 1.0
            total = loss_src + (lambda_kd * alpha_t) * loss_kd + lambda_ssl * loss_ssl + lambda_em * loss_em
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            global_step += 1

            ep_loss_src += loss_src.item()
            ep_loss_kd += loss_kd.item()
            ep_loss_ssl += loss_ssl.item()
            ep_loss_em += loss_em.item()
            ep_steps += 1
        sched.step()  # CosineAnnealingLR: decay LR after each epoch

        model.eval()
        with torch.no_grad():
            val_preds = []
            for xb_e, xb_s, _ in val_ld:
                logits, _ = model(xb_e.to(device), xb_s.to(device))
                val_preds.append(logits.argmax(1).cpu().numpy())
            val_preds = np.concatenate(val_preds)
        val_f1 = f1_score(y_va, val_preds, average="macro", zero_division=0)
        trust_rate = n_trusted / max(n_total, 1)

        if ep % 5 == 0 or ep == epochs:
            log.info(f"      Epoch {ep}/{epochs} | src_ce: {ep_loss_src/max(ep_steps,1):.4f} "
                     f"| kd: {ep_loss_kd/max(ep_steps,1):.4f} | ssl: {ep_loss_ssl/max(ep_steps,1):.4f} "
                     f"| em: {ep_loss_em/max(ep_steps,1):.4f} "
                     f"| trust_rate: {trust_rate:.3f} | alpha_t: {alpha_t:.3f} | SrcVal F1: {val_f1:.4f}")

        epoch_logs.append({
            "epoch": ep, "loss_src": ep_loss_src / max(ep_steps, 1),
            "loss_kd": ep_loss_kd / max(ep_steps, 1), "loss_ssl": ep_loss_ssl / max(ep_steps, 1),
            "loss_em": ep_loss_em / max(ep_steps, 1),
            "trust_rate": trust_rate, "alpha_t": alpha_t, "src_val_f1": val_f1,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                log.info(f"      Early stopping at epoch {ep} (source val F1 not improving)")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.time() - start_time
    log.info(f"      Training completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    if run_id and model_id:
        pd.DataFrame(epoch_logs).to_csv(
            config.EPOCH_LOGS_DIR / f"epoch_log_zeromatch_{model_id}_{run_id}.csv", index=False)
        ckpt_path = config.CHECKPOINTS_DIR / f"zeromatch_stub_{model_id}_{run_id}.pt"
        torch.save(model.state_dict(), ckpt_path)
        log.info(f"      Saved checkpoint: {ckpt_path.name}")

    return model


@torch.no_grad()
def evaluate_student(model, X_emb, X_stats, y, device, class_names=None, run_id="", model_id=""):
    """Evaluate student model on target set and generate metrics + confusion matrix."""
    model.eval()
    Xe = torch.tensor(X_emb, dtype=torch.float32)
    Xs = torch.tensor(X_stats, dtype=torch.float32)
    ld = DataLoader(TensorDataset(Xe, Xs), batch_size=256, shuffle=False)
    preds = []
    t0 = time.time()
    for xb_e, xb_s in ld:
        logits, _ = model(xb_e.to(device), xb_s.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    t1 = time.time()
    inf_time = t1 - t0
    sps = len(y) / inf_time if inf_time > 0 else 0

    log.info(f"      Eval: {len(y)} samples in {inf_time:.2f}s ({sps:.1f} samples/s)")

    # checklist #17: every final evaluation must save a confusion matrix plot.
    if run_id and model_id:
        try:
            labels_sorted = sorted(set(y.tolist()) | set(preds.tolist()))
            tick_labels = [class_names[i] for i in labels_sorted] if class_names else labels_sorted
            cm = confusion_matrix(y, preds, labels=labels_sorted)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", xticklabels=tick_labels, yticklabels=tick_labels, cmap="Blues")
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.title(f"ZeroMatch-stub confusion matrix: {model_id}")
            plot_path = config.PLOTS_DIR / f"cm_zeromatch_{model_id}_{run_id}.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()  # checklist #28: always close figures
            log.info(f"      Saved confusion matrix to {plot_path}")
        except Exception as e:
            # checklist #27: don't let a plotting failure crash the whole evaluation
            log.warning(f"      Could not save confusion matrix: {e}")

    return {
        "accuracy": accuracy_score(y, preds),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y, preds),
        "inf_time": inf_time,
        "samples_per_sec": sps
    }


def load_stats_filtered(model_id):
    """Load per-model patch spectral stats (train/test) for the STUDENT model.

    BUG FIXES:
      - Previously always read the generic un-prefixed train_patch_stats.npy/
        test_patch_stats.npy at the top of EMBEDDINGS_DIR, ignoring the
        per-model-prefixed files that 01b_extract_patch_stats.py actually
        writes for each foundation model. That risked silently pairing one
        model's embeddings with a DIFFERENT model's spectral stats. Now uses
        the same per-model-prefixed candidate fallback as 21_openmatch_socr_cv.py.
      - Previously did `tr_stats_raw[:len(y_tr_raw)]` -- blind truncation with
        no check the two were even the same length. Now raises instead of
        silently truncating.
    """
    stats_tr_cands = [
        (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_train_patch_stats.npy",
        (config.EMBEDDINGS_DIR / model_id) / "train_patch_stats.npy",
        config.EMBEDDINGS_DIR / f"{model_id}_train_patch_stats.npy",
        config.EMBEDDINGS_DIR / "train_patch_stats.npy",
    ]
    stats_te_cands = [
        (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_test_patch_stats.npy",
        (config.EMBEDDINGS_DIR / model_id) / "test_patch_stats.npy",
        config.EMBEDDINGS_DIR / f"{model_id}_test_patch_stats.npy",
        config.EMBEDDINGS_DIR / "test_patch_stats.npy",
    ]
    stats_tr_path = next((p for p in stats_tr_cands if p.exists()), None)
    stats_te_path = next((p for p in stats_te_cands if p.exists()), None)
    if stats_tr_path is None or stats_te_path is None:
        raise FileNotFoundError(
            f"train/test_patch_stats.npy not found for '{model_id}'.\n"
            f"  Tried train: {[str(p) for p in stats_tr_cands]}\n"
            f"  Tried test:  {[str(p) for p in stats_te_cands]}"
        )
    tr_stats_raw = np.load(stats_tr_path)
    te_stats_raw = np.load(stats_te_path)

    if config.FILTER_TO_PRESENT_CLASSES:
        cands_tr = [
            config.EMBEDDINGS_DIR / model_id / f"{model_id}_train_labels_y.npy",
            config.EMBEDDINGS_DIR / model_id / f"{model_id}_train_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_train_labels_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_train_y.npy",
            config.EMBEDDINGS_DIR / "train_labels_y.npy"
        ]
        cands_te = [
            config.EMBEDDINGS_DIR / model_id / f"{model_id}_test_labels_y.npy",
            config.EMBEDDINGS_DIR / model_id / f"{model_id}_test_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_test_labels_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_test_y.npy",
            config.EMBEDDINGS_DIR / "test_labels_y.npy"
        ]
        tr_path = next((p for p in cands_tr if p.exists()), None)
        te_path = next((p for p in cands_te if p.exists()), None)
        if tr_path is None or te_path is None:
            raise FileNotFoundError(f"Label files not found for '{model_id}'. "
                                    f"Tried: {[str(p) for p in cands_tr + cands_te]}")

        y_tr_raw = np.load(tr_path)
        y_te_raw = np.load(te_path)

        if len(tr_stats_raw) != len(y_tr_raw):
            raise ValueError(
                f"[ALIGNMENT ERROR] {model_id}: train_patch_stats has {len(tr_stats_raw)} rows "
                f"but train labels has {len(y_tr_raw)} rows. Refusing blind truncation."
            )
        if len(te_stats_raw) != len(y_te_raw):
            raise ValueError(
                f"[ALIGNMENT ERROR] {model_id}: test_patch_stats has {len(te_stats_raw)} rows "
                f"but test labels has {len(y_te_raw)} rows. Refusing blind truncation."
            )

        present = np.array(sorted(config.PRESENT_CLASS_INDICES))
        tr_mask = np.isin(y_tr_raw, present)
        te_mask = np.isin(y_te_raw, present)
        return tr_stats_raw[tr_mask], te_stats_raw[te_mask]
    return tr_stats_raw, te_stats_raw


# ── Global Optuna Tuning ─────────────────────────────────────────────────────

def global_tune_zeromatch_hyperparams(X_src_emb, X_src_stats, y_src, teacher_probs_src, teacher_mask_src,
                                       n_classes, device, run_id, model_id, n_trials=10):
    """Run Optuna on a source/target-like split to find best ZeroMatch hyperparams.

    Splits source data 70/30 into source-like and target-like subsets, trains
    the ZeroMatch student on the 70% with teacher signal, and optimizes
    post-adaptation F1 on the 30% held-out portion.

    IMPORTANT: The caller must pass SOURCE-ONLY data + corresponding teacher
    probs to prevent test-year label leakage. The 70/30 split happens within
    the source pool.

    Hyperparameters tuned:
      - lr: base classifier learning rate (log scale 1e-4 to 1e-2)
      - lr_shift: FiLM/shift encoder learning rate (log scale 1e-5 to 1e-3)
      - weight_decay: AdamW regularization (log scale 1e-5 to 1e-2)
      - lambda_kd: KD loss weight (log scale 0.1 to 5.0)
      - lambda_ssl: pseudo-label loss weight (log scale 0.1 to 5.0)
      - lambda_em: entropy minimization weight (log scale 0.01 to 0.5)
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log.info("      [Optuna] Starting global hyperparameter search for ZeroMatch...")

    scaler_emb = StandardScaler()
    scaler_stats = StandardScaler()
    X_src_emb_s = scaler_emb.fit_transform(X_src_emb)
    X_src_stats_s = scaler_stats.fit_transform(X_src_stats)

    try:
        X_tune_tr_e, X_tune_te_e, X_tune_tr_s, X_tune_te_s, y_tune_tr, y_tune_te, tp_tr, tp_te, tm_tr, tm_te = \
            train_test_split(
                X_src_emb_s, X_src_stats_s, y_src, teacher_probs_src, teacher_mask_src,
                test_size=0.3, random_state=config.RANDOM_SEED, stratify=y_src)
    except ValueError:
        X_tune_tr_e, X_tune_te_e, X_tune_tr_s, X_tune_te_s, y_tune_tr, y_tune_te, tp_tr, tp_te, tm_tr, tm_te = \
            train_test_split(
                X_src_emb_s, X_src_stats_s, y_src, teacher_probs_src, teacher_mask_src,
                test_size=0.3, random_state=config.RANDOM_SEED)

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        lr_shift = trial.suggest_float("lr_shift", 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        lambda_kd = trial.suggest_float("lambda_kd", 0.1, 5.0, log=True)
        lambda_ssl = trial.suggest_float("lambda_ssl", 0.1, 5.0, log=True)
        lambda_em = trial.suggest_float("lambda_em", 0.01, 0.5, log=True)

        trial_run_id = f"{run_id}_optuna_t{trial.number}"

        student = train_zeromatch_student(
            X_tune_tr_e, X_tune_tr_s, y_tune_tr,
            X_tune_te_e, X_tune_te_s, tp_te, tm_te,
            n_classes, device,
            epochs=25, lr=lr, lr_shift=lr_shift, weight_decay=weight_decay,
            lambda_kd=lambda_kd, lambda_ssl=lambda_ssl, lambda_em=lambda_em,
            patience=10, run_id=trial_run_id, model_id=model_id
        )

        res = evaluate_student(student, X_tune_te_e, X_tune_te_s, y_tune_te, device)
        return res["f1_macro"]

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    log.info(f"      [Optuna] Best Params: {study.best_params} | Best F1: {study.best_value:.4f}")
    return study.best_params


# ── CV fold runner (builds teacher INSIDE fold to prevent data leakage) ──────

def run_cv_fold(fold_name, fold_model_emb_tr, fold_model_emb_te, fold_model_y_tr,
                fold_student_stats_tr, fold_student_stats_te, y_te,
                n_classes, device, student_model_id, ensemble_model_ids,
                fold_model_patches_te=None,
                class_names=None, run_id="", hyperparams=None):
    """Run 3 independent seed trials for one temporal/spatial fold.

    CRITICAL: build_teacher_probs is called INSIDE this function, not in main(),
    so that the teacher ensemble is trained on each fold's own source rows only.
    Calling it in main() would leak future/held-out data into the teacher signal.

    Also computes a "Baseline" metric alongside "ZeroMatch": the zero-shot
    ensemble teacher's OWN accuracy (argmax of build_teacher_probs' output,
    no student training at all), restricted to rows the teacher actually
    covered (teacher_mask == True). This is the same quantity the ZeroMatch
    paper calls "Zero-shot" -- it costs nothing extra since teacher_probs is
    already built here, and it gives every caller a same-fold apples-to-apples
    comparison of "did training the student actually help over the raw
    ensemble vote".

    Args:
        fold_model_emb_tr: dict {model_id: X_tr_emb_array} for this fold's train side
        fold_model_emb_te: dict {model_id: X_te_emb_array} for this fold's test side
        fold_model_y_tr:   dict {model_id: y_tr_array} for this fold's train labels
        fold_student_stats_tr: student model's train patch stats for this fold
        fold_student_stats_te: student model's test patch stats for this fold
        y_te: test labels for evaluation (same across all models for this fold)
        ensemble_model_ids: the models that VOTE in the teacher ensemble for this
                             fold. The multi-student refactor in main() builds this
                             dynamically per student (every OTHER usable model,
                             excluding the student itself where possible), so this
                             list may or may not contain student_model_id.
        fold_model_patches_te: patch-ID arrays for EVERY model with metadata this
                                fold (a superset of ensemble_model_ids -- it must
                                always include student_model_id's own patches, even
                                when the student isn't a voting ensemble member,
                                since build_teacher_probs needs them as the
                                reference/index space).
        hyperparams: optional dict from Optuna tuning (keys: lr, lr_shift,
                     weight_decay, lambda_kd, lambda_ssl, lambda_em)
    """
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")
    X_student_tr = fold_model_emb_tr[student_model_id]
    X_student_te = fold_model_emb_te[student_model_id]
    log.info(f"  Train: {len(X_student_tr)} samples | Test: {len(X_student_te)} samples | Classes: {n_classes}")
    log.info(f"  Ensemble models for teacher (student excluded where possible): {ensemble_model_ids}")

    # Extract hyperparams from Optuna dict or fall back to defaults
    lr           = hyperparams.get("lr", 1e-3) if hyperparams else 1e-3
    lr_shift     = hyperparams.get("lr_shift", None) if hyperparams else None
    weight_decay = hyperparams.get("weight_decay", 1e-4) if hyperparams else 1e-4
    lambda_kd    = hyperparams.get("lambda_kd", 1.0) if hyperparams else 1.0
    lambda_ssl   = hyperparams.get("lambda_ssl", 1.0) if hyperparams else 1.0
    lambda_em    = hyperparams.get("lambda_em", 0.1) if hyperparams else 0.1

    if hyperparams:
        log.info(f"  [Optuna] Using tuned hyperparams: lr={lr:.2e} lr_shift={lr_shift:.2e} "
                 f"wd={weight_decay:.2e} lambda_kd={lambda_kd:.3f} "
                 f"lambda_ssl={lambda_ssl:.3f} lambda_em={lambda_em:.3f}")

    # Scale student embeddings and stats per-fold
    scaler_emb = StandardScaler()
    X_student_tr_s = scaler_emb.fit_transform(X_student_tr)
    X_student_te_s = scaler_emb.transform(X_student_te)
    scaler_stats = StandardScaler()
    stats_tr_s = scaler_stats.fit_transform(fold_student_stats_tr)
    stats_te_s = scaler_stats.transform(fold_student_stats_te)

    # Build teacher ensemble INSIDE the fold (no data leakage). ensemble_pairs
    # only contains VOTING members (typically excludes the student itself);
    # fold_model_patches_te is the broader dict that still contains the
    # student's own patches for build_teacher_probs' alignment reference.
    ensemble_pairs = {m: (fold_model_emb_tr[m], fold_model_emb_te[m])
                      for m in ensemble_model_ids if m in fold_model_emb_tr}
    log.info(f"  Building teacher ensemble from {list(ensemble_pairs.keys())}...")
    teacher_probs, teacher_mask = build_teacher_probs(
        ensemble_pairs, fold_model_y_tr,
        fold_model_patches_te,
        n_classes, device, student_model_id=student_model_id
    )

    # ── Baseline: raw zero-shot ensemble teacher accuracy, no student training ──
    teacher_preds = teacher_probs.argmax(axis=1)
    if teacher_mask.any():
        baseline_metrics = {
            "accuracy": accuracy_score(y_te[teacher_mask], teacher_preds[teacher_mask]),
            "f1_macro": f1_score(y_te[teacher_mask], teacher_preds[teacher_mask],
                                  average="macro", zero_division=0),
            "kappa": cohen_kappa_score(y_te[teacher_mask], teacher_preds[teacher_mask]),
        }
        log.info(f"  Baseline (zero-shot ensemble teacher, "
                 f"{int(teacher_mask.sum())}/{len(teacher_mask)} rows covered) | "
                 f"Acc: {baseline_metrics['accuracy']:.4f}, F1: {baseline_metrics['f1_macro']:.4f}")
    else:
        baseline_metrics = {"accuracy": float('nan'), "f1_macro": float('nan'), "kappa": float('nan')}
        log.warning("  Baseline: teacher had zero coverage on this fold's target set -- reporting N/A.")

    metrics = ["accuracy", "f1_macro", "kappa"]
    results = {m: [] for m in metrics}
    n_runs = 3
    last_model = None

    for run in range(n_runs):
        set_seed(config.RANDOM_SEED + run)
        try:
            fold_run_id = f"{run_id}_{fold_name}_run{run}"
            log.info(f"  -> Run {run+1}/{n_runs}: Training ZeroMatch student...")
            student = train_zeromatch_student(
                X_student_tr_s, stats_tr_s, fold_model_y_tr[student_model_id],
                X_student_te_s, stats_te_s, teacher_probs, teacher_mask,
                n_classes, device, lr=lr, lr_shift=lr_shift, weight_decay=weight_decay,
                lambda_kd=lambda_kd, lambda_ssl=lambda_ssl, lambda_em=lambda_em,
                run_id=fold_run_id, model_id=student_model_id
            )
            res = evaluate_student(
                student, X_student_te_s, stats_te_s, y_te, device,
                class_names=class_names, run_id=fold_run_id, model_id=student_model_id
            )
            for m in metrics:
                results[m].append(res[m])
            last_model = student
        except Exception as e:
            log.error(f"     [RUN FAILED] {fold_name} run {run+1}/{n_runs}: {e}")
            import traceback; log.info(traceback.format_exc())
            continue

    if not results["accuracy"]:
        raise RuntimeError(f"All {n_runs} runs failed for fold {fold_name}.")

    avg = {m: np.mean(v) for m, v in results.items()}
    log.info(f"     ZeroMatch [Avg of {len(results['accuracy'])}] | "
             f"Acc: {avg['accuracy']:.4f}, F1: {avg['f1_macro']:.4f}, Kappa: {avg['kappa']:.4f}")

    # Checkpoint + confusion matrix for last successful run
    if last_model is not None:
        safe_fold = fold_name.replace(" ", "_")
        ckpt_path = config.CHECKPOINTS_DIR / f"zeromatch_stub_{student_model_id}_{safe_fold}_{run_id}.pt"
        torch.save(last_model.state_dict(), ckpt_path)
        log.info(f"     Saved checkpoint: {ckpt_path.name}")

        try:
            last_model.eval()
            ld = DataLoader(
                TensorDataset(torch.tensor(X_student_te_s, dtype=torch.float32),
                              torch.tensor(stats_te_s, dtype=torch.float32)),
                batch_size=256, shuffle=False)
            preds = []
            with torch.no_grad():
                for xb_e, xb_s in ld:
                    logits, _ = last_model(xb_e.to(device), xb_s.to(device))
                    preds.append(logits.argmax(1).cpu().numpy())
            preds = np.concatenate(preds)
            labels_sorted = sorted(set(y_te.tolist()) | set(preds.tolist()))
            tick_labels = [class_names[i] for i in labels_sorted] if class_names else labels_sorted
            cm = confusion_matrix(y_te, preds, labels=labels_sorted)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", xticklabels=tick_labels,
                        yticklabels=tick_labels, cmap="Blues")
            plt.title(f"ZeroMatch confusion: {student_model_id} - {fold_name}")
            plot_path = config.PLOTS_DIR / f"cm_zeromatch_{student_model_id}_{safe_fold}_{run_id}.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
            log.info(f"     Saved confusion matrix: {plot_path.name}")
        except Exception as e:
            log.warning(f"     Could not save confusion matrix: {e}")

    return {"ZeroMatch": avg, "Baseline": baseline_metrics}


def aggregate_results(fold_results):
    """Collect per-fold dicts (each containing 'ZeroMatch' and 'Baseline' sub-dicts)
    into aggregated metric lists, for both methods."""
    metrics_map = {"Target_Acc": "accuracy", "Target_F1": "f1_macro", "Target_Kappa": "kappa"}
    agg = {method: {met: [] for met in metrics_map} for method in ["ZeroMatch", "Baseline"]}
    for fold in fold_results.values():
        for method in ["ZeroMatch", "Baseline"]:
            for agg_key, src_key in metrics_map.items():
                agg[method][agg_key].append(fold[method][src_key])
    return agg


def print_master_table(agg_data, cv_type, student_model_id):
    """Print markdown-formatted summary table comparing Baseline vs ZeroMatch for one CV type."""
    log.info(f"\n### {cv_type.upper()} Domain Shift -- Student: {student_model_id} ###\n")
    log.info(f"| Method | Avg Acc | Avg F1 | Avg Kappa | 60% Threshold |")
    log.info(f"|---|---|---|---|---|")
    for method in ["Baseline", "ZeroMatch"]:
        with np.errstate(invalid='ignore'):
            vals_acc = agg_data[method]["Target_Acc"]
            vals_f1 = agg_data[method]["Target_F1"]
            vals_kap = agg_data[method]["Target_Kappa"]
            acc = np.nanmean(vals_acc) if vals_acc else float('nan')
            f1 = np.nanmean(vals_f1) if vals_f1 else float('nan')
            kap = np.nanmean(vals_kap) if vals_kap else float('nan')
        flag = "N/A" if np.isnan(acc) else ("Pass" if acc >= DISCARD_THRESHOLD else "X Fail")
        acc_s = f"{acc*100:.2f}%" if not np.isnan(acc) else "N/A"
        f1_s = f"{f1*100:.2f}%" if not np.isnan(f1) else "N/A"
        kap_s = f"{kap:.4f}" if not np.isnan(kap) else "N/A"
        log.info(f"| {method} | {acc_s} | {f1_s} | {kap_s} | {flag} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                         default=list(config.MODELS_CONFIG.keys()),
                         help="Models for ensemble teacher + student pool.")
    parser.add_argument("--student-model", type=str, default=None,
                         help="Restrict to ONE model as the student. If omitted, "
                              "EVERY usable model in --models is tested as the "
                              "student in turn, one after another, in this run.")
    parser.add_argument("--min-fold-samples", type=int, default=50,
                         help="Minimum test samples to run a temporal fold (checklist #26: no magic numbers).")
    parser.add_argument("--tune", action="store_true",
                         help="Run Optuna hyperparameter tuning before CV, once PER STUDENT model.")
    parser.add_argument("--n-trials", type=int, default=10,
                         help="Number of Optuna trials per student (only used with --tune)")
    args = parser.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = setup_logging(run_id)
    set_seed(config.RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Run ID: {run_id} | Log: {log_file} | Device: {device}")
    log.info(f"Models (shared pool): {args.models}")
    log.info(f"Defaults: epochs=50, patience=15, lr=1e-3, lambda_kd=1.0, lambda_ssl=1.0, lambda_em=0.1, anneal_kd=True")
    log.info(f"Teacher probe: epochs=40, lr=1e-3, hidden=256, dropout=0.3")
    log.info(f"n_runs_per_fold=3 | DISCARD_THRESHOLD={DISCARD_THRESHOLD} | tune={args.tune}")

    t_run_start = time.time()

    # ════════════════════════════════════════════════════════════════════════
    # PHASE 1 -- PRE-LOAD SHARED DATA (once for the whole run, not per student)
    # ════════════════════════════════════════════════════════════════════════
    model_all_emb = {}      # {model_id: np.concat([X_tr, X_te], axis=0)}
    model_all_y = {}        # {model_id: np.concat([y_tr, y_te], axis=0)}
    model_n_classes = {}    # {model_id: int}
    model_class_names = {}  # {model_id: list[str]}

    log.info("\n--- LOADING EMBEDDINGS (once, shared across all students) ---")
    for model_id in args.models:
        try:
            X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
            model_all_emb[model_id] = np.concatenate([X_tr, X_te], axis=0)
            model_all_y[model_id] = np.concatenate([y_tr, y_te], axis=0)
            model_n_classes[model_id] = len(class_names)
            model_class_names[model_id] = class_names
            log.info(f"  Loaded '{model_id}': train={len(X_tr)}, test={len(X_te)}, "
                     f"total={len(X_tr)+len(X_te)}, classes={len(class_names)}")
        except Exception as e:
            log.warning(f"  Skipping model '{model_id}' (embeddings unavailable): {e}")

    available_models = [m for m in args.models if m in model_all_emb]
    if not available_models:
        log.error("No models loaded successfully. Aborting.")
        return
    log.info(f"Available models (embeddings OK): {available_models}")

    # ── Per-model metadata (years, patch_ids) -- also loaded once, shared ──────
    # CRITICAL: each model's metadata must align with THAT model's own embedding
    # row count (different models can have different extraction success rates),
    # never with a fixed "student" model's masks.
    local_emb = config.EMBEDDINGS_DIR

    def _load_metadata_for_model(mid):
        """Load and present-class-filter metadata for a single model.
        Returns (years, patch_ids) arrays aligned to model_all_emb[mid],
        or (None, None) if metadata is unavailable or misaligned.
        """
        local_mdl_m = local_emb / mid
        year_cands_m = [
            local_mdl_m / f"{mid}_metadata_years.npy",
            local_mdl_m / "metadata_years.npy",
            local_emb / "metadata_years.npy",
        ]
        patch_cands_m = [
            local_mdl_m / f"{mid}_metadata_patch_ids.npy",
            local_mdl_m / "metadata_patch_ids.npy",
            local_emb / "metadata_patch_ids.npy",
        ]
        year_path_m  = next((p for p in year_cands_m  if p.exists()), None)
        patch_path_m = next((p for p in patch_cands_m if p.exists()), None)
        if year_path_m is None or patch_path_m is None:
            log.warning(f"  [metadata] No metadata_years/patch_ids found for '{mid}'. "
                        f"Tried: {[str(p) for p in year_cands_m + patch_cands_m]}")
            return None, None

        years_m     = np.load(year_path_m)
        patch_ids_m = np.load(patch_path_m)

        if config.FILTER_TO_PRESENT_CLASSES:
            label_cands_tr = [
                local_mdl_m / f"{mid}_train_labels_y.npy",
                local_mdl_m / f"{mid}_train_y.npy",
                local_emb / f"{mid}_train_labels_y.npy",
                local_emb / f"{mid}_train_y.npy",
                local_emb / "train_labels_y.npy"
            ]
            label_cands_te = [
                local_mdl_m / f"{mid}_test_labels_y.npy",
                local_mdl_m / f"{mid}_test_y.npy",
                local_emb / f"{mid}_test_labels_y.npy",
                local_emb / f"{mid}_test_y.npy",
                local_emb / "test_labels_y.npy"
            ]
            tr_lp = next((p for p in label_cands_tr if p.exists()), None)
            te_lp = next((p for p in label_cands_te if p.exists()), None)
            if tr_lp and te_lp:
                y_tr_raw_m = np.load(tr_lp)
                y_te_raw_m = np.load(te_lp)
                all_mask_m = np.concatenate([
                    np.isin(y_tr_raw_m, config.PRESENT_CLASS_INDICES),
                    np.isin(y_te_raw_m, config.PRESENT_CLASS_INDICES)
                ], axis=0)
                if len(years_m) == len(all_mask_m):
                    years_m     = years_m[all_mask_m]
                    patch_ids_m = patch_ids_m[all_mask_m]
                else:
                    log.warning(f"  [metadata] '{mid}': len(years)={len(years_m)} != "
                                f"len(all_mask)={len(all_mask_m)}; skipping class filter on metadata.")

        if len(years_m) != len(model_all_emb[mid]):
            log.warning(
                f"  [metadata] '{mid}': metadata has {len(years_m)} rows after filtering "
                f"but model has {len(model_all_emb[mid])} embedding rows. "
                f"Cannot build per-model CV masks — this model will be excluded from "
                f"temporal/spatial CV entirely (its extraction pipeline may need to "
                f"regenerate per-model metadata via 12b_extract_metadata.py)."
            )
            return None, None

        log.info(f"  [metadata] '{mid}': loaded {len(years_m)} rows (aligned OK)")
        return years_m, patch_ids_m

    model_years = {}    # {model_id: years_array}
    model_patches = {}  # {model_id: patch_ids_array}
    log.info("\n--- LOADING METADATA (once, shared across all students) ---")
    for mid in available_models:
        yrs, pids = _load_metadata_for_model(mid)
        if yrs is not None:
            model_years[mid]   = yrs
            model_patches[mid] = pids

    models_with_metadata = [m for m in available_models if m in model_years]
    models_no_metadata   = [m for m in available_models if m not in model_years]
    if models_no_metadata:
        log.warning(f"  Models WITHOUT aligned metadata (excluded entirely, cannot do CV): {models_no_metadata}")
    log.info(f"  Models WITH aligned metadata (usable as student OR ensemble member): {models_with_metadata}")

    if not models_with_metadata:
        log.error("No models have usable metadata. Cannot run any CV. Aborting.")
        return

    # ── Per-model patch spectral stats -- also loaded once, shared ────────────
    # Stats are only strictly required for whichever model acts as STUDENT (the
    # DISC shift-encoder branch consumes them), but we load them for every
    # candidate up front here so any of models_with_metadata can serve as
    # student later without a second pass over disk.
    model_stats = {}
    log.info("\n--- LOADING PATCH STATS (once, shared across all students) ---")
    for mid in models_with_metadata:
        try:
            X_tr_stats_raw, X_te_stats_raw = load_stats_filtered(mid)
            model_stats[mid] = np.concatenate([X_tr_stats_raw, X_te_stats_raw], axis=0)
            log.info(f"  Loaded stats for '{mid}': {len(model_stats[mid])} rows")
        except Exception as e:
            log.warning(f"  Could not load patch stats for '{mid}': {e}. "
                        f"'{mid}' cannot serve as STUDENT this run (it can still "
                        f"serve as an ensemble teacher member, which doesn't need stats).")

    # Full student-alignment check (embeddings + stats + labels + metadata all
    # matching row counts) for every candidate, done ONCE up front so we know
    # immediately which models are actually usable as students before looping.
    candidate_students = []
    for mid in models_with_metadata:
        if mid not in model_stats:
            continue
        lens = {
            "embeddings": len(model_all_emb[mid]), "stats": len(model_stats[mid]),
            "labels": len(model_all_y[mid]), "years": len(model_years[mid]),
            "patch_ids": len(model_patches[mid]),
        }
        if len(set(lens.values())) != 1:
            log.warning(f"  [ALIGNMENT ERROR] '{mid}': length mismatch -- {lens}. "
                        f"'{mid}' cannot serve as STUDENT this run.")
            continue
        candidate_students.append(mid)

    if not candidate_students:
        log.error("No model passes the full student alignment check (embeddings/stats/"
                  "metadata all matching row counts). Aborting.")
        return
    log.info(f"  Models usable as STUDENT this run: {candidate_students}")

    # ── Decide which model(s) will be the student this run ────────────────────
    if args.student_model:
        if args.student_model not in candidate_students:
            log.error(f"Requested --student-model '{args.student_model}' is not usable as a "
                      f"student this run (see alignment warnings above). Aborting.")
            return
        student_models_to_test = [args.student_model]
    else:
        student_models_to_test = candidate_students
    log.info(f"\n{'='*70}\nStudent models to test this run: {student_models_to_test}\n{'='*70}")

    master_results = {}
    out_json = config.RESULTS_JSON_DIR / f"zeromatch_stub_{run_id}.json"

    # ════════════════════════════════════════════════════════════════════════
    # PHASE 2 -- OUTER LOOP: run the full ZeroMatch pipeline once per student
    # ════════════════════════════════════════════════════════════════════════
    for student_idx, student_model_id in enumerate(student_models_to_test):
        log.info(f"\n{'#'*70}\n### [{student_idx+1}/{len(student_models_to_test)}] "
                 f"STUDENT MODEL: {student_model_id}\n{'#'*70}")

        n_classes = model_n_classes[student_model_id]
        class_names_master = model_class_names[student_model_id]
        student_all_emb = model_all_emb[student_model_id]
        student_all_y   = model_all_y[student_model_id]
        years     = model_years[student_model_id]
        patch_ids = model_patches[student_model_id]
        all_stats = model_stats[student_model_id]

        # Dynamic ensemble: EVERY OTHER usable model teaches this student, so
        # the student never votes on its own pseudo-labels. Falls back to
        # single-model self-distillation only if no other model is available
        # (matches the original script's documented degenerate-case behavior).
        ensemble_for_student = [m for m in models_with_metadata if m != student_model_id]
        if not ensemble_for_student:
            log.warning(f"  No OTHER models available to teach '{student_model_id}' -- "
                        f"falling back to single-model self-distillation (student votes on itself).")
            ensemble_for_student = [student_model_id]
        log.info(f"  Teacher ensemble for this student (self excluded where possible): "
                 f"{ensemble_for_student}")

        # ── Global Optuna Tuning (if --tune), once PER student ───────────────
        best_hyperparams = None
        if args.tune:
            log.info(f"\n--- GLOBAL OPTUNA TUNING for student '{student_model_id}' "
                     f"({args.n_trials} trials) ---")
            X_tr_student, _, _, _, _ = load_embeddings_filtered(student_model_id)
            try:
                optuna_ensemble_pairs = {}
                optuna_labels = {}
                # student's own patches are needed as the alignment reference even
                # though the student itself is excluded from optuna_ensemble_pairs.
                optuna_patches_target = {
                    student_model_id: model_patches[student_model_id][:len(X_tr_student)]
                }
                for m in ensemble_for_student:
                    X_tr_m, _, _, _, _ = load_embeddings_filtered(m)
                    optuna_ensemble_pairs[m] = (X_tr_m, X_tr_m)  # train on m, predict on m's own train
                    optuna_labels[m] = model_all_y[m][:len(X_tr_m)]
                    optuna_patches_target[m] = model_patches[m][:len(X_tr_m)]
                optuna_teacher_src, optuna_teacher_mask = build_teacher_probs(
                    optuna_ensemble_pairs, optuna_labels,
                    optuna_patches_target,
                    n_classes, device, student_model_id=student_model_id
                )
            except Exception as e:
                log.warning(f"  [Optuna] Could not build teacher for tuning: {e}. Using self-distillation.")
                scaler_tmp = StandardScaler()
                X_tr_s_tmp = scaler_tmp.fit_transform(X_tr_student)
                probe_tmp = train_probe(X_tr_s_tmp, model_all_y[student_model_id][:len(X_tr_student)],
                                         n_classes, device)
                optuna_teacher_src = probe_predict_proba(probe_tmp, X_tr_s_tmp, device)
                optuna_teacher_mask = np.ones(len(X_tr_student), dtype=bool)

            X_tr_stats_student, _ = load_stats_filtered(student_model_id)
            best_hyperparams = global_tune_zeromatch_hyperparams(
                X_tr_student, X_tr_stats_student,
                model_all_y[student_model_id][:len(X_tr_student)],
                optuna_teacher_src, optuna_teacher_mask,
                n_classes, device, run_id, student_model_id,
                n_trials=args.n_trials
            )

        # ── Temporal CV: Leave-One-Year-Out ──────────────────────────────────
        temporal_results = {}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        log.info(f"\n--- TEMPORAL CV for '{student_model_id}': {len(unique_years)} years: {unique_years} ---")
        for test_year in unique_years:
            student_train_mask = (years != test_year) & (years > 0)
            student_test_mask  = (years == test_year)
            if student_test_mask.sum() < args.min_fold_samples:
                log.info(f"  Skipping year {test_year}: student has only "
                         f"{student_test_mask.sum()} test samples "
                         f"(min_fold_samples={args.min_fold_samples}).")
                continue
            try:
                # Build fold slices for EVERY model with metadata (not just this
                # student's ensemble subset), so build_teacher_probs can always
                # find the student's own reference patches regardless of whether
                # the student itself is a voting ensemble member this round.
                fold_model_emb_tr = {}
                fold_model_emb_te = {}
                fold_model_y_tr   = {}
                fold_model_patches_te = {}
                for m in models_with_metadata:
                    m_years = model_years[m]
                    m_train_mask = (m_years != test_year) & (m_years > 0)
                    m_test_mask  = (m_years == test_year)
                    fold_model_emb_tr[m] = model_all_emb[m][m_train_mask]
                    fold_model_emb_te[m] = model_all_emb[m][m_test_mask]
                    fold_model_y_tr[m]   = model_all_y[m][m_train_mask]
                    fold_model_patches_te[m] = model_patches[m][m_test_mask]

                temporal_results[f"Year_{test_year}"] = run_cv_fold(
                    f"Temporal_Year_{test_year}",
                    fold_model_emb_tr, fold_model_emb_te, fold_model_y_tr,
                    all_stats[student_train_mask], all_stats[student_test_mask],
                    student_all_y[student_test_mask],
                    n_classes, device, student_model_id, ensemble_for_student,
                    fold_model_patches_te=fold_model_patches_te,
                    class_names=class_names_master, run_id=run_id,
                    hyperparams=best_hyperparams
                )
            except Exception as e:
                log.error(f"  [FOLD FAILED] Temporal_Year_{test_year}: {e}")
                import traceback; log.info(traceback.format_exc())

        if temporal_results:
            agg_temporal = aggregate_results(temporal_results)
            print_master_table(agg_temporal, "Temporal", student_model_id)
        else:
            agg_temporal = None
            log.warning(f"  No successful temporal folds for '{student_model_id}'.")

        # ── Spatial CV: 5-fold GroupKFold ─────────────────────────────────────
        spatial_results = {}
        valid_mask = (patch_ids != -1)
        log.info(f"\n--- SPATIAL CV for '{student_model_id}': 5-fold GroupKFold "
                 f"({valid_mask.sum()} valid patches) ---")
        gkf = GroupKFold(n_splits=5)
        X_valid_emb = student_all_emb[valid_mask]
        y_valid     = student_all_y[valid_mask]
        stats_valid = all_stats[valid_mask]
        p_valid     = patch_ids[valid_mask]

        ensemble_valid_emb = {}
        ensemble_valid_y   = {}
        ensemble_valid_patches = {}
        for m in models_with_metadata:
            m_pids = model_patches[m]
            m_valid = (m_pids != -1)
            ensemble_valid_emb[m]     = model_all_emb[m][m_valid]
            ensemble_valid_y[m]       = model_all_y[m][m_valid]
            ensemble_valid_patches[m] = m_pids[m_valid]

        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid_emb, y_valid, groups=p_valid)):
            try:
                train_patch_ids = set(p_valid[tr_idx].tolist())
                test_patch_ids  = set(p_valid[te_idx].tolist())

                fold_model_emb_tr = {}
                fold_model_emb_te = {}
                fold_model_y_tr   = {}
                fold_model_patches_te = {}
                train_pids_arr = np.array(list(train_patch_ids))
                test_pids_arr  = np.array(list(test_patch_ids))
                for m in models_with_metadata:
                    m_pids = ensemble_valid_patches[m]
                    m_tr_mask = np.isin(m_pids, train_pids_arr)
                    m_te_mask = np.isin(m_pids, test_pids_arr)
                    fold_model_emb_tr[m] = ensemble_valid_emb[m][m_tr_mask]
                    fold_model_emb_te[m] = ensemble_valid_emb[m][m_te_mask]
                    fold_model_y_tr[m]   = ensemble_valid_y[m][m_tr_mask]
                    fold_model_patches_te[m] = m_pids[m_te_mask]

                spatial_results[f"Fold_{fold}"] = run_cv_fold(
                    f"Spatial_Fold_{fold}",
                    fold_model_emb_tr, fold_model_emb_te, fold_model_y_tr,
                    stats_valid[tr_idx], stats_valid[te_idx],
                    y_valid[te_idx],
                    n_classes, device, student_model_id, ensemble_for_student,
                    fold_model_patches_te=fold_model_patches_te,
                    class_names=class_names_master, run_id=run_id,
                    hyperparams=best_hyperparams
                )
            except Exception as e:
                log.error(f"  [FOLD FAILED] Spatial_Fold_{fold}: {e}")
                import traceback; log.info(traceback.format_exc())

        if spatial_results:
            agg_spatial = aggregate_results(spatial_results)
            print_master_table(agg_spatial, "Spatial", student_model_id)
        else:
            agg_spatial = None
            log.warning(f"  No successful spatial folds for '{student_model_id}'.")

        master_results[student_model_id] = {
            "temporal_agg": agg_temporal, "spatial_agg": agg_spatial
        }

        # ── Incremental save: write results after EVERY student, not just once
        #    at the very end -- a crash on student #5 of 8 no longer loses the
        #    first 4 students' completed results. ────────────────────────────
        with open(out_json, "w") as f:
            json.dump(master_results, f, indent=2)
        log.info(f"  [Incremental save] {student_idx+1}/{len(student_models_to_test)} students "
                 f"done -- results so far saved to {out_json}")

    # Checklist #11: total elapsed time
    elapsed = time.time() - t_run_start
    log.info(f"[DONE] Total run time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # ════════════════════════════════════════════════════════════════════════
    # PHASE 3 -- FINAL SUMMARY TABLE: Baseline vs ZeroMatch, ALL students tested
    # ════════════════════════════════════════════════════════════════════════
    log.info("\n### MASTER SUMMARY: Baseline (zero-shot ensemble teacher) vs ZeroMatch ###\n")
    log.info(f"| Student | T-Base Acc | T-ZM Acc | T-ΔAcc | T-Base F1 | T-ZM F1 | "
             f"S-Base Acc | S-ZM Acc | S-ΔAcc | S-Base F1 | S-ZM F1 | Pass/Fail |")
    log.info(f"|---|---|---|---|---|---|---|---|---|---|---|---|")

    def _fmt_pct(v):
        return f"{v*100:.2f}%" if v is not None and not np.isnan(v) else "N/A"

    def _fmt_delta(a, b):
        if a is None or b is None or np.isnan(a) or np.isnan(b):
            return "N/A"
        return f"{(b-a)*100:+.2f}%"

    def _get(agg, method, met):
        if agg is None or not agg[method][met]:
            return float('nan')
        with np.errstate(invalid='ignore'):
            return float(np.nanmean(agg[method][met]))

    for mid in student_models_to_test:
        res = master_results.get(mid)
        if res is None:
            log.info(f"| {mid:<10} | (no results -- this student failed entirely) |")
            continue

        t_base_acc = _get(res["temporal_agg"], "Baseline", "Target_Acc")
        t_zm_acc   = _get(res["temporal_agg"], "ZeroMatch", "Target_Acc")
        t_base_f1  = _get(res["temporal_agg"], "Baseline", "Target_F1")
        t_zm_f1    = _get(res["temporal_agg"], "ZeroMatch", "Target_F1")
        s_base_acc = _get(res["spatial_agg"], "Baseline", "Target_Acc")
        s_zm_acc   = _get(res["spatial_agg"], "ZeroMatch", "Target_Acc")
        s_base_f1  = _get(res["spatial_agg"], "Baseline", "Target_F1")
        s_zm_f1    = _get(res["spatial_agg"], "ZeroMatch", "Target_F1")

        flag = "N/A"
        if not np.isnan(t_zm_acc):
            flag = "Pass" if t_zm_acc >= DISCARD_THRESHOLD else "Fail"

        log.info(
            f"| {mid:<10} | {_fmt_pct(t_base_acc):>9} | {_fmt_pct(t_zm_acc):>7} | "
            f"{_fmt_delta(t_base_acc, t_zm_acc):>7} | {_fmt_pct(t_base_f1):>8} | {_fmt_pct(t_zm_f1):>6} | "
            f"{_fmt_pct(s_base_acc):>9} | {_fmt_pct(s_zm_acc):>7} | {_fmt_delta(s_base_acc, s_zm_acc):>7} | "
            f"{_fmt_pct(s_base_f1):>8} | {_fmt_pct(s_zm_f1):>6} | {flag} |"
        )

    log.info(f"\nFinal results file: {out_json}")


if __name__ == "__main__":
    main()