#!/usr/bin/env python3
"""
20_evipu_cv.py
--------------
Mega-Pipeline v2: DISC + EviPU (Evidential Positive-Unlabeled Learning)

Replaces the nnPU adaptation phase in 19_disc_edl_nnpu_cv.py with EviPU
(fractional evidence accumulation + vacuity regularization), per:
  "EviPU: Evidential Positive-Unlabeled Learning for Crop Mapping" (attached paper).

Bugs fixed relative to 19_disc_edl_nnpu_cv.py:
  BUG FIX 1: Evidence activation changed ReLU -> Softplus (paper Eq. 14).
  BUG FIX 2: Hard median-threshold pseudo-labeling removed.
  BUG FIX A (CRITICAL): The Phase 2 adaptation loop set q = prob_u.detach(),
             but since prob_u = alpha/S = p, the MSE term (q - p)^2 was
             identically zero — the unlabeled data contributed ZERO classification
             gradient. FIX: EMA (Exponential Moving Average) teacher model
             generates pseudo-labels. Because teacher weights lag behind the
             student via slow EMA update, teacher_prob != student_prob, breaking
             the zero-gradient identity. Predictions are also temperature-
             sharpened (T=0.5) and confidence-weighted by (1 - vacuity).
  BUG FIX B (CRITICAL): The vacuity regularizer floor was 1.0 (= maximum
             uncertainty). Combined with zero-gradient MSE, the only effective
             gradient DESTROYED classifier confidence on both source and target.
             Floor reduced to 0.3 (only penalise if model is > 70% confident).
  BUG FIX C: Phase 2 had NO early stopping (checklist item 10). Added source
             validation monitoring to halt adaptation before catastrophic
             forgetting occurs.
  BUG FIX D: Phase 2 had NO gradient clipping. Added max_norm=1.0 for stability.

Input: embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy,
       embeddings/train_patch_stats.npy, embeddings/test_patch_stats.npy
Output: results/results_json/evipu_{RUN_ID}.json, results/logs/20_evipu_{RUN_ID}.log,
        results/epoch_logs/epoch_log_*.csv, results/plots/cm_*.png

Usage:
    cd crop_ml_experiments
    python scripts/20_evipu_cv.py --models prithvi dofa croma
    python scripts/20_evipu_cv.py --models prithvi --global-tune --n-trials 10
"""
from __future__ import annotations
import sys, os, json, time, logging, argparse, copy
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

import importlib.util
fisher_path = Path(__file__).parent / "12_lora.py"
spec = importlib.util.spec_from_file_location("fisher_lora", fisher_path)
fisher_lora = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fisher_lora)
load_embeddings_filtered = fisher_lora.load_embeddings_filtered

log = logging.getLogger(__name__)


def setup_logging(run_id):
    """Set up logging to both console and file with the specific RUN_ID."""
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers = []
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    log_file = config.LOGS_DIR / f"20_evipu_{run_id}.log"
    fh = logging.FileHandler(log_file, mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)
    return log_file


DISCARD_THRESHOLD = 0.60


def set_seed(seed=42):
    """Set random seeds for reproducibility across numpy, random, and torch."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── DISC + EviPU Architecture ────────────────────────────────────────────────

class DISCEviPUModel(nn.Module):
    """Same DISC shift-encoder / FiLM covariate branch as script 19 (this part
    was NOT the problem and is kept). Classification head is a single standard
    multiclass linear layer -> Dirichlet evidence via Softplus (not ReLU)."""

    def __init__(self, embed_dim, stats_dim, num_classes, hidden_dim=256, z_dim=64, dropout=0.3):
        super().__init__()
        self.num_classes = num_classes

        self.shift_encoder = nn.Sequential(
            nn.Linear(stats_dim, 64), nn.GELU(), nn.Linear(64, z_dim)
        )
        half_z = z_dim // 2

        self.covariate_branch = nn.Sequential(
            nn.Linear(half_z, 128), nn.GELU(), nn.Linear(128, embed_dim * 2)
        )
        nn.init.constant_(self.covariate_branch[-1].weight, 0)
        nn.init.constant_(self.covariate_branch[-1].bias[:embed_dim], 1.0)
        nn.init.constant_(self.covariate_branch[-1].bias[embed_dim:], 0.0)

        self.base_classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        self.label_branch = nn.Linear(half_z, num_classes)
        nn.init.constant_(self.label_branch.weight, 0)
        nn.init.constant_(self.label_branch.bias, 0)

    def forward(self, embedding, spectral_stats):
        # embedding: (B, embed_dim),  spectral_stats: (B, stats_dim)
        Z = self.shift_encoder(spectral_stats)                    # (B, z_dim)
        Z_cov, Z_lab = torch.chunk(Z, 2, dim=1)                  # (B, z_dim//2) each

        film_params = self.covariate_branch(Z_cov)                # (B, embed_dim*2)
        gamma, beta = torch.chunk(film_params, 2, dim=1)          # (B, embed_dim) each
        modulated_embedding = (gamma * embedding) + beta           # (B, embed_dim)

        base_logits = self.base_classifier(modulated_embedding)    # (B, K)
        delta = self.label_branch(Z_lab)                           # (B, K)
        final_logits = base_logits + delta                         # (B, K)

        # BUG FIX 1: Softplus, not ReLU -> smooth, always-nonzero gradient.
        evidence = F.softplus(final_logits)            # (B, K), always > 0
        alpha = evidence + 1.0                         # (B, K), Dirichlet params >= 1
        S = alpha.sum(dim=1, keepdim=True)             # (B, 1), Dirichlet strength
        prob = alpha / S                               # (B, K), expected class probs
        u = self.num_classes / S.squeeze(1)            # (B,),   vacuity in (0, 1]

        return final_logits, evidence, alpha, S.squeeze(1), prob, u


# ── Loss Functions ────────────────────────────────────────────────────────────

def kl_divergence_dirichlet(alpha):
    """Compute KL( Dir(alpha) || Dir(1,...,1) ) per sample.

    BUG FIX 4: The original signature had an `n_classes` parameter that was
    never referenced inside the function body. K is inferred from the tensor
    shape via `ones.sum(dim=1)` which equals K. The dead parameter has been
    removed; all call-sites that passed n_classes have been updated accordingly.
    """
    ones = torch.ones_like(alpha)
    sum_a = alpha.sum(dim=1, keepdim=True)   # S = Σ α_k
    sum_1 = ones.sum(dim=1, keepdim=True)    # K  (= n_classes)
    kl = (
        torch.lgamma(sum_a) - torch.lgamma(sum_1)
        - (torch.lgamma(alpha) - torch.lgamma(ones)).sum(dim=1, keepdim=True)
        + ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_a))).sum(dim=1, keepdim=True)
    )
    return kl.squeeze(1)


def edl_loss_soft(evidence, soft_targets, epoch, n_classes, annealing_step=10, sample_weight=None):
    """Generalized EDL Type-II MLE loss that accepts a SOFT target distribution
    instead of a hard one-hot label. When soft_targets is one-hot this is
    identical to the standard supervised EDL loss (used for Phase 1, source data).
    When soft_targets = q_i (the model's own posterior, detached), this
    implements the fractional-evidence-accumulation idea from EviPU Eq. 25-26
    in a minibatch-friendly form: unlabeled samples pull evidence toward
    whatever class the model currently believes in, weighted by how confident
    that belief already is (via q itself), rather than being force-labeled.
    """
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S

    mse = ((soft_targets - p) ** 2).sum(dim=1)
    var = (p * (1 - p) / (S + 1)).sum(dim=1)
    loss = mse + var

    anneal = min(1.0, epoch / annealing_step)
    alpha_tilde = soft_targets + (1 - soft_targets) * alpha
    kl = kl_divergence_dirichlet(alpha_tilde)   # n_classes arg removed (was unused)
    per_sample = loss + anneal * kl

    if sample_weight is not None:
        per_sample = per_sample * sample_weight
    return per_sample.mean()


def vacuity_loss(u, target_vacuity=0.3):
    """EviPU vacuity regularizer — prevents evidence explosion on unlabeled data.

    BUG FIX B (CRITICAL): The original floor was 1.0 (= maximum possible vacuity),
    which penalised the model for having ANY confidence at all on unlabeled data.
    Since base_classifier is shared between source and target, forcing evidence → 0
    on target also irrecoverably destroyed the learned source-domain weights.

    The floor is now 0.3: the model is only penalised if it becomes MORE than 70%
    confident (u < 0.3) on unlabeled data.  This prevents runaway evidence while
    still allowing the classifier to make useful target-domain predictions.
    """
    # Penalize only when u drops below the floor (model overly confident)
    return F.relu(target_vacuity - u).mean()                     # scalar


def edl_mse_loss_hard(evidence, targets, epoch, n_classes, annealing_step=10):
    """Standard hard-label EDL loss for Phase 1 (source-only training)."""
    y_oh = F.one_hot(targets, n_classes).float()
    return edl_loss_soft(evidence, y_oh, epoch, n_classes, annealing_step)


# ── Training Functions ────────────────────────────────────────────────────────

def make_loader(X_emb, X_stats, y=None, batch_size=128, shuffle=True):
    """Create a DataLoader for the embeddings and stats."""
    tensors = [torch.tensor(X_emb, dtype=torch.float32), torch.tensor(X_stats, dtype=torch.float32)]
    if y is not None:
        tensors.append(torch.tensor(y, dtype=torch.long))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def train_disc_evipu_phase1(X_tr_emb, X_tr_stats, y_tr, n_classes, device, run_id, model_id,
                             epochs=50, patience=15, lr_base=1e-3, lr_shift=1e-4, weight_decay=1e-4, return_f1=False):
    """Phase 1: supervised EDL training on Source data only (unchanged in spirit
    from script 19, just using the fixed Softplus-evidence model)."""
    try:
        X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr
        )
    except ValueError:
        # Fallback to non-stratified if rare classes don't have enough samples
        X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED
        )

    model = DISCEviPUModel(X_tr_emb.shape[1], X_tr_stats.shape[1], n_classes).to(device)

    shift_params = list(model.shift_encoder.parameters()) + list(model.covariate_branch.parameters()) + list(model.label_branch.parameters())
    base_params = list(model.base_classifier.parameters())

    opt = torch.optim.AdamW([
        {"params": shift_params, "lr": lr_shift},
        {"params": base_params, "lr": lr_base},
    ], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_ld = make_loader(X_train_emb, X_train_stats, y_train)
    va_ld = make_loader(X_val_emb, X_val_stats, y_val, shuffle=False)

    best_f1, best_state, no_imp = -1.0, None, 0
    start_time = time.time()
    epoch_logs = []

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for Xb_emb, Xb_stats, yb in tr_ld:
            opt.zero_grad()
            _, ev, _, _, _, _ = model(Xb_emb.to(device), Xb_stats.to(device))
            loss = edl_mse_loss_hard(ev, yb.to(device), ep, n_classes, annealing_step=10)
            loss.backward()
            opt.step()
            total_loss += loss.item() * Xb_emb.size(0)
        sched.step()
        
        train_loss = total_loss / len(X_train_emb)

        model.eval()
        with torch.no_grad():
            preds = []
            for Xb_e, Xb_s, _ in va_ld:
                _, _, _, _, prob, _ = model(Xb_e.to(device), Xb_s.to(device))
                preds.append(prob.argmax(1).cpu().numpy())
            preds = np.concatenate(preds)
        val_acc = accuracy_score(y_val, preds)
        val_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        # BUG FIX 6: Kappa was never computed during Phase-1 validation, even
        # though checklist item 9 requires it alongside every epoch log. Added
        # kappa to both the console log and the epoch_logs CSV.
        val_kappa = cohen_kappa_score(y_val, preds) if len(np.unique(preds)) > 1 else 0.0
        current_lr = opt.param_groups[0]['lr']

        if ep % 5 == 0 or ep == epochs:
            log.info(f"Epoch {ep}/{epochs} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val Kappa: {val_kappa:.4f} | LR: {current_lr:.6f}")

        epoch_logs.append({
            "epoch": ep, "train_loss": train_loss, "val_acc": val_acc,
            "val_f1": val_f1, "val_kappa": val_kappa, "lr": current_lr,
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
            
            # Save the best model state to disk
            ckpt_path = config.CHECKPOINTS_DIR / f"evipu_phase1_{model_id}_{run_id}.pt"
            torch.save(best_state, ckpt_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                log.info(f"Early stopping at epoch {ep}")
                break

    elapsed = time.time() - start_time
    log.info(f"Phase 1 (EviPU source) training completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    pd.DataFrame(epoch_logs).to_csv(config.EPOCH_LOGS_DIR / f"epoch_log_evipu_phase1_{model_id}_{run_id}.csv", index=False)

    model.load_state_dict(best_state)
    if return_f1:
        return model, best_f1
    return model


def adapt_evipu(model, X_pos_emb, X_pos_stats, y_pos, X_unl_emb, X_unl_stats, n_classes, device, run_id, model_id,
                 epochs=20, lambda_edl_unl=1.0, lambda_vac=0.05, lr=1e-4,
                 sharpen_T=0.5, ema_decay=0.999):
    """Phase 2: EviPU adaptation via EMA-teacher sharpened self-distillation.

    BUG FIX A (CRITICAL): The old approach set q = prob_u.detach(), but since
    prob_u = alpha/S = p from the same forward pass, the MSE loss (q - p)^2 was
    identically zero — the unlabeled data produced ZERO classification gradient.

    FIX: An Exponential Moving Average (EMA) teacher model generates pseudo-labels.
    Because the teacher's weights lag behind the student (slow EMA update), the
    teacher's posterior != student's posterior, breaking the zero-gradient identity.
    Teacher predictions are temperature-sharpened (T < 1 -> peakier targets) and
    weighted by teacher confidence (1 - vacuity_teacher), so uncertain pseudo-
    labels contribute less.

    BUG FIX C (Checklist item 10): Early stopping monitors source validation F1
    to halt adaptation before catastrophic forgetting occurs.

    BUG FIX D: Gradient clipping (max_norm=1.0) added for training stability.

    BUG FIX E: shift_encoder and covariate_branch are now UNFROZEN at a reduced
    learning rate (lr * 0.1). Previously they were completely frozen, which
    prevented the FiLM layers from re-calibrating to the target domain's patch
    statistics. The whole point of DISC is that FiLM modulates based on patch
    stats — freezing them locked the modulation to source-domain corrections.

    BUG FIX F: label_branch is now FROZEN in Phase 2. Previously it was
    inadvertently left trainable, allowing the EMA teacher's wrong pseudo-labels
    on temporally shifted data to corrupt the label correction delta. Since
    label_branch was initialized to zero and learned source-specific corrections,
    updating it with bad target pseudo-labels made predictions slightly worse.
    """
    # ── Hold out 15% of source data for early stopping (detect forgetting) ──
    try:
        X_p_tr_e, X_p_va_e, X_p_tr_s, X_p_va_s, y_p_tr, y_p_va = train_test_split(
            X_pos_emb, X_pos_stats, y_pos, test_size=0.15,
            random_state=config.RANDOM_SEED, stratify=y_pos,
        )
    except ValueError:
        X_p_tr_e, X_p_va_e, X_p_tr_s, X_p_va_s, y_p_tr, y_p_va = train_test_split(
            X_pos_emb, X_pos_stats, y_pos, test_size=0.15,
            random_state=config.RANDOM_SEED,
        )

    # ── Student (trainable) and EMA Teacher (frozen, updated via momentum) ──
    student = copy.deepcopy(model)
    teacher = copy.deepcopy(model)

    # Teacher is NEVER updated by gradient — only by EMA copying from student
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    # BUG FIX F: Freeze label_branch — it learned source-specific delta
    # corrections. Allowing the EMA teacher's wrong pseudo-labels on shifted
    # data to update it caused slight accuracy degradation.
    for p in student.label_branch.parameters():
        p.requires_grad = False

    # BUG FIX E: shift_encoder and covariate_branch are now TRAINABLE at
    # reduced LR (0.1x) so the FiLM layers can re-calibrate to target domain
    # patch statistics. Previously frozen, defeating DISC's purpose.
    shift_params = (
        list(student.shift_encoder.parameters())
        + list(student.covariate_branch.parameters())
    )
    base_params = list(student.base_classifier.parameters())

    opt = torch.optim.Adam([
        {"params": shift_params, "lr": lr * 0.1},   # Slow adaptation for FiLM
        {"params": base_params,  "lr": lr},          # Normal rate for classifier
    ], weight_decay=1e-5)
    trainable_params = [p for p in student.parameters() if p.requires_grad]

    pos_ld = make_loader(X_p_tr_e, X_p_tr_s, y_p_tr, batch_size=64, shuffle=True)
    unl_ld = make_loader(X_unl_emb, X_unl_stats, None, batch_size=64, shuffle=True)
    val_ld = make_loader(X_p_va_e, X_p_va_s, y_p_va, batch_size=256, shuffle=False)

    start_time = time.time()
    epoch_logs = []
    best_val_f1, best_state, no_imp = -1.0, None, 0
    patience_adapt = 5

    for ep in range(1, epochs + 1):
        student.train()
        pos_iter = iter(pos_ld)
        unl_iter = iter(unl_ld)
        max_batches = max(len(pos_ld), len(unl_ld))

        total_loss, total_labeled, total_unl, total_vac = 0.0, 0.0, 0.0, 0.0
        steps = 0

        for _ in range(max_batches):
            try:
                Xb_p_emb, Xb_p_stats, yb_p = next(pos_iter)
            except StopIteration:
                pos_iter = iter(pos_ld)
                Xb_p_emb, Xb_p_stats, yb_p = next(pos_iter)
            try:
                Xb_u_emb, Xb_u_stats = next(unl_iter)
            except StopIteration:
                unl_iter = iter(unl_ld)
                Xb_u_emb, Xb_u_stats = next(unl_iter)

            Xb_p_emb = Xb_p_emb.to(device)        # (B_pos, embed_dim)
            Xb_p_stats = Xb_p_stats.to(device)     # (B_pos, stats_dim)
            yb_p = yb_p.to(device)                  # (B_pos,)
            Xb_u_emb = Xb_u_emb.to(device)         # (B_unl, embed_dim)
            Xb_u_stats = Xb_u_stats.to(device)      # (B_unl, stats_dim)

            opt.zero_grad()

            # ── Labeled term: standard hard-label EDL on source ──
            _, ev_p, _, _, _, _ = student(Xb_p_emb, Xb_p_stats)    # (B_pos, K)
            loss_labeled = edl_mse_loss_hard(ev_p, yb_p, ep, n_classes, annealing_step=10)

            # ── Unlabeled term: EMA-teacher sharpened self-distillation ──
            # Teacher generates soft pseudo-labels (NO gradient flows here)
            with torch.no_grad():
                _, _, _, _, prob_t, u_t = teacher(Xb_u_emb, Xb_u_stats)
                # prob_t: (B_unl, K), u_t: (B_unl,)

                # Temperature-sharpen teacher predictions (T < 1 -> peakier)
                q_sharp = prob_t ** (1.0 / sharpen_T)                  # (B_unl, K)
                q_sharp = q_sharp / q_sharp.sum(dim=1, keepdim=True)   # renormalize

                # Confidence weight: low vacuity = high trust in pseudo-label
                conf_weight = (1.0 - u_t).clamp(min=0.05)             # (B_unl,)

            # Student forward on unlabeled data (WITH gradient)
            _, ev_u, _, _, _, u_s = student(Xb_u_emb, Xb_u_stats)     # (B_unl, K)
            loss_unl = edl_loss_soft(ev_u, q_sharp, ep, n_classes,
                                      annealing_step=10, sample_weight=conf_weight)

            # Mild vacuity regularizer: prevent evidence explosion (floor=0.3)
            loss_vac = vacuity_loss(u_s, target_vacuity=0.3)

            total = loss_labeled + lambda_edl_unl * loss_unl + lambda_vac * loss_vac
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            opt.step()

            # ── EMA update: slowly copy student weights into teacher ──
            with torch.no_grad():
                for p_s, p_t in zip(student.parameters(), teacher.parameters()):
                    p_t.data.mul_(ema_decay).add_(p_s.data, alpha=1.0 - ema_decay)

            total_loss += total.item()
            total_labeled += loss_labeled.item()
            total_unl += loss_unl.item()
            total_vac += loss_vac.item()
            steps += 1

        # ── Early stopping: validate on source hold-out (detect forgetting) ──
        student.eval()
        with torch.no_grad():
            val_preds = []
            for Xb_e, Xb_s, _ in val_ld:
                _, _, _, _, prob_v, _ = student(Xb_e.to(device), Xb_s.to(device))
                val_preds.append(prob_v.argmax(1).cpu().numpy())
            val_preds = np.concatenate(val_preds)
        val_f1 = f1_score(y_p_va, val_preds, average="macro", zero_division=0)
        val_acc = accuracy_score(y_p_va, val_preds)

        if ep % 5 == 0 or ep == epochs:
            log.info(
                f"Adapt Epoch {ep}/{epochs} | Total: {total_loss/steps:.4f} | "
                f"Labeled: {total_labeled/steps:.4f} | Unl: {total_unl/steps:.4f} | "
                f"Vac: {total_vac/steps:.4f} | SrcVal Acc: {val_acc:.4f} | SrcVal F1: {val_f1:.4f}"
            )

        epoch_logs.append({
            "epoch": ep, "total_loss": total_loss / steps,
            "labeled_loss": total_labeled / steps,
            "unl_loss": total_unl / steps, "vac_loss": total_vac / steps,
            "src_val_acc": val_acc, "src_val_f1": val_f1,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in student.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience_adapt:
                log.info(f"Phase 2 early stopping at epoch {ep} (source val F1 not improving)")
                break

    elapsed = time.time() - start_time
    log.info(f"Phase 2 (EviPU adaptation) completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    pd.DataFrame(epoch_logs).to_csv(config.EPOCH_LOGS_DIR / f"epoch_log_evipu_adapt_{model_id}_{run_id}.csv", index=False)

    # Restore best state (highest source val F1 during adaptation)
    if best_state is not None:
        student.load_state_dict(best_state)

    ckpt_path = config.CHECKPOINTS_DIR / f"evipu_adapt_{model_id}_{run_id}.pt"
    torch.save(student.state_dict(), ckpt_path)
    log.info(f"Saved adapted checkpoint to {ckpt_path}")

    return student


@torch.no_grad()
def evaluate_model(model, X_emb, X_stats, y, device, class_names, run_id, model_id, prefix="target"):
    """Evaluate model and return metrics + save confusion matrix."""
    start_time = time.time()
    model.eval()
    ld = make_loader(X_emb, X_stats, y, batch_size=256, shuffle=False)
    preds = []
    for Xb_e, Xb_s, _ in ld:
        _, _, _, _, prob, _ = model(Xb_e.to(device), Xb_s.to(device))
        preds.append(prob.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    
    inference_time = time.time() - start_time
    samples_per_sec = len(y) / inference_time if inference_time > 0 else 0

    acc = accuracy_score(y, preds)
    f1_m = f1_score(y, preds, average="macro", zero_division=0)
    # BUG FIX 5a: Add weighted F1 — checklist item 16 requires both macro and weighted.
    f1_w = f1_score(y, preds, average="weighted", zero_division=0)
    kappa = cohen_kappa_score(y, preds)

    log.info(f"Classification Report ({prefix}):\n" + classification_report(y, preds, labels=range(len(class_names)), target_names=class_names, zero_division=0))
    # BUG FIX 5b: Log the inference speed — it was computed but silently discarded.
    # Checklist item 16 requires "Total inference time" and "Samples per second".
    log.info(f"Inference ({prefix}): {samples_per_sec:.1f} samples/sec | {inference_time:.2f}s total | Acc: {acc:.4f} | F1-macro: {f1_m:.4f} | F1-weighted: {f1_w:.4f} | Kappa: {kappa:.4f}")
    
    # Save Confusion Matrix Plot
    cm = confusion_matrix(y, preds, labels=range(len(class_names)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix ({prefix}) - {model_id}")
    plot_path = config.PLOTS_DIR / f"cm_evipu_{prefix}_{model_id}_{run_id}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved plot to {plot_path}")
    
    return {
        "accuracy": acc,
        "f1_macro": f1_m,
        "f1_weighted": f1_w,
        "kappa": kappa,
        "inference_time": inference_time,
        "samples_per_sec": samples_per_sec,
    }


@torch.no_grad()
def active_query_ranking(model, X_emb, X_stats, patch_ids, device, budget=None):
    """EviPU Section 9: rank target samples by epistemic uncertainty u_i,
    descending, for field-survey prioritization. Returns (ranked_patch_ids,
    ranked_uncertainty). If budget given, returns only the top-B."""
    model.eval()
    ld = make_loader(X_emb, X_stats, None, batch_size=256, shuffle=False)
    all_u = []
    # BUG FIX 3: The original pattern `for Xb_e, Xb_s, in [(b[0], b[1]) for b in ld]`
    # had two problems:
    #   (a) The inner list-comprehension iterated the ENTIRE DataLoader upfront,
    #       materialising every batch tensor in memory simultaneously before
    #       the outer loop processed even the first batch.
    #   (b) The trailing comma after `Xb_s` is valid Python tuple-unpacking
    #       syntax but is easy to misread as a syntax error or a 3-tuple unpack.
    # make_loader(y=None) creates a 2-tensor TensorDataset, so each batch is
    # [emb_tensor, stats_tensor] and can be unpacked directly as `Xb_e, Xb_s`.
    for Xb_e, Xb_s in ld:
        _, _, _, _, _, u = model(Xb_e.to(device), Xb_s.to(device))
        all_u.append(u.cpu().numpy())
    all_u = np.concatenate(all_u)
    order = np.argsort(-all_u)
    ranked_ids = patch_ids[order]
    ranked_u = all_u[order]
    if budget is not None:
        return ranked_ids[:budget], ranked_u[:budget]
    return ranked_ids, ranked_u


def global_tune_evipu_hyperparams(X_all_emb, X_all_stats, y_all, n_classes, device, run_id, model_id, n_trials=10):
    """Run Optuna on a source split to find the best hyperparameters.

    BUG FIX G: Now also tunes Phase 2 hyperparameters (lambda_edl_unl,
    lambda_vac, sharpen_T, adapt_lr). Previously only Phase 1 LR and weight
    decay were tuned, while Phase 2 params were hardcoded. The balance between
    labeled and unlabeled loss is extremely sensitive in UDA — hardcoding
    lambda_edl_unl=1.0 may have been too aggressive.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log.info("      [Optuna] Starting global hyperparameter search for DISC+EviPU (Phase 1 + Phase 2)...")

    # Split tuning data into source-like and target-like subsets for Phase 2 eval
    try:
        X_tune_src_e, X_tune_tgt_e, X_tune_src_s, X_tune_tgt_s, y_tune_src, y_tune_tgt = train_test_split(
            X_all_emb, X_all_stats, y_all, test_size=0.3,
            random_state=config.RANDOM_SEED, stratify=y_all,
        )
    except ValueError:
        X_tune_src_e, X_tune_tgt_e, X_tune_src_s, X_tune_tgt_s, y_tune_src, y_tune_tgt = train_test_split(
            X_all_emb, X_all_stats, y_all, test_size=0.3,
            random_state=config.RANDOM_SEED,
        )

    def objective(trial):
        # Phase 1 hyperparameters
        lr_base = trial.suggest_float("lr_base", 1e-4, 1e-2, log=True)
        lr_shift = trial.suggest_float("lr_shift", 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        # Phase 2 hyperparameters (BUG FIX G)
        lambda_edl_unl = trial.suggest_float("lambda_edl_unl", 0.1, 2.0, log=True)
        lambda_vac = trial.suggest_float("lambda_vac", 0.01, 0.5, log=True)
        sharpen_T = trial.suggest_float("sharpen_T", 0.3, 1.0)
        adapt_lr = trial.suggest_float("adapt_lr", 1e-5, 1e-3, log=True)

        # BUG FIX 2: Each Optuna trial must use a UNIQUE ID. Using the same
        # run_id for all trials caused every trial to overwrite the previous
        # trial's checkpoint (.pt) and epoch-log CSV with identical filenames,
        # silently discarding all intermediate results. The trial number makes
        # each filename distinct.
        trial_run_id = f"{run_id}_optuna_t{trial.number}"

        # Train Phase 1 on source subset
        model_p1, _ = train_disc_evipu_phase1(
            X_tune_src_e, X_tune_src_s, y_tune_src, n_classes, device, trial_run_id, model_id,
            epochs=30, patience=10, lr_base=lr_base, lr_shift=lr_shift,
            weight_decay=weight_decay, return_f1=True,
        )

        # Run Phase 2 adaptation with tuned hyperparameters
        model_p2 = adapt_evipu(
            model_p1, X_tune_src_e, X_tune_src_s, y_tune_src,
            X_tune_tgt_e, X_tune_tgt_s, n_classes, device,
            trial_run_id, model_id,
            epochs=10, lambda_edl_unl=lambda_edl_unl, lambda_vac=lambda_vac,
            lr=adapt_lr, sharpen_T=sharpen_T,
        )

        # Evaluate adapted model on target subset (still has labels for eval)
        model_p2.eval()
        ld = make_loader(X_tune_tgt_e, X_tune_tgt_s, y_tune_tgt, batch_size=256, shuffle=False)
        preds = []
        with torch.no_grad():
            for Xb_e, Xb_s, _ in ld:
                _, _, _, _, prob, _ = model_p2(Xb_e.to(device), Xb_s.to(device))
                preds.append(prob.argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        post_f1 = f1_score(y_tune_tgt, preds, average="macro", zero_division=0)
        return post_f1

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    log.info(f"      [Optuna] Best Params: {study.best_params} | Best Post-Adapt F1: {study.best_value:.4f}")
    return study.best_params


# ── CV Loop ───────────────────────────────────────────────────────────────────

def run_cv_fold(fold_name, X_tr_emb, X_tr_stats, y_tr, X_te_emb, X_te_stats, y_te,
                 n_classes, class_names, device, run_id, model_id, hyperparams=None):
    """Run one fold of Cross Validation for Phase 1 and Phase 2."""
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")

    scaler_emb = StandardScaler()
    X_tr_emb = scaler_emb.fit_transform(X_tr_emb)
    X_te_emb = scaler_emb.transform(X_te_emb)

    scaler_stats = StandardScaler()
    X_tr_stats = scaler_stats.fit_transform(X_tr_stats)
    X_te_stats = scaler_stats.transform(X_te_stats)

    # Phase 1 hyperparams
    lr_base = hyperparams["lr_base"] if hyperparams else 1e-3
    lr_shift = hyperparams["lr_shift"] if hyperparams else 1e-4
    weight_decay = hyperparams["weight_decay"] if hyperparams else 1e-4
    # Phase 2 hyperparams (BUG FIX G: now tunable via Optuna instead of hardcoded)
    adapt_lr = hyperparams.get("adapt_lr", 1e-4) if hyperparams else 1e-4
    lambda_edl_unl = hyperparams.get("lambda_edl_unl", 1.0) if hyperparams else 1.0
    lambda_vac = hyperparams.get("lambda_vac", 0.05) if hyperparams else 0.05
    sharpen_T = hyperparams.get("sharpen_T", 0.5) if hyperparams else 0.5

    metrics = ["accuracy", "f1_macro", "kappa"]
    pre_results = {m: [] for m in metrics}
    post_results = {m: [] for m in metrics}
    n_runs = 3

    for run in range(n_runs):
        set_seed(config.RANDOM_SEED + run)
        log.info(f"  -> Run {run+1}/{n_runs}: Phase 1 (DISC+EviPU on Source)...")

        model_pre = train_disc_evipu_phase1(X_tr_emb, X_tr_stats, y_tr, n_classes, device, 
                                             f"{run_id}_{fold_name}_run{run}", model_id,
                                             lr_base=lr_base, lr_shift=lr_shift, weight_decay=weight_decay)
        res_pre = evaluate_model(model_pre, X_te_emb, X_te_stats, y_te, device, class_names, f"{run_id}_{fold_name}_run{run}", model_id, prefix="preadapt")
        for m in metrics: pre_results[m].append(res_pre[m])

        # BUG FIX H: Reset seed before Phase 2 for independent reproducibility.
        # Previously, Phase 2's data shuffling depended on Phase 1's random
        # state consumption, making it non-reproducible across different
        # Phase 1 durations (e.g., early stopping at different epochs).
        set_seed(config.RANDOM_SEED + run + 1000)
        log.info(f"  -> Run {run+1}/{n_runs}: Phase 2 (EviPU adaptation on Target)...")
        # All target samples go into the unlabeled pool. No hard split. This is
        # the direct fix for BUG 2 in the nnPU script.
        model_post = adapt_evipu(model_pre, X_tr_emb, X_tr_stats, y_tr,
                                  X_te_emb, X_te_stats, n_classes, device,
                                  f"{run_id}_{fold_name}_run{run}", model_id,
                                  lr=adapt_lr, lambda_edl_unl=lambda_edl_unl,
                                  lambda_vac=lambda_vac, sharpen_T=sharpen_T)
        res_post = evaluate_model(model_post, X_te_emb, X_te_stats, y_te, device, class_names, f"{run_id}_{fold_name}_run{run}", model_id, prefix="postadapt")
        for m in metrics: post_results[m].append(res_post[m])

    avg_pre = {m: np.mean(v) for m, v in pre_results.items()}
    avg_post = {m: np.mean(v) for m, v in post_results.items()}

    log.info(f"     Pre-Adaptation (Zero-Shot) [Avg of 3] | Acc: {avg_pre['accuracy']:.4f}, F1: {avg_pre['f1_macro']:.4f}")
    log.info(f"     Post-Adaptation (EviPU)    [Avg of 3] | Acc: {avg_post['accuracy']:.4f}, F1: {avg_post['f1_macro']:.4f}")

    return {"Baseline": avg_pre, "DISC_EviPU": avg_post}


def print_master_table(agg_data, cv_type, model_id):
    """Print the final comparison table for the CV run.

    BUG FIX 7: Table previously omitted Kappa entirely. Checklist items 16 and
    18 require Kappa in the per-model summary. Added Kappa columns for both
    pre- and post-adaptation results.
    """
    log.info(f"\n### {cv_type.upper()} Domain Shift (DISC + EviPU)\n")
    log.info(f"| Foundation Model | Pre-Adapt Acc | Pre-Adapt F1 | Pre-Adapt Kappa | Post-Adapt Acc | Post-Adapt F1 | Post-Adapt Kappa | Delta Accuracy | 60% Threshold |")
    log.info(f"|---|---|---|---|---|---|---|---|---|")

    b_acc   = np.mean(agg_data["Baseline"]["Target_Acc"])
    b_f1    = np.mean(agg_data["Baseline"]["Target_F1"])
    b_kappa = np.mean(agg_data["Baseline"]["Target_Kappa"])
    d_acc   = np.mean(agg_data["DISC_EviPU"]["Target_Acc"])
    d_f1    = np.mean(agg_data["DISC_EviPU"]["Target_F1"])
    d_kappa = np.mean(agg_data["DISC_EviPU"]["Target_Kappa"])

    delta = d_acc - b_acc
    delta_str = f"+{delta*100:.2f}%" if delta > 0 else f"{delta*100:.2f}%"
    threshold = "Pass ✓" if d_acc >= DISCARD_THRESHOLD else "FAIL ✗"

    log.info(
        f"| **{model_id.upper()}** | {b_acc*100:.2f}% | {b_f1*100:.2f}% | {b_kappa:.4f} "
        f"| {d_acc*100:.2f}% | {d_f1*100:.2f}% | {d_kappa:.4f} "
        f"| {delta_str} | {threshold} |"
    )


def aggregate_results(fold_results):
    """Extract metrics from fold results to generate aggregations."""
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Baseline", "DISC_EviPU"]
    agg = {m: {met: [] for met in metrics} for m in methods}
    for fold in fold_results.values():
        for m in methods:
            agg[m]["Target_Acc"].append(fold[m]["accuracy"])
            agg[m]["Target_F1"].append(fold[m]["f1_macro"])
            agg[m]["Target_Kappa"].append(fold[m]["kappa"])
    return agg


def load_stats_filtered(model_id):
    """Load patch stats and optionally filter to only present classes."""
    tr_stats_raw = np.load(config.EMBEDDINGS_DIR / "train_patch_stats.npy")
    te_stats_raw = np.load(config.EMBEDDINGS_DIR / "test_patch_stats.npy")
    if config.FILTER_TO_PRESENT_CLASSES:
        cands_tr = [
            config.get_model_emb_dir(model_id) / f"{model_id}_train_labels_y.npy",
            config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_train_labels_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_train_y.npy",
            config.EMBEDDINGS_DIR / "train_labels_y.npy"
        ]
        cands_te = [
            config.get_model_emb_dir(model_id) / f"{model_id}_test_labels_y.npy",
            config.get_model_emb_dir(model_id) / f"{model_id}_test_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_test_labels_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_test_y.npy",
            config.EMBEDDINGS_DIR / "test_labels_y.npy"
        ]
        tr_path = next((p for p in cands_tr if p.exists()), cands_tr[0])
        te_path = next((p for p in cands_te if p.exists()), cands_te[0])
        
        y_tr_raw = np.load(tr_path)
        y_te_raw = np.load(te_path)
        present = np.array(sorted(config.PRESENT_CLASS_INDICES))
        tr_mask = np.isin(y_tr_raw, present)
        te_mask = np.isin(y_te_raw, present)
        return tr_stats_raw[:len(y_tr_raw)][tr_mask], te_stats_raw[:len(y_te_raw)][te_mask]
    return tr_stats_raw, te_stats_raw


def main():
    """Main execution loop for EVIPU experiments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["prithvi"])
    parser.add_argument("--global-tune", action="store_true")
    parser.add_argument("--n-trials", type=int, default=10)
    args = parser.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # BUG FIX 1: Create ALL output directories BEFORE setup_logging() is called.
    # setup_logging() opens a FileHandler pointing to config.LOGS_DIR. If that
    # directory does not exist yet, Python raises FileNotFoundError immediately.
    # LOGS_DIR must be created here, not after the log is opened.
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    config.EPOCH_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_JSON_DIR.mkdir(parents=True, exist_ok=True)

    log_file = setup_logging(run_id)
    set_seed(config.RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    log.info(f"Run ID: {run_id} | Log: {log_file}")

    master_results = {}

    for model_id in args.models:
        log.info(f"\n{'#'*80}\n## PROCESSING MODEL: {model_id.upper()}\n{'#'*80}")
        try:
            X_tr_emb, y_tr, X_te_emb, y_te, class_names = load_embeddings_filtered(model_id)
            X_tr_stats, X_te_stats = load_stats_filtered(model_id)

            X_all_emb = np.concatenate([X_tr_emb, X_te_emb], axis=0)
            X_all_stats = np.concatenate([X_tr_stats, X_te_stats], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            
            # Log all hyperparameters and dataset details
            log.info(f"Hyperparameters: epochs=50/20, batch_size=128/64, patience=15")
            log.info(f"Model: {model_id}, Device: {device}")
            log.info(f"Train samples: {len(X_tr_emb)}, Test samples: {len(X_te_emb)}")
            log.info(f"Number of classes: {n_classes}, Class names: {class_names}")

            years = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")
            if config.FILTER_TO_PRESENT_CLASSES:
                cands_tr = [
                    config.get_model_emb_dir(model_id) / f"{model_id}_train_labels_y.npy",
                    config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy",
                    config.EMBEDDINGS_DIR / f"{model_id}_train_labels_y.npy",
                    config.EMBEDDINGS_DIR / f"{model_id}_train_y.npy",
                    config.EMBEDDINGS_DIR / "train_labels_y.npy"
                ]
                cands_te = [
                    config.get_model_emb_dir(model_id) / f"{model_id}_test_labels_y.npy",
                    config.get_model_emb_dir(model_id) / f"{model_id}_test_y.npy",
                    config.EMBEDDINGS_DIR / f"{model_id}_test_labels_y.npy",
                    config.EMBEDDINGS_DIR / f"{model_id}_test_y.npy",
                    config.EMBEDDINGS_DIR / "test_labels_y.npy"
                ]
                tr_path = next((p for p in cands_tr if p.exists()), cands_tr[0])
                te_path = next((p for p in cands_te if p.exists()), cands_te[0])
                
                y_tr_raw = np.load(tr_path)
                y_te_raw = np.load(te_path)
                all_mask = np.concatenate([np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES), np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)], axis=0)
                if len(years) == len(all_mask):
                    years, patch_ids = years[all_mask], patch_ids[all_mask]

            min_len = min(len(X_all_emb), len(X_all_stats), len(y_all), len(years), len(patch_ids))
            X_all_emb, X_all_stats, y_all, years, patch_ids = (
                X_all_emb[:min_len], X_all_stats[:min_len], y_all[:min_len],
                years[:min_len], patch_ids[:min_len]
            )
        except Exception as e:
            log.error(f"Failed to load data for {model_id}. Error: {e}")
            continue

        best_hyperparams = None
        if args.global_tune:
            log.info(f"\n--- GLOBAL OPTUNA TUNING ({args.n_trials} trials) ---")
            # STRICT LEAK PREVENTION: Hold out 10% tuning set entirely from CV loops
            tune_idx = np.random.choice(len(X_all_emb), size=int(0.1 * len(X_all_emb)), replace=False)
            tune_mask = np.zeros(len(X_all_emb), dtype=bool)
            tune_mask[tune_idx] = True
            
            best_hyperparams = global_tune_evipu_hyperparams(
                X_all_emb[tune_mask], X_all_stats[tune_mask], y_all[tune_mask], 
                n_classes, device, run_id, model_id, n_trials=args.n_trials
            )
            
            # Remove the tuning set from full arrays to prevent leaking into CV folds
            X_all_emb = X_all_emb[~tune_mask]
            X_all_stats = X_all_stats[~tune_mask]
            y_all = y_all[~tune_mask]
            years = years[~tune_mask]
            patch_ids = patch_ids[~tune_mask]

        temporal_results = {}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        log.info(f"\n--- TEMPORAL CV: {len(unique_years)} years ---")
        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask = (years == test_year)
            if test_mask.sum() < 50: continue
            temporal_results[f"Year_{test_year}"] = run_cv_fold(
                f"Temporal_Year_{test_year}",
                X_all_emb[train_mask], X_all_stats[train_mask], y_all[train_mask],
                X_all_emb[test_mask], X_all_stats[test_mask], y_all[test_mask],
                n_classes, class_names, device, run_id, model_id, best_hyperparams
            )

        agg_temporal = aggregate_results(temporal_results)
        print_master_table(agg_temporal, "Temporal", model_id)

        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid_emb, X_valid_stats, y_valid, p_valid = (
            X_all_emb[valid_mask], X_all_stats[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        )

        log.info(f"\n--- SPATIAL CV: 5-fold GroupKFold ---")
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid_emb, y_valid, groups=p_valid)):
            spatial_results[f"Fold_{fold}"] = run_cv_fold(
                f"Spatial_Fold_{fold}",
                X_valid_emb[tr_idx], X_valid_stats[tr_idx], y_valid[tr_idx],
                X_valid_emb[te_idx], X_valid_stats[te_idx], y_valid[te_idx],
                n_classes, class_names, device, run_id, model_id, best_hyperparams
            )

        agg_spatial = aggregate_results(spatial_results)
        print_master_table(agg_spatial, "Spatial", model_id)

        master_results[model_id] = {"temporal_agg": agg_temporal, "spatial_agg": agg_spatial}

    out_json = config.RESULTS_JSON_DIR / f"evipu_{run_id}.json"
    with open(out_json, "w") as f:
        json.dump(master_results, f, indent=2)
    log.info(f"\nSaved full results to {out_json}")


if __name__ == "__main__":
    main()