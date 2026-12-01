#!/usr/bin/env python3
"""
21_openmatch_socr_cv.py
------------------------
Mega-Pipeline v3: DISC + OpenMatch (OVA) + SOCR + FreeMatch-style adaptive threshold

Keeps your existing 8-head One-vs-All architecture (that part of 19_disc_edl_nnpu_cv.py
was fine and is directly reusable). Replaces the nnPU adaptation phase with:

  1. Soft Open-set Consistency Regularization (SOCR): two stochastic "views" of
     each frozen target embedding are created via feature-level noise + dropout
     (a substitute for image augmentation, since we operate on frozen embeddings,
     not raw pixels). The OVA heads must agree on both views -> MSE penalty.
     This requires NO labels and NO pseudo-labels at all, so it cannot inject
     label noise the way hard pseudo-labeling can.

  2. FreeMatch-style Self-Adaptive Thresholding (SAT): instead of a fixed or
     median-split confidence cutoff (the bug in the nnPU script), we track an
     EMA of the model's own average confidence per class across the whole
     unlabeled stream. A sample only contributes a supervised (CE) term once
     its confidence clears its own class's adaptively-rising threshold. Early
     in training, when the model is unreliable, almost nothing passes -> almost
     no noise is injected. As the model improves, the threshold organically
     rises and more (increasingly correct) pseudo-labels are trusted.

  3. Entropy Minimization (L_em): encourages the model to make confident
     predictions on target-domain samples rather than hedging uniformly.
     Complements SOCR's consistency pressure with sharpening pressure.

Input: embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy,
       embeddings/train_patch_stats.npy, embeddings/test_patch_stats.npy
Output: results/results_json/openmatch_socr_{RUN_ID}.json,
        results/logs/21_openmatch_socr_{RUN_ID}.log,
        results/epoch_logs/epoch_log_openmatch_*.csv, results/plots/cm_*.png

Usage:
    cd crop_ml_experiments
    python scripts/21_openmatch_socr_cv.py --models prithvi dofa croma
    python scripts/21_openmatch_socr_cv.py --models prithvi --tune --n-trials 10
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
    """Load train/test embeddings and labels, filtering to present classes."""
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

    with open(_find_file(get_candidates("class_names.json"))) as f:
        class_names_all = json.load(f)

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
    log_file = config.LOGS_DIR / f"21_openmatch_socr_{run_id}.log"
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    log.addHandler(fh)


DISCARD_THRESHOLD = 0.60


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── DISC + Closed-Set Multi-Head Classifier ─────────────────────────────────
# NOTE: Despite the variable name "ova_heads", this is NOT the binary
# inlier/outlier OVA architecture from the OpenMatch paper. Each head outputs
# a single scalar (not a 2-way binary score), and they are concatenated and
# joint-softmaxed into a K-way multinomial — mathematically equivalent to
# nn.Linear(hidden_dim, K). This closed-set simplification is intentional:
# our task filters to present classes only (no outlier detection needed).
# The SOCR and entropy minimization losses are adapted accordingly.

class DISCOVAModel(nn.Module):
    def __init__(self, embed_dim, stats_dim, num_classes, hidden_dim=256, z_dim=64, dropout=0.3):
        super().__init__()
        self.num_classes = num_classes

        self.shift_encoder = nn.Sequential(nn.Linear(stats_dim, 64), nn.GELU(), nn.Linear(64, z_dim))
        half_z = z_dim // 2

        self.covariate_branch = nn.Sequential(nn.Linear(half_z, 128), nn.GELU(), nn.Linear(128, embed_dim * 2))
        nn.init.constant_(self.covariate_branch[-1].weight, 0)
        nn.init.constant_(self.covariate_branch[-1].bias[:embed_dim], 1.0)
        nn.init.constant_(self.covariate_branch[-1].bias[embed_dim:], 0.0)

        self.base_features = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.ova_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_classes)])

        self.label_branch = nn.Linear(half_z, num_classes)
        nn.init.constant_(self.label_branch.weight, 0)
        nn.init.constant_(self.label_branch.bias, 0)

    def forward(self, embedding, spectral_stats, feature_noise_std=0.0, feature_dropout_p=0.0):
        Z = self.shift_encoder(spectral_stats)
        Z_cov, Z_lab = torch.chunk(Z, 2, dim=1)
        film_params = self.covariate_branch(Z_cov)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        modulated = (gamma * embedding) + beta

        # Stochastic "view" generator for SOCR -- substitutes for image
        # augmentation since we only have frozen embeddings, not pixels.
        if feature_noise_std > 0:
            modulated = modulated + torch.randn_like(modulated) * feature_noise_std
        if feature_dropout_p > 0:
            modulated = F.dropout(modulated, p=feature_dropout_p, training=True)

        features = self.base_features(modulated)
        base_logits = torch.cat([head(features) for head in self.ova_heads], dim=1)
        delta = self.label_branch(Z_lab)
        final_logits = base_logits + delta
        probs = F.softmax(final_logits, dim=1)
        return final_logits, probs


# ── FreeMatch-style adaptive threshold tracker ───────────────────────────────

class AdaptiveThreshold:
    """Tracks a global EMA confidence and a per-class EMA confidence ratio,
    following FreeMatch's Self-Adaptive Thresholding (SAT). The effective
    per-class threshold = global_ema * (class_ema / max(class_ema)).
    Starts low (nothing trusted) and organically rises as the model improves."""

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


# ── Losses ────────────────────────────────────────────────────────────────────

def socr_loss(probs_weak, probs_strong):
    """Soft Open-set Consistency Regularization: squared distance between two
    stochastic views' predicted distributions. No labels required.
    Both views receive gradients (symmetric, per OpenMatch Eq. 3)."""
    return ((probs_weak - probs_strong) ** 2).sum(dim=1).mean()


def ova_ce_loss(logits, targets):
    return F.cross_entropy(logits, targets)


# ── Data / training scaffolding ──────────────────────────────────────────────

def make_loader(X_emb, X_stats, y=None, batch_size=128, shuffle=True):
    tensors = [torch.tensor(X_emb, dtype=torch.float32), torch.tensor(X_stats, dtype=torch.float32)]
    if y is not None:
        tensors.append(torch.tensor(y, dtype=torch.long))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def train_source_phase1(X_tr_emb, X_tr_stats, y_tr, n_classes, device, epochs=100, patience=20,
                         lr_base=1e-3, lr_shift=1e-4, weight_decay=1e-4,
                         run_id="", model_id="", return_f1=False):
    """Phase-1 source-domain training: DISC+OVA on labeled source embeddings + stats."""
    try:
        X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE,
            random_state=config.RANDOM_SEED, stratify=y_tr
        )
    except ValueError as e:
        # P23 fix: rare-class fold may have too few samples for stratify
        log.warning(f"      [STRATIFY FALLBACK] stratify=y_tr failed ({e}); "
                    f"falling back to non-stratified split.")
        X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE,
            random_state=config.RANDOM_SEED
        )
    model = DISCOVAModel(X_tr_emb.shape[1], X_tr_stats.shape[1], n_classes).to(device)

    shift_params = list(model.shift_encoder.parameters()) + list(model.covariate_branch.parameters()) + list(model.label_branch.parameters())
    base_params = list(model.base_features.parameters()) + list(model.ova_heads.parameters())
    opt = torch.optim.AdamW([
        {"params": shift_params, "lr": lr_shift},
        {"params": base_params, "lr": lr_base},
    ], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_ld = make_loader(X_train_emb, X_train_stats, y_train)
    va_ld = make_loader(X_val_emb, X_val_stats, y_val, shuffle=False)

    best_f1, best_state, no_imp = -1.0, None, 0
    start_time = time.time()
    epoch_logs = []  # Checklist #14

    for ep in range(1, epochs + 1):
        model.train()
        train_loss_sum, train_n = 0.0, 0
        for Xb_e, Xb_s, yb in tr_ld:
            opt.zero_grad()
            logits, _ = model(Xb_e.to(device), Xb_s.to(device))
            loss = ova_ce_loss(logits, yb.to(device))
            loss.backward()
            opt.step()
            train_loss_sum += loss.item() * len(yb)
            train_n += len(yb)
        sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for Xb_e, Xb_s, _ in va_ld:
                _, probs = model(Xb_e.to(device), Xb_s.to(device))
                preds.append(probs.argmax(1).cpu().numpy())
        val_f1 = f1_score(y_val, np.concatenate(preds), average="macro", zero_division=0)
        train_loss = train_loss_sum / max(train_n, 1)
        current_lr = sched.get_last_lr()[0]

        # Checklist #9: epoch-wise progress logging with train loss + val F1
        if ep % 10 == 0 or ep == epochs:
            log.info(f"      Epoch {ep}/{epochs} | Train Loss: {train_loss:.4f} "
                     f"| Val F1: {val_f1:.4f} | Best: {best_f1:.4f} "
                     f"| LR: {current_lr:.2e}")

        # Checklist #14: track epoch logs for CSV export
        epoch_logs.append({"epoch": ep, "train_loss": train_loss, "val_f1": val_f1, "lr": current_lr})

        if val_f1 > best_f1:
            best_f1, best_state, no_imp = val_f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
            if no_imp >= patience:
                log.info(f"      Early stopping at epoch {ep}")
                break

    log.info(f"      Phase 1 (source, OVA) completed in {time.time()-start_time:.1f}s")

    # Checklist #14: save epoch logs to CSV
    if run_id and model_id:
        pd.DataFrame(epoch_logs).to_csv(
            config.EPOCH_LOGS_DIR / f"epoch_log_openmatch_p1_{model_id}_{run_id}.csv", index=False)

    model.load_state_dict(best_state)
    if return_f1:
        return model, best_f1
    return model


def adapt_openmatch(model, X_pos_emb, X_pos_stats, y_pos, X_unl_emb, X_unl_stats, n_classes, device,
                     epochs=50, lambda_socr=1.0, lambda_pseudo=1.0, lambda_em=0.1, lr=1e-4,
                     run_id="", model_id=""):
    """Phase-2 OpenMatch adaptation: SOCR consistency + FreeMatch pseudo-labels on target.

    Bug fixes applied:
      BUG 1 FIX: SOCR is now SYMMETRIC — both views receive gradients (OpenMatch Eq. 3).
                 Previously probs_weak.detach() cut the weak branch's gradient, letting
                 pseudo-label predictions drift unconstrained.
      BUG 3 FIX: Weak-view pseudo-labels are now generated in EVAL mode (no dropout),
                 producing clean, deterministic predictions. Train-mode dropout in
                 base_features was making both views equally stochastic.
      BUG 4 FIX: patience_adapt raised from 10 to 25 — FiLM recalibration causes a
                 temporary source F1 dip before recovery. patience=10 killed adaptation
                 during the dip. patience=25 allows full temporal re-calibration.
      L_em ADDED: Entropy minimization on target predictions (OpenMatch Eq. 2 analogue).
                  Encourages confident target predictions, preventing uniform hedging.
    Also includes:
      - FiLM layers unfrozen at 0.1x LR for domain re-calibration
      - Label branch frozen to prevent pseudo-label corruption
      - Gradient clipping (max_norm=1.0) for stability
      - Dual-cycling dataloader to prevent catastrophic undersampling
      - Early stopping on source validation F1 (detect forgetting)
    """
    model = copy.deepcopy(model)
    model.train()

    # Freeze label_branch — pseudo-labels from target domain will
    # corrupt the source-learned label-shift delta.
    for p in model.label_branch.parameters():
        p.requires_grad = False

    # Unfreeze FiLM layers at reduced LR so they can re-calibrate
    # to target domain spectral statistics.
    film_params = list(model.shift_encoder.parameters()) + list(model.covariate_branch.parameters())
    base_params = list(model.base_features.parameters()) + list(model.ova_heads.parameters())
    opt = torch.optim.Adam([
        {"params": film_params, "lr": lr * 0.1},   # Slow FiLM adaptation
        {"params": base_params, "lr": lr},
    ], weight_decay=1e-5)

    thresholder = AdaptiveThreshold(n_classes, momentum=0.999, device=device)

    # Hold out 15% of source for early stopping (detect catastrophic forgetting)
    try:
        X_p_tr_e, X_p_va_e, X_p_tr_s, X_p_va_s, y_p_tr, y_p_va = train_test_split(
            X_pos_emb, X_pos_stats, y_pos, test_size=0.15,
            random_state=config.RANDOM_SEED, stratify=y_pos)
    except ValueError:
        X_p_tr_e, X_p_va_e, X_p_tr_s, X_p_va_s, y_p_tr, y_p_va = train_test_split(
            X_pos_emb, X_pos_stats, y_pos, test_size=0.15,
            random_state=config.RANDOM_SEED)

    pos_ld = make_loader(X_p_tr_e, X_p_tr_s, y_p_tr, batch_size=64, shuffle=True)
    unl_ld = make_loader(X_unl_emb, X_unl_stats, None, batch_size=64, shuffle=True)
    val_ld = make_loader(X_p_va_e, X_p_va_s, y_p_va, batch_size=256, shuffle=False)

    epoch_logs = []
    best_val_f1, best_state, no_imp = -1.0, None, 0
    # BUG 4 FIX: Raised from 10 to 25. FiLM recalibration causes a temporary
    # source F1 dip before recovery — patience=10 killed temporal adaptation
    # during this dip, before the model could recover.
    patience_adapt = 25

    for ep in range(1, epochs + 1):
        model.train()
        # Dual-cycling loop guarantees 100% of BOTH datasets are seen every epoch.
        n_batches = max(len(pos_ld), len(unl_ld))
        pos_iter = iter(pos_ld)
        unl_iter = iter(unl_ld)
        n_trusted, n_total = 0, 0
        ep_loss_labeled, ep_loss_socr, ep_loss_pseudo, ep_loss_em, ep_steps = 0.0, 0.0, 0.0, 0.0, 0

        for step in range(n_batches):
            # Cycle both loaders independently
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

            opt.zero_grad()

            # Labeled term: plain CE on source data.
            logits_p, _ = model(Xb_p_emb.to(device), Xb_p_stats.to(device))
            loss_labeled = ova_ce_loss(logits_p, yb_p.to(device))

            # ── BUG 3 FIX: Clean predictions for pseudo-labels ──────────────
            # Switch to eval mode so nn.Dropout(0.3) in base_features is OFF.
            # This produces clean, deterministic predictions for:
            #   (a) FreeMatch threshold updates
            #   (b) Pseudo-label targets
            # Without this, base_features dropout makes the "weak" view just
            # as stochastic as the "strong" view, defeating SOCR's purpose.
            Xb_u_emb, Xb_u_stats = Xb_u_emb.to(device), Xb_u_stats.to(device)
            model.eval()
            with torch.no_grad():
                _, probs_clean = model(Xb_u_emb, Xb_u_stats)
            model.train()
            # Note: model.train()/eval() only toggles self.training (dropout/BN).
            # It does NOT change requires_grad. label_branch freeze is preserved.

            # ── Two stochastic views for SOCR (train mode — dropout active) ──
            logits_weak, probs_weak = model(Xb_u_emb, Xb_u_stats, feature_noise_std=0.01, feature_dropout_p=0.0)
            logits_strong, probs_strong = model(Xb_u_emb, Xb_u_stats, feature_noise_std=0.1, feature_dropout_p=0.3)

            # ── BUG 1 FIX: Symmetric SOCR — both views get gradients ────────
            # Previously probs_weak.detach() made SOCR one-directional: only
            # strong was pulled toward a frozen weak target. The weak view
            # floated freely, causing pseudo-label quality to degrade.
            # OpenMatch Eq. 3 explicitly defines SOCR as symmetric.
            loss_socr = socr_loss(probs_weak, probs_strong)

            # ── FreeMatch trust gate — uses CLEAN predictions (BUG 3 FIX) ────
            with torch.no_grad():
                max_probs, max_idx = probs_clean.max(dim=1)
                thresholder.update(probs_clean)
                thresh = thresholder.per_sample_threshold(max_idx)
                trust_mask = max_probs >= thresh
            n_trusted += trust_mask.sum().item()
            n_total += trust_mask.numel()

            if trust_mask.any():
                loss_pseudo = F.cross_entropy(logits_strong[trust_mask], max_idx[trust_mask])
            else:
                loss_pseudo = torch.tensor(0.0, device=device)

            # ── L_em: GATED entropy minimization on target ────────────────
            # Encourages confident predictions on TRUSTED target samples only.
            # Ungated L_em on all samples risks majority-class collapse: under
            # severe temporal shift (near-random starting accuracy), the cheapest
            # way to satisfy L_em + symmetric SOCR is to predict the dominant
            # class for everything. Gating by trust_mask ensures entropy pressure
            # only applies to samples the model is already somewhat confident on.
            if trust_mask.any():
                probs_trusted = probs_weak[trust_mask]
                ent = -(probs_trusted * torch.log(probs_trusted.clamp(min=1e-8))).sum(dim=1).mean()
                loss_em = ent
            else:
                loss_em = torch.tensor(0.0, device=device)

            total = loss_labeled + lambda_socr * loss_socr + lambda_pseudo * loss_pseudo + lambda_em * loss_em
            total.backward()
            # Gradient clipping for training stability.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            ep_loss_labeled += loss_labeled.item()
            ep_loss_socr += loss_socr.item()
            ep_loss_pseudo += loss_pseudo.item()
            ep_loss_em += loss_em.item()
            ep_steps += 1

        # Early stopping: validate on source hold-out (detect forgetting)
        model.eval()
        with torch.no_grad():
            val_preds = []
            for Xb_e, Xb_s, _ in val_ld:
                _, probs = model(Xb_e.to(device), Xb_s.to(device))
                val_preds.append(probs.argmax(1).cpu().numpy())
            val_preds = np.concatenate(val_preds)
        val_f1 = f1_score(y_p_va, val_preds, average="macro", zero_division=0)
        val_acc = accuracy_score(y_p_va, val_preds)

        trust_rate = n_trusted / max(n_total, 1)
        if ep % 5 == 0 or ep == epochs:
            log.info(f"      [OpenMatch] Epoch {ep}/{epochs} | "
                     f"L_ce={ep_loss_labeled/max(ep_steps,1):.4f} "
                     f"L_socr={ep_loss_socr/max(ep_steps,1):.4f} "
                     f"L_pseudo={ep_loss_pseudo/max(ep_steps,1):.4f} "
                     f"L_em={ep_loss_em/max(ep_steps,1):.4f} | "
                     f"trust_rate={trust_rate:.3f} "
                     f"| global_ema={thresholder.global_ema.item():.3f} "
                     f"| SrcVal F1={val_f1:.4f}")

        # Checklist #14: epoch logs
        epoch_logs.append({
            "epoch": ep,
            "loss_labeled": ep_loss_labeled / max(ep_steps, 1),
            "loss_socr": ep_loss_socr / max(ep_steps, 1),
            "loss_pseudo": ep_loss_pseudo / max(ep_steps, 1),
            "loss_em": ep_loss_em / max(ep_steps, 1),
            "trust_rate": trust_rate,
            "src_val_f1": val_f1, "src_val_acc": val_acc,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience_adapt:
                log.info(f"      Phase 2 early stopping at epoch {ep} (source val F1 not improving)")
                break

    # Checklist #14: save epoch logs to CSV
    if run_id and model_id:
        pd.DataFrame(epoch_logs).to_csv(
            config.EPOCH_LOGS_DIR / f"epoch_log_openmatch_p2_{model_id}_{run_id}.csv", index=False)

    # Restore best state (highest source val F1 during adaptation)
    if best_state is not None:
        model.load_state_dict(best_state)

    return model


@torch.no_grad()
def evaluate_model(model, X_emb, X_stats, y, device):
    model.eval()
    ld = make_loader(X_emb, X_stats, y, batch_size=256, shuffle=False)
    preds = []
    for Xb_e, Xb_s, _ in ld:
        _, probs = model(Xb_e.to(device), Xb_s.to(device))
        preds.append(probs.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    return {
        "accuracy": accuracy_score(y, preds),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y, preds),
    }


# ── CV Loop (identical structure to 19/20 for direct ablation comparability) ─

def run_cv_fold(fold_name, X_tr_emb, X_tr_stats, y_tr, X_te_emb, X_te_stats, y_te,
                n_classes, device, run_id="", model_id="", hyperparams=None):
    """Run 3 independent seed trials for one temporal/spatial fold and return averaged metrics."""
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")
    log.info(f"  Train: {len(X_tr_emb)} samples | Test: {len(X_te_emb)} samples | Classes: {n_classes}")

    scaler_emb = StandardScaler()
    X_tr_emb = scaler_emb.fit_transform(X_tr_emb)
    X_te_emb = scaler_emb.transform(X_te_emb)
    scaler_stats = StandardScaler()
    X_tr_stats = scaler_stats.fit_transform(X_tr_stats)
    X_te_stats = scaler_stats.transform(X_te_stats)

    # Extract hyperparams from Optuna dict or fall back to defaults
    lr_base       = hyperparams.get("lr_base", 1e-3) if hyperparams else 1e-3
    lr_shift      = hyperparams.get("lr_shift", 1e-4) if hyperparams else 1e-4
    weight_decay  = hyperparams.get("weight_decay", 1e-4) if hyperparams else 1e-4
    adapt_lr      = hyperparams.get("adapt_lr", 1e-4) if hyperparams else 1e-4
    lambda_socr   = hyperparams.get("lambda_socr", 1.0) if hyperparams else 1.0
    lambda_pseudo = hyperparams.get("lambda_pseudo", 1.0) if hyperparams else 1.0
    lambda_em     = hyperparams.get("lambda_em", 0.1) if hyperparams else 0.1

    if hyperparams:
        log.info(f"  [Optuna] Using tuned hyperparams: lr_base={lr_base:.2e} lr_shift={lr_shift:.2e} "
                 f"wd={weight_decay:.2e} adapt_lr={adapt_lr:.2e} "
                 f"lambda_socr={lambda_socr:.3f} lambda_pseudo={lambda_pseudo:.3f} "
                 f"lambda_em={lambda_em:.3f}")

    metrics = ["accuracy", "f1_macro", "kappa"]
    pre_results  = {m: [] for m in metrics}
    post_results = {m: [] for m in metrics}
    n_runs = 3
    last_post_model = None  # keep for checkpoint saving

    for run in range(n_runs):
        set_seed(config.RANDOM_SEED + run)
        try:
            fold_run_id = f"{run_id}_{fold_name}_run{run}"

            log.info(f"  -> Run {run+1}/{n_runs}: Phase 1 (DISC+OVA on Source)...")
            model_pre = train_source_phase1(
                X_tr_emb, X_tr_stats, y_tr, n_classes, device,
                lr_base=lr_base, lr_shift=lr_shift, weight_decay=weight_decay,
                run_id=fold_run_id, model_id=model_id)
            res_pre = evaluate_model(model_pre, X_te_emb, X_te_stats, y_te, device)
            for m in metrics: pre_results[m].append(res_pre[m])

            # Reset seed before Phase 2 for independent reproducibility
            # (Phase 2's data shuffling should not depend on Phase 1's random
            # state consumption, e.g. early stopping at different epochs).
            set_seed(config.RANDOM_SEED + run + 1000)
            log.info(f"  -> Run {run+1}/{n_runs}: Phase 2 (OpenMatch SOCR + FreeMatch on Target)...")
            model_post = adapt_openmatch(
                model_pre, X_tr_emb, X_tr_stats, y_tr, X_te_emb, X_te_stats,
                n_classes, device, lr=adapt_lr, lambda_socr=lambda_socr,
                lambda_pseudo=lambda_pseudo, lambda_em=lambda_em,
                run_id=fold_run_id, model_id=model_id)
            res_post = evaluate_model(model_post, X_te_emb, X_te_stats, y_te, device)
            for m in metrics: post_results[m].append(res_post[m])
            last_post_model = model_post

        except Exception as e:
            log.error(f"     [RUN FAILED] {fold_name} run {run+1}/{n_runs}: {e}")
            import traceback; log.debug(traceback.format_exc())
            continue

    if not pre_results["accuracy"] or not post_results["accuracy"]:
        raise RuntimeError(f"All {n_runs} runs failed for fold {fold_name}.")

    avg_pre  = {m: np.mean(v) for m, v in pre_results.items()}
    avg_post = {m: np.mean(v) for m, v in post_results.items()}
    log.info(f"     Pre-Adaptation  [Avg of {len(pre_results['accuracy'])}] | "
             f"Acc: {avg_pre['accuracy']:.4f}, F1: {avg_pre['f1_macro']:.4f}")
    log.info(f"     Post-Adaptation [Avg of {len(post_results['accuracy'])}] | "
             f"Acc: {avg_post['accuracy']:.4f}, F1: {avg_post['f1_macro']:.4f}")

    # BUG 5 FIX: Checklist #12 — checkpoint path now includes run_id
    if last_post_model is not None:
        safe_fold = fold_name.replace(" ", "_")
        ckpt_path = config.CHECKPOINTS_DIR / f"openmatch_socr_{safe_fold}_{run_id}.pt"
        torch.save(last_post_model.state_dict(), ckpt_path)
        log.info(f"     Saved checkpoint: {ckpt_path.name}")

        # BUG 6 FIX: Checklist #17 — plot path now includes run_id
        last_post_model.eval()
        with torch.no_grad():
            preds = []
            ld = make_loader(X_te_emb, X_te_stats, y_te, batch_size=256, shuffle=False)
            for Xb_e, Xb_s, _ in ld:
                _, probs = last_post_model(Xb_e.to(device), Xb_s.to(device))
                preds.append(probs.argmax(1).cpu().numpy())
            preds = np.concatenate(preds)
            cm = confusion_matrix(y_te, preds)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
            plt.title(f"Confusion Matrix: {fold_name}")
            plot_path = config.PLOTS_DIR / f"cm_openmatch_{safe_fold}_{run_id}.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
            log.info(f"     Saved confusion matrix: {plot_path.name}")

    return {"Baseline": avg_pre, "DISC_OpenMatch": avg_post}


def print_master_table(agg_data, cv_type, model_id):
    log.info(f"\n### {cv_type.upper()} Domain Shift (DISC + OpenMatch SOCR)\n")
    log.info(f"| Foundation Model | Pre-Adapt Acc | Pre-Adapt F1 | Post-Adapt Acc | Post-Adapt F1 | Delta Accuracy | 60% Threshold |")
    log.info(f"|---|---|---|---|---|---|---|")
    b_acc, b_f1 = np.mean(agg_data["Baseline"]["Target_Acc"]), np.mean(agg_data["Baseline"]["Target_F1"])
    d_acc, d_f1 = np.mean(agg_data["DISC_OpenMatch"]["Target_Acc"]), np.mean(agg_data["DISC_OpenMatch"]["Target_F1"])
    delta = d_acc - b_acc
    delta_str = f"+{delta*100:.2f}%" if delta > 0 else f"{delta*100:.2f}%"
    threshold = "Pass" if d_acc >= DISCARD_THRESHOLD else "X Fail"
    log.info(f"| **{model_id.upper()}** | {b_acc*100:.2f}% | {b_f1*100:.2f}% | {d_acc*100:.2f}% | {d_f1*100:.2f}% | {delta_str} | {threshold} |")


def aggregate_results(fold_results):
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Baseline", "DISC_OpenMatch"]
    agg = {m: {met: [] for met in metrics} for m in methods}
    for fold in fold_results.values():
        for m in methods:
            agg[m]["Target_Acc"].append(fold[m]["accuracy"])
            agg[m]["Target_F1"].append(fold[m]["f1_macro"])
            agg[m]["Target_Kappa"].append(fold[m]["kappa"])
    return agg


def load_stats_filtered(model_id):
    """
    Load per-model-filtered patch spectral stats (train/test).

    Multi-candidate fallback + strict alignment checks (see daily_changes.md).
    """
    # Multi-candidate fallback for stats files (P24 fix)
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
            f"  Tried test:  {[str(p) for p in stats_te_cands]}\n"
            f"  Run 01b_extract_patch_stats.py first and confirm where it saves."
        )
    tr_stats_raw = np.load(stats_tr_path)
    te_stats_raw = np.load(stats_te_path)
    log.info(f"  [stats] Loaded train stats from {stats_tr_path.name} ({len(tr_stats_raw)} rows)")
    log.info(f"  [stats] Loaded test  stats from {stats_te_path.name} ({len(te_stats_raw)} rows)")

    if config.FILTER_TO_PRESENT_CLASSES:
        # Multi-candidate label fallback — no mkdir side-effect (plain path construction)
        cands_tr = [
            (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_train_labels_y.npy",
            (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_train_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_train_labels_y.npy",
            config.EMBEDDINGS_DIR / f"{model_id}_train_y.npy",
            config.EMBEDDINGS_DIR / "train_labels_y.npy"
        ]
        cands_te = [
            (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_test_labels_y.npy",
            (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_test_y.npy",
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

        # Strict alignment check — refuse to silently mask misaligned arrays
        if len(tr_stats_raw) != len(y_tr_raw):
            raise ValueError(
                f"[ALIGNMENT ERROR] {model_id}: train_patch_stats has {len(tr_stats_raw)} rows "
                f"but train labels has {len(y_tr_raw)} rows. These must come from the same "
                f"extraction run in the same order. Check 01b_extract_patch_stats.py output."
            )
        if len(te_stats_raw) != len(y_te_raw):
            raise ValueError(
                f"[ALIGNMENT ERROR] {model_id}: test_patch_stats has {len(te_stats_raw)} rows "
                f"but test labels has {len(y_te_raw)} rows."
            )

        present = np.array(sorted(config.PRESENT_CLASS_INDICES))
        tr_mask = np.isin(y_tr_raw, present)
        te_mask = np.isin(y_te_raw, present)
        return tr_stats_raw[tr_mask], te_stats_raw[te_mask]
    return tr_stats_raw, te_stats_raw


# ── Global Optuna Tuning ─────────────────────────────────────────────────────

def global_tune_openmatch_hyperparams(X_all_emb, X_all_stats, y_all, n_classes, device,
                                       run_id, model_id, n_trials=10):
    """Run Optuna on a source/target-like split to find best Phase 1 + Phase 2 hyperparams.

    Splits data 70/30 into source-like and target-like subsets, trains Phase 1
    on source, adapts Phase 2 on target, and optimizes post-adaptation F1.

    IMPORTANT: The caller must pass SOURCE-ONLY data to prevent test-year label
    leakage (BUG 2 FIX). The 70/30 split happens within the source pool.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log.info("      [Optuna] Starting global hyperparameter search for DISC+OpenMatch (Phase 1 + Phase 2)...")

    # Scale features BEFORE tuning so Optuna's learning-rate picks match
    # the scaled feature distribution that every real CV fold uses.
    scaler_emb = StandardScaler()
    scaler_stats = StandardScaler()
    X_all_emb = scaler_emb.fit_transform(X_all_emb)
    X_all_stats = scaler_stats.fit_transform(X_all_stats)

    try:
        X_tune_src_e, X_tune_tgt_e, X_tune_src_s, X_tune_tgt_s, y_tune_src, y_tune_tgt = train_test_split(
            X_all_emb, X_all_stats, y_all, test_size=0.3,
            random_state=config.RANDOM_SEED, stratify=y_all)
    except ValueError:
        X_tune_src_e, X_tune_tgt_e, X_tune_src_s, X_tune_tgt_s, y_tune_src, y_tune_tgt = train_test_split(
            X_all_emb, X_all_stats, y_all, test_size=0.3,
            random_state=config.RANDOM_SEED)

    def objective(trial):
        # Phase 1 hyperparameters
        lr_base = trial.suggest_float("lr_base", 1e-4, 1e-2, log=True)
        lr_shift = trial.suggest_float("lr_shift", 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        # Phase 2 hyperparameters
        adapt_lr = trial.suggest_float("adapt_lr", 1e-5, 1e-3, log=True)
        lambda_socr = trial.suggest_float("lambda_socr", 0.1, 5.0, log=True)
        lambda_pseudo = trial.suggest_float("lambda_pseudo", 0.1, 5.0, log=True)
        lambda_em = trial.suggest_float("lambda_em", 0.01, 0.5, log=True)

        trial_run_id = f"{run_id}_optuna_t{trial.number}"

        # Phase 1 on source subset (shorter epochs for speed)
        model_p1 = train_source_phase1(
            X_tune_src_e, X_tune_src_s, y_tune_src, n_classes, device,
            epochs=50, patience=15, lr_base=lr_base, lr_shift=lr_shift,
            weight_decay=weight_decay, run_id=trial_run_id, model_id=model_id)

        # Phase 2 adaptation (shorter epochs for speed)
        model_p2 = adapt_openmatch(
            model_p1, X_tune_src_e, X_tune_src_s, y_tune_src,
            X_tune_tgt_e, X_tune_tgt_s, n_classes, device,
            epochs=20, lambda_socr=lambda_socr, lambda_pseudo=lambda_pseudo,
            lambda_em=lambda_em, lr=adapt_lr, run_id=trial_run_id, model_id=model_id)

        # Evaluate adapted model on target subset (still has labels for eval)
        model_p2.eval()
        ld = make_loader(X_tune_tgt_e, X_tune_tgt_s, y_tune_tgt, batch_size=256, shuffle=False)
        preds = []
        with torch.no_grad():
            for Xb_e, Xb_s, _ in ld:
                _, probs = model_p2(Xb_e.to(device), Xb_s.to(device))
                preds.append(probs.argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        post_f1 = f1_score(y_tune_tgt, preds, average="macro", zero_division=0)
        return post_f1

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    log.info(f"      [Optuna] Best Params: {study.best_params} | Best Post-Adapt F1: {study.best_value:.4f}")
    return study.best_params


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", 
                        default=list(config.MODELS_CONFIG.keys()))
    parser.add_argument("--tune", action="store_true",
                        help="Run global Optuna hyperparameter tuning before CV")
    parser.add_argument("--n-trials", type=int, default=10,
                        help="Number of Optuna trials (only used with --tune)")
    args = parser.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(run_id)
    set_seed(config.RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Run ID: {run_id} | Device: {device}")
    log.info(f"Models: {args.models}")
    # Checklist #6: log all hyperparameters at the start
    log.info(f"Phase-1 defaults: epochs=100, patience=20, lr_base=1e-3, lr_shift=1e-4, weight_decay=1e-4")
    log.info(f"Phase-2 defaults: epochs=50, lambda_socr=1.0, lambda_pseudo=1.0, lambda_em=0.1, lr=1e-4, weight_decay=1e-5")
    log.info(f"n_runs_per_fold=3 | DISCARD_THRESHOLD={DISCARD_THRESHOLD} | tune={args.tune}")

    t_run_start = time.time()
    master_results = {}

    for model_id in args.models:
        log.info(f"\n{'#'*80}\n## PROCESSING MODEL: {model_id.upper()}\n{'#'*80}")
        try:
            X_tr_emb, y_tr, X_te_emb, y_te, class_names = load_embeddings_filtered(model_id)
            X_tr_stats, X_te_stats = load_stats_filtered(model_id)
            X_all_emb   = np.concatenate([X_tr_emb,   X_te_emb],   axis=0)
            X_all_stats = np.concatenate([X_tr_stats, X_te_stats], axis=0)
            y_all       = np.concatenate([y_tr, y_te],             axis=0)
            n_classes   = len(class_names)
            log.info(f"  Train: {len(X_tr_emb)} | Test: {len(X_te_emb)} | Classes: {n_classes} {class_names}")

            # Metadata: multi-candidate fallback (no get_model_emb_dir mkdir side-effect)
            year_cands = [
                (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_metadata_years.npy",
                (config.EMBEDDINGS_DIR / model_id) / "metadata_years.npy",
                config.EMBEDDINGS_DIR / "metadata_years.npy",
            ]
            patch_cands = [
                (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_metadata_patch_ids.npy",
                (config.EMBEDDINGS_DIR / model_id) / "metadata_patch_ids.npy",
                config.EMBEDDINGS_DIR / "metadata_patch_ids.npy",
            ]
            year_path  = next((p for p in year_cands  if p.exists()), None)
            patch_path = next((p for p in patch_cands if p.exists()), None)
            if year_path is None or patch_path is None:
                raise FileNotFoundError(
                    f"metadata_years.npy / metadata_patch_ids.npy not found for '{model_id}'. "
                    f"Tried: {[str(p) for p in year_cands + patch_cands]}"
                )
            years     = np.load(year_path)
            patch_ids = np.load(patch_path)
            log.info(f"  Metadata: {year_path.name}, {patch_path.name}")

            if config.FILTER_TO_PRESENT_CLASSES:
                cands_tr = [
                    (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_train_labels_y.npy",
                    (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_train_y.npy",
                    config.EMBEDDINGS_DIR / f"{model_id}_train_labels_y.npy",
                    config.EMBEDDINGS_DIR / f"{model_id}_train_y.npy",
                    config.EMBEDDINGS_DIR / "train_labels_y.npy"
                ]
                cands_te = [
                    (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_test_labels_y.npy",
                    (config.EMBEDDINGS_DIR / model_id) / f"{model_id}_test_y.npy",
                    config.EMBEDDINGS_DIR / f"{model_id}_test_labels_y.npy",
                    config.EMBEDDINGS_DIR / f"{model_id}_test_y.npy",
                    config.EMBEDDINGS_DIR / "test_labels_y.npy"
                ]
                tr_path = next((p for p in cands_tr if p.exists()), None)
                te_path = next((p for p in cands_te if p.exists()), None)
                if tr_path is None or te_path is None:
                    raise FileNotFoundError(f"Label files not found for '{model_id}'.")
                y_tr_raw = np.load(tr_path)
                y_te_raw = np.load(te_path)
                all_mask = np.concatenate([
                    np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES),
                    np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)
                ], axis=0)
                if len(years) == len(all_mask):
                    years, patch_ids = years[all_mask], patch_ids[all_mask]
                else:
                    log.warning(f"  len(years)={len(years)} != len(all_mask)={len(all_mask)}; "
                                f"skipping present-class mask on years/patch_ids.")

            # Strict alignment check: refuse blind truncation (see daily_changes.md 2026-06-30 bug)
            lens = {
                "X_all_emb": len(X_all_emb), "X_all_stats": len(X_all_stats),
                "y_all": len(y_all), "years": len(years), "patch_ids": len(patch_ids),
            }
            if len(set(lens.values())) != 1:
                log.error(
                    f"[ALIGNMENT ERROR] {model_id}: length mismatch — {lens}. "
                    f"Refusing blind truncation (would silently pair embeddings with wrong "
                    f"year/location). Check extraction pipeline for this model."
                )
                continue

        except Exception as e:
            log.error(f"Failed to load data for {model_id}. Error: {e}")
            import traceback; log.debug(traceback.format_exc())
            continue

        # ── Global Optuna Tuning (if --tune) ─────────────────────────────────
        best_hyperparams = None
        if args.tune:
            log.info(f"\n--- GLOBAL OPTUNA TUNING ({args.n_trials} trials) ---")
            # BUG 2 FIX: Use SOURCE-ONLY data for Optuna to prevent test-year
            # label leakage. Previously X_all_emb (train+test merged) was passed,
            # meaning Optuna's target subset contained labeled test-year samples —
            # hyperparameters were optimistically tuned against the very distribution
            # we're trying to generalize to. Now Optuna sees only training data.
            best_hyperparams = global_tune_openmatch_hyperparams(
                X_tr_emb, X_tr_stats, y_tr, n_classes, device,
                run_id, model_id, n_trials=args.n_trials
            )

        # ── Temporal CV: Leave-One-Year-Out ──────────────────────────────────
        temporal_results = {}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        log.info(f"\n--- TEMPORAL CV: {len(unique_years)} years ---")
        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask  = (years == test_year)
            if test_mask.sum() < 50:
                continue
            # Checklist #27: fold-level fault isolation
            try:
                temporal_results[f"Year_{test_year}"] = run_cv_fold(
                    f"Temporal_Year_{test_year}",
                    X_all_emb[train_mask], X_all_stats[train_mask], y_all[train_mask],
                    X_all_emb[test_mask],  X_all_stats[test_mask],  y_all[test_mask],
                    n_classes, device, run_id=run_id, model_id=model_id,
                    hyperparams=best_hyperparams
                )
            except Exception as e:
                log.error(f"  [FOLD FAILED] Temporal_Year_{test_year} for {model_id}: {e}")
                import traceback; log.debug(traceback.format_exc())

        if temporal_results:
            agg_temporal = aggregate_results(temporal_results)
            print_master_table(agg_temporal, "Temporal", model_id)
        else:
            agg_temporal = None
            log.warning(f"  No successful temporal folds for {model_id}.")

        # ── Spatial CV: 5-fold GroupKFold ─────────────────────────────────────
        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid_emb, X_valid_stats, y_valid, p_valid = (
            X_all_emb[valid_mask], X_all_stats[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        )
        log.info(f"\n--- SPATIAL CV: 5-fold GroupKFold ---")
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid_emb, y_valid, groups=p_valid)):
            try:
                spatial_results[f"Fold_{fold}"] = run_cv_fold(
                    f"Spatial_Fold_{fold}",
                    X_valid_emb[tr_idx], X_valid_stats[tr_idx], y_valid[tr_idx],
                    X_valid_emb[te_idx], X_valid_stats[te_idx], y_valid[te_idx],
                    n_classes, device, run_id=run_id, model_id=model_id,
                    hyperparams=best_hyperparams
                )
            except Exception as e:
                log.error(f"  [FOLD FAILED] Spatial_Fold_{fold} for {model_id}: {e}")
                import traceback; log.debug(traceback.format_exc())

        if spatial_results:
            agg_spatial = aggregate_results(spatial_results)
            print_master_table(agg_spatial, "Spatial", model_id)
        else:
            agg_spatial = None
            log.warning(f"  No successful spatial folds for {model_id}.")

        master_results[model_id] = {"temporal_agg": agg_temporal, "spatial_agg": agg_spatial}

        # Checklist #13: incremental save after every model (crash on model N won't lose N-1)
        partial_path = config.RESULTS_JSON_DIR / f"openmatch_socr_{run_id}_partial.json"
        with open(partial_path, "w") as f:
            json.dump(master_results, f, indent=2)
        log.info(f"  [CHECKPOINT] Partial results saved: {partial_path.name}")

    # Checklist #13: final combined save
    out_json = config.RESULTS_JSON_DIR / f"openmatch_socr_{run_id}.json"
    with open(out_json, "w") as f:
        json.dump(master_results, f, indent=2)

    # Checklist #11: total elapsed time
    elapsed = time.time() - t_run_start
    log.info(f"\nSaved full results to {out_json}")
    log.info(f"[DONE] Total run time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Checklist #18: master summary table across all models
    log.info("\n### MASTER SUMMARY ###")
    log.info(f"| Model | Pre-Adapt Temporal | Post-Adapt Temporal | Post-Adapt Spatial | Pass/Fail |")
    log.info(f"|-------|-------------------|---------------------|-------------------|-----------|")
    for mid, res in master_results.items():
        if res["temporal_agg"] and res["spatial_agg"]:
            t_pre  = np.mean(res["temporal_agg"]["Baseline"]["Target_Acc"])
            t_post = np.mean(res["temporal_agg"]["DISC_OpenMatch"]["Target_Acc"])
            s_post = np.mean(res["spatial_agg"]["DISC_OpenMatch"]["Target_Acc"])
            flag   = "Pass" if t_post >= DISCARD_THRESHOLD else "Fail"
            log.info(f"| {mid:<12} | {t_pre*100:.2f}% | {t_post*100:.2f}% | {s_post*100:.2f}% | {flag} |")


if __name__ == "__main__":
    main()