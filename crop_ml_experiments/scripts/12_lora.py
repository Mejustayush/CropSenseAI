#!/usr/bin/env python3
"""
12_lora.py
------------------
*** THIS FILE IS STANDARD LoRA — NOT Fisher LoRA ***

[IMPORTANT NOTE - 2026-08-01]:
Despite the filename containing "fisher", the method labelled "FisherLoRA" in
this script is mathematically STANDARD LoRA. The Fisher EWC penalty evaluates
to 0.0 because:
  1. Base weights are frozen (requires_grad=False) → EWC on base has no effect
  2. LoRA adapters are reset (reset_lora=True) → excluded from EWC
  3. Result: zero EWC penalty → identical to standard LoRA fine-tuning

The strong results from this script come from Standard LoRA's inherent
low-rank constraint, NOT from Fisher regularization.

For TRUE Fisher LoRA (base weights protected by EWC + LoRA free to adapt),
see: 13_fisher_lora_grid_cv.py (fixed 2026-08-01).

This file is NOT renamed because 9+ other scripts import from it as a
shared utility library (load_embeddings_filtered, evaluate, make_loader,
compute_fisher_diagonal, train_source, finetune).

Architecture:
  ProjectionMLP with LoRA:
    x -> [W_base + A @ B] x + bias -> BN -> ReLU -> Dropout -> W_head -> logits
  where W_base is frozen, A (in_dim, r) and B (r, hidden_dim) are learned.

Training pipeline:
  Phase 1: Pre-train full model on source (2020-2023). Save weights as theta*.
  Phase 2: Compute diagonal FIM (kept for API compatibility with other scripts).
  Phase 3: Few-shot fine-tune on target with:
    - Frozen: No fine-tuning (source model applied directly to 2024)
    - NaiveFT: Fine-tune all weights, no EWC
    - "FisherLoRA" (actually Standard LoRA): Freeze base, train LoRA only, EWC=0

Reported: Model | Frozen | NaiveFT | FisherLoRA (at k=5, 10, 20 shots)

Usage:
    cd crop_ml_experiments
    python scripts/12_lora.py
    python scripts/12_lora.py --models dofa croma
    python scripts/12_lora.py --models prithvi --shots 5 10 20 --lambda-ewc 500
"""
from __future__ import annotations
import sys, os, json, time, copy, logging, argparse
from pathlib import Path

import numpy as np
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config


log = logging.getLogger(__name__)

# ── 60% accuracy threshold (advisor requirement) ─────────────────────────────
DISCARD_THRESHOLD = 0.60


# ── Data loading ──────────────────────────────────────────────────────────────

def _find_file(candidates):
    for p in candidates:
        if p and Path(p).exists():
            return Path(p)
    raise FileNotFoundError("Could not find file in any of:\n" + "\n".join(f"  - {p}" for p in candidates if p))

def load_embeddings_filtered(model_id: str):
    # Search paths: The configured EMBEDDINGS_DIR (local)
    local_emb = config.EMBEDDINGS_DIR
    local_mdl = local_emb / model_id
    
    def get_candidates(filename_no_prefix, is_label=False):
        cands = []
        filename_prefix = f"{model_id}_{filename_no_prefix}"
        
        # 1. model subdir with prefix (v5)
        cands.append(local_mdl / filename_prefix)
        # 2. model subdir without prefix (v4.1)
        cands.append(local_mdl / filename_no_prefix)
        # 3. root with prefix (v4-style X)
        cands.append(local_emb / filename_prefix)
        # 4. root without prefix (v4 labels)
        cands.append(local_emb / filename_no_prefix)
        
        return cands

    X_tr_raw = np.load(_find_file(get_candidates("train_X.npy")))
    X_te_raw = np.load(_find_file(get_candidates("test_X.npy")))
    
    y_tr_raw = np.load(_find_file(get_candidates("train_labels_y.npy", True)))
    y_te_raw = np.load(_find_file(get_candidates("test_labels_y.npy", True)))
    
    with open(_find_file(get_candidates("class_names.json"))) as f:
        class_names_all = json.load(f)

    X_tr_raw = X_tr_raw[:len(y_tr_raw)]
    X_te_raw = X_te_raw[:len(y_te_raw)]

    if config.FILTER_TO_PRESENT_CLASSES:
        present = np.array(sorted(config.PRESENT_CLASS_INDICES))
        old2new = {int(o): n for n, o in enumerate(present)}
        tr_mask = np.isin(y_tr_raw, present)
        te_mask = np.isin(y_te_raw, present)
        X_tr = X_tr_raw[tr_mask]
        y_tr = np.array([old2new[l] for l in y_tr_raw[tr_mask]])
        X_te = X_te_raw[te_mask]
        y_te = np.array([old2new[l] for l in y_te_raw[te_mask]])
        class_names = [class_names_all[i] for i in present]
    else:
        X_tr, y_tr, X_te, y_te = X_tr_raw, y_tr_raw, X_te_raw, y_te_raw
        class_names = class_names_all

    return X_tr, y_tr, X_te, y_te, class_names


# ── LoRA Linear Layer ─────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """
    Linear layer with Low-Rank Adapter (LoRA).

    Forward: y = (W_base + scaling * A @ B) @ x + bias
    During adaptation:
      - W_base and bias are FROZEN
      - Only A and B are updated
      - scaling = lora_alpha / r controls the magnitude of the adaptation
    """
    def __init__(self, in_features: int, out_features: int,
                 r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

        # LoRA components
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r

        # A is initialized from normal distribution, B is zero-initialized
        # so LoRA contribution starts at zero (delta_W = A @ B = 0)
        self.lora_A = nn.Parameter(torch.zeros(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        base_out = self.linear(x)
        lora_out = (x @ self.lora_A @ self.lora_B) * self.scaling
        return base_out + lora_out

    def freeze_base(self):
        """Freeze the base linear weights, keep LoRA trainable."""
        self.linear.weight.requires_grad = False
        self.linear.bias.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze everything (for pre-training phase)."""
        self.linear.weight.requires_grad = True
        self.linear.bias.requires_grad = True


# ── LoRA MLP ──────────────────────────────────────────────────────────────────

class LoRAMLP(nn.Module):
    """Classification MLP with LoRA adapters in both projection and head layers."""
    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int,
                 dropout: float = 0.3, lora_r: int = 8):
        super().__init__()
        self.proj = LoRALinear(input_dim, hidden_dim, r=lora_r)
        self.ln   = nn.LayerNorm(hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = LoRALinear(hidden_dim, n_classes, r=min(lora_r, n_classes))

    def forward(self, x):
        z = self.proj(x)
        z_act = self.act(self.ln(z))
        z_drop = self.drop(z_act)
        return self.head(z_drop)

    def freeze_base_for_lora(self):
        """Freeze base weights, keep LoRA + LN trainable."""
        self.proj.freeze_base()
        self.head.freeze_base()
        # Keep LN trainable (it needs to adapt to new domain stats)

    def unfreeze_all(self):
        self.proj.unfreeze_all()
        self.head.unfreeze_all()


# ── Training helpers ──────────────────────────────────────────────────────────

def make_loader(X, y, batch_size=128, shuffle=True):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_source(X_tr, y_tr, n_classes, device, lora_r=8, epochs=100, patience=20, silent=False):
    """Phase 1: Train full LoRAMLP on source data (all weights unfrozen)."""
    # 80/20 split to match baseline config
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr,
    )
    model = LoRAMLP(X_tr.shape[1], 256, n_classes, lora_r=lora_r).to(device)
    model.unfreeze_all()

    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss()

    tr_ld = make_loader(X_train, y_train)
    va_ld = make_loader(X_val, y_val, shuffle=False)

    best_f1, best_state, no_imp = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        batches = 0
        for Xb, yb in tr_ld:
            opt.zero_grad()
            loss = crit(model(Xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            batches += 1
        sched.step()
        ep_loss /= max(1, batches)

        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(Xb.to(device)).argmax(1)
                               for Xb, _ in va_ld]).cpu().numpy()
        val_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, preds)

        if not silent and (ep % 10 == 0 or ep == 1 or ep == epochs):
            log.info(f"    [Source] ep {ep:03d}/{epochs:03d} | loss={ep_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            if not silent:
                log.info(f"    [Source] Early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    if not silent:
        log.info(f"    [Source] Best val F1: {best_f1:.4f}")
    return model, X_val, y_val


# ── Fisher Information ────────────────────────────────────────────────────────

def compute_fisher_diagonal(model, X_src, y_src, device, n_samples=500):
    """Phase 2: Estimate diagonal FIM via Monte Carlo gradient samples."""
    model.eval()
    model.to(device)

    rng = np.random.default_rng(config.RANDOM_SEED)
    idx = rng.choice(len(X_src), min(n_samples, len(X_src)), replace=False)
    X_sub, y_sub = X_src[idx], y_src[idx]

    fisher = {n: torch.zeros_like(p)
              for n, p in model.named_parameters() if p.requires_grad}
    ld = make_loader(X_sub, y_sub, batch_size=64, shuffle=False)

    total = 0
    for Xb, yb in ld:
        Xb, yb = Xb.to(device), yb.to(device)
        logits = model(Xb)
        log_prob = F.log_softmax(logits, dim=1)
        log_liks = log_prob.gather(1, yb.unsqueeze(1)).squeeze(1)
        for ll in log_liks:
            model.zero_grad()
            ll.backward(retain_graph=True)
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data.pow(2)
            total += 1

    for n in fisher:
        fisher[n] /= total

    model.zero_grad()
    log.info(f"    Fisher diagonal computed on {total} samples")

    # Top-5 parameter Fisher norms
    norms = {n: float(f.norm()) for n, f in fisher.items()}
    for k in sorted(norms, key=norms.get, reverse=True)[:5]:
        log.info(f"      {k}: ||F||={norms[k]:.4f}")

    return fisher


# ── Fine-tuning with optional EWC ─────────────────────────────────────────────

def finetune(
    model_init, fisher, X_ft, y_ft, X_eval, y_eval,
    n_classes, device, lambda_ewc=0.0, freeze_base=False,
    epochs=50, lr=5e-4, label="", silent=False, reset_lora=False,
    epoch_log_tag=None
):
    """
    Fine-tune a copy of model_init on (X_ft, y_ft).

    fisher=None -> NaiveFT (no regularization)
    fisher + lambda_ewc > 0 -> FisherLoRA (EWC penalty on unfrozen base params)
    freeze_base=True -> only LoRA weights + LN are updated
    reset_lora=True -> re-initialize LoRA A/B before adaptation so adapters
        start fresh and are not penalized by EWC (correct Fisher-LoRA semantics:
        Fisher identifies critical params to freeze; LoRA provides fresh adaptation
        capacity and should not be EWC-penalized)
    """
    model = copy.deepcopy(model_init).to(device)

    if freeze_base:
        model.freeze_base_for_lora()

    # reset_lora works independently of freeze_base so callers can
    # combine EWC-on-base (freeze_base=False) with fresh adapters.
    if reset_lora:
        for mod in model.modules():
            if isinstance(mod, LoRALinear):
                nn.init.normal_(mod.lora_A, std=0.02)
                nn.init.zeros_(mod.lora_B)

    ref_params = {n: p.data.clone() for n, p in model.named_parameters()}

    # EWC target selection:
    #   reset_lora=True → exclude LoRA and LN from EWC; only base weights
    #                     get the Fisher penalty (if they are trainable).
    #   reset_lora=False → all params in the Fisher dict get EWC.
    # Combined with freeze_base:
    #   freeze_base=True  + reset_lora=True  → EWC=0 (Standard LoRA)  [script 12]
    #   freeze_base=False + reset_lora=True  → EWC on base (Fisher LoRA) [script 13]
    #   freeze_base=False + reset_lora=False → EWC on all (aggressive)   [not used]
    ewc_names = set()
    if fisher is not None and lambda_ewc > 0:
        if reset_lora:
            # Exclude LoRA and LN — only base weights get EWC protection
            ewc_names = {n for n, p in model.named_parameters()
                         if p.requires_grad and n in fisher
                         and 'lora' not in n.lower() and 'ln.' not in n.lower()}
        else:
            ewc_names = set(fisher.keys())

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt  = torch.optim.Adam(trainable, lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    tr_ld = make_loader(X_ft, y_ft, batch_size=min(32, len(X_ft)))
    va_ld = make_loader(X_eval, y_eval, batch_size=256, shuffle=False)

    epoch_logs = []
    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        batches = 0
        for Xb, yb in tr_ld:
            Xb, yb = Xb.to(device), yb.to(device)
            loss = crit(model(Xb), yb)

            # EWC penalty
            if fisher is not None and lambda_ewc > 0 and ewc_names:
                ewc = torch.tensor(0.0, device=device)
                for n, p in model.named_parameters():
                    if p.requires_grad and n in ewc_names and n in ref_params:
                        ewc = ewc + (fisher[n].to(device) * (p - ref_params[n].to(device)).pow(2)).sum()
                loss = loss + (lambda_ewc / 2.0) * ewc

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            batches += 1
        sched.step()
        ep_loss /= max(1, batches)

        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(Xb.to(device)).argmax(1)
                               for Xb, _ in va_ld]).cpu().numpy()
        acc = accuracy_score(y_eval, preds)
        f1 = f1_score(y_eval, preds, average="macro", zero_division=0)
        
        # Only log every 10 epochs or first/last to avoid massive logs if requested, 
        # but user specifically asked for ALL 50 epochs
        if not silent and (ep % 10 == 0 or ep == 1 or ep == epochs):
            log.info(f"      [{label}] ep {ep:03d}/{epochs:03d} | loss={ep_loss:.4f} | val_acc={acc:.4f} | val_f1={f1:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            
        if epoch_log_tag:
            epoch_logs.append({
                "epoch": ep,
                "train_loss": round(ep_loss, 4),
                "val_acc": round(acc, 4),
                "val_f1": round(f1, 4),
                "lr": opt.param_groups[0]['lr']
            })

    if epoch_log_tag:
        import pandas as pd
        pd.DataFrame(epoch_logs).to_csv(
            config.EPOCH_LOGS_DIR / f"epoch_log_{epoch_log_tag}.csv", index=False
        )

    model.load_state_dict(best_state)
    if not silent:
        log.info(f"      [{label}] final selected best val acc: {best_acc:.4f}")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, X, y, device):
    model.eval()
    ld = make_loader(X, y, batch_size=256, shuffle=False)
    pred = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in ld]).cpu().numpy()
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "f1_macro": round(f1_score(y, pred, average="macro", zero_division=0), 4),
        "kappa":    round(cohen_kappa_score(y, pred), 4),
        "y_true": y,
        "y_pred": pred
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_shot_comparison(shot_results, model_id, exp_suffix=""):
    shots   = sorted(shot_results.keys())
    methods = ["Frozen", "NaiveFT", "FisherLoRA"]
    colors  = ["steelblue", "coral", "forestgreen"]
    x = np.arange(len(shots))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for i, (method, color) in enumerate(zip(methods, colors)):
        acc_vals = [shot_results[s].get(method, {}).get("accuracy", 0) for s in shots]
        f1_vals  = [shot_results[s].get(method, {}).get("f1_macro", 0) for s in shots]
        offset = (i - 1) * w
        b1 = ax1.bar(x + offset, acc_vals, w, label=method, color=color, alpha=0.85)
        b2 = ax2.bar(x + offset, f1_vals,  w, label=method, color=color, alpha=0.85)
        for bar, v in zip(b1, acc_vals):
            ax1.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}",
                     ha="center", fontsize=7)
        for bar, v in zip(b2, f1_vals):
            ax2.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}",
                     ha="center", fontsize=7)

    for ax, metric in [(ax1, "Accuracy"), (ax2, "Macro-F1")]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}-shot" for s in shots])
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1)
        ax.set_title(f"[{model_id.upper()}] {metric} on 2024 Test")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle(f"Fisher-LoRA Adaptation: {model_id.upper()}", fontsize=12)
    plt.tight_layout()
    out = config.PLOTS_DIR / f"fisher_lora_{model_id}{exp_suffix}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"  Plot saved: {out}")


# ── Per-model pipeline ────────────────────────────────────────────────────────

def run_for_model(model_id, shots, lambda_ewc, n_runs, lora_r, do_tune, exp_suffix=""):
    log.info(f"\n{'='*60}")
    log.info(f"Fisher-LoRA Adaptation -- {model_id.upper()}")
    log.info(f"  shots={shots} | lambda_ewc={lambda_ewc} | lora_r={lora_r}")
    log.info(f"{'='*60}")

    X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
    n_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    # Phase 1: Pre-train on source
    log.info("  Phase 1: Pre-training on source (2020-2023)...")
    source_model, X_val_src, y_val_src = train_source(X_tr_sc, y_tr, n_classes, device, lora_r=lora_r)
    ckpt = config.CHECKPOINTS_DIR / "baseline" / f"FisherLoRA_source_{model_id}.pt"
    torch.save(source_model.state_dict(), ckpt)

    frozen_result = evaluate(source_model, X_te_sc, y_te, device)
    log.info(f"  Frozen (no FT): Acc={frozen_result['accuracy']:.4f} F1={frozen_result['f1_macro']:.4f}")

    # Phase 2: Fisher diagonal
    log.info("  Phase 2: Computing Fisher diagonal on source data...")
    fisher = compute_fisher_diagonal(source_model, X_tr_sc, y_tr, device, n_samples=1000)

    # Phase 2.5: Optuna Tuning
    if do_tune:
        log.info("  Phase 2.5: Tuning hyperparameters on source validation data...")
        def objective(trial):
            lr_t = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
            lam_t = trial.suggest_float("lambda_ewc", 10.0, 10000.0, log=True)
            
            # Simulate 5-shot
            ft_idx = []
            for c in range(n_classes):
                c_idx = np.where(y_val_src == c)[0]
                ft_idx.extend(c_idx[:min(5, len(c_idx))])
            ft_idx = np.array(ft_idx)
            eval_idx = np.array([i for i in range(len(y_val_src)) if i not in set(ft_idx)])
            if len(ft_idx) == 0 or len(eval_idx) == 0: return 0.0
            
            # Use fewer epochs for faster tuning
            m = finetune(source_model, fisher, X_val_src[ft_idx], y_val_src[ft_idx], X_val_src[eval_idx], y_val_src[eval_idx], n_classes, device, lam_t, freeze_base=True, epochs=20, lr=lr_t, label="Optuna")
            res = evaluate(m, X_val_src[eval_idx], y_val_src[eval_idx], device)
            return res["accuracy"]
            
        study = optuna.create_study(direction="maximize")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=10)
        best_lr = study.best_params["lr"]
        lambda_ewc = study.best_params["lambda_ewc"]
        log.info(f"    Tuned LR: {best_lr:.6f} | Tuned Lambda: {lambda_ewc:.2f}")
    else:
        best_lr = 5e-4

    # Phase 3: Few-shot adaptation
    shot_results = {}
    for n_shot in shots:
        log.info(f"\n  -- {n_shot}-shot adaptation ({n_classes} classes = {n_shot*n_classes} samples) --")
        total_needed = n_shot * n_classes

        if len(X_te) < total_needed * 2:
            log.warning(f"  Not enough 2024 samples for {n_shot}-shot. Skipping.")
            continue

        run_metrics = {"Frozen": [], "NaiveFT": [], "FisherLoRA": []}
        for run in range(n_runs):
            if n_shot == 0:
                # 0-shot means no training, just evaluate on entire test set
                frozen_m = evaluate(source_model, X_te_sc, y_te, device)
                run_metrics["Frozen"].append(frozen_m)
                run_metrics["NaiveFT"].append(frozen_m)
                run_metrics["FisherLoRA"].append(frozen_m)
                log.info(f"    run {run+1}: 0-shot (Frozen) Acc={frozen_m['accuracy']:.3f}")
                continue

            # Stratified sampling of n_shot per class from 2024
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=len(X_te) - total_needed,
                random_state=config.RANDOM_SEED + run,
            )
            try:
                ft_idx, eval_idx = next(sss.split(X_te_sc, y_te))
                ft_idx_bal = []
                for cls in range(n_classes):
                    cls_idx = [i for i in ft_idx if y_te[i] == cls]
                    ft_idx_bal.extend(cls_idx[:n_shot])
                ft_idx = np.array(ft_idx_bal)
                eval_idx = np.array([i for i in range(len(y_te)) if i not in set(ft_idx)])
            except Exception:
                continue

            X_ft, y_ft = X_te_sc[ft_idx], y_te[ft_idx]
            X_eval, y_eval = X_te_sc[eval_idx], y_te[eval_idx]

            if len(X_eval) < 50:
                continue

            # Frozen
            frozen_m = evaluate(source_model, X_eval, y_eval, device)
            run_metrics["Frozen"].append(frozen_m)

            # NaiveFT: fine-tune all weights, no EWC, no LoRA freeze
            naive_model = finetune(
                source_model, fisher=None,
                X_ft=X_ft, y_ft=y_ft, X_eval=X_ft, y_eval=y_ft,
                n_classes=n_classes, device=device,
                lambda_ewc=0, freeze_base=False,
                epochs=50, lr=best_lr,
                label=f"NaiveFT-{n_shot}s-r{run}",
            )
            naive_m = evaluate(naive_model, X_eval, y_eval, device)
            run_metrics["NaiveFT"].append(naive_m)

            # FisherLoRA: freeze base, only LoRA + LN, with EWC
            lora_model = finetune(
                source_model, fisher=fisher,
                X_ft=X_ft, y_ft=y_ft, X_eval=X_ft, y_eval=y_ft,
                n_classes=n_classes, device=device,
                lambda_ewc=lambda_ewc, freeze_base=True,
                epochs=50, lr=best_lr,
                label=f"FisherLoRA-{n_shot}s-r{run}",
            )
            lora_m = evaluate(lora_model, X_eval, y_eval, device)
            run_metrics["FisherLoRA"].append(lora_m)

            log.info(f"    run {run+1}: Frozen={frozen_m['accuracy']:.3f} "
                     f"NaiveFT={naive_m['accuracy']:.3f} FisherLoRA={lora_m['accuracy']:.3f}")

        # Average
        def avg(runs):
            if not runs:
                return {}
            return {k: round(float(np.mean([r[k] for r in runs])), 4)
                    for k in ["accuracy", "f1_macro", "kappa"]}

        shot_results[n_shot] = {m: avg(v) for m, v in run_metrics.items()}
        for method, m in shot_results[n_shot].items():
            if m:
                log.info(f"  [{n_shot}-shot avg] {method}: Acc={m.get('accuracy',0):.4f} "
                         f"F1={m.get('f1_macro',0):.4f}")

    if shot_results:
        plot_shot_comparison(shot_results, model_id, exp_suffix)

    return {
        "model_id": model_id,
        "n_classes": n_classes,
        "class_names": class_names,
        "lora_r": lora_r,
        "lambda_ewc": lambda_ewc,
        "frozen_2024": frozen_result,
        "shot_results": shot_results,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fisher-Regularized LoRA Adaptation")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--shots", nargs="+", type=int, default=[0, 1, 5])
    parser.add_argument("--lambda-ewc", type=float, default=1000.0)
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=8,
                        help="LoRA rank (default: 8)")
    parser.add_argument("--tune", action="store_true",
                        help="Run Optuna to tune lr and lambda_ewc on source validation data")
    parser.add_argument("--exp-name", type=str, default="",
                        help="Experiment name suffix for saving plots and results without overwriting")
    args = parser.parse_args()

    # Reconfigure logging to include timestamp and exp-name
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"_{args.exp_name}_{timestamp}" if args.exp_name else f"_{timestamp}"
    
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers = []
    
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    
    # Log stem deliberately keeps the old "12_fisher_lora" name even though this
    # file is now 12_lora.py: results/logs/ already holds four runs under that
    # stem, and renaming would split one log series across two names.
    log_file = config.LOGS_DIR / f"12_fisher_lora{exp_suffix}.log"
    fh = logging.FileHandler(log_file, mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)

    config.set_seed()

    log.info("=" * 60)
    log.info("Step 12: Fisher-Regularized LoRA Adaptation")
    log.info(f"  Shots: {args.shots} | Lambda EWC: {args.lambda_ewc} | LoRA rank: {args.lora_r}")
    log.info("=" * 60)

    if args.models:
        models = args.models
    else:
        models = [f.stem.replace("_train_X", "")
                  for f in config.EMBEDDINGS_DIR.rglob("*_train_X.npy")]
        log.info(f"Auto-detected: {models}")

    all_results = {}
    for model_id in models:
        try:
            all_results[model_id] = run_for_model(
                model_id, args.shots, args.lambda_ewc, args.n_runs, args.lora_r, args.tune, exp_suffix
            )
        except FileNotFoundError as e:
            log.warning(f"Skipping {model_id}: {e}")
        except Exception as e:
            log.error(f"Failed {model_id}: {e}", exc_info=True)

    out = config.RESULTS_JSON_DIR / f"fisher_lora_results{exp_suffix}.json"
    with open(out, "w") as f:
        json.dump({"experiment": f"FisherLoRA_Adaptation{exp_suffix}", "results": all_results}, f, indent=2)
    log.info(f"Results saved: {out}")

    # Summary table
    print(f"\n{'='*95}")
    print("FISHER-LoRA ADAPTATION SUMMARY (2024 Test)")
    print(f"{'='*95}")
    print(f"{'Model':<10} {'Shot':>5} {'Frozen Acc':>10} {'Frozen F1':>10} "
          f"{'NaiveFT Acc':>12} {'NaiveFT F1':>11} "
          f"{'FLoRA Acc':>10} {'FLoRA F1':>9} {'60%'}")
    print("-" * 95)
    for m_id, res in all_results.items():
        for n_shot in sorted(res.get("shot_results", {})):
            methods = res["shot_results"][n_shot]
            fa = methods.get("Frozen", {}).get("accuracy", 0)
            ff = methods.get("Frozen", {}).get("f1_macro", 0)
            na = methods.get("NaiveFT", {}).get("accuracy", 0)
            nf = methods.get("NaiveFT", {}).get("f1_macro", 0)
            ea = methods.get("FisherLoRA", {}).get("accuracy", 0)
            ef = methods.get("FisherLoRA", {}).get("f1_macro", 0)
            best_acc = max(fa, na, ea)
            keep = '✓' if best_acc >= DISCARD_THRESHOLD else '✗'
            print(f"{m_id:<10} {n_shot:>5}     "
                  f"{fa:>10.4f} {ff:>10.4f} "
                  f"{na:>12.4f} {nf:>11.4f} "
                  f"{ea:>10.4f} {ef:>9.4f} {keep}")
    print("=" * 95)
    print(f"60% threshold: techniques below {DISCARD_THRESHOLD:.0%} accuracy are marked ✗ DISCARD")


if __name__ == "__main__":
    main()
