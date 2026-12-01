#!/usr/bin/env python3
"""
10_group_sparse.py
-------------------
Model Adaptation Step 2: GTCR + L2,1 Group Sparse Projection.

Building on GTCR (script 09), this adds L2,1 norm regularization on the
projection layer weights. The L2,1 norm forces the model to:
  - Select entire GROUPS of robust features (structural radar entropy,
    specific patch tokens with year-stable spectral signatures).
  - Completely ZERO OUT the weights of volatile, shift-sensitive feature groups
    (features that changed between 2020-2023 and 2024).

Mathematical formulation:
  L2,1 norm of weight matrix W (shape [out_dim, in_dim]):
    ||W||_{2,1} = sum_j sqrt(sum_i W_{ij}^2)
  This computes the L2 norm of each COLUMN (= each input feature dimension),
  then sums them with L1 penalty. The L1 outer sum drives entire columns to zero.

Combined loss:
  L = CrossEntropy + lambda_gtcr * Tr(Z^T L Z) + lambda_l21 * ||W_proj||_{2,1}

Comparison (3 variants trained from scratch):
  1. Baseline MLP (no regularization)
  2. GTCR-only (graph smoothing, no sparsity)
  3. GTCR + L2,1 (graph smoothing + feature group selection)

Usage:
    cd crop_ml_experiments
    python scripts/10_group_sparse.py
    python scripts/10_group_sparse.py --models dofa croma
    python scripts/10_group_sparse.py --models prithvi --lambda-gtcr 0.01 --lambda-l21 0.005
"""
from __future__ import annotations
import sys, os, json, time, logging, argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import optuna
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, cohen_kappa_score,
    classification_report,
)

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

import logging
log = logging.getLogger(__name__)

def setup_logging(exp_name):
    log.setLevel(logging.INFO)
    if not log.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        log.addHandler(ch)
        
        log_file = config.LOGS_DIR / f"{exp_name}_{config.RUN_ID}.log"
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        log.addHandler(fh)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "10_group_sparse.log", mode="w"),
    ],
)

# ── 60% accuracy threshold (advisor requirement) ─────────────────────────────
DISCARD_THRESHOLD = 0.60


# ── Data loading ──────────────────────────────────────────────────────────────

def load_embeddings_filtered(model_id: str):
    emb = config.EMBEDDINGS_DIR
    X_tr_raw = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_train_X.npy")
    X_te_raw = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_test_X.npy")
    y_tr_raw = np.load(emb / "train_labels_y.npy")
    y_te_raw = np.load(emb / "test_labels_y.npy")
    with open(emb / "class_names.json") as f:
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


# ── Loss components ───────────────────────────────────────────────────────────

class GTCRLoss(nn.Module):
    """
    Graph Trace Criterion Regularization (GTCR) Loss Module.
    Uses RBF kernel + k-NN sparsity (consistent with script 09).
    Topology built on frozen FM embeddings, trace constraint on learned Z.
    """
    def __init__(self, k_neighbors=5, sigma=1.0):
        super(GTCRLoss, self).__init__()
        self.k_neighbors = k_neighbors
        self.sigma = sigma

    def forward(self, X_raw: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        B = X_raw.size(0)
        x_norm = F.normalize(X_raw, p=2, dim=1)
        similarity_matrix = torch.mm(x_norm, x_norm.t())

        k = min(self.k_neighbors + 1, B)
        topk_vals, topk_indices = torch.topk(similarity_matrix, k=k, dim=1)

        mask = torch.zeros_like(similarity_matrix)
        mask.scatter_(1, topk_indices, 1.0)

        acos_term = torch.acos(torch.clamp(similarity_matrix, -1.0 + 1e-7, 1.0 - 1e-7))
        W = torch.exp(-(acos_term**2) / (2 * self.sigma**2))
        W = W * mask
        W = (W + W.t()) / 2.0
        W.fill_diagonal_(0.0)

        D_vec = torch.sum(W, dim=1)
        D = torch.diag(D_vec)
        L = D - W

        trace_val = torch.trace(torch.mm(torch.mm(Z.t(), L), Z))
        return trace_val / (B * B)

#L2,1 regularization:
def compute_l21_norm(weight: torch.Tensor) -> torch.Tensor:
    """
    L2,1 norm of weight matrix W (shape [out_features, in_features]).
    
    ||W||_{2,1} = sum_j( ||W[:,j]||_2 )
    
    Each column j corresponds to one input feature dimension.
    The L1 outer sum drives entire columns to zero, meaning the model
    learns to ignore entire feature dimensions that are volatile/shift-sensitive.
    """
    # L2 norm along out_features dimension (dim=0) for each input feature (column)
    col_norms = torch.sqrt(torch.sum(weight ** 2, dim=0) + 1e-8)
    return col_norms.sum()


@torch.no_grad()
def proximal_group_threshold(model: nn.Module, threshold: float):
    """
    Proximal operator for L2,1 group sparsity (group soft-thresholding).
    
    After the optimizer step, explicitly zero out entire columns of the
    projection weight matrix whose L2 norm falls below the threshold.
    
    Why this is needed:
      Just adding ||W||_{2,1} to the loss and doing backprop only produces
      subgradients that shrink weights toward zero but NEVER actually zero
      them out (especially with Adam). The proximal step is the
      mathematically correct way to enforce group sparsity.
    """
    W = model.proj.weight.data  # shape: (hidden_dim, input_dim)
    col_norms = torch.sqrt((W ** 2).sum(dim=0))  # L2 norm per input column
    
    # Columns below threshold -> snap to exactly zero
    zero_mask = col_norms < threshold
    W[:, zero_mask] = 0.0


# ── MLP Model ────────────────────────────────────────────────────────────────

class ProjectionMLP(nn.Module):
    """
    Projection MLP with GELU + LayerNorm (consistent with script 09).
    - GELU: smooth non-zero weights for negative inputs, prevents dead neurons.
    - LayerNorm: per-sample normalization, no stale running stats on OOD 2024 data.
    """
    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int,
                 dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.ln   = nn.LayerNorm(hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, return_z=False):
        z = self.proj(x)                    # (B, H)
        z_act = self.act(self.ln(z))        # LayerNorm → GELU
        z_drop = self.drop(z_act)
        logits = self.head(z_drop)          # (B, K)
        if return_z:
            return logits, z
        return logits


# ── Training ──────────────────────────────────────────────────────────────────

def train_variant(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    n_classes: int,
    device: str,
    lambda_gtcr: float = 0.0,
    lambda_l21: float = 0.0,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 128,
    patience: int = 20,
    tag: str = "",
) -> ProjectionMLP:
    model = ProjectionMLP(
        X_tr.shape[1], config.TRAIN_CONFIG["hidden_dim"],
        n_classes, config.TRAIN_CONFIG["dropout"],
    ).to(device)
    # Bug fix: AdamW's adaptive learning rates fight against L2,1 sparsity.
    # When L2,1 is active, use SGD+momentum for the projection layer (where
    # we want sparsity) and AdamW for the rest (head, layernorm).
    if lambda_l21 > 0:
        proj_params = list(model.proj.parameters())
        other_params = [p for n, p in model.named_parameters()
                        if not n.startswith('proj.')]
        opt = torch.optim.SGD(proj_params, lr=lr, momentum=0.9, weight_decay=1e-4)
        opt_head = torch.optim.AdamW(other_params, lr=lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        opt_head = None

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss()
    gtcr_crit = GTCRLoss(k_neighbors=5, sigma=1.0).to(device)

    # Proximal threshold: columns with L2 norm below this get snapped to zero.
    prox_threshold = 0.01 if lambda_l21 > 0 else 0.0

    def make_loader(X, y, shuffle=True):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    tr_ld  = make_loader(X_tr, y_tr, shuffle=True)
    val_ld = make_loader(X_val, y_val, shuffle=False)

    best_val_acc, best_state, no_imp = 0.0, None, 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_ce, ep_gtcr, ep_l21 = 0.0, 0.0, 0.0

        for Xb, yb in tr_ld:
            Xb, yb = Xb.to(device), yb.to(device)
            logits, Z = model(Xb, return_z=True)
            loss_ce = crit(logits, yb)
            loss = loss_ce

            if lambda_gtcr > 0:
                lg = gtcr_crit(Xb, Z)
                loss = loss + lambda_gtcr * lg
                ep_gtcr += lg.item()

            if lambda_l21 > 0:
                ll = compute_l21_norm(model.proj.weight)
                loss = loss + lambda_l21 * ll
                ep_l21 += ll.item()

            opt.zero_grad()
            if opt_head is not None:
                opt_head.zero_grad()
            loss.backward()
            opt.step()
            if opt_head is not None:
                opt_head.step()

            # Proximal step: snap near-zero columns to exactly zero
            if prox_threshold > 0:
                proximal_group_threshold(model, prox_threshold)

            ep_ce += loss_ce.item()

        sched.step()

        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for Xb, yb in val_ld:
                preds = model(Xb.to(device)).argmax(1).cpu().numpy()
                all_preds.append(preds)
                all_true.append(yb.numpy())
        val_acc = accuracy_score(np.concatenate(all_true), np.concatenate(all_preds))

        if ep % 20 == 0 or ep == 1:
            parts = [f"ce={ep_ce/len(tr_ld):.4f}"]
            if lambda_gtcr > 0:
                parts.append(f"gtcr={ep_gtcr/len(tr_ld):.4f}")
            if lambda_l21 > 0:
                parts.append(f"l21={ep_l21/len(tr_ld):.2f}")
            log.info(f"    [{tag}] ep {ep:03d} | {' '.join(parts)} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            log.info(f"    [{tag}] Early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    log.info(f"    [{tag}] Best val acc: {best_val_acc:.4f}")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(model, X, y, class_names, device):
    model.eval()
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    ld = DataLoader(ds, batch_size=256, shuffle=False)
    all_pred, all_true = [], []
    for Xb, yb in ld:
        all_pred.append(model(Xb.to(device)).argmax(1).cpu().numpy())
        all_true.append(yb.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "f1_macro":  round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "kappa":     round(cohen_kappa_score(y_true, y_pred), 4),
        "per_class": {
            cn: {"f1": round(report[cn]["f1-score"], 4), "support": int(report[cn]["support"])}
            for cn in class_names if cn in report
        },
    }


# ── Feature sparsity analysis ─────────────────────────────────────────────────

def analyze_sparsity(model_baseline, model_sparse, model_id):
    """Compare projection weight norms to see which features got zeroed."""
    w_base = model_baseline.proj.weight.detach().cpu()
    w_sparse = model_sparse.proj.weight.detach().cpu()

    # Column norms = importance of each input feature dimension
    norms_base   = torch.sqrt((w_base ** 2).sum(dim=0)).numpy()
    norms_sparse = torch.sqrt((w_sparse ** 2).sum(dim=0)).numpy()

    # How many features effectively zeroed (norm < 1% of max)?
    threshold = 0.01 * norms_sparse.max()
    n_zeroed = int((norms_sparse < threshold).sum())
    n_total  = len(norms_sparse)

    log.info(f"  Feature sparsity analysis:")
    log.info(f"    Baseline: mean col norm = {norms_base.mean():.4f}, std = {norms_base.std():.4f}")
    log.info(f"    GTCR+L21: mean col norm = {norms_sparse.mean():.4f}, std = {norms_sparse.std():.4f}")
    log.info(f"    Zeroed features: {n_zeroed}/{n_total} ({100*n_zeroed/n_total:.1f}%)")

    # Plot weight norm comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    ax1.plot(sorted(norms_base, reverse=True), label="Baseline", color="steelblue", alpha=0.7)
    ax1.plot(sorted(norms_sparse, reverse=True), label="GTCR+L2,1", color="coral", alpha=0.7)
    ax1.set_xlabel("Feature Index (sorted by weight norm)")
    ax1.set_ylabel("Column L2 Norm")
    ax1.set_title(f"[{model_id.upper()}] Feature Importance (Projection Layer)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.hist(norms_base, bins=40, alpha=0.5, label="Baseline", color="steelblue")
    ax2.hist(norms_sparse, bins=40, alpha=0.5, label="GTCR+L2,1", color="coral")
    ax2.set_xlabel("Column L2 Norm")
    ax2.set_ylabel("Count")
    ax2.set_title(f"[{model_id.upper()}] Weight Norm Distribution")
    ax2.axvline(threshold, color="red", linestyle="--", linewidth=1, label=f"Zero threshold ({threshold:.3f})")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = config.PLOTS_DIR / f"group_sparse_weights_{model_id}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"  Sparsity plot: {out}")

    return {"n_zeroed": n_zeroed, "n_total": n_total, "pct_zeroed": round(100*n_zeroed/n_total, 1)}


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_comparison(results_dict, class_names, model_id):
    variants = list(results_dict.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Per-class F1
    x = np.arange(len(class_names))
    w = 0.8 / len(variants)
    colors = ["steelblue", "coral", "forestgreen"]
    for i, (var, color) in enumerate(zip(variants, colors)):
        f1s = [results_dict[var]["per_class"].get(cn, {}).get("f1", 0) for cn in class_names]
        ax1.bar(x + (i - len(variants)/2 + 0.5) * w, f1s, w, label=var, color=color, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("F1 Score")
    ax1.set_title(f"[{model_id.upper()}] Per-Class F1 (2024 Test)")
    ax1.set_ylim(0, 1)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # Overall metrics
    metrics = ["accuracy", "f1_macro", "kappa"]
    x2 = np.arange(len(metrics))
    for i, (var, color) in enumerate(zip(variants, colors)):
        vals = [results_dict[var][m] for m in metrics]
        bars = ax2.bar(x2 + (i - len(variants)/2 + 0.5) * w, vals, w, label=var, color=color, alpha=0.8)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}",
                     ha="center", fontsize=7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Accuracy", "Macro-F1", "Kappa"])
    ax2.set_ylabel("Score")
    ax2.set_title(f"[{model_id.upper()}] Overall Metrics (2024 Test)")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = config.PLOTS_DIR / f"group_sparse_comparison_{model_id}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"  Comparison plot: {out}")


# ── Per-model pipeline ────────────────────────────────────────────────────────
def tune_for_model(model_id, epochs, n_trials=20):
    log.info(f"\n{'='*60}")
    log.info(f"Optuna Tuning -- {model_id.upper()}")
    log.info(f"{'='*60}")

    X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
    n_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    
    # Split for tuning
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_sc, y_tr, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED, stratify=y_tr,
    )

    def objective(trial):
        # Sample lambdas on a log scale
        l_gtcr = trial.suggest_float("lambda_gtcr", 1e-4, 1.0, log=True)
        l_l21 = trial.suggest_float("lambda_l21", 1e-4, 1.0, log=True)
        lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
        
        # Suppress logging during tuning
        old_level = log.level
        log.setLevel(logging.WARNING)
        
        try:
            m_sparse = train_variant(
                X_train, y_train, X_val, y_val, n_classes, device,
                lambda_gtcr=l_gtcr, lambda_l21=l_l21, epochs=epochs,
                lr=lr, tag=f"Tune-{model_id}"
            )
            
            # Evaluate on validation set
            m_sparse.eval()
            ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                               torch.tensor(y_val, dtype=torch.long))
            ld = DataLoader(ds, batch_size=256, shuffle=False)
            all_pred, all_true = [], []
            with torch.no_grad():
                for Xb, yb in ld:
                    all_pred.append(m_sparse(Xb.to(device)).argmax(1).cpu().numpy())
                    all_true.append(yb.numpy())
            val_acc = accuracy_score(np.concatenate(all_true), np.concatenate(all_pred))
        finally:
            log.setLevel(old_level)
            
        return val_acc

    # Run study, suppress optuna's default stdout logging to keep output clean
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    log.info(f"  Running {n_trials} Optuna trials for {model_id}...")
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    best_val_acc = study.best_value
    
    log.info(f"  Best params for {model_id}:")
    log.info(f"    lambda_gtcr = {best_params['lambda_gtcr']:.4f}")
    log.info(f"    lambda_l21  = {best_params['lambda_l21']:.4f}")
    log.info(f"    lr          = {best_params['lr']:.6f}")
    log.info(f"    Best Val Acc= {best_val_acc:.4f}")
    
    return best_params


def run_for_model(model_id, lambda_gtcr, lambda_l21, lr, epochs):
    log.info(f"\n{'='*60}")
    log.info(f"Group Sparse Projection -- {model_id.upper()}")
    log.info(f"{'='*60}")

    X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
    n_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    log.info(f"  Train: {X_tr.shape}, Test: {X_te.shape}, Classes: {n_classes}")

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    # Internal train/val split (80/20 to match baseline config TEST_SIZE=0.2)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_sc, y_tr, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED, stratify=y_tr,
    )

    results = {}

    # 1. Baseline
    log.info("\n  Training Baseline MLP...")
    m_base = train_variant(X_train, y_train, X_val, y_val, n_classes, device,
                           lambda_gtcr=0, lambda_l21=0, epochs=epochs,
                           lr=lr, tag=f"Baseline-{model_id}")
    results["Baseline"] = evaluate_model(m_base, X_te_sc, y_te, class_names, device)
    log.info(f"  Baseline 2024: Acc={results['Baseline']['accuracy']:.4f}")

    # 2. GTCR-only
    log.info(f"\n  Training GTCR-only MLP (lambda_gtcr={lambda_gtcr})...")
    m_gtcr = train_variant(X_train, y_train, X_val, y_val, n_classes, device,
                           lambda_gtcr=lambda_gtcr, lambda_l21=0, epochs=epochs,
                           lr=lr, tag=f"GTCR-{model_id}")
    results["GTCR"] = evaluate_model(m_gtcr, X_te_sc, y_te, class_names, device)
    log.info(f"  GTCR 2024: Acc={results['GTCR']['accuracy']:.4f}")

    # 3. GTCR + L2,1
    log.info(f"\n  Training GTCR+L2,1 MLP (lambda_gtcr={lambda_gtcr}, lambda_l21={lambda_l21})...")
    m_sparse = train_variant(X_train, y_train, X_val, y_val, n_classes, device,
                             lambda_gtcr=lambda_gtcr, lambda_l21=lambda_l21, epochs=epochs,
                             lr=lr, tag=f"GTCR+L21-{model_id}")
    results["GTCR+L2,1"] = evaluate_model(m_sparse, X_te_sc, y_te, class_names, device)
    log.info(f"  GTCR+L2,1 2024: Acc={results['GTCR+L2,1']['accuracy']:.4f}")

    # Sparsity analysis
    sparsity = analyze_sparsity(m_base, m_sparse, model_id)

    # Delta log
    for var in ["GTCR", "GTCR+L2,1"]:
        d = results[var]["accuracy"] - results["Baseline"]["accuracy"]
        log.info(f"  Delta {var} vs Baseline: {d:+.4f}")

    # Per-class delta
    log.info("  Per-class F1 (Baseline -> GTCR+L2,1):")
    for cn in class_names:
        bf1 = results["Baseline"]["per_class"].get(cn, {}).get("f1", 0)
        sf1 = results["GTCR+L2,1"]["per_class"].get(cn, {}).get("f1", 0)
        d = sf1 - bf1
        arrow = "▲" if d > 0.01 else ("▼" if d < -0.01 else "─")
        log.info(f"    {cn:15s}: {bf1:.3f} -> {sf1:.3f} ({d:+.3f}) {arrow}")

    plot_comparison(results, class_names, model_id)

    # Verdict
    best_var = max(results, key=lambda v: results[v]["accuracy"])
    best_delta = results[best_var]["accuracy"] - results["Baseline"]["accuracy"]

    return {
        "model_id": model_id,
        "lambda_gtcr": lambda_gtcr,
        "lambda_l21": lambda_l21,
        "lr": lr,
        "results": results,
        "sparsity": sparsity,
        "best_variant": best_var,
        "best_delta": round(best_delta, 4),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GTCR + L2,1 Group Sparse Projection")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--lambda-gtcr", type=float, default=0.01)
    parser.add_argument("--lambda-l21", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning before evaluating")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials")
    args = parser.parse_args()

    config.set_seed()

    log.info("=" * 60)
    log.info("Step 10: GTCR + L2,1 Group Sparse Projection")
    log.info(f"  lambda_gtcr={args.lambda_gtcr}  lambda_l21={args.lambda_l21} lr={args.lr}")
    log.info("=" * 60)

    if args.models:
        models = args.models
    else:
        models = [f.stem.replace("_train_X", "")
                  for f in config.EMBEDDINGS_DIR.rglob("*_train_X.npy")]
        if not models:
            log.error("No embeddings found.")
            sys.exit(1)
        log.info(f"Auto-detected: {models}")

    all_results = {}
    for model_id in models:
        try:
            if args.tune:
                best_params = tune_for_model(model_id, args.epochs, args.n_trials)
                final_gtcr = best_params["lambda_gtcr"]
                final_l21 = best_params["lambda_l21"]
                final_lr = best_params["lr"]
            else:
                final_gtcr = args.lambda_gtcr
                final_l21 = args.lambda_l21
                final_lr = args.lr
                
            all_results[model_id] = run_for_model(
                model_id, final_gtcr, final_l21, final_lr, args.epochs
            )
        except FileNotFoundError as e:
            log.warning(f"Skipping {model_id}: {e}")
        except Exception as e:
            log.error(f"Failed {model_id}: {e}", exc_info=True)

    if not all_results:
        sys.exit(1)

    out = config.RESULTS_JSON_DIR / "group_sparse_results.json"
    with open(out, "w") as f:
        json.dump({"experiment": "GTCR_GroupSparse", "results": all_results}, f, indent=2)
    log.info(f"\nResults saved: {out}")

    # Summary table
    print(f"\n{'='*110}")
    print("GTCR + L2,1 GROUP SPARSE SUMMARY (2024 Test)")
    print(f"{'='*110}")
    print(f"{'Model':<12} {'Base Acc':>9} {'Base F1':>9} {'GTCR Acc':>9} {'GTCR F1':>9} "
          f"{'L21 Acc':>9} {'L21 F1':>9} {'Best Δ':>8} {'Zeroed':>8}  {'60% Check':<12} {'Best'}")
    print("-" * 110)
    for m_id, r in all_results.items():
        res = r["results"]
        best_acc = res[r['best_variant']]['accuracy']
        keep = '✓' if best_acc >= DISCARD_THRESHOLD else '✗'
        print(f"{m_id:<12} "
              f"{res['Baseline']['accuracy']:>9.4f} "
              f"{res['Baseline']['f1_macro']:>9.4f} "
              f"{res['GTCR']['accuracy']:>9.4f} "
              f"{res['GTCR']['f1_macro']:>9.4f} "
              f"{res['GTCR+L2,1']['accuracy']:>9.4f} "
              f"{res['GTCR+L2,1']['f1_macro']:>9.4f} "
              f"{r['best_delta']:>+8.4f} "
              f"{r['sparsity']['pct_zeroed']:>7.1f}%  "
              f"{keep:<12} "
              f"{r['best_variant']}")
    print("=" * 110)
    print(f"60% threshold: techniques below {DISCARD_THRESHOLD:.0%} accuracy are marked ✗ DISCARD")


if __name__ == "__main__":
    setup_logging("10_group_sparse")
    main()
