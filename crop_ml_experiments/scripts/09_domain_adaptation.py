#!/usr/bin/env python3
"""
09_domain_adaptation.py
-----------------------
Post-hoc Diagnosis Step 3: Domain Adaptation via nnPU, GTCR, Group Sparsity, and Fisher-LoRA.

If EDL Uncertainty (Step 2) confirms a P(X|Y) Covariate Shift on the 2024 dataset,
this script realigns the feature space without 2024 ground-truth labels.

Techniques integrated into the single training loop:
  1. GTCR Node Laplacian: Trace constraint on cross-patch similarities.
  2. Group Sparse Projection: L2,1 norm on projection weights to drop volatile features.
  3. nnPU Loss: Non-negative PU risk estimator treating 2024 as Unlabeled and a
     source anchor class (e.g., Corn) as Positive.
  4. Fisher-Regularized LoRA: FIM-based EWC penalty to prevent catastrophic forgetting
     of the source domain boundary.

Usage:
    cd crop_ml_experiments
    python scripts/09_domain_adaptation.py --models prithvi --anchor-class 1010
"""
from __future__ import annotations

import sys
import os
import json
import time
import logging
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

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

# ── Logging ────────────────────────────────────────────────────────────────────
os.makedirs(config.LOGS_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "09_domain_adaptation.log", mode="w"),
    ],
)


# ── Data loading ───────────────────────────────────────────────────────────────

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
        X_tr = X_tr_raw[tr_mask]
        y_tr = np.array([old2new[l] for l in y_tr_raw[tr_mask]])

        te_mask = np.isin(y_te_raw, present)
        X_te = X_te_raw[te_mask]
        y_te = np.array([old2new[l] for l in y_te_raw[te_mask]])
        class_names = [class_names_all[i] for i in present]
        
        # Mappings
        new_to_orig = {n: int(o) for n, o in enumerate(present)}
    else:
        X_tr, y_tr, X_te, y_te = X_tr_raw, y_tr_raw, X_te_raw, y_te_raw
        class_names = class_names_all
        new_to_orig = {i: i for i in range(len(class_names))}

    return X_tr, y_tr, X_te, y_te, class_names, new_to_orig


# ── LoRA Linear Module ─────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        
        # LoRA components
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r
        
        self.lora_A = nn.Parameter(torch.zeros(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        base_out = self.linear(x)
        lora_out = (x @ self.lora_A @ self.lora_B) * self.scaling
        return base_out + lora_out


class DomainAdaptationMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout=0.3):
        super().__init__()
        # First projection layer with Group Sparsity targeting
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)
        # Final classification layer with LoRA adapter
        self.head = LoRALinear(hidden_dim, num_classes, r=8)

    def forward(self, x, return_z=False):
        z = self.proj(x)
        z_act = self.act(self.ln(z))
        z_drop = self.dropout(z_act)
        logits = self.head(z_drop)
        if return_z:
            return logits, z
        return logits


# ── Loss Components ────────────────────────────────────────────────────────────

def compute_gtcr_laplacian_penalty(X_latent, Z_proj):
    """
    GTCR Node Laplacian: 
    X_latent: raw FM embeddings (B, D)
    Z_proj: projection head outputs (B, H)
    """
    # Cosine similarity matrix W in latent space
    X_norm = F.normalize(X_latent, p=2, dim=1)
    W = torch.mm(X_norm, X_norm.t())
    # Zero out diagonal
    W.fill_diagonal_(0)
    # Thresholding for sparsity (optional, e.g., keep top-k or > threshold)
    W = F.relu(W) 
    
    # Degree matrix
    D = torch.diag(torch.sum(W, dim=1))
    L = D - W
    
    # Trace constraint on Z
    # Tr(Z^T L Z) = sum_ij W_ij ||Z_i - Z_j||^2
    penalty = torch.trace(torch.mm(Z_proj.t(), torch.mm(L, Z_proj)))
    return penalty / (X_latent.size(0) * X_latent.size(0))


def compute_l2_1_norm(weight_matrix):
    """
    Group Sparse Projection: L2,1 norm on the weights.
    Calculates the sum of L2 norms of each column (input feature dimension).
    """
    # weight_matrix is [out_features, in_features]
    # L2 norm along out_features (dim=0)
    l2_norms = torch.sqrt(torch.sum(weight_matrix ** 2, dim=0) + 1e-8)
    # L1 norm of the L2 norms
    l2_1_norm = torch.sum(l2_norms)
    return l2_1_norm


def compute_nnpu_loss(logits, is_positive_mask, prior_p, anchor_class_idx):
    """
    logits: (B, num_classes)
    is_positive_mask: (B,) boolean mask (True if from Source Anchor)
    """
    # Binary predictions for the anchor class
    p_hat = torch.sigmoid(logits[:, anchor_class_idx])
    
    loss_pos = -torch.log(p_hat + 1e-8)
    loss_neg = -torch.log(1 - p_hat + 1e-8)
    
    # P risk: expected loss on positive samples
    if is_positive_mask.sum() > 0:
        risk_p = torch.mean(loss_pos[is_positive_mask])
        risk_p_neg = torch.mean(loss_neg[is_positive_mask])
    else:
        risk_p = 0.0
        risk_p_neg = 0.0
        
    # U risk: expected loss on unlabeled samples
    is_unlabeled = ~is_positive_mask
    if is_unlabeled.sum() > 0:
        risk_u_neg = torch.mean(loss_neg[is_unlabeled])
    else:
        risk_u_neg = 0.0
        
    # nnPU formula: R_pu = pi_p * R_p^+ + max(0, R_u^- - pi_p * R_p^-)
    unlabeled_risk = risk_u_neg - prior_p * risk_p_neg
    if unlabeled_risk < 0:
        unlabeled_risk = -unlabeled_risk # Non-negative correction (gradient ascent on this batch if needed)
        
    total_risk = prior_p * risk_p + unlabeled_risk
    return total_risk


# ── FIM and EWC ────────────────────────────────────────────────────────────────

def compute_fisher_information(model, dataloader, device):
    model.eval()
    fisher_matrix = {name: torch.zeros_like(param) for name, param in model.named_parameters() if param.requires_grad}
    
    crit = nn.CrossEntropyLoss()
    
    for Xb, yb in dataloader:
        Xb, yb = Xb.to(device), yb.to(device)
        model.zero_grad()
        logits = model(Xb)
        # Empirical Fisher
        loss = crit(logits, yb)
        loss.backward()
        
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher_matrix[name] += (param.grad ** 2) / len(dataloader)
                
    model.zero_grad()
    return fisher_matrix


def compute_ewc_penalty(model, fisher_matrix, source_weights, ewc_lambda):
    penalty = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad and name in fisher_matrix:
            fisher = fisher_matrix[name]
            source_param = source_weights[name]
            penalty += torch.sum(fisher * (param - source_param) ** 2)
    return (ewc_lambda / 2) * penalty


# ── Training Pipelines ─────────────────────────────────────────────────────────

def pretrain_source_model(model, X_tr, y_tr, device):
    """Standard pretraining on source data."""
    log.info("  [Pre-training] Training on source data (2020-2023)...")
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    
    ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long))
    ld = DataLoader(ds, batch_size=128, shuffle=True)
    
    for ep in range(30):
        for Xb, yb in ld:
            Xb, yb = Xb.to(device), yb.to(device)
            optim.zero_grad()
            crit(model(Xb), yb).backward()
            optim.step()


def run_domain_adaptation(model_id: str, anchor_orig_idx: int):
    log.info(f"\n{'='*60}")
    log.info(f"Domain Adaptation -- {model_id.upper()}")
    log.info(f"{'='*60}")

    X_tr_raw, y_tr_raw, X_te_raw, y_te_raw, class_names, new_to_orig = load_embeddings_filtered(model_id)
    n_classes = len(class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Scale
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw) # Treating as Unlabeled pool

    # Map anchor_orig_idx to internal index
    orig_to_new = {v: k for k, v in new_to_orig.items()}
    if anchor_orig_idx not in orig_to_new:
        log.error(f"Anchor class {anchor_orig_idx} not present in filtered classes!")
        sys.exit(1)
    anchor_idx = orig_to_new[anchor_orig_idx]
    log.info(f"  Anchor Class: {class_names[anchor_idx]} (Internal index: {anchor_idx})")

    model = DomainAdaptationMLP(X_tr.shape[1], 256, n_classes).to(device)

    # 1. Pre-train on source
    pretrain_source_model(model, X_tr, y_tr_raw, device)

    # Zero-shot accuracy before adaptation
    model.eval()
    with torch.no_grad():
        preds_zs = model(torch.tensor(X_te, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
    acc_zs = accuracy_score(y_te_raw, preds_zs)
    log.info(f"  Zero-Shot Baseline Acc (Before Adaptation): {acc_zs:.4f}")

    # 2. Compute Fisher Information Matrix on source
    log.info("  Computing Fisher Information Matrix on source data...")
    ds_src = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr_raw, dtype=torch.long))
    ld_src = DataLoader(ds_src, batch_size=128, shuffle=False)
    fisher_matrix = compute_fisher_information(model, ld_src, device)
    source_weights = {name: param.clone().detach() for name, param in model.named_parameters() if param.requires_grad}

    # 3. Prepare PU dataloader (Source Positive Anchor + Target Unlabeled)
    # Positive set: Only samples of the anchor class from Source
    pos_mask = y_tr_raw == anchor_idx
    X_pos = X_tr[pos_mask]
    
    # Unlabeled set: All 2024 test patches (we do not use labels y_te_raw during training)
    X_unl = X_te
    
    # Combine
    X_pu = np.vstack([X_pos, X_unl])
    is_positive = np.concatenate([np.ones(len(X_pos), dtype=bool), np.zeros(len(X_unl), dtype=bool)])
    
    # Shuffle
    idx = np.random.permutation(len(X_pu))
    X_pu, is_positive = X_pu[idx], is_positive[idx]
    
    ds_pu = TensorDataset(torch.tensor(X_pu, dtype=torch.float32), torch.tensor(is_positive, dtype=torch.bool))
    ld_pu = DataLoader(ds_pu, batch_size=128, shuffle=True)
    
    prior_p = len(X_pos) / (len(X_pos) + len(X_unl))
    
    # 4. Domain Adaptation Training Loop
    log.info("  Starting Domain Adaptation Training Loop...")
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4) # Lower LR for adaptation
    
    # Hyperparameters
    lambda_gtcr = 0.01
    lambda_l21 = 0.001
    lambda_ewc = 1000.0
    
    model.train()
    epochs = 15
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for Xb, is_pos_b in ld_pu:
            Xb, is_pos_b = Xb.to(device), is_pos_b.to(device)
            optim.zero_grad()
            
            # Forward pass
            logits, Z = model(Xb, return_z=True)
            
            # 4.1 nnPU Loss on classification head
            loss_pu = compute_nnpu_loss(logits, is_pos_b, prior_p, anchor_idx)
            
            # 4.2 GTCR Node Laplacian penalty on Z
            loss_gtcr = compute_gtcr_laplacian_penalty(Xb, Z)
            
            # 4.3 Group Sparse Projection (L2,1) on first projection layer
            loss_l21 = compute_l2_1_norm(model.proj.weight)
            
            # 4.4 Fisher EWC penalty on LoRA weights (and everything else)
            loss_ewc = compute_ewc_penalty(model, fisher_matrix, source_weights, lambda_ewc)
            
            # Combined Loss
            loss = loss_pu + lambda_gtcr * loss_gtcr + lambda_l21 * loss_l21 + loss_ewc
            loss.backward()
            optim.step()
            
            total_loss += loss.item()
            
        if ep % 5 == 0 or ep == 1:
            log.info(f"    [Adaptation] ep {ep:02d} | loss={total_loss/len(ld_pu):.4f}")

    # Evaluate after adaptation
    model.eval()
    with torch.no_grad():
        preds_adapt = model(torch.tensor(X_te, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
    acc_adapt = accuracy_score(y_te_raw, preds_adapt)
    log.info(f"  Post-Adaptation Acc (2024 Test Set): {acc_adapt:.4f}")
    log.info(f"  Net Improvement: {acc_adapt - acc_zs:+.4f}")
    
    return {
        "model_id": model_id,
        "acc_zero_shot": acc_zs,
        "acc_adapted": acc_adapt,
        "improvement": acc_adapt - acc_zs
    }


def main():
    parser = argparse.ArgumentParser(description="Domain Adaptation Pipeline for OOD Realignment")
    parser.add_argument("--models", nargs="+", default=["prithvi"])
    parser.add_argument("--anchor-class", type=int, default=4, help="Original class ID for nnPU positive anchor (default 4 Corn)")
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()

    log.info("=" * 60)
    log.info("Step 9: Domain Adaptation (OOD Realignment)")
    log.info("  Techniques: nnPU Loss, GTCR Laplacian, L2,1 Sparsity, Fisher-LoRA")
    log.info("=" * 60)

    all_results = {}
    for model_id in args.models:
        all_results[model_id] = run_domain_adaptation(model_id, args.anchor_class)

    # Print summary
    print(f"\n{'='*60}")
    print("DOMAIN ADAPTATION SUMMARY")
    print(f"{'='*60}")
    header = f"{'Model':<12} {'Zero-Shot Acc':>15} {'Adapted Acc':>15} {'Improvement':>15}"
    print(header)
    print("-" * 60)
    for model_id, r in all_results.items():
        print(f"{model_id:<12} {r['acc_zero_shot']:>15.4f} {r['acc_adapted']:>15.4f} {r['improvement']:>15.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    setup_logging("09_domain_adaptation")
    main()
