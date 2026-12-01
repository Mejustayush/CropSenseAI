#!/usr/bin/env python3
"""
19_disc_edl_nnpu_cv.py
-----------------------
Mega-Pipeline: DISC + Evidential Deep Learning (EDL) + nnPU Realignment

Workflow:
1. Feature Extraction (DISC): Extract shift-invariant features.
2. EDL Head: Train on Source (2020-2023) using Dirichlet MSE + KL divergence.
3. Uncertainty Estimation: Generate belief matrix/uncertainty on Target (2024).
4. Target Pseudo-labeling: Filter Highly Certain Target samples vs Uncertain.
5. nnPU Realignment: Fine-tune classification head purely on nnPU risk using
   Target Confident + Source Anchor as Positive, and Target Uncertain as Unlabeled.

Input: embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy
Output: results/disc_edl_nnpu_{RUN_ID}.json

Usage:



    cd crop_ml_experiments
    python scripts/19_disc_edl_nnpu_cv.py --models prithvi dofa croma
"""
from __future__ import annotations
import sys, os, json, time, logging, argparse, copy
from pathlib import Path
from datetime import datetime

import numpy as np
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GroupKFold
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

import importlib.util
# Dynamically import dependencies for loading data
fisher_path = Path(__file__).parent / "12_lora.py"
spec = importlib.util.spec_from_file_location("fisher_lora", fisher_path)
fisher_lora = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fisher_lora)
load_embeddings_filtered = fisher_lora.load_embeddings_filtered

log = logging.getLogger(__name__)

def setup_logging(run_id):
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers = []
    
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    
    log_file = config.LOGS_DIR / f"19_disc_edl_nnpu_{run_id}.log"
    fh = logging.FileHandler(log_file, mode="w")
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

# ── DISC + EDL Architecture ──────────────────────────────────────────────────

class DISCEDLModel(nn.Module):
    def __init__(self, embed_dim, stats_dim, num_classes, hidden_dim=256, z_dim=64, dropout=0.3):
        super().__init__()
        self.num_classes = num_classes
        
        # Shift Encoder
        self.shift_encoder = nn.Sequential(
            nn.Linear(stats_dim, 64),
            nn.GELU(),
            nn.Linear(64, z_dim)
        )
        half_z = z_dim // 2
        
        # Covariate Branch (FiLM)
        self.covariate_branch = nn.Sequential(
            nn.Linear(half_z, 128),
            nn.GELU(),
            nn.Linear(128, embed_dim * 2) 
        )
        nn.init.constant_(self.covariate_branch[-1].weight, 0)
        nn.init.constant_(self.covariate_branch[-1].bias[:embed_dim], 1.0)
        nn.init.constant_(self.covariate_branch[-1].bias[embed_dim:], 0.0)
        
        # Base Features for OVA nnPU
        self.base_features = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        # 8 Independent Binary Heads
        self.ova_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_classes)])
        
        # Label Branch
        self.label_branch = nn.Linear(half_z, num_classes)
        nn.init.constant_(self.label_branch.weight, 0)
        nn.init.constant_(self.label_branch.bias, 0)
        
    def forward(self, embedding, spectral_stats):
        # 1. Shift Encoder
        Z = self.shift_encoder(spectral_stats)
        
        # 2. Decoupling
        Z_cov, Z_lab = torch.chunk(Z, 2, dim=1)
        
        # 3. Covariate Branch (FiLM Modulation)
        film_params = self.covariate_branch(Z_cov)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        modulated_embedding = (gamma * embedding) + beta
        
        # 4. Base Features & OVA Heads
        features = self.base_features(modulated_embedding)
        base_logits = torch.cat([head(features) for head in self.ova_heads], dim=1)
        
        # 5. Label Branch
        delta = self.label_branch(Z_lab)
        
        # 6. Final Output (Raw Logits with Shift Correction)
        final_logits = base_logits + delta
        
        # 7. EDL Conversion
        evidence = F.relu(final_logits) # MUST be ReLU for non-negative evidence
        alpha = evidence + 1.0
        S = alpha.sum(dim=1, keepdim=True)
        prob = alpha / S                      # probability for each class 
        u = self.num_classes / S.squeeze(1)     # uncertainty score
        
        return final_logits, evidence, alpha, S.squeeze(1), prob, u

# ── Loss Functions ────────────────────────────────────────────────────────────

def kl_divergence_dirichlet(alpha, n_classes):
    ones = torch.ones_like(alpha)
    sum_a = alpha.sum(dim=1, keepdim=True)
    sum_1 = ones.sum(dim=1, keepdim=True)
    kl = (
        torch.lgamma(sum_a) - torch.lgamma(sum_1)
        - (torch.lgamma(alpha) - torch.lgamma(ones)).sum(dim=1, keepdim=True)
        + ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_a))).sum(dim=1, keepdim=True)
    )
    return kl.squeeze(1)

def edl_mse_loss(evidence, targets, epoch, n_classes, annealing_step=10):
    y_oh = F.one_hot(targets, n_classes).float()
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S

    mse = ((y_oh - p) ** 2).sum(dim=1)
    var = (p * (1 - p) / (S + 1)).sum(dim=1)
    loss = (mse + var).mean()

    anneal = min(1.0, epoch / annealing_step)
    alpha_tilde = y_oh + (1 - y_oh) * alpha
    kl = kl_divergence_dirichlet(alpha_tilde, n_classes).mean()
    return loss + anneal * kl

def compute_nnpu_loss(logits, is_positive, anchor_idx, prior_p):
    p_anchor = torch.sigmoid(logits[:, anchor_idx])
    loss_pos = -torch.log(p_anchor + 1e-8)
    loss_neg = -torch.log(1 - p_anchor + 1e-8)

    pos_mask = is_positive.bool()
    unl_mask = ~pos_mask

    n_pos = pos_mask.sum().float().clamp(min=1)
    n_unl = unl_mask.sum().float().clamp(min=1)

    risk_p_pos = loss_pos[pos_mask].sum() / n_pos if pos_mask.any() else torch.tensor(0.0, device=logits.device)
    risk_p_neg = loss_neg[pos_mask].sum() / n_pos if pos_mask.any() else torch.tensor(0.0, device=logits.device)
    risk_u_neg = loss_neg[unl_mask].sum() / n_unl if unl_mask.any() else torch.tensor(0.0, device=logits.device)

    estimated_neg_risk = risk_u_neg - prior_p * risk_p_neg
    if estimated_neg_risk < 0:
        nnpu_risk = prior_p * risk_p_pos - estimated_neg_risk
    else:
        nnpu_risk = prior_p * risk_p_pos + estimated_neg_risk
    return nnpu_risk

# ── Training Functions ────────────────────────────────────────────────────────

def make_loader(X_emb, X_stats, y=None, is_pos=None, batch_size=128, shuffle=True):
    tensors = [torch.tensor(X_emb, dtype=torch.float32), torch.tensor(X_stats, dtype=torch.float32)]
    if y is not None:
        tensors.append(torch.tensor(y, dtype=torch.long))
    if is_pos is not None:
        tensors.append(torch.tensor(is_pos, dtype=torch.bool))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)

def train_disc_edl(X_tr_emb, X_tr_stats, y_tr, n_classes, device, epochs=50, patience=15, lr_base=1e-3, lr_shift=1e-4, weight_decay=1e-4, return_f1=False):
    """Phase 1: Train DISC + EDL on Source Data"""
    try:
        X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr
        )
    except ValueError:
        X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED
        )
    
    model = DISCEDLModel(X_tr_emb.shape[1], X_tr_stats.shape[1], n_classes).to(device)
    
    shift_params = list(model.shift_encoder.parameters()) + list(model.covariate_branch.parameters()) + list(model.label_branch.parameters())
    base_params = list(model.base_features.parameters()) + list(model.ova_heads.parameters())
    
    opt = torch.optim.AdamW([
        {"params": shift_params, "lr": lr_shift},
        {"params": base_params, "lr": lr_base}
    ], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    
    tr_ld = make_loader(X_train_emb, X_train_stats, y_train)
    va_ld = make_loader(X_val_emb, X_val_stats, y_val, shuffle=False)
    
    best_f1, best_state, no_imp = -1.0, None, 0
    start_time = time.time()
    
    for ep in range(1, epochs + 1):
        model.train()
        for Xb_emb, Xb_stats, yb in tr_ld:
            opt.zero_grad()
            _, ev, _, _, _, _ = model(Xb_emb.to(device), Xb_stats.to(device))
            loss = edl_mse_loss(ev, yb.to(device), ep, n_classes, annealing_step=10)
            loss.backward()
            opt.step()
        sched.step()
        
        model.eval()
        with torch.no_grad():
            preds = []
            for Xb_e, Xb_s, _ in va_ld:
                _, _, _, _, prob, _ = model(Xb_e.to(device), Xb_s.to(device))
                preds.append(prob.argmax(1).cpu().numpy())
        val_f1 = f1_score(y_val, np.concatenate(preds), average="macro", zero_division=0)
        
        if ep % 10 == 0 or ep == epochs:
            log.info(f"      Epoch {ep}/{epochs} | Val F1: {val_f1:.4f} | Best: {best_f1:.4f}")
            
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience: 
                log.info(f"      Early stopping at epoch {ep}")
                break
                
    elapsed = time.time() - start_time
    log.info(f"      Phase 1 training completed in {elapsed:.1f}s")
            
    model.load_state_dict(best_state)
    if return_f1:
        return model, best_f1
    return model

def adapt_nnpu(model, X_pos_emb, X_pos_stats, y_pos, X_unl_emb, X_unl_stats, prior_p, n_classes, device, epochs=20):
    """Phase 2: Fine-tune all OVA heads using nnPU on Confident Target + Source vs Target Uncertain"""
    model = copy.deepcopy(model)
    model.train()
    
    # Freeze shift encoder and covariate branch to prevent breaking the learned domain mapping
    for param in model.shift_encoder.parameters(): param.requires_grad = False
    for param in model.covariate_branch.parameters(): param.requires_grad = False
        
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-5)
    
    X_pu_emb = np.vstack([X_pos_emb, X_unl_emb])
    X_pu_stats = np.vstack([X_pos_stats, X_unl_stats])
    y_pu = np.concatenate([y_pos, np.full(len(X_unl_emb), -1)]) # -1 marks unlabeled
    
    ld = make_loader(X_pu_emb, X_pu_stats, y=y_pu, batch_size=128, shuffle=True)
    
    for ep in range(1, epochs + 1):
        for Xb_emb, Xb_stats, yb in ld:
            logits, _, _, _, _, _ = model(Xb_emb.to(device), Xb_stats.to(device))
            yb = yb.to(device)
            
            total_loss = 0
            for k in range(n_classes):
                is_positive = (yb == k)
                total_loss += compute_nnpu_loss(logits, is_positive, k, prior_p[k])
                
            opt.zero_grad()
            total_loss.backward()
            opt.step()
    return model

@torch.no_grad()
def evaluate_model(model, X_emb, X_stats, y, device):
    model.eval()
    ld = make_loader(X_emb, X_stats, y, batch_size=256, shuffle=False)
    preds = []
    for Xb_e, Xb_s, _ in ld:
        _, _, _, _, prob, _ = model(Xb_e.to(device), Xb_s.to(device))
        preds.append(prob.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    return {
        "accuracy": accuracy_score(y, preds),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y, preds)
    }

def global_tune_disc_edl_hyperparams(X_all_emb, X_all_stats, y_all, n_classes, device, n_trials=10):
    """Run Optuna on a source split to find the best hyperparameters."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log.info("      [Optuna] Starting global hyperparameter search for DISC+EDL Phase 1...")

    def objective(trial):
        lr_base = trial.suggest_float("lr_base", 1e-4, 1e-2, log=True)
        lr_shift = trial.suggest_float("lr_shift", 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        
        _, best_f1 = train_disc_edl(
            X_all_emb, X_all_stats, y_all, n_classes, device,
            epochs=30, patience=10, lr_base=lr_base, lr_shift=lr_shift,
            weight_decay=weight_decay, return_f1=True,
        )
        return best_f1
        
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    
    log.info(f"      [Optuna] Best Params: {study.best_params} | Best Val F1: {study.best_value:.4f}")
    return study.best_params

# ── CV Loop ───────────────────────────────────────────────────────────────────

def run_cv_fold(fold_name, X_tr_emb, X_tr_stats, y_tr, X_te_emb, X_te_stats, y_te,
                n_classes, anchor_idx, device, hyperparams=None):
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")
    
    scaler_emb = StandardScaler()
    X_tr_emb = scaler_emb.fit_transform(X_tr_emb)
    X_te_emb = scaler_emb.transform(X_te_emb)
    
    scaler_stats = StandardScaler()
    X_tr_stats = scaler_stats.fit_transform(X_tr_stats)
    X_te_stats = scaler_stats.transform(X_te_stats)
    
    # 1. Train Pre-adaptation Model (DISC+EDL)
    lr_base = hyperparams["lr_base"] if hyperparams else 1e-3
    lr_shift = hyperparams["lr_shift"] if hyperparams else 1e-4
    weight_decay = hyperparams["weight_decay"] if hyperparams else 1e-4
    
    metrics = ["accuracy", "f1_macro", "kappa"]
    pre_results = {m: [] for m in metrics}
    post_results = {m: [] for m in metrics}
    n_runs = 3
    
    for run in range(n_runs):
        set_seed(config.RANDOM_SEED + run)
        log.info(f"  -> Run {run+1}/{n_runs}: Phase 1 (DISC+EDL on Source)...")
        
        model_pre = train_disc_edl(X_tr_emb, X_tr_stats, y_tr, n_classes, device, lr_base=lr_base, lr_shift=lr_shift, weight_decay=weight_decay)
        res_pre = evaluate_model(model_pre, X_te_emb, X_te_stats, y_te, device)
        for m in metrics: pre_results[m].append(res_pre[m])
        
        # 2. Extract Uncertainty and filter Target data
        model_pre.eval()
        with torch.no_grad():
            _, _, _, _, prob_te, u_te = model_pre(torch.tensor(X_te_emb, dtype=torch.float32).to(device),
                                                  torch.tensor(X_te_stats, dtype=torch.float32).to(device))
            prob_te = prob_te.cpu().numpy()
            u_te = u_te.cpu().numpy()
            pred_te = prob_te.argmax(1)
            
        median_u = np.median(u_te)
        # Target confident: low uncertainty across all classes
        confident_mask = (u_te < median_u)
        uncertain_mask = ~confident_mask
        
        # Positive Set = All Source + Confident Target
        X_pos_emb = np.vstack([X_tr_emb, X_te_emb[confident_mask]])
        X_pos_stats = np.vstack([X_tr_stats, X_te_stats[confident_mask]])
        y_pos = np.concatenate([y_tr, pred_te[confident_mask]])
        
        # Unlabeled Set = Uncertain Target
        X_unl_emb = X_te_emb[uncertain_mask]
        X_unl_stats = X_te_stats[uncertain_mask]
        
        # Calculate prior probability for each of the 8 classes
        prior_p = []
        total_samples = len(X_pos_emb) + len(X_unl_emb)
        for k in range(n_classes):
            prior_p.append((y_pos == k).sum() / total_samples)
        
        # 3. nnPU Adaptation
        if len(X_unl_emb) > 0:
            model_post = adapt_nnpu(model_pre, X_pos_emb, X_pos_stats, y_pos, X_unl_emb, X_unl_stats, prior_p, n_classes, device)
            res_post = evaluate_model(model_post, X_te_emb, X_te_stats, y_te, device)
        else:
            res_post = res_pre # Fallback if no uncertain samples (unlikely)
            
        for m in metrics: post_results[m].append(res_post[m])

    avg_pre = {m: np.mean(v) for m, v in pre_results.items()}
    avg_post = {m: np.mean(v) for m, v in post_results.items()}
    
    log.info(f"     Pre-Adaptation (Zero-Shot) [Avg of 3] | Acc: {avg_pre['accuracy']:.4f}, F1: {avg_pre['f1_macro']:.4f}")
    log.info(f"     Post-Adaptation (nnPU)     [Avg of 3] | Acc: {avg_post['accuracy']:.4f}, F1: {avg_post['f1_macro']:.4f}")
    
    return {"Baseline": avg_pre, "DISC_EDL_nnPU": avg_post}

def print_master_table(agg_data, cv_type, model_id):
    log.info(f"\n### {cv_type.upper()} Domain Shift (Mega-Pipeline)\n")
    log.info(f"| Foundation Model | Pre-Adapt Acc | Pre-Adapt F1 | Post-Adapt Acc | Post-Adapt F1 | $\\Delta$ Accuracy | 60% Threshold |")
    log.info(f"|---|---|---|---|---|---|---|")
    
    b_acc = np.mean(agg_data["Baseline"]["Target_Acc"])
    b_f1  = np.mean(agg_data["Baseline"]["Target_F1"])
    
    d_acc = np.mean(agg_data["DISC_EDL_nnPU"]["Target_Acc"])
    d_f1  = np.mean(agg_data["DISC_EDL_nnPU"]["Target_F1"])
    
    delta = d_acc - b_acc
    delta_str = f"+{delta*100:.2f}%" if delta > 0 else f"{delta*100:.2f}%"
    threshold = "Pass" if d_acc >= DISCARD_THRESHOLD else "X Fail"
    
    log.info(f"| **{model_id.upper()}** | {b_acc*100:.2f}% | {b_f1*100:.2f}% | {d_acc*100:.2f}% | {d_f1*100:.2f}% | {delta_str} | {threshold} |")

def aggregate_results(fold_results):
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Baseline", "DISC_EDL_nnPU"]
    agg = {m: {met: [] for met in metrics} for m in methods}
    for fold in fold_results.values():
        for m in methods:
            agg[m]["Target_Acc"].append(fold[m]["accuracy"])
            agg[m]["Target_F1"].append(fold[m]["f1_macro"])
            agg[m]["Target_Kappa"].append(fold[m]["kappa"])
    return agg

def load_stats_filtered():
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["prithvi"])
    parser.add_argument("--anchor-class", type=int, default=4, help="Internal class ID for Corn (default=4)")
    parser.add_argument("--global-tune", action="store_true", help="Run Optuna on a 20% global subset to find robust hyperparams")
    parser.add_argument("--n-trials", type=int, default=10, help="Number of Optuna trials for global tuning")
    args = parser.parse_args()
    
    
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(run_id)
    
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Run ID: {run_id} | Device: {device}")
    
    master_results = {}
    
    for model_id in args.models:
        log.info(f"\n{'#'*80}\n## PROCESSING MODEL: {model_id.upper()}\n{'#'*80}")
        try:
            X_tr_emb, y_tr, X_te_emb, y_te, class_names = load_embeddings_filtered(model_id)
            X_tr_stats, X_te_stats = load_stats_filtered()
            
            X_all_emb = np.concatenate([X_tr_emb, X_te_emb], axis=0)
            X_all_stats = np.concatenate([X_tr_stats, X_te_stats], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            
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
            X_all_emb, X_all_stats, y_all, years, patch_ids = X_all_emb[:min_len], X_all_stats[:min_len], y_all[:min_len], years[:min_len], patch_ids[:min_len]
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
            
            best_hyperparams = global_tune_disc_edl_hyperparams(
                X_all_emb[tune_mask], X_all_stats[tune_mask], y_all[tune_mask], 
                n_classes, device, n_trials=args.n_trials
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
                n_classes, args.anchor_class, device, best_hyperparams
            )

        agg_temporal = aggregate_results(temporal_results)
        print_master_table(agg_temporal, "Temporal", model_id)

        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid_emb, X_valid_stats, y_valid, p_valid = X_all_emb[valid_mask], X_all_stats[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        
        log.info(f"\n--- SPATIAL CV: 5-fold GroupKFold ---")
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid_emb, y_valid, groups=p_valid)):
            spatial_results[f"Fold_{fold}"] = run_cv_fold(
                f"Spatial_Fold_{fold}",
                X_valid_emb[tr_idx], X_valid_stats[tr_idx], y_valid[tr_idx],
                X_valid_emb[te_idx], X_valid_stats[te_idx], y_valid[te_idx],
                n_classes, args.anchor_class, device, best_hyperparams
            )

        agg_spatial = aggregate_results(spatial_results)
        print_master_table(agg_spatial, "Spatial", model_id)

        master_results[model_id] = {"temporal_agg": agg_temporal, "spatial_agg": agg_spatial}

    out_json = config.RESULTS_JSON_DIR / f"disc_edl_nnpu_{run_id}.json"
    with open(out_json, "w") as f: json.dump(master_results, f, indent=2)
    log.info(f"\nSaved full results to {out_json}")

if __name__ == "__main__":
    main()
