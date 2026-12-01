#!/usr/bin/env python3
"""
17_fisher_dora_optuna_cv.py
----------------------------
DoRA (Weight-Decomposed Low-Rank Adaptation) with Optuna Hyperparameter Tuning
and Fisher EWC regularization, evaluated via Temporal + Spatial Cross-Validation.

This script combines three techniques:
  1. DoRA: Decomposes the weight update into magnitude (m) and direction (LoRA),
     giving finer geometric control over the decision boundary than standard LoRA.
  2. Optuna: Automatically searches for the best learning rate, weight decay, and
     LoRA rank before running the final CV evaluation.
  3. Fisher EWC: Optionally applies Elastic Weight Consolidation to protect
     source-domain knowledge during few-shot adaptation.

Architecture (DoRAMLP):
  Input (768-dim frozen FM embedding)
    -> DoRALinear(768, hidden) with learnable magnitude + LoRA direction
    -> LayerNorm -> GELU -> Dropout
    -> DoRALinear(hidden, n_classes) with learnable magnitude + LoRA direction
    -> Logits

Cross-Validation:
  - Temporal CV: Leave-One-Year-Out across 2020-2024
  - Spatial CV: 5-fold GroupKFold by patch_id (prevents geographic leakage)

Input:
  embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy
  embeddings/train_labels_y.npy, embeddings/test_labels_y.npy
  embeddings/metadata_years.npy, embeddings/metadata_patch_ids.npy

Output:
  results/fisher_dora_optuna_cv_{model}_{timestamp}.json
  results/logs/17_fisher_dora_optuna_{exp_name}.log

Usage:
    cd crop_ml_experiments
    python scripts/17_fisher_dora_optuna_cv.py --models prithvi
    python scripts/17_fisher_dora_optuna_cv.py --models prithvi dofa croma --n-trials 20

Dependencies:
    Imports DoRA modules and data loading from 12_lora.py via importlib.
"""
import sys, os, json, time, copy, logging, argparse
import optuna
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, cohen_kappa_score
import pandas as pd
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
if not fisher_path.exists():
    fisher_path = Path.cwd() / "12_lora.py"

spec = importlib.util.spec_from_file_location("fisher_lora", fisher_path)
fisher_lora = importlib.util.module_from_spec(spec)
sys.modules["fisher_lora"] = fisher_lora
spec.loader.exec_module(fisher_lora)

load_embeddings_filtered = fisher_lora.load_embeddings_filtered
evaluate = fisher_lora.evaluate
make_loader = fisher_lora.make_loader
compute_fisher_diagonal = fisher_lora.compute_fisher_diagonal

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

log = logging.getLogger(__name__)

# Unique per-execution timestamp (checklist #4/#5/#12): every log, result, plot and
# epoch CSV carries it, so no run can ever overwrite a previous one.
RUN_ID = time.strftime("%Y%m%d_%H%M%S")


def setup_logging(exp_name):
    """
    Console + dated file handler.

    Pre-2026-08-04 this wrote `17_fisher_dora_optuna_{exp_name}.log` with mode="w" and
    NO timestamp, so re-running the same experiment name silently destroyed the
    previous run's log. Checklist #4 requires dated logs that are never overwritten.
    """
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    log_path = config.LOGS_DIR / f"17_fisher_dora_optuna_{exp_name}_{RUN_ID}.log"
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    log.addHandler(fh)
    log.info(f"Run ID: {RUN_ID} | Log: {log_path}")   # checklist #5
    return log_path

# ── DoRA Modules ─────────────────────────────────────────────────────────────

class DoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r

        self.lora_A = nn.Parameter(torch.zeros(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)

        with torch.no_grad():
            W = self.linear.weight.data
            self.magnitude = nn.Parameter(W.norm(dim=1, keepdim=False).clone())

    def forward(self, x):
        lora_delta = (self.lora_A @ self.lora_B).T
        W_adapted = self.linear.weight + self.scaling * lora_delta
        W_norm = W_adapted.norm(dim=1, keepdim=True).clamp(min=1e-8)
        W_direction = W_adapted / W_norm
        W_final = self.magnitude.unsqueeze(1) * W_direction
        return F.linear(x, W_final, self.linear.bias)

    def freeze_base(self):
        self.linear.weight.requires_grad = False
        self.linear.bias.requires_grad = False

    def unfreeze_all(self):
        self.linear.weight.requires_grad = True
        self.linear.bias.requires_grad = True

class DoRAMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int, dropout: float = 0.3, lora_r: int = 8):
        super().__init__()
        self.proj = DoRALinear(input_dim, hidden_dim, r=lora_r)
        self.ln   = nn.LayerNorm(hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = DoRALinear(hidden_dim, n_classes, r=min(lora_r, n_classes))

    def forward(self, x):
        z = self.proj(x)
        z_act = self.act(self.ln(z))
        z_drop = self.drop(z_act)
        return self.head(z_drop)

    def freeze_base_for_dora(self):
        self.proj.freeze_base()
        self.head.freeze_base()

    def unfreeze_all(self):
        self.proj.unfreeze_all()
        self.head.unfreeze_all()

# ── Training Functions ───────────────────────────────────────────────────────

def train_source(X_tr, y_tr, n_classes, device, lora_r=8, epochs=100, patience=20):
    X_train, X_val, y_train, y_val = train_test_split(X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr)
    model = DoRAMLP(X_tr.shape[1], 256, n_classes, lora_r=lora_r).to(device)
    model.unfreeze_all()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    tr_ld = make_loader(X_train, y_train)
    va_ld = make_loader(X_val, y_val, shuffle=False)

    best_f1, best_state, no_imp = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for Xb, yb in tr_ld:
            opt.zero_grad()
            loss = crit(model(Xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in va_ld]).cpu().numpy()
        val_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        
        if val_f1 > best_f1:
            best_f1, best_state, no_imp = val_f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
            if no_imp >= patience: break

    model.load_state_dict(best_state)
    return model, X_val, y_val

def finetune_dora_fisher(
    model_init, fisher, X_ft, y_ft, X_eval, y_eval, n_classes, device, 
    lambda_ewc=0.0, epochs=50, base_lr=5e-4, mag_lr_multiplier=1.0, 
    silent=False, reset_dora=False, epoch_log_tag=""
):
    """Fine-tune a DoRAMLP with optional Fisher EWC on direction params.

    Args:
        epoch_log_tag: If non-empty, save epoch-level CSV to EPOCH_LOGS_DIR.
    """
    model = copy.deepcopy(model_init).to(device)
    model.freeze_base_for_dora()
    
    if reset_dora:
        for mod in model.modules():
            if isinstance(mod, DoRALinear):
                nn.init.normal_(mod.lora_A, std=0.02)
                nn.init.zeros_(mod.lora_B)
                with torch.no_grad():
                    mod.magnitude.copy_(mod.linear.weight.data.norm(dim=1))

    ref_params = {n: p.data.clone() for n, p in model.named_parameters()}
    
    # EWC targets: Active direction matrices only. Exclude Magnitude.
    ewc_names = set()
    if fisher is not None and lambda_ewc > 0:
        ewc_names = {n for n, p in model.named_parameters() if p.requires_grad and 'magnitude' not in n and 'ln.' not in n}

    mag_params = []
    dir_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if 'magnitude' in n:
            mag_params.append(p)
        else:
            dir_params.append(p)

    opt = torch.optim.AdamW([
        {'params': dir_params, 'lr': base_lr},
        {'params': mag_params, 'lr': base_lr * mag_lr_multiplier}
    ], weight_decay=1e-5)
    
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    tr_ld = make_loader(X_ft, y_ft, batch_size=min(32, len(X_ft)))
    va_ld = make_loader(X_eval, y_eval, batch_size=256, shuffle=False)

    epoch_rows = []  # For CSV logging (checklist #14)
    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        batches = 0
        for Xb, yb in tr_ld:
            Xb, yb = Xb.to(device), yb.to(device)
            loss = crit(model(Xb), yb)
            
            # Applying EWC exclusively to Direction
            if fisher is not None and lambda_ewc > 0 and ewc_names:
                ewc = torch.tensor(0.0, device=device)
                for n, p in model.named_parameters():
                    if n in ewc_names and n in fisher and n in ref_params:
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
            preds = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in va_ld]).cpu().numpy()
        acc = accuracy_score(y_eval, preds)
        f1 = f1_score(y_eval, preds, average="macro", zero_division=0)

        epoch_rows.append({"epoch": ep, "loss": round(ep_loss, 5),
                           "val_acc": round(acc, 5), "val_f1": round(f1, 5)})
        
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}

    # Save epoch-level CSV (checklist #14)
    if epoch_log_tag and epoch_rows:
        csv_path = config.EPOCH_LOGS_DIR / f"epoch_log_{epoch_log_tag}_{RUN_ID}.csv"
        pd.DataFrame(epoch_rows).to_csv(csv_path, index=False)

    model.load_state_dict(best_state)
    return model

# ── Optuna Search ────────────────────────────────────────────────────────────

def sample_shots(X, y, n_shot, n_classes):
    if n_shot == 0:
        return np.array([], dtype=int), np.arange(len(y))
    ft_idx = []
    for c in range(n_classes):
        c_idx = np.where(y == c)[0]
        if len(c_idx) == 0: continue
        chosen = np.random.choice(c_idx, min(n_shot, len(c_idx)), replace=False)
        ft_idx.extend(chosen)
    ft_idx = np.array(ft_idx)
    eval_idx = np.array([i for i in range(len(y)) if i not in set(ft_idx)])
    return ft_idx, eval_idx

def tune_fisher_dora(source_model, fisher, X_tr, y_tr, n_classes, device, n_trials=10):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log.info("      [Optuna] Tuning Differential LRs and Lambda EWC on Source...")
    
    # 5-shot proxy on source data
    ft_idx, eval_idx = sample_shots(X_tr, y_tr, 5, n_classes)
    
    def objective(trial):
        base_lr = trial.suggest_float("base_lr", 1e-5, 5e-3, log=True)
        mag_lr_multiplier = trial.suggest_float("mag_lr_multiplier", 1.0, 30.0)
        lam_ewc = trial.suggest_float("lambda_ewc", 10.0, 10000.0, log=True)
        
        m = finetune_dora_fisher(
            source_model, fisher, X_tr[ft_idx], y_tr[ft_idx], X_tr[eval_idx], y_tr[eval_idx],
            n_classes, device, lambda_ewc=lam_ewc, epochs=20, 
            base_lr=base_lr, mag_lr_multiplier=mag_lr_multiplier, silent=True, reset_dora=False
        )
        return evaluate(m, X_tr[eval_idx], y_tr[eval_idx], device)["accuracy"]
        
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    log.info(f"      [Optuna] Best Params: {study.best_params} | Best Source Val Acc: {study.best_value:.4f}")
    return study.best_params

# ── CV Loop ──────────────────────────────────────────────────────────────────

def run_cv_fold(fold_name, X_tr, y_tr, X_te, y_te, n_classes, ranks, shots, device, model_id, n_runs=3, tune=True, n_trials=10):
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Frozen", "NaiveDoRA", "FisherDoRA"]
    results = {r: {s: {m: {met: [] for met in metrics} for m in methods} for s in shots} for r in ranks}

    for lora_r in ranks:
        log.info(f"\n  --> Pre-training Source DoRA with Rank {lora_r}")
        source_model, _, _ = train_source(X_tr, y_tr, n_classes, device, lora_r=lora_r, epochs=100)
        
        base_te = evaluate(source_model, X_te, y_te, device)
        log.info(f"      [Rank {lora_r}] Frozen Zero-Shot: Target={base_te['accuracy']:.4f}")
        
        log.info("      Computing Fisher diagonal on Source Data...")
        fisher = compute_fisher_diagonal(source_model, X_tr, y_tr, device, n_samples=500)
        
        if tune:
            try:
                best_params = tune_fisher_dora(source_model, fisher, X_tr, y_tr, n_classes, device, n_trials)
                base_lr = best_params["base_lr"]
                mag_mult = best_params["mag_lr_multiplier"]
                lam_ewc = best_params["lambda_ewc"]
            except Exception as e:
                log.warning(f"      [Optuna] Tuning failed: {e}. Falling back to defaults.")
                base_lr, mag_mult, lam_ewc = 5e-4, 5.0, 1000.0
        else:
            base_lr, mag_mult, lam_ewc = 5e-4, 5.0, 1000.0

        for n_shot in shots:
            log.info(f"    --> Evaluating {n_shot}-shot")
            for run in range(n_runs):
                # Per-run seed for reproducible shot sampling
                np.random.seed(config.RANDOM_SEED + run)

                if n_shot == 0:
                    for meth in methods:
                        results[lora_r][0][meth]["Target_Acc"].append(base_te["accuracy"])
                        results[lora_r][0][meth]["Target_F1"].append(base_te["f1_macro"])
                        results[lora_r][0][meth]["Target_Kappa"].append(base_te.get("kappa", 0))
                    continue

                ft_idx, eval_idx = sample_shots(X_te, y_te, n_shot, n_classes)
                if len(eval_idx) == 0: eval_idx = ft_idx
                X_ft, y_ft = X_te[ft_idx], y_te[ft_idx]
                X_eval, y_eval = X_te[eval_idx], y_te[eval_idx]

                run_tag = f"{model_id}_{fold_name}_r{lora_r}_s{n_shot}_run{run}"

                # NaiveDoRA: Fine-tune without EWC. We use reset_dora=True here because 
                # this is the standard DoRA baseline trick that worked best previously.
                # ── CRITICAL FIX (2026-08-04): test-set leakage in model selection ──
                # X_eval/y_eval (the HELD-OUT set) was passed in as the selection set.
                # finetune_dora_fisher picks its checkpoint by argmax accuracy over the
                # epochs, so the returned model was the best-of-50 ON TEST and was then
                # scored on that same split by evaluate() below.
                #
                # Every NaiveDoRA / FisherDoRA number produced before this date is
                # optimistically biased. It also made the DoRA-vs-LoRA comparison unfair,
                # because 12_lora.py selects on the SUPPORT set and never leaked.
                #
                # Fix: select on the support set (X_ft), matching 12_lora.py.
                # The held-out split is now touched exactly once, by evaluate().
                naive_m = finetune_dora_fisher(
                    source_model, fisher=None, X_ft=X_ft, y_ft=y_ft, X_eval=X_ft, y_eval=y_ft,
                    n_classes=n_classes, device=device, lambda_ewc=0.0, epochs=50,
                    base_lr=base_lr, mag_lr_multiplier=mag_mult, silent=True, reset_dora=True,
                    epoch_log_tag=f"{run_tag}_naiveDora"
                )
                n_te = evaluate(naive_m, X_eval, y_eval, device)

                # FisherDoRA: EWC on Direction, Free Magnitude.
                # CRITICAL: reset_dora=False! We MUST retain the source-trained LoRA parameters 
                # so that EWC can actually lock onto their learned geometric values!
                # Same leakage fix as NaiveDoRA above: select on the support set, not
                # on the held-out split. reset_dora stays False here deliberately -- EWC
                # must anchor to the SOURCE-TRAINED adapter values, so resetting them
                # first would anchor to a fresh random init and make the penalty
                # meaningless.
                fisher_m = finetune_dora_fisher(
                    source_model, fisher=fisher, X_ft=X_ft, y_ft=y_ft, X_eval=X_ft, y_eval=y_ft,
                    n_classes=n_classes, device=device, lambda_ewc=lam_ewc, epochs=50,
                    base_lr=base_lr, mag_lr_multiplier=mag_mult, silent=True, reset_dora=False,
                    epoch_log_tag=f"{run_tag}_fisherDora"
                )
                f_te = evaluate(fisher_m, X_eval, y_eval, device)

                results[lora_r][n_shot]["Frozen"]["Target_Acc"].append(base_te["accuracy"])
                results[lora_r][n_shot]["Frozen"]["Target_F1"].append(base_te["f1_macro"])
                results[lora_r][n_shot]["Frozen"]["Target_Kappa"].append(base_te.get("kappa", 0))
                
                results[lora_r][n_shot]["NaiveDoRA"]["Target_Acc"].append(n_te["accuracy"])
                results[lora_r][n_shot]["NaiveDoRA"]["Target_F1"].append(n_te["f1_macro"])
                results[lora_r][n_shot]["NaiveDoRA"]["Target_Kappa"].append(n_te.get("kappa", 0))
                
                results[lora_r][n_shot]["FisherDoRA"]["Target_Acc"].append(f_te["accuracy"])
                results[lora_r][n_shot]["FisherDoRA"]["Target_F1"].append(f_te["f1_macro"])
                results[lora_r][n_shot]["FisherDoRA"]["Target_Kappa"].append(f_te.get("kappa", 0))

    return results

def aggregate_cv_results(all_folds_results, ranks, shots):
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Frozen", "NaiveDoRA", "FisherDoRA"]
    agg = {r: {s: {m: {met: [] for met in metrics} for m in methods} for s in shots} for r in ranks}
    for fold_res in all_folds_results.values():
        for r in ranks:
            for s in shots:
                for m in methods:
                    for met in metrics:
                        agg[r][s][m][met].extend(fold_res[r][s][m][met])
    return agg

def print_master_table(agg_data, ranks, shots, cv_type, model_id):
    log.info(f"\n\n### {cv_type.upper()} Domain Shift: FISHER-DORA\n")
    log.info(f"| Foundation Model | Rank | Shots | Frozen Acc | NaiveDoRA Acc | FisherDoRA Acc | FisherDoRA F1 | $\\Delta$ Accuracy | Verdict |")
    log.info(f"|---|---|---|---|---|---|---|---|---|")
    for r in ranks:
        for s in shots:
            if s == 0: continue
            f_acc = np.mean(agg_data[r][s]["Frozen"]["Target_Acc"])
            n_acc = np.mean(agg_data[r][s]["NaiveDoRA"]["Target_Acc"])
            d_acc = np.mean(agg_data[r][s]["FisherDoRA"]["Target_Acc"])
            d_f1  = np.mean(agg_data[r][s]["FisherDoRA"]["Target_F1"])
            
            delta = d_acc - f_acc
            delta_str = f"+{delta*100:.2f}%" if delta > 0 else f"{delta*100:.2f}%"
            verdict = "SUCCESS" if d_acc >= 0.60 else "FAILED"
            log.info(f"| **{model_id.upper()}** | {r} | {s} | {f_acc*100:.2f}% | {n_acc*100:.2f}% | {d_acc*100:.2f}% | {d_f1*100:.2f}% | {delta_str} | {verdict} |")
    log.info("\n")

def plot_confusion_matrix(y_true, y_pred, class_names, title, out_path):
    """Save a confusion matrix heatmap (checklist #17)."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Directional Fisher-DoRA with Optuna")
    parser.add_argument("--models", nargs="+", type=str, default=None,
                        help="List of models to process. If None, auto-detects from embeddings folder.")
    parser.add_argument("--ranks", nargs="+", type=int, default=[16])
    parser.add_argument("--shots", nargs="+", type=int, default=[0, 1, 5, 20])
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--exp-name", type=str, default="fisher_dora")
    parser.add_argument("--tune", action="store_true", default=False,
                        help="Run Optuna to tune LR, magnitude multiplier, lambda_ewc")
    parser.add_argument("--n-trials", type=int, default=10)
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"multi_{args.exp_name}_{timestamp}"
    setup_logging(exp_suffix)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)

    if args.models:
        models_to_run = args.models
    else:
        models_to_run = [f.stem.replace("_train_X", "")
                         for f in config.EMBEDDINGS_DIR.rglob("*_train_X.npy")]
        log.info(f"Auto-detected models: {models_to_run}")

    log.info(f"Starting Directional Fisher-DoRA Grid Search: {exp_suffix}")
    master_results = {}

    for model_id in models_to_run:
        log.info(f"\n{'#'*80}\n## PROCESSING MODEL: {model_id.upper()}\n{'#'*80}")
        try:
            X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
            X_all = np.concatenate([X_tr, X_te], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            years = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")

            if config.FILTER_TO_PRESENT_CLASSES:
                # Load raw (unfiltered) labels to create metadata mask.
                # Labels may be in different locations depending on pipeline version.
                emb_dir = config.EMBEDDINGS_DIR
                mdl_dir = emb_dir / model_id
                y_tr_raw = y_te_raw = None
                for cand_tr, cand_te in [
                    (mdl_dir / f"{model_id}_train_labels_y.npy", mdl_dir / f"{model_id}_test_labels_y.npy"),
                    (mdl_dir / "train_labels_y.npy", mdl_dir / "test_labels_y.npy"),
                    (emb_dir / f"{model_id}_train_labels_y.npy", emb_dir / f"{model_id}_test_labels_y.npy"),
                    (emb_dir / "train_labels_y.npy", emb_dir / "test_labels_y.npy"),
                ]:
                    if cand_tr.exists() and cand_te.exists():
                        y_tr_raw = np.load(cand_tr)
                        y_te_raw = np.load(cand_te)
                        break

                if y_tr_raw is not None:
                    all_mask = np.concatenate([np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES),
                                               np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)], axis=0)
                    # BUG FIX (2026-08-04): this guard silently SKIPPED filtering on a length
                    # mismatch, leaving metadata unfiltered while embeddings were filtered -- so
                    # every downstream years/patch_id mask indexed the wrong rows. Same pattern
                    # fixed in 18_ensemble_fusion_cv.py on 2026-08-03. A guard that silently
                    # skips turns a loud crash into wrong numbers; it must raise.
                    if len(years) != len(all_mask):
                        raise RuntimeError(
                            f"Metadata length {len(years)} != raw label count {len(all_mask)} "
                            f"for '{model_id}'. Regenerate metadata alongside the embeddings."
                        )
                    years, patch_ids = years[all_mask], patch_ids[all_mask]
                else:
                    log.warning(f"  Could not find raw label files for {model_id}, skipping metadata filter")
        except Exception as e:
            log.error(f"Failed to load data for {model_id}. Error: {e}")
            continue

        temporal_results = {}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask = (years == test_year)
            if test_mask.sum() < 50: continue
            temporal_results[f"Year_{test_year}"] = run_cv_fold(
                f"Temporal_Year_{test_year}", X_all[train_mask], y_all[train_mask],
                X_all[test_mask], y_all[test_mask], n_classes, args.ranks, args.shots, device, model_id, args.n_runs, args.tune, args.n_trials
            )
        agg_temporal = aggregate_cv_results(temporal_results, args.ranks, args.shots)
        print_master_table(agg_temporal, args.ranks, args.shots, "Temporal", model_id)

        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid, y_valid, p_valid = X_all[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid, y_valid, groups=p_valid)):
            spatial_results[f"Fold_{fold}"] = run_cv_fold(
                f"Spatial_Fold_{fold}", X_valid[tr_idx], y_valid[tr_idx],
                X_valid[te_idx], y_valid[te_idx], n_classes, args.ranks, args.shots, device, model_id, args.n_runs, args.tune, args.n_trials
            )
        agg_spatial = aggregate_cv_results(spatial_results, args.ranks, args.shots)
        print_master_table(agg_spatial, args.ranks, args.shots, "Spatial", model_id)

        master_results[model_id] = {"temporal_agg": agg_temporal, "spatial_agg": agg_spatial}

        # Incremental save after each model (prevents total data loss on crash)
        out_json = config.RESULTS_JSON_DIR / f"fisher_dora_cv_results_{exp_suffix}.json"
        with open(out_json, "w") as f:
            json.dump(master_results, f, indent=2)
        log.info(f"  [Incremental save] {len(master_results)}/{len(args.models)} models done -- results saved to {out_json}")

    out_json = config.RESULTS_JSON_DIR / f"fisher_dora_cv_results_{exp_suffix}.json"
    log.info(f"\n[DONE] Saved complete multi-model Fisher-DoRA results to {out_json}")

if __name__ == "__main__":
    main()
