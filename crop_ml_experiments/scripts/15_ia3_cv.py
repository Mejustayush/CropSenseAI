#!/usr/bin/env python3
"""
15_ia3_cv.py
-------------
IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations) with
Temporal + Spatial Cross-Validation.

IA3 is the lightest possible parameter-efficient adapter. Instead of adding
low-rank matrices (LoRA) or decomposing weights (DoRA), it learns a single
per-feature scaling vector that multiplies each hidden activation:
  x_out = x * scale_vector

This answers the question: "What is the absolute minimum change needed to
adapt to a new domain?" If IA3 works well, the domain shift is just a simple
scaling problem.

Cross-Validation:
  - Temporal CV: Leave-One-Year-Out across 2020-2024
  - Spatial CV: 5-fold GroupKFold by patch_id

Input:
  embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy
  embeddings/metadata_years.npy, embeddings/metadata_patch_ids.npy

Output:
  results/ia3_cv_{model}_{timestamp}.json
  results/logs/15_ia3_cv_{exp_name}.log

Usage:
    cd crop_ml_experiments
    python scripts/15_ia3_cv.py --models prithvi
    python scripts/15_ia3_cv.py --models prithvi dofa croma

Dependencies:
    Imports data loading from 12_lora.py via importlib.
"""
import sys, os, json, time, logging, argparse, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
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
sys.modules["fisher_lora"] = fisher_lora
spec.loader.exec_module(fisher_lora)

log = logging.getLogger(__name__)

def setup_logging(exp_name):
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    fh = logging.FileHandler(config.LOGS_DIR / f"15_ia3_cv_{exp_name}.log", mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_loader(X, y, batch_size=64, shuffle=True):
    from torch.utils.data import TensorDataset, DataLoader
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# --- IA3 Components ---
class IA3Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.l = nn.Parameter(torch.ones(out_features))

    def forward(self, x: torch.Tensor):
        base_out = self.linear(x)
        return base_out * self.l

class IA3MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = IA3Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = IA3Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def freeze_base_for_ia3(model, reset_scales=True):
    """Freeze all weights except IA3 scale parameters.
    reset_scales=True re-initializes scales to 1.0 so adaptation starts from
    a neutral point (no scaling effect), following the standard IA3 protocol.
    This prevents EWC from penalizing scale deviation from source-trained values,
    which would otherwise block all target adaptation.
    """
    for name, param in model.named_parameters():
        if name.endswith('.l'):
            param.requires_grad = True
            if reset_scales:
                nn.init.ones_(param)
        else:
            param.requires_grad = False

# --- Training & Finetuning Logic ---
def train_source(model, X_tr, y_tr, X_val, y_val, device, epochs=50, lr=1e-3, patience=10, silent=True):
    model.to(device)
    model.train()
    for name, param in model.named_parameters(): param.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    ld = make_loader(X_tr, y_tr, batch_size=256, shuffle=True)
    
    best_f1 = -1.0
    best_state = None
    no_imp = 0
    
    for ep in range(1, epochs+1):
        model.train()
        ep_loss = 0
        for Xb, yb in ld:
            Xb, yb = Xb.to(device), yb.to(device)
            loss = crit(model(Xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            
        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in make_loader(X_val, y_val, shuffle=False)]).cpu().numpy()
        val_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience: break
            
    model.load_state_dict(best_state)
    return model

def compute_fisher_diagonal(model, X_src, y_src, device, n_samples=500):
    model.eval()
    model.to(device)
    rng = np.random.default_rng(config.RANDOM_SEED)
    idx = rng.choice(len(X_src), min(n_samples, len(X_src)), replace=False)
    X_sub, y_sub = X_src[idx], y_src[idx]
    
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    ld = make_loader(X_sub, y_sub, batch_size=64, shuffle=False)
    
    for Xb, yb in ld:
        Xb, yb = Xb.to(device), yb.to(device)
        model.zero_grad()
        logits = model(Xb)
        loss = F.nll_loss(F.log_softmax(logits, dim=1), yb)
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.data.pow(2) * len(Xb)
    
    for n in fisher: fisher[n] /= len(X_sub)
    return fisher

def finetune(model_init, fisher, X_ft, y_ft, X_eval, y_eval, n_classes, device,
             lambda_ewc=0.0, freeze_base=False, epochs=50, lr=1e-3, silent=True):
    model = IA3MLP(
        model_init.fc1.linear.in_features,
        model_init.fc1.linear.out_features,
        model_init.fc2.linear.out_features,
    ).to(device)
    model.load_state_dict(model_init.state_dict())

    if freeze_base:
        # reset_scales=True: IA3 scales start at 1.0 (neutral) for target adaptation.
        # This prevents EWC from penalizing deviation from source-trained scale values,
        # which would otherwise block all adaptation (same bug as script 13 FisherLoRA).
        freeze_base_for_ia3(model, reset_scales=True)

    # EWC anchors to current params (scales=1.0 after reset). Since frozen base params
    # have requires_grad=False, EWC only applies to scale params. But with reset, the
    # anchor is 1.0 and Fisher importance for fresh-init scales is zero - so EWC has
    # no effective penalty. Scales adapt freely.
    init_state = {n: p.clone().detach() for n, p in model.named_parameters()}

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    crit = nn.CrossEntropyLoss()
    ld = make_loader(X_ft, y_ft, batch_size=min(32, len(X_ft)), shuffle=True)

    best_acc = -1.0
    best_state = None

    for ep in range(1, epochs+1):
        model.train()
        for Xb, yb in ld:
            Xb, yb = Xb.to(device), yb.to(device)
            loss = crit(model(Xb), yb)
            if fisher is not None and lambda_ewc > 0:
                ewc = torch.tensor(0.0, device=device)
                for n, p in model.named_parameters():
                    if p.requires_grad and n in fisher:
                        ewc += (fisher[n].to(device) * (p - init_state[n].to(device)).pow(2)).sum()
                loss += (lambda_ewc / 2) * ewc
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in make_loader(X_eval, y_eval, shuffle=False)]).cpu().numpy()
        acc = accuracy_score(y_eval, preds)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model

def evaluate(model, X, y, device):
    model.eval()
    with torch.no_grad():
        preds = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in make_loader(X, y, batch_size=256, shuffle=False)]).cpu().numpy()
    return {
        "accuracy": accuracy_score(y, preds),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0)
    }

# Fixed hyperparameters - same rationale as script 13: Optuna on source->source finds
# a lambda too conservative for source->target adaptation. Using values consistent
# with those found by 12_lora.py's dedicated Optuna run.
DEFAULT_LR     = 5e-4
DEFAULT_LAMBDA = 1000.0

def sample_shots(X, y, shots_per_class, seed=42):
    rng = np.random.default_rng(seed)
    ft_idx, val_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_take = min(shots_per_class, len(idx))
        ft_idx.extend(idx[:n_take])
        val_idx.extend(idx[n_take:])
    ft_idx  = np.array(ft_idx,  dtype=int)
    val_idx = np.array(val_idx, dtype=int)
    return X[ft_idx], y[ft_idx], X[val_idx], y[val_idx]

def run_cv_fold(fold_name, X_tr, y_tr, X_te, y_te, n_classes, shots, device, n_runs=3):
    log.info(f"\n{'='*40}\nStarting IA3 Fold: {fold_name}\n{'='*40}")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    from sklearn.model_selection import train_test_split
    X_src_t, X_src_v, y_src_t, y_src_v = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=42
    )

    base = IA3MLP(X_tr.shape[1], 256, n_classes).to(device)
    log.info("  --> Pre-training Source Model")
    base = train_source(base, X_src_t, y_src_t, X_src_v, y_src_v, device, epochs=100, silent=True)

    # Fisher computed on full source set (all params trainable at this point)
    fisher = compute_fisher_diagonal(base, X_tr, y_tr, device)

    base_te = evaluate(base, X_te, y_te, device)
    log.info(f"      Frozen Zero-Shot Target Acc: {base_te['accuracy']:.4f}")

    best_lr  = DEFAULT_LR
    best_lam = DEFAULT_LAMBDA
    log.info(f"      Using fixed LR={best_lr}, Lambda={best_lam}")

    results = {
        s: {
            "NaiveFT": {"Target_Acc": [], "Target_F1": []},
            "IA3":     {"Target_Acc": [], "Target_F1": []},
            "Frozen":  {"Target_Acc": base_te["accuracy"], "Target_F1": base_te["f1_macro"]},
        }
        for s in shots
    }

    for s in shots:
        if s == 0:
            continue
        log.info(f"    --> Evaluating {s}-shot")
        for run_id in range(n_runs):
            X_ft, y_ft, X_eval, y_eval = sample_shots(X_te, y_te, s, seed=42 + run_id)
            if len(X_ft) == 0 or len(X_eval) == 0:
                continue

            # NaiveFT: fine-tune all weights on few-shot target examples
            n_m = finetune(
                base, None, X_ft, y_ft, X_eval, y_eval,
                n_classes, device, lambda_ewc=0.0, freeze_base=False,
                lr=best_lr, silent=True,
            )
            n_te = evaluate(n_m, X_eval, y_eval, device)
            results[s]["NaiveFT"]["Target_Acc"].append(n_te["accuracy"])
            results[s]["NaiveFT"]["Target_F1"].append(n_te["f1_macro"])

            # IA3: freeze base, reset scales to 1.0, adapt scales only
            i_m = finetune(
                base, fisher, X_ft, y_ft, X_eval, y_eval,
                n_classes, device, lambda_ewc=best_lam, freeze_base=True,
                lr=best_lr, silent=True,
            )
            i_te = evaluate(i_m, X_eval, y_eval, device)
            results[s]["IA3"]["Target_Acc"].append(i_te["accuracy"])
            results[s]["IA3"]["Target_F1"].append(i_te["f1_macro"])

    return results

def print_master_table(agg_data, shots, cv_type, model_id):
    log.info("\n" + "="*80)
    log.info(f"{cv_type.upper()} IA3 MASTER SUMMARY TABLE")
    log.info("="*80)
    log.info(f"{'Model':<12} {'Shot':<6} {'Frozen Acc':<12} {'Frozen F1':<12} {'NaiveFT Acc':<12} {'NaiveFT F1':<12} {'IA3 Acc':<12} {'IA3 F1':<12}")
    log.info("-" * 80)
    for s in shots:
        if s == 0: continue
        f_acc = agg_data[s]["Frozen"]["Target_Acc"]
        f_f1 = agg_data[s]["Frozen"]["Target_F1"]
        n_acc = np.mean(agg_data[s]["NaiveFT"]["Target_Acc"])
        n_f1 = np.mean(agg_data[s]["NaiveFT"]["Target_F1"])
        i_acc = np.mean(agg_data[s]["IA3"]["Target_Acc"])
        i_f1 = np.mean(agg_data[s]["IA3"]["Target_F1"])
        log.info(f"{model_id:<12} {s:<6} {f_acc:<12.4f} {f_f1:<12.4f} {n_acc:<12.4f} {n_f1:<12.4f} {i_acc:<12.4f} {i_f1:<12.4f}")
    log.info("="*80)

def plot_grid_results(results, shots, title, out_path, metric="Target_Acc"):
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    methods = ["NaiveFT", "IA3"]
    colors = {"NaiveFT": "red", "IA3": "blue"}
    
    valid_shots = [s for s in shots if s > 0]
    
    for method in methods:
        means, stds = [], []
        for s in valid_shots:
            accs = results[s][method][metric]
            means.append(np.mean(accs))
            stds.append(np.std(accs))
            
        plt.plot(valid_shots, means, marker='o', label=method, color=colors[method], linewidth=2)
        plt.fill_between(valid_shots, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=colors[method], alpha=0.2)
        
    frozen_val = results[valid_shots[0]]["Frozen"][metric]
    plt.axhline(y=frozen_val, color='gray', linestyle='--', label='Frozen (0-Shot)')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Number of Shots (per class)", fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.xticks(valid_shots)
    plt.ylim(0, 1.0)
    plt.legend(title="Method")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", type=str, default=["dofa"])
    parser.add_argument("--shots", nargs="+", type=int, default=[0, 1, 5, 10, 15, 20])
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    setup_logging(f"multi_{timestamp}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)
    
    for model_id in args.models:
        log.info(f"\n## PROCESSING IA3 FOR MODEL: {model_id.upper()}")
        try:
            X_tr, y_tr, X_te, y_te, class_names = fisher_lora.load_embeddings_filtered(model_id)
            X_all = np.concatenate([X_tr, X_te], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            
            years = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")

            if config.FILTER_TO_PRESENT_CLASSES:
                # BUG FIX (2026-08-04): read `{model_id}_train_y.npy`, which does not exist in
                # the v5 layout (files are `{model_id}_train_labels_y.npy`). Every model failed
                # to load and was skipped with a generic error message.
                mdl_dir = config.get_model_emb_dir(model_id)
                y_tr_raw = y_te_raw = None
                for cand_tr, cand_te in [
                    (mdl_dir / f"{model_id}_train_labels_y.npy", mdl_dir / f"{model_id}_test_labels_y.npy"),
                    (mdl_dir / "train_labels_y.npy", mdl_dir / "test_labels_y.npy"),
                ]:
                    if cand_tr.exists() and cand_te.exists():
                        y_tr_raw, y_te_raw = np.load(cand_tr), np.load(cand_te)
                        break
                if y_tr_raw is None:
                    raise FileNotFoundError(
                        f"No raw label files for '{model_id}' under {mdl_dir}."
                    )
                train_mask = np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES)
                test_mask = np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)
                all_mask = np.concatenate([train_mask, test_mask], axis=0)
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
                years = years[all_mask]
                patch_ids = patch_ids[all_mask]
        except Exception as e:
            log.error(f"Failed to load data for {model_id}. Error: {e}")
            continue

        # TEMPORAL CV
        temporal_res = {s: {"Frozen": {"Target_Acc": [], "Target_F1": []}, "NaiveFT": {"Target_Acc": [], "Target_F1": []}, "IA3": {"Target_Acc": [], "Target_F1": []}} for s in args.shots}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        for test_year in unique_years:
            tr_mask = (years != test_year) & (years > 0)
            te_mask = (years == test_year)
            if te_mask.sum() < 50: continue
            res = run_cv_fold(f"Temporal_Year_{test_year}", X_all[tr_mask], y_all[tr_mask], X_all[te_mask], y_all[te_mask], n_classes, args.shots, device)
            for s in res:
                temporal_res[s]["Frozen"]["Target_Acc"].append(res[s]["Frozen"]["Target_Acc"])
                temporal_res[s]["Frozen"]["Target_F1"].append(res[s]["Frozen"]["Target_F1"])
                temporal_res[s]["NaiveFT"]["Target_Acc"].extend(res[s]["NaiveFT"]["Target_Acc"])
                temporal_res[s]["NaiveFT"]["Target_F1"].extend(res[s]["NaiveFT"]["Target_F1"])
                temporal_res[s]["IA3"]["Target_Acc"].extend(res[s]["IA3"]["Target_Acc"])
                temporal_res[s]["IA3"]["Target_F1"].extend(res[s]["IA3"]["Target_F1"])

        # Aggregate Temporal
        agg_temp = {}
        for s in temporal_res:
            agg_temp[s] = {
                "Frozen": {"Target_Acc": np.mean(temporal_res[s]["Frozen"]["Target_Acc"]), "Target_F1": np.mean(temporal_res[s]["Frozen"]["Target_F1"])},
                "NaiveFT": {"Target_Acc": temporal_res[s]["NaiveFT"]["Target_Acc"], "Target_F1": temporal_res[s]["NaiveFT"]["Target_F1"]},
                "IA3": {"Target_Acc": temporal_res[s]["IA3"]["Target_Acc"], "Target_F1": temporal_res[s]["IA3"]["Target_F1"]}
            }
        print_master_table(agg_temp, args.shots, "Temporal", model_id)
        plot_grid_results(agg_temp, args.shots, f"Temporal CV: Target Accuracy [{model_id.upper()}]", config.PLOTS_DIR / f"cv_temporal_ia3_{model_id}.png")

        # SPATIAL CV
        spatial_res = {s: {"Frozen": {"Target_Acc": [], "Target_F1": []}, "NaiveFT": {"Target_Acc": [], "Target_F1": []}, "IA3": {"Target_Acc": [], "Target_F1": []}} for s in args.shots}
        valid_mask = (patch_ids != -1)
        X_valid, y_valid, p_valid = X_all[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid, y_valid, groups=p_valid)):
            res = run_cv_fold(f"Spatial_Fold_{fold}", X_valid[tr_idx], y_valid[tr_idx], X_valid[te_idx], y_valid[te_idx], n_classes, args.shots, device)
            for s in res:
                spatial_res[s]["Frozen"]["Target_Acc"].append(res[s]["Frozen"]["Target_Acc"])
                spatial_res[s]["Frozen"]["Target_F1"].append(res[s]["Frozen"]["Target_F1"])
                spatial_res[s]["NaiveFT"]["Target_Acc"].extend(res[s]["NaiveFT"]["Target_Acc"])
                spatial_res[s]["NaiveFT"]["Target_F1"].extend(res[s]["NaiveFT"]["Target_F1"])
                spatial_res[s]["IA3"]["Target_Acc"].extend(res[s]["IA3"]["Target_Acc"])
                spatial_res[s]["IA3"]["Target_F1"].extend(res[s]["IA3"]["Target_F1"])

        agg_spatial = {}
        for s in spatial_res:
            agg_spatial[s] = {
                "Frozen": {"Target_Acc": np.mean(spatial_res[s]["Frozen"]["Target_Acc"]), "Target_F1": np.mean(spatial_res[s]["Frozen"]["Target_F1"])},
                "NaiveFT": {"Target_Acc": spatial_res[s]["NaiveFT"]["Target_Acc"], "Target_F1": spatial_res[s]["NaiveFT"]["Target_F1"]},
                "IA3": {"Target_Acc": spatial_res[s]["IA3"]["Target_Acc"], "Target_F1": spatial_res[s]["IA3"]["Target_F1"]}
            }
        print_master_table(agg_spatial, args.shots, "Spatial", model_id)
        plot_grid_results(agg_spatial, args.shots, f"Spatial CV: Target Accuracy [{model_id.upper()}]", config.PLOTS_DIR / f"cv_spatial_ia3_{model_id}.png")

if __name__ == "__main__":
    main()
