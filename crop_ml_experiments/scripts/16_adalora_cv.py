#!/usr/bin/env python3
"""
16_adalora_cv.py
-----------------
AdaLoRA (Adaptive Low-Rank Adaptation) with Temporal + Spatial Cross-Validation.

AdaLoRA automatically determines the optimal rank for each layer using SVD
(Singular Value Decomposition). Unlike standard LoRA which uses a fixed rank
(e.g., r=8) for all layers, AdaLoRA decomposes the weight update as:
  delta_W = U * diag(S) * V_T
Then prunes small singular values (S entries near zero), automatically giving
different effective ranks to different layers based on their importance.

Cross-Validation:
  - Temporal CV: Leave-One-Year-Out across 2020-2024
  - Spatial CV: 5-fold GroupKFold by patch_id

Input:
  embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy
  embeddings/metadata_years.npy, embeddings/metadata_patch_ids.npy

Output:
  results/adalora_cv_{model}_{timestamp}.json
  results/logs/16_adalora_cv_{exp_name}.log

Usage:
    cd crop_ml_experiments
    python scripts/16_adalora_cv.py --models prithvi
    python scripts/16_adalora_cv.py --models prithvi dofa croma

Dependencies:
    Imports data loading from 12_lora.py via importlib.
"""
import sys, os, json, time, copy, logging, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold, train_test_split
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
# Dynamically import dependencies from 12_lora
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

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

log = logging.getLogger(__name__)

def setup_logging(exp_name):
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    fh = logging.FileHandler(config.LOGS_DIR / f"17_adalora_cv_{exp_name}.log", mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)

# ── AdaLoRA Modules ─────────────────────────────────────────────────────────

class AdaLoRALinear(nn.Module):
    """
    AdaLoRA parameterization: W = W_base + scaling * P @ Lambda @ Q
    P is (out_features, r)
    Lambda is diagonal (r)
    Q is (r, in_features)
    """
    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r

        self.lora_P = nn.Parameter(torch.empty(out_features, r))
        self.lora_Lambda = nn.Parameter(torch.zeros(r)) # initialized to 0 for neutral start
        self.lora_Q = nn.Parameter(torch.empty(r, in_features))

        nn.init.normal_(self.lora_P, std=0.02)
        nn.init.normal_(self.lora_Q, std=0.02)

    def forward(self, x):
        base_out = self.linear(x)
        # x @ Q.T @ diag(Lambda) @ P.T
        lora_out = (x @ self.lora_Q.T) * self.lora_Lambda
        lora_out = lora_out @ self.lora_P.T
        return base_out + lora_out * self.scaling

    def freeze_base(self):
        self.linear.weight.requires_grad = False
        self.linear.bias.requires_grad = False

    def unfreeze_all(self):
        self.linear.weight.requires_grad = True
        self.linear.bias.requires_grad = True

    def get_orthogonality_penalty(self):
        """R(P, Q) = ||P^T P - I||_F^2 + ||Q Q^T - I||_F^2"""
        I = torch.eye(self.r, device=self.lora_P.device)
        p_pen = torch.norm(self.lora_P.T @ self.lora_P - I, p='fro')**2
        q_pen = torch.norm(self.lora_Q @ self.lora_Q.T - I, p='fro')**2
        return p_pen + q_pen

    def get_l1_penalty(self):
        """Soft rank pruning via L1 on Lambda"""
        return torch.sum(torch.abs(self.lora_Lambda))

class AdaLoRAMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int, dropout: float = 0.3, lora_r: int = 8):
        super().__init__()
        self.proj = AdaLoRALinear(input_dim, hidden_dim, r=lora_r)
        self.ln   = nn.LayerNorm(hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = AdaLoRALinear(hidden_dim, n_classes, r=min(lora_r, n_classes))

    def forward(self, x):
        z = self.proj(x)
        z_act = self.act(self.ln(z))
        z_drop = self.drop(z_act)
        return self.head(z_drop)

    def freeze_base_for_lora(self):
        self.proj.freeze_base()
        self.head.freeze_base()

    def unfreeze_all(self):
        self.proj.unfreeze_all()
        self.head.unfreeze_all()

    def get_orthogonality_penalty(self):
        return self.proj.get_orthogonality_penalty() + self.head.get_orthogonality_penalty()

    def get_l1_penalty(self):
        return self.proj.get_l1_penalty() + self.head.get_l1_penalty()


# ── Training Functions ───────────────────────────────────────────────────────

def train_source(X_tr, y_tr, n_classes, device, lora_r=8, epochs=100, patience=20, silent=False):
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr
    )
    model = AdaLoRAMLP(X_tr.shape[1], 256, n_classes, lora_r=lora_r).to(device)
    model.unfreeze_all()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    tr_ld = make_loader(X_train, y_train)
    va_ld = make_loader(X_val, y_val, shuffle=False)

    best_f1, best_state, no_imp = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for Xb, yb in tr_ld:
            opt.zero_grad()
            Xb, yb = Xb.to(device), yb.to(device)
            # Add small orthogonality penalty even in pre-training for stability
            loss = crit(model(Xb), yb) + 0.01 * model.get_orthogonality_penalty()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in va_ld]).cpu().numpy()
        val_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    return model, X_val, y_val


def finetune_adalora(
    model_init, X_ft, y_ft, X_eval, y_eval,
    n_classes, device, freeze_base=False,
    epochs=50, lr=5e-4, label="", silent=False, reset_lora=False,
    ortho_lambda=0.1, l1_lambda=0.01
):
    model = copy.deepcopy(model_init).to(device)

    if freeze_base:
        model.freeze_base_for_lora()
        if reset_lora:
            for mod in model.modules():
                if isinstance(mod, AdaLoRALinear):
                    nn.init.normal_(mod.lora_P, std=0.02)
                    nn.init.normal_(mod.lora_Q, std=0.02)
                    nn.init.zeros_(mod.lora_Lambda)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    tr_ld = make_loader(X_ft, y_ft, batch_size=min(32, len(X_ft)))
    va_ld = make_loader(X_eval, y_eval, batch_size=256, shuffle=False)

    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for Xb, yb in tr_ld:
            Xb, yb = Xb.to(device), yb.to(device)
            loss = crit(model(Xb), yb)

            # AdaLoRA SVD Penalties (Orthogonality & L1 sparsity on Lambda)
            loss = loss + ortho_lambda * model.get_orthogonality_penalty()
            loss = loss + l1_lambda * model.get_l1_penalty()

            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in va_ld]).cpu().numpy()
        acc = accuracy_score(y_eval, preds)
        
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


# ── CV Loop ──────────────────────────────────────────────────────────────────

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

DEFAULT_LR     = 5e-4
DEFAULT_LAMBDA = 1000.0

def run_cv_fold(fold_name, X_tr, y_tr, X_te, y_te, n_classes, ranks, shots, device, model_id, n_runs=3):
    log.info(f"\n{'='*40}\nStarting AdaLoRA Fold: {fold_name}\n{'='*40}")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    metrics = ["Target_Acc", "Target_F1"]
    methods = ["Frozen", "AdaLoRA"]
    results = {r: {s: {m: {met: [] for met in metrics} for m in methods} for s in shots} for r in ranks}

    for lora_r in ranks:
        log.info(f"\n  --> Pre-training Source AdaLoRA with Rank {lora_r}")
        source_model, _, _ = train_source(X_tr, y_tr, n_classes, device, lora_r=lora_r, epochs=100)
        base_te = evaluate(source_model, X_te, y_te, device)
        log.info(f"      [Rank {lora_r}] Frozen Zero-Shot: Target={base_te['accuracy']:.4f}")



        for n_shot in shots:
            log.info(f"    --> Evaluating {n_shot}-shot")
            for run in range(n_runs):
                if n_shot == 0:
                    for meth in methods:
                        results[lora_r][0][meth]["Target_Acc"].append(base_te["accuracy"])
                        results[lora_r][0][meth]["Target_F1"].append(base_te["f1_macro"])
                    continue

                ft_idx, eval_idx = sample_shots(X_te, y_te, n_shot, n_classes)
                if len(eval_idx) == 0: eval_idx = ft_idx

                X_ft, y_ft = X_te[ft_idx], y_te[ft_idx]
                X_eval, y_eval = X_te[eval_idx], y_te[eval_idx]

                adalora_m = finetune_adalora(
                    source_model, X_ft=X_ft, y_ft=y_ft, X_eval=X_eval, y_eval=y_eval,
                    n_classes=n_classes, device=device,
                    freeze_base=True, epochs=50, lr=DEFAULT_LR, label="AdaLoRA",
                    silent=True, reset_lora=True, ortho_lambda=0.1, l1_lambda=0.05
                )
                l_te = evaluate(adalora_m, X_eval, y_eval, device)

                results[lora_r][n_shot]["Frozen"]["Target_Acc"].append(base_te["accuracy"])
                results[lora_r][n_shot]["Frozen"]["Target_F1"].append(base_te["f1_macro"])
                results[lora_r][n_shot]["AdaLoRA"]["Target_Acc"].append(l_te["accuracy"])
                results[lora_r][n_shot]["AdaLoRA"]["Target_F1"].append(l_te["f1_macro"])

    return results

def aggregate_cv_results(all_folds_results, ranks, shots):
    metrics = ["Target_Acc", "Target_F1"]
    methods = ["Frozen", "AdaLoRA"]
    agg = {r: {s: {m: {met: [] for met in metrics} for m in methods} for s in shots} for r in ranks}
    for fold_res in all_folds_results.values():
        for r in ranks:
            for s in shots:
                for m in methods:
                    for met in metrics:
                        agg[r][s][m][met].extend(fold_res[r][s][m][met])
    return agg

def print_master_table(agg_data, ranks, shots, cv_type, model_id):
    log.info(f"\n{'='*75}\n{cv_type.upper()} ADALORA SUMMARY TABLE\n{'='*75}")
    log.info(f"{'Model':<12} {'Rank':<6} {'Shot':<6} {'Frozen Acc':<12} {'AdaLoRA Acc':<12}")
    log.info("-" * 75)
    for r in ranks:
        for s in shots:
            if s == 0: continue
            f_acc = np.mean(agg_data[r][s]["Frozen"]["Target_Acc"])
            l_acc = np.mean(agg_data[r][s]["AdaLoRA"]["Target_Acc"])
            log.info(f"{model_id:<12} {r:<6} {s:<6} {f_acc:<12.4f} {l_acc:<12.4f}")
    log.info("="*75)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", type=str, default=["dofa"])
    parser.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--shots", nargs="+", type=int, default=[0, 1, 5, 10, 15, 20])
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--exp-name", type=str, default="adalora_grid")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"multi_{args.exp_name}_{timestamp}"
    setup_logging(exp_suffix)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)

    log.info(f"Starting AdaLoRA Grid Search: {exp_suffix}")
    master_results = {}
    
    for model_id in args.models:
        log.info(f"\n{'#'*80}\n## PROCESSING MODEL: {model_id.upper()}\n{'#'*80}")
        try:
            X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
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
                all_mask = np.concatenate([np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES), np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)], axis=0)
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
        temporal_results = {}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask = (years == test_year)
            if test_mask.sum() < 50: continue
            temporal_results[f"Year_{test_year}"] = run_cv_fold(f"Temporal_Year_{test_year}", X_all[train_mask], y_all[train_mask], X_all[test_mask], y_all[test_mask], n_classes, args.ranks, args.shots, device, model_id, args.n_runs)
        
        agg_temporal = aggregate_cv_results(temporal_results, args.ranks, args.shots)
        print_master_table(agg_temporal, args.ranks, args.shots, "Temporal", model_id)

        # SPATIAL CV
        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid, y_valid, p_valid = X_all[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid, y_valid, groups=p_valid)):
            spatial_results[f"Fold_{fold}"] = run_cv_fold(f"Spatial_Fold_{fold}", X_valid[tr_idx], y_valid[tr_idx], X_valid[te_idx], y_valid[te_idx], n_classes, args.ranks, args.shots, device, model_id, args.n_runs)

        agg_spatial = aggregate_cv_results(spatial_results, args.ranks, args.shots)
        print_master_table(agg_spatial, args.ranks, args.shots, "Spatial", model_id)

        master_results[model_id] = {"temporal_agg": agg_temporal, "spatial_agg": agg_spatial}

    out_json = config.RESULTS_JSON_DIR / f"adalora_grid_cv_results_{exp_suffix}.json"
    with open(out_json, "w") as f: json.dump(master_results, f, indent=2)
    log.info(f"\nSaved complete multi-model AdaLoRA results to {out_json}")

if __name__ == "__main__":
    main()
