#!/usr/bin/env python3
"""
17_dora_cv.py
--------------
DoRA (Weight-Decomposed Low-Rank Adaptation) with Temporal + Spatial
Cross-Validation.

DoRA decomposes each weight matrix into two learnable components:
  1. Magnitude (m): A scalar per output neuron controlling "how strongly" it fires.
  2. Direction (LoRA delta): A low-rank update controlling "which direction" the
     neuron points in the embedding space.
This decomposition gives finer control than standard LoRA because the magnitude
and direction can be tuned independently.

Key difference from 17_fisher_dora_optuna_cv.py:
  - This script does NOT use Optuna for hyperparameter tuning.
  - This script does NOT use Fisher EWC regularization.
  - This is the "clean DoRA only" evaluation for the ablation study.

Cross-Validation:
  - Temporal CV: Leave-One-Year-Out across 2020-2024
  - Spatial CV: 5-fold GroupKFold by patch_id

Input:
  embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy
  embeddings/metadata_years.npy, embeddings/metadata_patch_ids.npy

Output:
  results/dora_cv_{model}_{timestamp}.json
  results/logs/17_dora_cv_{exp_name}.log

Usage:
    cd crop_ml_experiments
    python scripts/17_dora_cv.py --models prithvi
    python scripts/17_dora_cv.py --models prithvi dofa croma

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

# Unique per-execution timestamp (checklist #4/#5/#12): every log, result, plot and
# epoch CSV carries it, so no run can ever overwrite a previous one.
RUN_ID = time.strftime("%Y%m%d_%H%M%S")


def setup_logging(exp_name):
    """
    Console + dated file handler.

    Pre-2026-08-04 this wrote `17_dora_cv_{exp_name}.log` with mode="w" and NO
    timestamp, so re-running the same experiment name silently destroyed the previous
    run's log. Checklist #4 requires dated log files that are never overwritten.
    """
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    log_path = config.LOGS_DIR / f"17_dora_cv_{exp_name}_{RUN_ID}.log"
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    log.addHandler(fh)
    log.info(f"Run ID: {RUN_ID} | Log: {log_path}")   # checklist #5
    return log_path


# ── DoRA Modules ─────────────────────────────────────────────────────────────
#
# DoRA (Weight-Decomposed Low-Rank Adaptation) — Liu et al. 2024
# Key idea: Decompose the pretrained weight W into:
#   W = m * (W_base + ΔW) / ||W_base + ΔW||_row
# where:
#   m       = learned magnitude vector (one scalar per output neuron)
#   W_base  = frozen pretrained weight
#   ΔW      = A @ B  (standard LoRA low-rank delta, applied to direction only)
#
# During adaptation:
#   - W_base is FROZEN
#   - m (magnitude) is learned — allows global scaling per neuron
#   - A, B (LoRA) are learned — allows fine directional adjustments
#
# Why this helps for temporal shift:
#   The 2024 domain shift is primarily an affine translation of embeddings.
#   DoRA can adjust both the direction (via LoRA on the normalised weight)
#   AND the magnitude independently, giving finer geometric control over
#   the crop class decision boundaries than standard LoRA.

class DoRALinear(nn.Module):
    """
    Linear layer with DoRA (Weight-Decomposed Low-Rank Adaptation).

    Forward:
        direction = W_base + scaling * (A @ B)
        direction_normed = direction / ||direction||_row    (per-output-neuron L2 norm)
        output = x @ (m * direction_normed).T + bias

    During adaptation:
      - W_base and bias are FROZEN
      - Only m (magnitude), A, and B are updated
    """
    def __init__(self, in_features: int, out_features: int,
                 r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

        # LoRA components (applied to direction)
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r

        # A: (in_features, r), B: (r, out_features)
        # LoRA delta starts at zero: A ~ N(0, 0.02), B = 0
        self.lora_A = nn.Parameter(torch.zeros(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)

        # DoRA magnitude vector: one scalar per output neuron
        # Initialized to match the pretrained weight's row norms so the
        # output is identical to the base model at initialization.
        with torch.no_grad():
            W = self.linear.weight.data  # (out_features, in_features)
            self.magnitude = nn.Parameter(W.norm(dim=1, keepdim=False).clone())

    def forward(self, x):
        # Compute adapted weight = W_base + scaling * (A @ B).T
        # Note: self.linear.weight is (out, in), and lora_A @ lora_B is (in, out)
        # so the LoRA delta in weight-space is (lora_A @ lora_B).T = (out, in)
        lora_delta = (self.lora_A @ self.lora_B).T  # (out_features, in_features)
        W_adapted = self.linear.weight + self.scaling * lora_delta

        # Normalise each row (per output neuron) to get unit direction
        W_norm = W_adapted.norm(dim=1, keepdim=True).clamp(min=1e-8)
        W_direction = W_adapted / W_norm

        # Scale by learned magnitude
        W_final = self.magnitude.unsqueeze(1) * W_direction  # (out, in)

        return F.linear(x, W_final, self.linear.bias)

    def freeze_base(self):
        """Freeze the base linear weights, keep DoRA (magnitude + LoRA) trainable."""
        self.linear.weight.requires_grad = False
        self.linear.bias.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze everything (for pre-training phase)."""
        self.linear.weight.requires_grad = True
        self.linear.bias.requires_grad = True


class DoRAMLP(nn.Module):
    """Classification MLP with DoRA adapters in both projection and head layers."""
    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int,
                 dropout: float = 0.3, lora_r: int = 8):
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
        """Freeze base weights, keep DoRA (magnitude + LoRA) + LN trainable."""
        self.proj.freeze_base()
        self.head.freeze_base()
        # Keep LN trainable (it needs to adapt to new domain stats)

    def unfreeze_all(self):
        self.proj.unfreeze_all()
        self.head.unfreeze_all()


# ── Training Functions ───────────────────────────────────────────────────────

def train_source(X_tr, y_tr, n_classes, device, lora_r=8, epochs=100, patience=20, silent=False):
    """Phase 1: Train full DoRAMLP on source data (all weights unfrozen)."""
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr
    )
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
        ep_loss = 0.0
        for Xb, yb in tr_ld:
            opt.zero_grad()
            Xb, yb = Xb.to(device), yb.to(device)
            loss = crit(model(Xb), yb)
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


def finetune_dora(
    model_init, X_ft, y_ft, X_eval, y_eval,
    n_classes, device, freeze_base=False,
    epochs=50, lr=5e-4, label="", silent=False, reset_dora=False
):
    """
    Fine-tune a copy of model_init on (X_ft, y_ft) using DoRA.

    reset_dora=True: Re-initialise LoRA A/B to standard init and magnitude
        to match the current base weight norms. This ensures adaptation starts
        fresh and is not penalized by EWC anchoring to source-trained values.
    """
    model = copy.deepcopy(model_init).to(device)

    if freeze_base:
        model.freeze_base_for_dora()
        if reset_dora:
            for mod in model.modules():
                if isinstance(mod, DoRALinear):
                    nn.init.normal_(mod.lora_A, std=0.02)
                    nn.init.zeros_(mod.lora_B)
                    # Re-init magnitude to match base weight norms
                    with torch.no_grad():
                        mod.magnitude.copy_(
                            mod.linear.weight.data.norm(dim=1)
                        )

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
    log.info(f"\n{'='*40}\nStarting DoRA Fold: {fold_name}\n{'='*40}")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Frozen", "DoRA"]
    results = {r: {s: {m: {met: [] for met in metrics} for m in methods} for s in shots} for r in ranks}

    for lora_r in ranks:
        log.info(f"\n  --> Pre-training Source DoRA with Rank {lora_r}")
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
                        results[lora_r][0][meth]["Target_Kappa"].append(base_te.get("kappa", 0))
                    continue

                ft_idx, eval_idx = sample_shots(X_te, y_te, n_shot, n_classes)
                if len(eval_idx) == 0: eval_idx = ft_idx

                X_ft, y_ft = X_te[ft_idx], y_te[ft_idx]
                X_eval, y_eval = X_te[eval_idx], y_te[eval_idx]

                # ── CRITICAL FIX (2026-08-04): test-set leakage in model selection ──
                # This previously passed X_eval/y_eval (the HELD-OUT set) into
                # finetune_dora, which picks its checkpoint by argmax accuracy over 50
                # epochs. The chosen model was therefore the best-of-50 ON TEST, and was
                # then scored on that same set -- an optimistically biased number
                # reported as held-out performance.
                #
                # Every DoRA figure produced before this date is affected, including the
                # 75.32% temporal / 86.21% spatial headline. It also made the
                # DoRA-vs-LoRA comparison unfair, since 12_lora.py selects on the
                # SUPPORT set and never had this bug.
                #
                # Fix: select on the support set, matching 12_lora.py. The test
                # split is now touched exactly once, by evaluate() below.
                dora_m = finetune_dora(
                    source_model, X_ft=X_ft, y_ft=y_ft, X_eval=X_ft, y_eval=y_ft,
                    n_classes=n_classes, device=device,
                    freeze_base=True, epochs=50, lr=DEFAULT_LR, label="DoRA",
                    silent=True, reset_dora=True
                )
                d_te = evaluate(dora_m, X_eval, y_eval, device)

                results[lora_r][n_shot]["Frozen"]["Target_Acc"].append(base_te["accuracy"])
                results[lora_r][n_shot]["Frozen"]["Target_F1"].append(base_te["f1_macro"])
                results[lora_r][n_shot]["Frozen"]["Target_Kappa"].append(base_te.get("kappa", 0))
                
                results[lora_r][n_shot]["DoRA"]["Target_Acc"].append(d_te["accuracy"])
                results[lora_r][n_shot]["DoRA"]["Target_F1"].append(d_te["f1_macro"])
                results[lora_r][n_shot]["DoRA"]["Target_Kappa"].append(d_te.get("kappa", 0))

    return results

def aggregate_cv_results(all_folds_results, ranks, shots):
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Frozen", "DoRA"]
    agg = {r: {s: {m: {met: [] for met in metrics} for m in methods} for s in shots} for r in ranks}
    for fold_res in all_folds_results.values():
        for r in ranks:
            for s in shots:
                for m in methods:
                    for met in metrics:
                        agg[r][s][m][met].extend(fold_res[r][s][m][met])
    return agg

def print_master_table(agg_data, ranks, shots, cv_type, model_id):
    log.info(f"\n\n### {cv_type.upper()} Domain Shift\n")
    log.info(f"| Foundation Model | Rank | Shots | Baseline Acc (Frozen) | Baseline F1 | Adapted Acc (DoRA) | Adapted F1 | Adapted Kappa | $\\Delta$ Accuracy | 60% Threshold | Verdict |")
    log.info(f"|---|---|---|---|---|---|---|---|---|---|---|")
    
    for r in ranks:
        for s in shots:
            if s == 0: continue
            
            f_acc = np.mean(agg_data[r][s]["Frozen"]["Target_Acc"])
            f_f1  = np.mean(agg_data[r][s]["Frozen"]["Target_F1"])
            
            d_acc = np.mean(agg_data[r][s]["DoRA"]["Target_Acc"])
            d_f1  = np.mean(agg_data[r][s]["DoRA"]["Target_F1"])
            d_kappa = np.mean(agg_data[r][s]["DoRA"]["Target_Kappa"])
            
            delta = d_acc - f_acc
            delta_str = f"+{delta*100:.2f}%" if delta > 0 else f"{delta*100:.2f}%"
            
            threshold = "Pass" if d_acc >= 0.60 else "X Fail"
            verdict = "SUCCESS" if d_acc >= 0.60 else "FAILED"
            
            log.info(f"| **{model_id.upper()}** | {r} | {s} | {f_acc*100:.2f}% | {f_f1*100:.2f}% | {d_acc*100:.2f}% | {d_f1*100:.2f}% | {d_kappa*100:.2f}% | {delta_str} | {threshold} | {verdict} |")
    log.info("\n")

def plot_grid_results(results, ranks, shots, title, out_path, metric="Target_Acc"):
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, r in enumerate(ranks):
        means, stds = [], []
        for s in shots:
            accs = results[r][s]["DoRA"][metric]
            means.append(np.mean(accs))
            stds.append(np.std(accs))
        plt.plot(shots, means, marker='o', label=f"Rank {r}", color=colors[i % len(colors)], linewidth=2)
        plt.fill_between(shots, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=colors[i % len(colors)], alpha=0.2)

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Number of Shots (per class)", fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.xticks(shots)
    plt.ylim(0, 1.0)
    plt.legend(title="DoRA Rank")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="DoRA (Weight-Decomposed LoRA) Cross-Validation")
    parser.add_argument("--models", nargs="+", type=str, default=["dofa"])
    parser.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--shots", nargs="+", type=int, default=[0, 1, 5, 10, 15, 20])
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--exp-name", type=str, default="dora_grid")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"multi_{args.exp_name}_{timestamp}"
    setup_logging(exp_suffix)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)

    log.info(f"Starting DoRA Grid Search: {exp_suffix}")
    log.info(f"Models: {args.models} | Ranks: {args.ranks} | Shots: {args.shots}")
    master_results = {}

    for model_id in args.models:
        log.info(f"\n{'#'*80}\n## PROCESSING MODEL: {model_id.upper()}\n{'#'*80}")
        try:
            X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
            X_all = np.concatenate([X_tr, X_te], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            years     = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")

            if config.FILTER_TO_PRESENT_CLASSES:
                # BUG FIX (2026-08-04) #1 - wrong filename.
                # This read `{model}_train_y.npy`, which does not exist in the v5 layout
                # (the label files are `{model}_train_labels_y.npy`). Every model
                # therefore failed to load and was skipped with a generic error, so the
                # script silently produced an empty result file.
                mdl_dir = config.get_model_emb_dir(model_id)
                y_tr_raw = y_te_raw = None
                for cand_tr, cand_te in [
                    (mdl_dir / f"{model_id}_train_labels_y.npy",
                     mdl_dir / f"{model_id}_test_labels_y.npy"),
                    (mdl_dir / "train_labels_y.npy", mdl_dir / "test_labels_y.npy"),
                    (config.EMBEDDINGS_DIR / f"{model_id}_train_labels_y.npy",
                     config.EMBEDDINGS_DIR / f"{model_id}_test_labels_y.npy"),
                ]:
                    if cand_tr.exists() and cand_te.exists():
                        y_tr_raw, y_te_raw = np.load(cand_tr), np.load(cand_te)
                        break
                if y_tr_raw is None:
                    raise FileNotFoundError(
                        f"FILTER_TO_PRESENT_CLASSES is on but no raw label files were "
                        f"found for '{model_id}' under {mdl_dir}."
                    )

                all_mask = np.concatenate([
                    np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES),
                    np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)
                ], axis=0)

                # BUG FIX (2026-08-04) #2 - silent-skip guard.
                # This was `if len(years) == len(all_mask):` with no else, so on a length
                # mismatch the metadata was left UNFILTERED while the embeddings were
                # filtered. Every downstream `years != test_year` / patch_id mask was then
                # computed against the wrong rows - either an IndexError deep in the CV
                # loop or, worse, silently wrong fold membership. The identical pattern was
                # fixed in 18_ensemble_fusion_cv.py on 2026-08-03; it survived here.
                # A guard that silently skips is worse than no guard: it turns a loud
                # crash into wrong numbers. It must raise.
                if len(years) != len(all_mask):
                    raise RuntimeError(
                        f"Metadata length {len(years)} != raw label count {len(all_mask)} "
                        f"for '{model_id}'. metadata_years.npy must cover the same "
                        "unfiltered rows as the label files."
                    )
                years     = years[all_mask]
                patch_ids = patch_ids[all_mask]

            if len(years) != len(y_all):
                raise RuntimeError(
                    f"Filtered metadata length {len(years)} != embedding rows "
                    f"{len(y_all)} for '{model_id}'."
                )
        except Exception as e:
            log.error(f"Failed to load data for {model_id}. Error: {e}")
            continue

        # TEMPORAL CV
        temporal_results = {}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask  = (years == test_year)
            if test_mask.sum() < 50: continue
            temporal_results[f"Year_{test_year}"] = run_cv_fold(
                f"Temporal_Year_{test_year}",
                X_all[train_mask], y_all[train_mask],
                X_all[test_mask],  y_all[test_mask],
                n_classes, args.ranks, args.shots, device, model_id, args.n_runs
            )

        agg_temporal = aggregate_cv_results(temporal_results, args.ranks, args.shots)
        print_master_table(agg_temporal, args.ranks, args.shots, "Temporal", model_id)
        plot_grid_results(
            agg_temporal, args.ranks, args.shots,
            f"Temporal CV: DoRA Target Accuracy [{model_id.upper()}]",
            config.PLOTS_DIR / f"cv_temporal_dora_{model_id}_{RUN_ID}.png"
        )

        # SPATIAL CV
        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid, y_valid, p_valid = X_all[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid, y_valid, groups=p_valid)):
            spatial_results[f"Fold_{fold}"] = run_cv_fold(
                f"Spatial_Fold_{fold}",
                X_valid[tr_idx], y_valid[tr_idx],
                X_valid[te_idx], y_valid[te_idx],
                n_classes, args.ranks, args.shots, device, model_id, args.n_runs
            )

        agg_spatial = aggregate_cv_results(spatial_results, args.ranks, args.shots)
        print_master_table(agg_spatial, args.ranks, args.shots, "Spatial", model_id)
        plot_grid_results(
            agg_spatial, args.ranks, args.shots,
            f"Spatial CV: DoRA Target Accuracy [{model_id.upper()}]",
            config.PLOTS_DIR / f"cv_spatial_dora_{model_id}_{RUN_ID}.png"
        )

        master_results[model_id] = {"temporal_agg": agg_temporal, "spatial_agg": agg_spatial}

    out_json = config.RESULTS_JSON_DIR / f"dora_grid_cv_results_{exp_suffix}.json"
    with open(out_json, "w") as f:
        json.dump(master_results, f, indent=2)
    log.info(f"\nSaved complete multi-model DoRA results to {out_json}")

if __name__ == "__main__":
    main()

