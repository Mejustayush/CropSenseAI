import sys, os, json, time, copy, logging, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))
import config_v4 as config

import importlib.util

# Dynamically import 12_fisher_lora.py since it starts with a number
fisher_path = Path(__file__).parent / "12_fisher_lora.py"
if not fisher_path.exists():
    fisher_path = Path.cwd() / "12_fisher_lora.py"

spec = importlib.util.spec_from_file_location("fisher_lora", fisher_path)
fisher_lora = importlib.util.module_from_spec(spec)
sys.modules["fisher_lora"] = fisher_lora
spec.loader.exec_module(fisher_lora)

load_embeddings_filtered = fisher_lora.load_embeddings_filtered
train_source = fisher_lora.train_source
compute_fisher_diagonal = fisher_lora.compute_fisher_diagonal
finetune = fisher_lora.finetune
evaluate = fisher_lora.evaluate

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
    fh = logging.FileHandler(config.LOGS_DIR / f"13_grid_cv_{exp_name}.log", mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)

def sample_shots(X, y, n_shot, n_classes):
    """Sample n_shot per class from (X, y) and return ft_idx, eval_idx."""
    if n_shot == 0:
        return np.array([], dtype=int), np.arange(len(y))
        
    ft_idx = []
    for c in range(n_classes):
        c_idx = np.where(y == c)[0]
        if len(c_idx) == 0:
            continue
        take = min(n_shot, len(c_idx))
        chosen = np.random.choice(c_idx, take, replace=False)
        ft_idx.extend(chosen)
        
    ft_idx = np.array(ft_idx)
    eval_idx = np.array([i for i in range(len(y)) if i not in set(ft_idx)])
    return ft_idx, eval_idx

# Fixed hyperparameters validated by script 12 Optuna runs across models.
# Tuning on source->source adaptation finds a different optimal lambda than
# source->target adaptation (high lambda preserves source but prevents target
# learning). Using the values found in the dedicated 12_fisher_lora.py Optuna
# run (source->source), which are empirically reasonable for cross-domain use.
DEFAULT_LR     = 5e-4
DEFAULT_LAMBDA = 1000.0

def run_cv_fold(fold_name, X_tr, y_tr, X_te, y_te, n_classes, ranks, shots, device, model_id, n_runs=3):
    """Runs the Rank & Shot grid for a single train/test split."""
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    metrics = ["Target_Acc", "Target_F1", "Source_Acc", "Source_F1"]
    methods = ["Frozen", "NaiveFT", "FisherLoRA"]

    results = {r: {s: {m: {met: [] for met in metrics} for m in methods} for s in shots} for r in ranks}

    for lora_r in ranks:
        log.info(f"\n  --> Pre-training Source Model with Rank {lora_r}")
        # Train source model with full epochs (100) + early stopping for reliable Fisher
        source_model, _, _ = train_source(X_tr, y_tr, n_classes, device, lora_r=lora_r, epochs=100)

        base_te = evaluate(source_model, X_te, y_te, device)
        base_tr = evaluate(source_model, X_tr, y_tr, device)
        log.info(f"      [Rank {lora_r}] Frozen Zero-Shot: Target={base_te['accuracy']:.4f} Source={base_tr['accuracy']:.4f}")

        ckpt_src = config.CHECKPOINTS_DIR / f"source_model_{model_id}_{fold_name}_Rank_{lora_r}.pt"
        torch.save(source_model.state_dict(), ckpt_src)

        fisher = compute_fisher_diagonal(source_model, X_tr, y_tr, device, n_samples=500)

        # Use fixed hyperparameters (validated by script 12 Optuna). Tuning on
        # source->source data finds a lambda that is too conservative for
        # source->target adaptation and adds significant runtime cost.
        best_lr     = DEFAULT_LR
        best_lambda = DEFAULT_LAMBDA
        log.info(f"      Using fixed LR={best_lr}, Lambda={best_lambda}")

        for n_shot in shots:
            log.info(f"\n    --> Evaluating {n_shot}-shot")
            for run in range(n_runs):
                if n_shot == 0:
                    for meth in methods:
                        results[lora_r][0][meth]["Target_Acc"].append(base_te["accuracy"])
                        results[lora_r][0][meth]["Target_F1"].append(base_te["f1_macro"])
                        results[lora_r][0][meth]["Source_Acc"].append(base_tr["accuracy"])
                        results[lora_r][0][meth]["Source_F1"].append(base_tr["f1_macro"])
                    continue

                ft_idx, eval_idx = sample_shots(X_te, y_te, n_shot, n_classes)
                if len(eval_idx) == 0:
                    eval_idx = ft_idx

                X_ft, y_ft   = X_te[ft_idx],   y_te[ft_idx]
                X_eval, y_eval = X_te[eval_idx], y_te[eval_idx]

                # NaiveFT: fine-tune all weights on target, no EWC
                naive_m = finetune(
                    source_model, fisher=None,
                    X_ft=X_ft, y_ft=y_ft, X_eval=X_eval, y_eval=y_eval,
                    n_classes=n_classes, device=device,
                    lambda_ewc=0, freeze_base=False, epochs=50,
                    lr=best_lr, label="NaiveFT", silent=True,
                )
                n_te = evaluate(naive_m, X_eval, y_eval, device)
                n_tr = evaluate(naive_m, X_tr,   y_tr,   device)

                # FisherLoRA: freeze base, re-init LoRA adapters, train LoRA freely.
                # reset_lora=True ensures LoRA starts from initialization and is NOT
                # penalized by EWC - fixing the bug where EWC on source-trained LoRA
                # params prevented any meaningful target adaptation.
                lora_m = finetune(
                    source_model, fisher=fisher,
                    X_ft=X_ft, y_ft=y_ft, X_eval=X_eval, y_eval=y_eval,
                    n_classes=n_classes, device=device,
                    lambda_ewc=best_lambda, freeze_base=True, epochs=50,
                    lr=best_lr, label="FisherLoRA", silent=True, reset_lora=True,
                )
                l_te = evaluate(lora_m, X_eval, y_eval, device)
                l_tr = evaluate(lora_m, X_tr,   y_tr,   device)

                if n_shot == max(shots) and run == 0:
                    ckpt_lora = config.CHECKPOINTS_DIR / f"fisher_lora_{model_id}_{fold_name}_Rank_{lora_r}_Shot_{n_shot}.pt"
                    torch.save(lora_m.state_dict(), ckpt_lora)

                for meth in methods:
                    if meth == "Frozen":
                        results[lora_r][n_shot][meth]["Target_Acc"].append(base_te["accuracy"])
                        results[lora_r][n_shot][meth]["Target_F1"].append(base_te["f1_macro"])
                        results[lora_r][n_shot][meth]["Source_Acc"].append(base_tr["accuracy"])
                        results[lora_r][n_shot][meth]["Source_F1"].append(base_tr["f1_macro"])
                    elif meth == "NaiveFT":
                        results[lora_r][n_shot][meth]["Target_Acc"].append(n_te["accuracy"])
                        results[lora_r][n_shot][meth]["Target_F1"].append(n_te["f1_macro"])
                        results[lora_r][n_shot][meth]["Source_Acc"].append(n_tr["accuracy"])
                        results[lora_r][n_shot][meth]["Source_F1"].append(n_tr["f1_macro"])
                    elif meth == "FisherLoRA":
                        results[lora_r][n_shot][meth]["Target_Acc"].append(l_te["accuracy"])
                        results[lora_r][n_shot][meth]["Target_F1"].append(l_te["f1_macro"])
                        results[lora_r][n_shot][meth]["Source_Acc"].append(l_tr["accuracy"])
                        results[lora_r][n_shot][meth]["Source_F1"].append(l_tr["f1_macro"])

    return results

def aggregate_cv_results(all_folds_results, ranks, shots):
    """Averages results across all folds."""
    metrics = ["Target_Acc", "Target_F1", "Source_Acc", "Source_F1"]
    methods = ["Frozen", "NaiveFT", "FisherLoRA"]
    
    agg = {r: {s: {m: {met: [] for met in metrics} for m in methods} for s in shots} for r in ranks}
    for fold, fold_res in all_folds_results.items():
        for r in ranks:
            for s in shots:
                for m in methods:
                    for met in metrics:
                        agg[r][s][m][met].extend(fold_res[r][s][m][met])
    return agg

def print_master_table(agg_data, ranks, shots, cv_type, model_id):
    """Prints the requested markdown-style table into the log."""
    log.info("\n" + "="*95)
    log.info(f"{cv_type.upper()} MASTER SUMMARY TABLE (Averages across Folds)")
    log.info("="*95)
    log.info(f"{'Model':<12} {'Rank':<6} {'Shot':<6} {'Frozen Acc':<12} {'Frozen F1':<12} {'NaiveFT Acc':<12} {'NaiveFT F1':<12} {'FLoRA Acc':<12} {'FLoRA F1':<12}")
    log.info("-" * 95)
    
    for r in ranks:
        for s in shots:
            if s == 0: continue
            
            f_acc = np.mean(agg_data[r][s]["Frozen"]["Target_Acc"])
            f_f1 = np.mean(agg_data[r][s]["Frozen"]["Target_F1"])
            
            n_acc = np.mean(agg_data[r][s]["NaiveFT"]["Target_Acc"])
            n_f1 = np.mean(agg_data[r][s]["NaiveFT"]["Target_F1"])
            
            l_acc = np.mean(agg_data[r][s]["FisherLoRA"]["Target_Acc"])
            l_f1 = np.mean(agg_data[r][s]["FisherLoRA"]["Target_F1"])
            
            line = f"{model_id:<12} {r:<6} {s:<6} {f_acc:<12.4f} {f_f1:<12.4f} {n_acc:<12.4f} {n_f1:<12.4f} {l_acc:<12.4f} {l_f1:<12.4f}"
            log.info(line)
            
    log.info("="*95)

def plot_grid_results(results, ranks, shots, title, out_path, metric="Target_Acc"):
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, r in enumerate(ranks):
        means, stds = [], []
        for s in shots:
            accs = results[r][s]["FisherLoRA"][metric]
            means.append(np.mean(accs))
            stds.append(np.std(accs))
        plt.plot(shots, means, marker='o', label=f"Rank {r}", color=colors[i % len(colors)], linewidth=2)
        plt.fill_between(shots, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=colors[i % len(colors)], alpha=0.2)
        
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Number of Shots (per class)", fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.xticks(shots)
    plt.ylim(0, 1.0)
    plt.legend(title="Fisher-LoRA Rank")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_grid_results_by_rank(results, ranks, shots, title, out_path, metric="Target_Acc"):
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # We plot Rank on X-axis, and different lines for Shots
    for i, s in enumerate(shots):
        if s == 0: continue # 0-shot is the same for all ranks basically
        means, stds = [], []
        for r in ranks:
            accs = results[r][s]["FisherLoRA"][metric]
            means.append(np.mean(accs))
            stds.append(np.std(accs))
            
        plt.plot(ranks, means, marker='o', label=f"{s}-Shot", color=colors[i % len(colors)], linewidth=2)
        plt.fill_between(ranks, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=colors[i % len(colors)], alpha=0.2)
        
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("LoRA Rank", fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.xticks(ranks)
    plt.ylim(0, 1.0)
    plt.legend(title="Few-Shot")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", type=str, default=["dofa"])
    parser.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--shots", nargs="+", type=int, default=[0, 1, 5, 10, 15, 20])
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--exp-name", type=str, default="full_grid")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"multi_{args.exp_name}_{timestamp}"
    setup_logging(exp_suffix)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)

    log.info(f"Starting Cross-Validation Grid Search: {exp_suffix}")
    log.info(f"Models: {args.models} | Ranks: {args.ranks} | Shots: {args.shots}")
    
    master_results = {}
    
    for model_id in args.models:
        log.info("\n" + "#"*80 + f"\n## PROCESSING MODEL: {model_id.upper()}\n" + "#"*80)
        try:
            X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
            X_all = np.concatenate([X_tr, X_te], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            
            years = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")

            if config.FILTER_TO_PRESENT_CLASSES:
                y_tr_raw = np.load(config.EMBEDDINGS_DIR / "train_labels_y.npy")
                y_te_raw = np.load(config.EMBEDDINGS_DIR / "test_labels_y.npy")
                train_mask = np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES)
                test_mask = np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)
                all_mask = np.concatenate([train_mask, test_mask], axis=0)
                if len(years) == len(all_mask):
                    years = years[all_mask]
                    patch_ids = patch_ids[all_mask]
            
            if len(years) != len(X_all):
                raise ValueError(f"Length mismatch: X={len(X_all)}, years={len(years)}")
                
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
            X_tr_f, y_tr_f = X_all[train_mask], y_all[train_mask]
            X_te_f, y_te_f = X_all[test_mask], y_all[test_mask]
            temporal_results[f"Year_{test_year}"] = run_cv_fold(f"Temporal_Year_{test_year}", X_tr_f, y_tr_f, X_te_f, y_te_f, n_classes, args.ranks, args.shots, device, model_id, args.n_runs)

        agg_temporal = aggregate_cv_results(temporal_results, args.ranks, args.shots)
        print_master_table(agg_temporal, args.ranks, args.shots, "Temporal", model_id)
        plot_grid_results(agg_temporal, args.ranks, args.shots, f"Temporal CV: Target Accuracy vs Shots [{model_id.upper()}]", config.PLOTS_DIR / f"cv_temporal_{model_id}_vs_shots_{exp_suffix}.png", metric="Target_Acc")
        plot_grid_results_by_rank(agg_temporal, args.ranks, args.shots, f"Temporal CV: Target Accuracy vs Rank [{model_id.upper()}]", config.PLOTS_DIR / f"cv_temporal_{model_id}_vs_rank_{exp_suffix}.png", metric="Target_Acc")

        # SPATIAL CV
        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid, y_valid, p_valid = X_all[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid, y_valid, groups=p_valid)):
            spatial_results[f"Fold_{fold}"] = run_cv_fold(f"Spatial_Fold_{fold}", X_valid[tr_idx], y_valid[tr_idx], X_valid[te_idx], y_valid[te_idx], n_classes, args.ranks, args.shots, device, model_id, args.n_runs)

        agg_spatial = aggregate_cv_results(spatial_results, args.ranks, args.shots)
        print_master_table(agg_spatial, args.ranks, args.shots, "Spatial", model_id)
        plot_grid_results(agg_spatial, args.ranks, args.shots, f"Spatial CV: Target Accuracy vs Shots [{model_id.upper()}]", config.PLOTS_DIR / f"cv_spatial_{model_id}_vs_shots_{exp_suffix}.png", metric="Target_Acc")
        plot_grid_results_by_rank(agg_spatial, args.ranks, args.shots, f"Spatial CV: Target Accuracy vs Rank [{model_id.upper()}]", config.PLOTS_DIR / f"cv_spatial_{model_id}_vs_rank_{exp_suffix}.png", metric="Target_Acc")

        master_results[model_id] = {
            "temporal": temporal_results,
            "temporal_agg": agg_temporal,
            "spatial": spatial_results,
            "spatial_agg": agg_spatial
        }

    out_json = config.RESULTS_JSON_DIR / f"grid_cv_results_{exp_suffix}.json"
    with open(out_json, "w") as f:
        json.dump(master_results, f, indent=2)
    log.info(f"\nSaved complete multi-model results to {out_json}")

if __name__ == "__main__":
    main()
