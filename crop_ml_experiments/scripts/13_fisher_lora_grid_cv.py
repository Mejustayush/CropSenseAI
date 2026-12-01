"""
13_fisher_lora_grid_cv.py
-------------------------
Grid Search Cross-Validation for TRUE Fisher-LoRA.

[FIXED 2026-08-01]: This script now implements CORRECT Fisher LoRA:
  - Base weights are TRAINABLE (not frozen) but protected by Fisher EWC
  - LoRA adapters are RESET to fresh initialization and FREE to adapt
  - Fisher penalty prevents catastrophic forgetting of source knowledge
  - LoRA provides unconstrained adaptation capacity for target domain

Input: Precomputed embeddings from config.EMBEDDINGS_DIR.
Output: results/grid_cv_results_{RUN_ID}.json, results/plots/cv_spatial_{RUN_ID}.png, etc.

Usage:
    cd crop_ml_experiments
    python scripts/13_fisher_lora_grid_cv.py --tune --n-trials 10
"""
import sys, os, json, time, copy, logging, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import optuna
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

# Dynamically import 12_lora.py since it starts with a number
fisher_path = Path(__file__).parent / "12_lora.py"
if not fisher_path.exists():
    fisher_path = Path.cwd() / "12_lora.py"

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

def setup_logging(exp_suffix, run_id):
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    fh = logging.FileHandler(config.LOGS_DIR / f"13_grid_cv_{exp_suffix}.log", mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)
    log.info(f"Run ID: {run_id} | Log: {config.LOGS_DIR}/13_grid_cv_{exp_suffix}.log")

def sample_shots(X, y, n_shot, n_classes):
    """Sample n_shot per class from (X, y) and return ft_idx, eval_idx."""
    if n_shot == 0:
        return np.array([], dtype=int), np.arange(len(y))
        
    ft_idx = []
    rng = np.random.default_rng(config.RANDOM_SEED)
    for c in range(n_classes):
        c_idx = np.where(y == c)[0]
        if len(c_idx) == 0:
            continue
        take = min(n_shot, len(c_idx))
        chosen = rng.choice(c_idx, take, replace=False)
        ft_idx.extend(chosen)
        
    ft_idx = np.array(ft_idx)
    eval_idx = np.array([i for i in range(len(y)) if i not in set(ft_idx)])
    return ft_idx, eval_idx

# Fixed hyperparameters validated by script 12 Optuna runs across models.
# Tuning on source->source adaptation finds a different optimal lambda than
# source->target adaptation (high lambda preserves source but prevents target
# learning). Using the values found in the dedicated 12_lora.py Optuna
# run (source->source), which are empirically reasonable for cross-domain use.
DEFAULT_LR     = 5e-4
DEFAULT_LAMBDA = 1000.0

def tune_fisher_lora(source_model, fisher, X_tr, y_tr, n_classes, device, n_trials=10):
    log.info("      [Optuna] Tuning LR and Lambda EWC on Source Proxy...")
    
    # 5-shot proxy on source data
    ft_idx, eval_idx = sample_shots(X_tr, y_tr, 5, n_classes)
    if len(eval_idx) == 0:
        log.warning("Not enough source data to tune; using defaults.")
        return DEFAULT_LR, DEFAULT_LAMBDA
        
    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)
        lam_ewc = trial.suggest_float("lambda_ewc", 10.0, 10000.0, log=True)
        
        m = finetune(
            source_model, fisher, X_tr[ft_idx], y_tr[ft_idx], X_tr[eval_idx], y_tr[eval_idx],
            n_classes, device, lambda_ewc=lam_ewc, epochs=20, 
            lr=lr, silent=True, reset_lora=True
        )
        return evaluate(m, X_tr[eval_idx], y_tr[eval_idx], device)["accuracy"]
        
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    
    log.info(f"      [Optuna] Best Params: {study.best_params}")
    log.info(f"      [Optuna] Best Acc: {study.best_value:.4f}")
    return study.best_params["lr"], study.best_params["lambda_ewc"]

def run_cv_fold(fold_name, X_tr, y_tr, X_te, y_te, n_classes, class_names, ranks, shots, device, model_id, n_runs=3, tune=False, n_trials=10, exp_suffix=""):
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

        ckpt_src = config.CHECKPOINTS_DIR / f"source_model_{model_id}_{fold_name}_Rank_{lora_r}_{exp_suffix}.pt"
        torch.save(source_model.state_dict(), ckpt_src)
        log.info(f"      Saved checkpoint to {ckpt_src}")

        fisher = compute_fisher_diagonal(source_model, X_tr, y_tr, device, n_samples=500)

        if tune:
            best_lr, best_lambda = tune_fisher_lora(source_model, fisher, X_tr, y_tr, n_classes, device, n_trials)
        else:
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
                epoch_tag_naive = f"naive_{model_id}_{fold_name}_Rank_{lora_r}_Shot_{n_shot}_{exp_suffix}" if run == 0 else None
                naive_m = finetune(
                    source_model, fisher=None,
                    X_ft=X_ft, y_ft=y_ft, X_eval=X_eval, y_eval=y_eval,
                    n_classes=n_classes, device=device,
                    lambda_ewc=0, freeze_base=False, epochs=50,
                    lr=best_lr, label="NaiveFT", silent=True,
                    epoch_log_tag=epoch_tag_naive
                )
                n_te = evaluate(naive_m, X_eval, y_eval, device)
                n_tr = evaluate(naive_m, X_tr,   y_tr,   device)

                # FisherLoRA: Base weights trainable but protected by Fisher EWC,
                # LoRA adapters reset to fresh and free to adapt to target.
                # freeze_base=False → base weights have requires_grad=True → EWC applies
                # reset_lora=True  → LoRA excluded from EWC → free to learn target
                epoch_tag_lora = f"fisher_lora_{model_id}_{fold_name}_Rank_{lora_r}_Shot_{n_shot}_{exp_suffix}" if run == 0 else None
                lora_m = finetune(
                    source_model, fisher=fisher,
                    X_ft=X_ft, y_ft=y_ft, X_eval=X_eval, y_eval=y_eval,
                    n_classes=n_classes, device=device,
                    lambda_ewc=best_lambda, freeze_base=False, epochs=50,
                    lr=best_lr, label="FisherLoRA", silent=True, reset_lora=True,
                    epoch_log_tag=epoch_tag_lora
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

                if n_shot == max(shots) and run == 0:
                    cm_path = config.PLOTS_DIR / f"cm_{model_id}_{fold_name}_Rank_{lora_r}_{exp_suffix}.png"
                    # We pass the evaluate results which now include y_true and y_pred
                    plot_confusion_matrix(l_te["y_true"], l_te["y_pred"], class_names, f"Confusion Matrix: FisherLoRA {model_id.upper()} ({fold_name})", cm_path)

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
    """Prints the requested markdown-style table into the log with 60% Discard Threshold."""
    log.info("\n" + "="*105)
    log.info(f"{cv_type.upper()} MASTER SUMMARY TABLE (Averages across Folds)")
    log.info("="*105)
    log.info("| Model | Method | Rank | Shots | Target Acc | Target F1 | Source Acc | Source F1 | Verdict |")
    log.info("|-------|--------|------|-------|------------|-----------|------------|-----------|---------|")
    
    methods = ["Frozen", "NaiveFT", "FisherLoRA"]
    for r in ranks:
        for s in shots:
            for m in methods:
                d = agg_data[r][s][m]
                t_acc = np.mean(d["Target_Acc"])
                t_f1  = np.mean(d["Target_F1"])
                s_acc = np.mean(d["Source_Acc"])
                s_f1  = np.mean(d["Source_F1"])
                
                verdict = "SUCCESS" if t_acc >= 0.60 else "FAILED"
                if np.isnan(t_acc):
                    t_acc, t_f1, s_acc, s_f1 = 0, 0, 0, 0
                    verdict = "FAILED"
                    
                log.info(f"| {model_id.upper():<5} | {m:<6} | {r:<4} | {s:<5} | {t_acc:10.2%} | {t_f1:9.2%} | {s_acc:10.2%} | {s_f1:9.2%} | {verdict:<7} |")
    log.info("="*105)
    # Legacy table format removed in favor of markdown table above

def plot_confusion_matrix(y_true, y_pred, class_names, title, out_path):
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    log.info(f"Saved confusion matrix to {out_path}")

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
    parser.add_argument("--models", nargs="+", type=str, default=None,
                        help="List of models to process. If None, auto-detects from embeddings folder.")
    parser.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--shots", nargs="+", type=int, default=[0, 1, 5, 10, 15, 20])
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--tune", action="store_true", help="Run Optuna to tune lr and lambda_ewc")
    parser.add_argument("--n-trials", type=int, default=10, help="Number of Optuna trials")
    parser.add_argument("--exp-name", type=str, default="full_grid")
    args = parser.parse_args()

    start_time = time.time()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"multi_{args.exp_name}_{timestamp}"
    setup_logging(exp_suffix, timestamp)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)

    if args.models:
        models_to_run = args.models
    else:
        models_to_run = [f.stem.replace("_train_X", "")
                         for f in config.EMBEDDINGS_DIR.rglob("*_train_X.npy")]
        log.info(f"Auto-detected models: {models_to_run}")

    log.info(f"Starting Cross-Validation Grid Search: {exp_suffix}")
    log.info(f"Models: {models_to_run} | Ranks: {args.ranks} | Shots: {args.shots} | Tune: {args.tune} ({args.n_trials} trials)")
    
    master_results = {}
    
    for model_id in models_to_run:
        log.info("\n" + "#"*80 + f"\n## PROCESSING MODEL: {model_id.upper()}\n" + "#"*80)
        try:
            X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
            X_all = np.concatenate([X_tr, X_te], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            
            years = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")

            if config.FILTER_TO_PRESENT_CLASSES:
                # Load raw (unfiltered) labels to create metadata mask.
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
                else:
                    log.warning(f"Could not find raw label files for {model_id}, skipping metadata filter")
            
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
            temporal_results[f"Year_{test_year}"] = run_cv_fold(f"Temporal_Year_{test_year}", X_tr_f, y_tr_f, X_te_f, y_te_f, n_classes, class_names, args.ranks, args.shots, device, model_id, args.n_runs, args.tune, args.n_trials, exp_suffix)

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
            spatial_results[f"Fold_{fold}"] = run_cv_fold(f"Spatial_Fold_{fold}", X_valid[tr_idx], y_valid[tr_idx], X_valid[te_idx], y_valid[te_idx], n_classes, class_names, args.ranks, args.shots, device, model_id, args.n_runs, args.tune, args.n_trials, exp_suffix)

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

    elapsed = time.time() - start_time
    log.info(f"Training completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")

if __name__ == "__main__":
    main()
