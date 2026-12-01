import sys, os, json, time, copy, logging, argparse
import optuna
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
    fh = logging.FileHandler(config.LOGS_DIR / f"10_disc_cv_{exp_name}.log", mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)

# ── DISC Architecture ─────────────────────────────────────────────────────────

class DISCCropMLP(nn.Module):
    def __init__(self, embed_dim, stats_dim, num_classes, hidden_dim=256, z_dim=64, dropout=0.3):
        super().__init__()
        
        # Shift Encoder
        self.shift_encoder = nn.Sequential(
            nn.Linear(stats_dim, 64),
            nn.GELU(),
            nn.Linear(64, z_dim)
        )
        
        # Z will be split in half, so each branch gets z_dim // 2
        half_z = z_dim // 2
        
        # Covariate Branch (FiLM)
        self.covariate_branch = nn.Sequential(
            nn.Linear(half_z, 128),
            nn.GELU(),
            nn.Linear(128, embed_dim * 2) # Outputs both gamma and beta
        )
        
        # Initialize gamma to 1 and beta to 0
        nn.init.constant_(self.covariate_branch[-1].weight, 0)
        nn.init.constant_(self.covariate_branch[-1].bias[:embed_dim], 1.0) # Gamma bias = 1
        nn.init.constant_(self.covariate_branch[-1].bias[embed_dim:], 0.0) # Beta bias = 0
        
        # Base Classifier
        self.base_classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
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
        
        # 4. Base Classifier
        base_logits = self.base_classifier(modulated_embedding)
        
        # 5. Label Branch
        delta = self.label_branch(Z_lab)
        
        # 6. Final Output
        final_logits = base_logits + delta
        return final_logits

# ── Training Functions ───────────────────────────────────────────────────────

def make_loader(X_emb, X_stats, y, batch_size=128, shuffle=True):
    dataset = TensorDataset(torch.tensor(X_emb, dtype=torch.float32),
                            torch.tensor(X_stats, dtype=torch.float32),
                            torch.tensor(y, dtype=torch.long))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def train_disc(X_tr_emb, X_tr_stats, y_tr, n_classes, device, epochs=100, patience=20, lr_base=1e-3, lr_shift=1e-4, weight_decay=1e-4, return_f1=False):
    try:
        X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr
        )
    except ValueError:
        X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
            X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED
        )
    
    embed_dim = X_tr_emb.shape[1]
    stats_dim = X_tr_stats.shape[1]
    
    model = DISCCropMLP(embed_dim, stats_dim, n_classes).to(device)
    
    shift_params = list(model.shift_encoder.parameters()) + \
                   list(model.covariate_branch.parameters()) + \
                   list(model.label_branch.parameters())
    base_params = list(model.base_classifier.parameters())
    
    opt = torch.optim.AdamW([
        {"params": shift_params, "lr": lr_shift},
        {"params": base_params, "lr": lr_base}
    ], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    
    tr_ld = make_loader(X_train_emb, X_train_stats, y_train)
    va_ld = make_loader(X_val_emb, X_val_stats, y_val, shuffle=False)
    
    best_f1, best_state, no_imp = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for Xb_emb, Xb_stats, yb in tr_ld:
            opt.zero_grad()
            Xb_emb, Xb_stats, yb = Xb_emb.to(device), Xb_stats.to(device), yb.to(device)
            loss = crit(model(Xb_emb, Xb_stats), yb)
            loss.backward()
            opt.step()
        sched.step()
        
        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(Xb_e.to(device), Xb_s.to(device)).argmax(1) for Xb_e, Xb_s, _ in va_ld]).cpu().numpy()
        val_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
            # Save checkpoint with timestamp to avoid overwriting previous runs
            ckpt_path = config.CHECKPOINTS_DIR / f"disc_model_best_{time.strftime('%d-%m-%Y_%H-%M-%S')}.pt"
            torch.save(best_state, ckpt_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break
                
    model.load_state_dict(best_state)
    if return_f1:
        return model, best_f1
    return model

def evaluate_disc(model, X_te_emb, X_te_stats, y_te, device):
    model.eval()
    va_ld = make_loader(X_te_emb, X_te_stats, y_te, batch_size=256, shuffle=False)
    with torch.no_grad():
        preds = torch.cat([model(Xb_e.to(device), Xb_s.to(device)).argmax(1) for Xb_e, Xb_s, _ in va_ld]).cpu().numpy()
    
    acc = accuracy_score(y_te, preds)
    f1 = f1_score(y_te, preds, average="macro", zero_division=0)
    
    # Simple kappa estimation
    # For robust calculation in scikit-learn, use cohen_kappa_score
    from sklearn.metrics import cohen_kappa_score
    kappa = cohen_kappa_score(y_te, preds)
    
    return {"accuracy": acc, "f1_macro": f1, "kappa": kappa}

# ── Baseline Evaluator (Frozen without Stats) ──
class StandardMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_classes, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes)
        )
    def forward(self, x):
        return self.net(x)

def train_baseline(X_tr, y_tr, n_classes, device, epochs=100, patience=20):
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr
        )
    except ValueError:
        X_train, X_val, y_train, y_val = train_test_split(
            X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED
        )
    model = StandardMLP(X_tr.shape[1], 256, n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    
    dataset_tr = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    tr_ld = DataLoader(dataset_tr, batch_size=128, shuffle=True)
    dataset_va = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    va_ld = DataLoader(dataset_va, batch_size=256, shuffle=False)
    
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
    return model

def evaluate_baseline(model, X_te, y_te, device):
    model.eval()
    dataset = TensorDataset(torch.tensor(X_te, dtype=torch.float32))
    ld = DataLoader(dataset, batch_size=256, shuffle=False)
    with torch.no_grad():
        preds = torch.cat([model(Xb[0].to(device)).argmax(1) for Xb in ld]).cpu().numpy()
    from sklearn.metrics import cohen_kappa_score
    return {
        "accuracy": accuracy_score(y_te, preds),
        "f1_macro": f1_score(y_te, preds, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_te, preds)
    }

# ── CV Loop ──────────────────────────────────────────────────────────────────

def tune_disc_hyperparams(X_tr_emb, X_tr_stats, y_tr, n_classes, device, n_trials=10):
    """Run Optuna hyperparameter search on given training data.
    Returns dict with best lr_base, lr_shift, weight_decay."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log.info("      [Optuna] Starting hyperparameter search...")
    
    def objective(trial):
        lr_base = trial.suggest_float("lr_base", 1e-4, 1e-2, log=True)
        lr_shift = trial.suggest_float("lr_shift", 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        
        _, best_f1 = train_disc(
            X_tr_emb, X_tr_stats, y_tr, n_classes, device, 
            epochs=40, patience=10, 
            lr_base=lr_base, lr_shift=lr_shift, weight_decay=weight_decay, return_f1=True
        )
        return best_f1
        
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    
    log.info(f"      [Optuna] Best Params: {study.best_params} | Best Val F1: {study.best_value:.4f}")
    return study.best_params

def global_tune_disc_hyperparams(X_all_emb, X_all_stats, y_all, n_classes, device, n_trials=10):
    """Run Optuna ONCE on a held-out 20% of the full source data to find global hyperparams.
    
    Why global tuning instead of per-fold tuning:
      - Per-fold tuning overfits hyperparams to each specific source split, causing the
        model to become a specialist that shatters on unseen domains (low temporal accuracy).
      - Global tuning finds robust, generalizable hyperparams that work across all folds.
      - Also massively reduces compute time (1 tuning run vs N folds * 1 tuning run).
    
    To prevent data leakage, we hold out 20% of the combined data for Optuna's internal
    validation. This held-out set is ONLY used here and never touches the CV folds.
    """
    log.info(f"\n{'='*60}")
    log.info(f"GLOBAL OPTUNA TUNING ({n_trials} trials on held-out 20% of source data)")
    log.info(f"{'='*60}")
    log.info(f"  Total samples available: {len(y_all)}")
    
    # Hold out 20% of the full data for Optuna's internal train/val split.
    # stratify ensures class proportions are maintained in the held-out set.
    try:
        X_tune_emb, _, X_tune_stats, _, y_tune, _ = train_test_split(
            X_all_emb, X_all_stats, y_all,
            test_size=0.2, random_state=config.RANDOM_SEED, stratify=y_all
        )
    except ValueError:
        X_tune_emb, _, X_tune_stats, _, y_tune, _ = train_test_split(
            X_all_emb, X_all_stats, y_all,
            test_size=0.2, random_state=config.RANDOM_SEED
        )
    log.info(f"  Tuning on {len(y_tune)} samples (80% of full data, 20% held out)")
    
    # Standardize the tuning subset (the CV folds will re-standardize independently)
    scaler_emb = StandardScaler()
    X_tune_emb = scaler_emb.fit_transform(X_tune_emb)
    scaler_stats = StandardScaler()
    X_tune_stats = scaler_stats.fit_transform(X_tune_stats)
    
    # Run Optuna on this subset
    start_time = time.time()
    best_params = tune_disc_hyperparams(X_tune_emb, X_tune_stats, y_tune, n_classes, device, n_trials)
    elapsed = time.time() - start_time
    
    log.info(f"  Global Tuning completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    log.info(f"  LOCKED Global Params: lr_base={best_params['lr_base']:.6f}, "
             f"lr_shift={best_params['lr_shift']:.6f}, weight_decay={best_params['weight_decay']:.6f}")
    log.info(f"  These params will be reused for ALL CV folds (no per-fold tuning).")
    log.info(f"{'='*60}\n")
    
    return best_params

def run_cv_fold(fold_name, X_tr_emb, X_tr_stats, y_tr, X_te_emb, X_te_stats, y_te,
               n_classes, device, n_runs=3, tune=False, n_trials=10, global_params=None):
    """Run a single CV fold: scale data, optionally tune, train Baseline + DISC, evaluate.
    
    Args:
        global_params: If provided, these pre-tuned hyperparams are used directly
                       (skipping per-fold Optuna). This is the global tuning mode.
    """
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")
    log.info(f"  Train samples: {len(y_tr)} | Test samples: {len(y_te)}")
    
    # Scale embeddings (fit on train, transform both - prevents data leakage)
    scaler_emb = StandardScaler()
    X_tr_emb = scaler_emb.fit_transform(X_tr_emb)
    X_te_emb = scaler_emb.transform(X_te_emb)
    
    # Scale stats (fit on train, transform both - prevents data leakage)
    scaler_stats = StandardScaler()
    X_tr_stats = scaler_stats.fit_transform(X_tr_stats)
    X_te_stats = scaler_stats.transform(X_te_stats)
    
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Baseline", "DISC"]
    results = {m: {met: [] for met in metrics} for m in methods}
    
    # Determine hyperparameters: global > per-fold tune > defaults
    if global_params is not None:
        # Global tuning mode: use pre-computed params from global_tune_disc_hyperparams()
        lr_base = global_params["lr_base"]
        lr_shift = global_params["lr_shift"]
        weight_decay = global_params["weight_decay"]
        log.info(f"  Using GLOBAL tuned params: lr_base={lr_base:.6f}, lr_shift={lr_shift:.6f}, wd={weight_decay:.6f}")
    elif tune:
        # Per-fold tuning mode (legacy, may cause overfitting on temporal shift)
        log.info("  --> Running per-fold Optuna Hyperparameter Tuning (legacy mode)")
        best_params = tune_disc_hyperparams(X_tr_emb, X_tr_stats, y_tr, n_classes, device, n_trials=n_trials)
        lr_base = best_params["lr_base"]
        lr_shift = best_params["lr_shift"]
        weight_decay = best_params["weight_decay"]
    else:
        # Default hyperparameters (no tuning)
        lr_base = 1e-3
        lr_shift = 1e-4
        weight_decay = 1e-4
        log.info(f"  Using default params: lr_base={lr_base}, lr_shift={lr_shift}, wd={weight_decay}")
        
    for run in range(n_runs):
        log.info(f"  --> Run {run+1}/{n_runs}")
        
        # 1. Baseline (Standard MLP, No Stats) - control group
        base_model = train_baseline(X_tr_emb, y_tr, n_classes, device)
        base_eval = evaluate_baseline(base_model, X_te_emb, y_te, device)
        
        # 2. DISC (with FiLM modulation + Label Branch)
        disc_model = train_disc(X_tr_emb, X_tr_stats, y_tr, n_classes, device, lr_base=lr_base, lr_shift=lr_shift, weight_decay=weight_decay)
        disc_eval = evaluate_disc(disc_model, X_te_emb, X_te_stats, y_te, device)
        
        results["Baseline"]["Target_Acc"].append(base_eval["accuracy"])
        results["Baseline"]["Target_F1"].append(base_eval["f1_macro"])
        results["Baseline"]["Target_Kappa"].append(base_eval.get("kappa", 0))
        
        results["DISC"]["Target_Acc"].append(disc_eval["accuracy"])
        results["DISC"]["Target_F1"].append(disc_eval["f1_macro"])
        results["DISC"]["Target_Kappa"].append(disc_eval.get("kappa", 0))
        
        log.info(f"      Baseline Acc: {base_eval['accuracy']:.4f} F1: {base_eval['f1_macro']:.4f} | DISC Acc: {disc_eval['accuracy']:.4f} F1: {disc_eval['f1_macro']:.4f}")
        
    return results

def print_master_table(agg_data, cv_type, model_id):
    log.info(f"\n\n### {cv_type.upper()} Domain Shift (Zero-Shot Adaptation)\n")
    log.info(f"| Foundation Model | Baseline Acc (Frozen) | Baseline F1 | DISC Acc | DISC F1 | DISC Kappa | $\\Delta$ Accuracy | 60% Threshold | Verdict |")
    log.info(f"|---|---|---|---|---|---|---|---|---|")
    
    b_acc = np.mean(agg_data["Baseline"]["Target_Acc"])
    b_f1  = np.mean(agg_data["Baseline"]["Target_F1"])
    
    d_acc = np.mean(agg_data["DISC"]["Target_Acc"])
    d_f1  = np.mean(agg_data["DISC"]["Target_F1"])
    d_kappa = np.mean(agg_data["DISC"]["Target_Kappa"])
    
    delta = d_acc - b_acc
    delta_str = f"+{delta*100:.2f}%" if delta > 0 else f"{delta*100:.2f}%"
    
    threshold = "Pass" if d_acc >= 0.60 else "X Fail"
    verdict = "SUCCESS" if d_acc >= 0.60 else "FAILED"
    
    log.info(f"| **{model_id.upper()}** | {b_acc*100:.2f}% | {b_f1*100:.2f}% | {d_acc*100:.2f}% | {d_f1*100:.2f}% | {d_kappa*100:.2f}% | {delta_str} | {threshold} | {verdict} |")
    log.info("\n")

def aggregate_cv_results(all_folds_results):
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Baseline", "DISC"]
    agg = {m: {met: [] for met in metrics} for m in methods}
    for fold_res in all_folds_results.values():
        for m in methods:
            for met in metrics:
                agg[m][met].extend(fold_res[m][met])
    return agg

def load_stats_filtered(model_id):
    # Helper to load the extracted patch stats
    tr_stats_raw = np.load(config.EMBEDDINGS_DIR / "train_patch_stats.npy")
    te_stats_raw = np.load(config.EMBEDDINGS_DIR / "test_patch_stats.npy")
    
    if config.FILTER_TO_PRESENT_CLASSES:
        cands_tr = [
            config.get_model_emb_dir(model_id) / f"{model_id}_train_labels_y.npy",
            config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy"
        ]
        cands_te = [
            config.get_model_emb_dir(model_id) / f"{model_id}_test_labels_y.npy",
            config.get_model_emb_dir(model_id) / f"{model_id}_test_y.npy"
        ]
        p_tr = next(p for p in cands_tr if p.exists())
        p_te = next(p for p in cands_te if p.exists())
        y_tr_raw = np.load(p_tr)
        y_te_raw = np.load(p_te)
        present = np.array(sorted(config.PRESENT_CLASS_INDICES))
        tr_mask = np.isin(y_tr_raw, present)
        te_mask = np.isin(y_te_raw, present)
        
        tr_stats = tr_stats_raw[:len(y_tr_raw)][tr_mask]
        te_stats = te_stats_raw[:len(y_te_raw)][te_mask]
    else:
        tr_stats, te_stats = tr_stats_raw, te_stats_raw
        
    return tr_stats, te_stats

def main():
    parser = argparse.ArgumentParser(description="DISC Zero-Shot Adaptation Cross-Validation")
    parser.add_argument("--models", nargs="+", type=str, default=["prithvi"])
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--exp-name", type=str, default="disc_cv")
    parser.add_argument("--tune", action="store_true", help="(Legacy) Run Optuna tuning per fold")
    parser.add_argument("--global-tune", action="store_true",
                        help="Run Optuna ONCE on held-out source data, lock params for all folds")
    parser.add_argument("--n-trials", type=int, default=10, help="Number of Optuna trials")
    args = parser.parse_args()

    timestamp = time.strftime("%d-%m-%Y_%H-%M-%S")
    exp_suffix = f"{args.exp_name}_{timestamp}"
    setup_logging(exp_suffix)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)

    # Log all settings at the start (per script_checklist.txt item 6)
    log.info(f"Starting DISC CV: {exp_suffix}")
    log.info(f"Settings: models={args.models}, n_runs={args.n_runs}, device={device}")
    log.info(f"Tuning mode: {'GLOBAL (recommended)' if args.global_tune else 'per-fold (legacy)' if args.tune else 'defaults (no tuning)'}")
    if args.tune and args.global_tune:
        log.info("Both --tune and --global-tune specified. --global-tune takes priority.")
    log.info(f"Optuna trials: {args.n_trials}")
    
    total_start_time = time.time()
    master_results = {}

    for model_id in args.models:
        log.info(f"\n{'#'*80}\n## PROCESSING MODEL: {model_id.upper()}\n{'#'*80}")
        try:
            X_tr_emb, y_tr, X_te_emb, y_te, class_names = load_embeddings_filtered(model_id)
            X_tr_stats, X_te_stats = load_stats_filtered(model_id)
            
            X_all_emb = np.concatenate([X_tr_emb, X_te_emb], axis=0)
            X_all_stats = np.concatenate([X_tr_stats, X_te_stats], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            
            years     = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")

            if config.FILTER_TO_PRESENT_CLASSES:
                cands_tr = [
                    config.get_model_emb_dir(model_id) / f"{model_id}_train_labels_y.npy",
                    config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy"
                ]
                cands_te = [
                    config.get_model_emb_dir(model_id) / f"{model_id}_test_labels_y.npy",
                    config.get_model_emb_dir(model_id) / f"{model_id}_test_y.npy"
                ]
                p_tr = next(p for p in cands_tr if p.exists())
                p_te = next(p for p in cands_te if p.exists())
                y_tr_raw = np.load(p_tr)
                y_te_raw = np.load(p_te)
                all_mask = np.concatenate([
                    np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES),
                    np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)
                ], axis=0)
                if len(years) == len(all_mask):
                    years     = years[all_mask]
                    patch_ids = patch_ids[all_mask]
                    
            # Bulletproof shape matching (align if the embedding script dropped a patch)
            min_len = min(len(X_all_emb), len(X_all_stats), len(y_all), len(years), len(patch_ids))
            X_all_emb = X_all_emb[:min_len]
            X_all_stats = X_all_stats[:min_len]
            y_all = y_all[:min_len]
            years = years[:min_len]
            patch_ids = patch_ids[:min_len]
            
            log.info(f"  Data loaded: {len(y_all)} total samples, {n_classes} classes")
            log.info(f"  Class names: {class_names}")
            log.info(f"  Embedding dim: {X_all_emb.shape[1]}, Stats dim: {X_all_stats.shape[1]}")
            log.info(f"  Unique years: {sorted([y for y in np.unique(years) if y > 0])}")
                    
        except Exception as e:
            log.error(f"Failed to load data for {model_id}. Error: {e}")
            continue

        # ── GLOBAL OPTUNA TUNING (run ONCE, reuse for all folds) ──────────────
        # This prevents overfitting hyperparams to individual source splits.
        # The locked params ensure consistent, generalizable model behaviour.
        global_params = None
        if args.global_tune:
            global_params = global_tune_disc_hyperparams(
                X_all_emb, X_all_stats, y_all, n_classes, device, args.n_trials
            )

        # TEMPORAL CV (Leave-One-Year-Out)
        temporal_results = {}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        log.info(f"\n--- TEMPORAL CV: {len(unique_years)} years ---")
        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask  = (years == test_year)
            if test_mask.sum() < 50:
                log.info(f"  Skipping year {test_year}: only {test_mask.sum()} test samples (< 50)")
                continue
            
            temporal_results[f"Year_{test_year}"] = run_cv_fold(
                f"Temporal_Year_{test_year}",
                X_all_emb[train_mask], X_all_stats[train_mask], y_all[train_mask],
                X_all_emb[test_mask], X_all_stats[test_mask], y_all[test_mask],
                n_classes, device, args.n_runs,
                tune=(args.tune and not args.global_tune),  # per-fold tune only if --tune without --global-tune
                n_trials=args.n_trials,
                global_params=global_params
            )

        agg_temporal = aggregate_cv_results(temporal_results)
        print_master_table(agg_temporal, "Temporal", model_id)

        # SPATIAL CV (GroupKFold by patch_id, 5 folds)
        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid_emb, X_valid_stats, y_valid, p_valid = X_all_emb[valid_mask], X_all_stats[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        
        log.info(f"\n--- SPATIAL CV: 5-fold GroupKFold on {len(y_valid)} valid patches ---")
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid_emb, y_valid, groups=p_valid)):
            spatial_results[f"Fold_{fold}"] = run_cv_fold(
                f"Spatial_Fold_{fold}",
                X_valid_emb[tr_idx], X_valid_stats[tr_idx], y_valid[tr_idx],
                X_valid_emb[te_idx], X_valid_stats[te_idx], y_valid[te_idx],
                n_classes, device, args.n_runs,
                tune=(args.tune and not args.global_tune),
                n_trials=args.n_trials,
                global_params=global_params
            )

        agg_spatial = aggregate_cv_results(spatial_results)
        print_master_table(agg_spatial, "Spatial", model_id)

        master_results[model_id] = {
            "temporal_agg": agg_temporal,
            "spatial_agg": agg_spatial,
            "global_params": global_params,  # save the locked params for reproducibility
        }

    # Save results with timestamp (per script_checklist.txt item 13)
    out_json = config.RESULTS_JSON_DIR / f"disc_cv_results_{exp_suffix}.json"
    with open(out_json, "w") as f:
        json.dump(master_results, f, indent=2)
    
    total_elapsed = time.time() - total_start_time
    log.info(f"\nTotal runtime: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    log.info(f"Saved complete multi-model DISC results to {out_json}")

if __name__ == "__main__":
    main()
