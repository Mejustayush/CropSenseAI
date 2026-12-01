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

sys.path.insert(0, str(Path(__file__).parent.parent))
import config_v4 as config

import importlib.util
# Dynamically import dependencies from 12_fisher_lora
fisher_path = Path(__file__).parent / "12_fisher_lora.py"
if not fisher_path.exists():
    fisher_path = Path.cwd() / "12_fisher_lora.py"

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
            nn.ReLU(),
            nn.Linear(64, z_dim)
        )
        
        # Z will be split in half, so each branch gets z_dim // 2
        half_z = z_dim // 2
        
        # Covariate Branch (FiLM)
        self.covariate_branch = nn.Sequential(
            nn.Linear(half_z, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim * 2) # Outputs both gamma and beta
        )
        
        # Initialize gamma to 1 and beta to 0
        nn.init.constant_(self.covariate_branch[-1].weight, 0)
        nn.init.constant_(self.covariate_branch[-1].bias[:embed_dim], 1.0) # Gamma bias = 1
        nn.init.constant_(self.covariate_branch[-1].bias[embed_dim:], 0.0) # Beta bias = 0
        
        # Base Classifier
        self.base_classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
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

def train_disc(X_tr_emb, X_tr_stats, y_tr, n_classes, device, epochs=100, patience=20):
    X_train_emb, X_val_emb, X_train_stats, X_val_stats, y_train, y_val = train_test_split(
        X_tr_emb, X_tr_stats, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr
    )
    
    embed_dim = X_tr_emb.shape[1]
    stats_dim = X_tr_stats.shape[1]
    
    model = DISCCropMLP(embed_dim, stats_dim, n_classes).to(device)
    
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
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
            # Save the checkpoint to disk
            ckpt_path = config.CHECKPOINTS_DIR / "disc_model_best.pt"
            torch.save(best_state, ckpt_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break
                
    model.load_state_dict(best_state)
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
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes)
        )
    def forward(self, x):
        return self.net(x)

def train_baseline(X_tr, y_tr, n_classes, device, epochs=100, patience=20):
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr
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

def run_cv_fold(fold_name, X_tr_emb, X_tr_stats, y_tr, X_te_emb, X_te_stats, y_te, n_classes, device, n_runs=3):
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")
    
    # Scale embeddings
    scaler_emb = StandardScaler()
    X_tr_emb = scaler_emb.fit_transform(X_tr_emb)
    X_te_emb = scaler_emb.transform(X_te_emb)
    
    # Scale stats
    scaler_stats = StandardScaler()
    X_tr_stats = scaler_stats.fit_transform(X_tr_stats)
    X_te_stats = scaler_stats.transform(X_te_stats)
    
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Baseline", "DISC"]
    results = {m: {met: [] for met in metrics} for m in methods}
    
    for run in range(n_runs):
        log.info(f"  --> Run {run+1}/{n_runs}")
        
        # 1. Baseline (Standard MLP, No Stats)
        base_model = train_baseline(X_tr_emb, y_tr, n_classes, device)
        base_eval = evaluate_baseline(base_model, X_te_emb, y_te, device)
        
        # 2. DISC
        disc_model = train_disc(X_tr_emb, X_tr_stats, y_tr, n_classes, device)
        disc_eval = evaluate_disc(disc_model, X_te_emb, X_te_stats, y_te, device)
        
        results["Baseline"]["Target_Acc"].append(base_eval["accuracy"])
        results["Baseline"]["Target_F1"].append(base_eval["f1_macro"])
        results["Baseline"]["Target_Kappa"].append(base_eval.get("kappa", 0))
        
        results["DISC"]["Target_Acc"].append(disc_eval["accuracy"])
        results["DISC"]["Target_F1"].append(disc_eval["f1_macro"])
        results["DISC"]["Target_Kappa"].append(disc_eval.get("kappa", 0))
        
        log.info(f"      Baseline Acc: {base_eval['accuracy']:.4f} | DISC Acc: {disc_eval['accuracy']:.4f}")
        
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

def load_stats_filtered():
    # Helper to load the extracted patch stats
    tr_stats_raw = np.load(config.EMBEDDINGS_DIR / "train_patch_stats.npy")
    te_stats_raw = np.load(config.EMBEDDINGS_DIR / "test_patch_stats.npy")
    
    if config.FILTER_TO_PRESENT_CLASSES:
        y_tr_raw = np.load(config.EMBEDDINGS_DIR / "train_labels_y.npy")
        y_te_raw = np.load(config.EMBEDDINGS_DIR / "test_labels_y.npy")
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
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"{args.exp_name}_{timestamp}"
    setup_logging(exp_suffix)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)

    log.info(f"Starting DISC CV: {exp_suffix}")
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
            
            years     = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")

            if config.FILTER_TO_PRESENT_CLASSES:
                y_tr_raw = np.load(config.EMBEDDINGS_DIR / "train_labels_y.npy")
                y_te_raw = np.load(config.EMBEDDINGS_DIR / "test_labels_y.npy")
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
                X_all_emb[train_mask], X_all_stats[train_mask], y_all[train_mask],
                X_all_emb[test_mask], X_all_stats[test_mask], y_all[test_mask],
                n_classes, device, args.n_runs
            )

        agg_temporal = aggregate_cv_results(temporal_results)
        print_master_table(agg_temporal, "Temporal", model_id)

        # SPATIAL CV
        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid_emb, X_valid_stats, y_valid, p_valid = X_all_emb[valid_mask], X_all_stats[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid_emb, y_valid, groups=p_valid)):
            spatial_results[f"Fold_{fold}"] = run_cv_fold(
                f"Spatial_Fold_{fold}",
                X_valid_emb[tr_idx], X_valid_stats[tr_idx], y_valid[tr_idx],
                X_valid_emb[te_idx], X_valid_stats[te_idx], y_valid[te_idx],
                n_classes, device, args.n_runs
            )

        agg_spatial = aggregate_cv_results(spatial_results)
        print_master_table(agg_spatial, "Spatial", model_id)

        master_results[model_id] = {"temporal_agg": agg_temporal, "spatial_agg": agg_spatial}

    out_json = config.RESULTS_DIR / f"disc_cv_results_{exp_suffix}.json"
    with open(out_json, "w") as f:
        json.dump(master_results, f, indent=2)
    log.info(f"\nSaved complete multi-model DISC results to {out_json}")

if __name__ == "__main__":
    main()
