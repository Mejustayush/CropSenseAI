#!/usr/bin/env python3
"""
14_protonet_cv.py
------------------
ProtoNet (Prototypical Networks) Few-Shot Classification with Temporal + Spatial
Cross-Validation.

Evaluates the ProtoNet few-shot head (from 03_run_protonet.py) using rigorous
Leave-One-Year-Out temporal CV and 5-fold GroupKFold spatial CV. This ensures
the few-shot results are not inflated by geographic or temporal data leakage.

Architecture:
  Frozen FM Embedding (768-dim) -> Linear(768, 256) -> ReLU -> Dropout(0.1)
  -> Linear(256, 128) -> L2-normalize -> Euclidean distance to class prototypes

Cross-Validation:
  - Temporal CV: Leave-One-Year-Out across 2020-2024
  - Spatial CV: 5-fold GroupKFold by patch_id

Input:
  embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy
  embeddings/metadata_years.npy, embeddings/metadata_patch_ids.npy

Output:
  results/protonet_cv_{model}_{timestamp}.json
  results/logs/14_protonet_cv_{exp_name}.log

Usage:
    cd crop_ml_experiments
    python scripts/14_protonet_cv.py --models prithvi
    python scripts/14_protonet_cv.py --models prithvi dofa croma --shots 1 5 10
"""
import sys, os, json, time, logging, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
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

log = logging.getLogger(__name__)

def setup_logging(exp_name):
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    fh = logging.FileHandler(config.LOGS_DIR / f"14_protonet_cv_{exp_name}.log", mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# --- Data Loading (from 12_lora) ---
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
        te_mask = np.isin(y_te_raw, present)
        X_tr = X_tr_raw[tr_mask]
        y_tr = np.array([old2new[l] for l in y_tr_raw[tr_mask]])
        X_te = X_te_raw[te_mask]
        y_te = np.array([old2new[l] for l in y_te_raw[te_mask]])
        class_names = [class_names_all[i] for i in present]
    else:
        X_tr, y_tr, X_te, y_te = X_tr_raw, y_tr_raw, X_te_raw, y_te_raw
        class_names = class_names_all

    return X_tr, y_tr, X_te, y_te, class_names

# --- ProtoNet Components ---
class ProjectionMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, p=2, dim=-1)

def sample_episode(X: torch.Tensor, y: torch.Tensor, n_way: int, k_shot: int, query_size: int):
    classes = torch.unique(y)
    if len(classes) < n_way:
        selected = classes
    else:
        perm = torch.randperm(len(classes))[:n_way]
        selected = classes[perm]

    support_x, support_y = [], []
    query_x, query_y = [], []

    for new_label, cls in enumerate(selected):
        cls_indices = (y == cls).nonzero(as_tuple=True)[0]
        total_needed = k_shot + query_size
        if len(cls_indices) < total_needed:
            perm = torch.randint(0, len(cls_indices), (total_needed,))
        else:
            perm = torch.randperm(len(cls_indices))[:total_needed]

        selected_indices = cls_indices[perm]
        support_idx = selected_indices[:k_shot]
        query_idx   = selected_indices[k_shot:k_shot + query_size]

        support_x.append(X[support_idx])
        support_y.append(torch.full((len(support_idx),), new_label, dtype=torch.long, device=X.device))
        query_x.append(X[query_idx])
        query_y.append(torch.full((len(query_idx),), new_label, dtype=torch.long, device=X.device))

    return torch.cat(support_x), torch.cat(support_y), torch.cat(query_x), torch.cat(query_y)

def compute_prototypes(support_embeddings: torch.Tensor, support_labels: torch.Tensor, n_way: int) -> torch.Tensor:
    prototypes = []
    for cls in range(n_way):
        mask = support_labels == cls
        if mask.sum() > 0:
            prototypes.append(support_embeddings[mask].mean(dim=0))
        else:
            prototypes.append(torch.zeros_like(support_embeddings[0]))
    return torch.stack(prototypes)

def protonet_loss(prototypes: torch.Tensor, query_embeddings: torch.Tensor, query_labels: torch.Tensor):
    dists = torch.cdist(query_embeddings, prototypes, p=2)
    log_probs = F.log_softmax(-dists, dim=1)
    loss = F.nll_loss(log_probs, query_labels)
    preds = log_probs.argmax(dim=1)
    acc = (preds == query_labels).float().mean().item()
    return loss, acc

def train_protonet(model, X_train, y_train, n_way, k_shot, num_episodes, device):
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.PROTONET["lr"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=config.PROTONET["lr_schedule_milestones"], gamma=config.PROTONET["lr_gamma"]
    )
    X_train = X_train.to(device)
    y_train = y_train.to(device)

    # Dynamically scale query size for training episodes
    cls_counts = [(y_train == c).sum().item() for c in y_train.unique()]
    query_size = max(1, min(config.PROTONET["query_size"], min(cls_counts) - k_shot))

    for ep in range(1, num_episodes + 1):
        sx, sy, qx, qy = sample_episode(X_train, y_train, n_way, k_shot, query_size)
        support_emb, query_emb = model(sx), model(qx)
        prototypes = compute_prototypes(support_emb, sy, n_way)
        loss, acc = protonet_loss(prototypes, query_emb, qy)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if ep % 200 == 0 or ep == 1:
            log.info(f"      [ProtoTrain] ep {ep:04d}/{num_episodes} | loss={loss.item():.4f} | acc={acc:.4f}")

def evaluate_protonet(model, X_test, y_test, n_way, k_shot, num_episodes, device):
    model.to(device)
    model.eval()
    X_test = X_test.to(device)
    y_test = y_test.to(device)

    cls_counts = [(y_test == c).sum().item() for c in y_test.unique()]
    query_size = max(1, min(config.PROTONET["query_size"], min(cls_counts) - k_shot))

    accuracies = []
    with torch.no_grad():
        for _ in range(num_episodes):
            sx, sy, qx, qy = sample_episode(X_test, y_test, n_way, k_shot, query_size)
            support_emb, query_emb = model(sx), model(qx)
            prototypes = compute_prototypes(support_emb, sy, n_way)
            _, acc = protonet_loss(prototypes, query_emb, qy)
            accuracies.append(acc)

    return np.mean(accuracies)

# --- CV Logic ---
def run_cv_fold(fold_name, X_tr, y_tr, X_te, y_te, n_classes, shots, device):
    log.info(f"\n{'='*40}\nStarting ProtoNet Fold: {fold_name}\n{'='*40}")
    
    scaler = StandardScaler()
    X_tr_sc = torch.from_numpy(scaler.fit_transform(X_tr)).float()
    X_te_sc = torch.from_numpy(scaler.transform(X_te)).float()
    y_tr_t = torch.from_numpy(y_tr).long()
    y_te_t = torch.from_numpy(y_te).long()

    input_dim = X_tr.shape[1]
    hidden_dim = config.PROTONET["hidden_dim"]
    output_dim = config.PROTONET["output_dim"]
    
    results = {s: [] for s in shots if s > 0}
    
    # Pre-train ProtoNet Projection Head on Source Domain (we use 10-shot for train episodes as standard)
    model = ProjectionMLP(input_dim, hidden_dim, output_dim)
    log.info("  --> Training Projection MLP on Source Domain...")
    train_protonet(model, X_tr_sc, y_tr_t, n_way=n_classes, k_shot=10, num_episodes=config.PROTONET["train_episodes"], device=device)
    
    for s in shots:
        if s == 0: continue
        log.info(f"    --> Evaluating {s}-shot on Target Domain")
        acc = evaluate_protonet(model, X_te_sc, y_te_t, n_way=n_classes, k_shot=s, num_episodes=config.PROTONET["test_episodes"], device=device)
        results[s].append(acc)
        log.info(f"        {s}-shot Target Acc: {acc:.4f}")
        
    return results

def print_master_table(agg_data, shots, cv_type, model_id):
    log.info("\n" + "="*50)
    log.info(f"{cv_type.upper()} PROTONET SUMMARY TABLE")
    log.info("="*50)
    log.info(f"{'Model':<12} {'Shot':<6} {'ProtoNet Target Acc':<20}")
    log.info("-" * 50)
    
    for s in shots:
        if s == 0: continue
        acc = np.mean(agg_data[s])
        log.info(f"{model_id:<12} {s:<6} {acc:<20.4f}")
    log.info("="*50)

def plot_grid_results(results, shots, title, out_path):
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    valid_shots = [s for s in shots if s > 0]
    means, stds = [], []
    for s in valid_shots:
        accs = results[s]
        means.append(np.mean(accs))
        stds.append(np.std(accs))
        
    plt.plot(valid_shots, means, marker='o', label="ProtoNet", color="green", linewidth=2)
    plt.fill_between(valid_shots, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color="green", alpha=0.2)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Number of Shots (per class)", fontsize=12)
    plt.ylabel("Target Accuracy", fontsize=12)
    plt.xticks(valid_shots)
    plt.ylim(0, 1.0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", type=str, default=["dofa"])
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10, 15, 20])
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    setup_logging(f"multi_{timestamp}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)

    master_results = {}
    
    for model_id in args.models:
        log.info("\n" + "#"*80 + f"\n## PROCESSING PROTONET FOR MODEL: {model_id.upper()}\n" + "#"*80)
        try:
            X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
            X_all = np.concatenate([X_tr, X_te], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            
            years = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
            patch_ids = np.load(config.EMBEDDINGS_DIR / "metadata_patch_ids.npy")

            if config.FILTER_TO_PRESENT_CLASSES:
                # BUG FIX (2026-08-04): read `{model_id}_train_y.npy`, which does not
                # exist in the v5 layout (files are `{model_id}_train_labels_y.npy`), so
                # every model failed to load and was skipped with a generic error.
                mdl_dir = config.get_model_emb_dir(model_id)
                y_tr_raw = y_te_raw = None
                for cand_tr, cand_te in [
                    (mdl_dir / f"{model_id}_train_labels_y.npy",
                     mdl_dir / f"{model_id}_test_labels_y.npy"),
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
                # mismatch, leaving metadata unfiltered while embeddings were filtered --
                # so every downstream years/patch_id mask indexed the wrong rows. Same
                # pattern fixed in 18_ensemble_fusion_cv.py on 2026-08-03. A guard that
                # silently skips turns a loud crash into wrong numbers; it must raise.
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
        temporal_results = {s: [] for s in args.shots if s > 0}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask = (years == test_year)
            if test_mask.sum() < 50: continue
            X_tr_f, y_tr_f = X_all[train_mask], y_all[train_mask]
            X_te_f, y_te_f = X_all[test_mask], y_all[test_mask]
            res = run_cv_fold(f"Temporal_Year_{test_year}", X_tr_f, y_tr_f, X_te_f, y_te_f, n_classes, args.shots, device)
            for s in res: temporal_results[s].extend(res[s])

        print_master_table(temporal_results, args.shots, "Temporal", model_id)
        plot_grid_results(temporal_results, args.shots, f"Temporal CV: ProtoNet Accuracy [{model_id.upper()}]", config.PLOTS_DIR / f"cv_temporal_protonet_{model_id}.png")

        # SPATIAL CV
        spatial_results = {s: [] for s in args.shots if s > 0}
        valid_mask = (patch_ids != -1)
        X_valid, y_valid, p_valid = X_all[valid_mask], y_all[valid_mask], patch_ids[valid_mask]
        gkf = GroupKFold(n_splits=5)
        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid, y_valid, groups=p_valid)):
            res = run_cv_fold(f"Spatial_Fold_{fold}", X_valid[tr_idx], y_valid[tr_idx], X_valid[te_idx], y_valid[te_idx], n_classes, args.shots, device)
            for s in res: spatial_results[s].extend(res[s])

        print_master_table(spatial_results, args.shots, "Spatial", model_id)
        plot_grid_results(spatial_results, args.shots, f"Spatial CV: ProtoNet Accuracy [{model_id.upper()}]", config.PLOTS_DIR / f"cv_spatial_protonet_{model_id}.png")

        master_results[model_id] = {
            "temporal": {str(s): {"mean": float(np.mean(temporal_results[s])), "std": float(np.std(temporal_results[s])), "vals": [float(v) for v in temporal_results[s]]} for s in temporal_results},
            "spatial":  {str(s): {"mean": float(np.mean(spatial_results[s])),  "std": float(np.std(spatial_results[s])),  "vals": [float(v) for v in spatial_results[s]]}  for s in spatial_results},
        }

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_json = config.RESULTS_JSON_DIR / f"protonet_cv_results_{timestamp}.json"
    with open(out_json, "w") as f:
        json.dump(master_results, f, indent=2)
    log.info(f"Saved results to {out_json}")

if __name__ == "__main__":
    main()
