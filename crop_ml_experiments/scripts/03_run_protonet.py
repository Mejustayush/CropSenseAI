#!/usr/bin/env python3
"""
03_run_protonet.py
──────────────────
Method 3.2: Meta-Learning Projection Head (ProtoNet).

We do NOT meta-train the whole Prithvi model — only a lightweight 2-layer MLP
projection head that maps frozen 768-dim embeddings to a ProtoNet-compatible
space for few-shot classification.

Architecture:
    Frozen Foundation Embedding (768-dim)
        → Linear(768, 256) → ReLU → Dropout
        → Linear(256, 128)
        → L2-normalize
        → ProtoNet distance-based classification

Evaluation: N-way K-shot with K = {1, 5, 10}

Generates Table 4 of the paper (Few-shot generalization).

Usage:
    python scripts/03_run_protonet.py
    python scripts/03_run_protonet.py --models prithvi
    python scripts/03_run_protonet.py --shots 1 5 10
"""
from __future__ import annotations
import sys
import os
import json
import time
import logging
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Works whether script is in scripts/ subfolder (local) or project root (server)
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent if _script_dir.name == "scripts" else _script_dir
sys.path.insert(0, str(_project_root))
import config_v4 as config

# ── Logging ────────────────────────────────────────────────────────────────────
# BUG 10 FIX: Use named logger instead of basicConfig to prevent root logger
# hijack if this script is ever imported by another script.
log = logging.getLogger(__name__)

def setup_logging(run_ts: str):
    """Configure file + console logging for this run. Safe to import."""
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    fh = logging.FileHandler(config.LOGS_DIR / f"03_protonet_{run_ts}.log", mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)


# ─────────────────────────────────────────────────────────────────────────────
# ProtoNet Components
# ─────────────────────────────────────────────────────────────────────────────

class ProjectionMLP(nn.Module):
    """
    Lightweight projection head for ProtoNet.
    Maps frozen foundation model embeddings to a lower-dimensional space
    optimized for nearest-prototype classification.

    This is the ONLY trainable component — the foundation model stays frozen.
    """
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
        # L2-normalize for cosine-like distance
        return F.normalize(z, p=2, dim=-1)


class EmbeddingDataset(Dataset):
    """Simple dataset wrapping precomputed embedding arrays."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def sample_episode(
    X: torch.Tensor,
    y: torch.Tensor,
    n_way: int,
    k_shot: int,
    query_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample one N-way K-shot episode from the dataset.

    Returns:
        support_x:  (n_way * k_shot, emb_dim)
        support_y:  (n_way * k_shot,)
        query_x:    (n_way * query_size, emb_dim)
        query_y:    (n_way * query_size,)
    """
    classes = torch.unique(y)

    # Randomly select n_way classes
    if len(classes) < n_way:
        selected = classes
    else:
        perm = torch.randperm(len(classes))[:n_way]
        selected = classes[perm]

    support_x, support_y = [], []
    query_x, query_y = [], []

    for new_label, cls in enumerate(selected):
        cls_indices = (y == cls).nonzero(as_tuple=True)[0]

        # Need at least k_shot + query_size samples per class
        total_needed = k_shot + query_size
        if len(cls_indices) < total_needed:
            # If not enough, sample with replacement for support, use rest for query
            perm = torch.randint(0, len(cls_indices), (total_needed,))
        else:
            perm = torch.randperm(len(cls_indices))[:total_needed]

        selected_indices = cls_indices[perm]

        support_idx = selected_indices[:k_shot]
        query_idx   = selected_indices[k_shot:k_shot + query_size]

        support_x.append(X[support_idx])
        support_y.append(torch.full((len(support_idx),), new_label, dtype=torch.long))
        query_x.append(X[query_idx])
        query_y.append(torch.full((len(query_idx),), new_label, dtype=torch.long))

    return (
        torch.cat(support_x),
        torch.cat(support_y),
        torch.cat(query_x),
        torch.cat(query_y),
    )


def compute_prototypes(
    support_embeddings: torch.Tensor,
    support_labels: torch.Tensor,
    n_way: int,
) -> torch.Tensor:
    """Compute class prototypes as mean of support embeddings per class."""
    prototypes = []
    for cls in range(n_way):
        mask = support_labels == cls
        if mask.sum() > 0:
            prototypes.append(support_embeddings[mask].mean(dim=0))
        else:
            prototypes.append(torch.zeros_like(support_embeddings[0]))
    return torch.stack(prototypes)  # (n_way, output_dim)


def protonet_loss(
    prototypes: torch.Tensor,
    query_embeddings: torch.Tensor,
    query_labels: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """
    ProtoNet loss: negative log probability using Euclidean distance.
    Returns (loss, accuracy).
    """
    # Euclidean distance: (n_query, n_way)
    dists = torch.cdist(query_embeddings, prototypes, p=2)
    # Convert distances to log-probabilities (closer = higher probability)
    log_probs = F.log_softmax(-dists, dim=1)
    loss = F.nll_loss(log_probs, query_labels)
    # Accuracy
    preds = log_probs.argmax(dim=1)
    acc = (preds == query_labels).float().mean().item()
    return loss, acc


def train_protonet(
    model: ProjectionMLP,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_way: int,
    k_shot: int,
    num_episodes: int,
    device: str,
) -> list[dict]:
    """Train the projection MLP with episodic ProtoNet training."""
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.PROTONET["lr"])
    # MultiStepLR: reduce at milestones [500, 800] so the head has 500 full-LR
    # episodes before the first cut. Previous StepLR(step_size=50) cut LR 4x
    # in 200 episodes — the head never converged before the LR was decimated.
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=config.PROTONET["lr_schedule_milestones"],
        gamma=config.PROTONET["lr_gamma"],
    )

    X_train = X_train.to(device)
    y_train = y_train.to(device)

    history = []
    best_acc = 0.0
    query_size = min(config.PROTONET["query_size"],
                     min([(y_train == c).sum().item() for c in y_train.unique()]) - k_shot)
    query_size = max(query_size, 1)

    for ep in range(1, num_episodes + 1):
        sx, sy, qx, qy = sample_episode(X_train, y_train, n_way, k_shot, query_size)
        sx, sy, qx, qy = sx.to(device), sy.to(device), qx.to(device), qy.to(device)

        support_emb = model(sx)
        query_emb   = model(qx)

        prototypes = compute_prototypes(support_emb, sy, n_way)
        loss, acc = protonet_loss(prototypes, query_emb, qy)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        history.append({"episode": ep, "loss": round(loss.item(), 4), "accuracy": round(acc, 4), "lr": lr_now})

        if acc > best_acc:
            best_acc = acc

        if ep % 100 == 0 or ep == 1:
            log.info(
                f"    Episode {ep:4d}/{num_episodes} | "
                f"loss={loss.item():.4f} | acc={acc:.4f} | best={best_acc:.4f} | lr={lr_now:.2e}"
            )

    return history


def evaluate_protonet(
    model: ProjectionMLP,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    n_way: int,
    k_shot: int,
    num_episodes: int,
    device: str,
) -> dict:
    """Evaluate ProtoNet on test set with multiple episodes."""
    model.to(device)
    model.eval()

    X_test = X_test.to(device)
    y_test = y_test.to(device)

    query_size = min(config.PROTONET["query_size"],
                     min([(y_test == c).sum().item() for c in y_test.unique()]) - k_shot)
    query_size = max(query_size, 1)

    accuracies = []

    with torch.no_grad():
        for _ in range(num_episodes):
            sx, sy, qx, qy = sample_episode(X_test, y_test, n_way, k_shot, query_size)
            sx, sy, qx, qy = sx.to(device), sy.to(device), qx.to(device), qy.to(device)

            support_emb = model(sx)
            query_emb   = model(qx)
            prototypes  = compute_prototypes(support_emb, sy, n_way)
            _, acc = protonet_loss(prototypes, query_emb, qy)
            accuracies.append(acc)

    return {
        "mean_accuracy": round(float(np.mean(accuracies)), 4),
        "std_accuracy":  round(float(np.std(accuracies)), 4),
        "num_episodes":  num_episodes,
        "k_shot":        k_shot,
        "n_way":         n_way,
        "ci_95":         round(1.96 * float(np.std(accuracies)) / np.sqrt(num_episodes), 4),
    }


def run_protonet_experiment(
    model_id: str,
    X: np.ndarray,
    y: np.ndarray,
    class_names: list[str],
    shots: list[int],
    device: str,
) -> dict:
    """Full ProtoNet experiment for one foundation model."""

    log.info(f"{'─' * 60}")
    log.info(f"ProtoNet -- Foundation Model: {model_id.upper()}")
    log.info(f"  X: {X.shape} | Classes: {len(class_names)} | Device: {device}")
    log.info(f"{'─' * 60}")

    input_dim  = X.shape[1]
    n_way      = len(class_names)
    hidden_dim = config.PROTONET["hidden_dim"]
    output_dim = config.PROTONET["output_dim"]

    # Train/test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )

    X_train_t = torch.from_numpy(X_train).float()
    X_test_t  = torch.from_numpy(X_test).float()
    y_train_t = torch.from_numpy(y_train).long()
    y_test_t  = torch.from_numpy(y_test).long()

    model_results = {
        "model_id":      model_id,
        "input_dim":     input_dim,
        "hidden_dim":    hidden_dim,
        "output_dim":    output_dim,
        "n_way":         n_way,
        "class_names":   class_names,
        "num_train":     len(X_train),
        "num_test":      len(X_test),
        "shot_results":  {},
    }

    for k_shot in shots:
        log.info(f"  {n_way}-way {k_shot}-shot evaluation")

        # Create fresh model for each shot setting
        model = ProjectionMLP(input_dim, hidden_dim, output_dim)
        total_params = sum(p.numel() for p in model.parameters())
        log.info(f"    Projection MLP: {total_params:,} trainable parameters")

        # Train
        log.info(f"    Training ({config.PROTONET['train_episodes']} episodes)...")
        t_train = time.time()
        history = train_protonet(
            model, X_train_t, y_train_t,
            n_way=n_way, k_shot=k_shot,
            num_episodes=config.PROTONET["train_episodes"],
            device=device,
        )
        train_time = time.time() - t_train

        # Save per-episode training curve to CSV
        ep_csv = config.LOGS_DIR / f"03_protonet_{model_id}_{k_shot}shot_{RUN_TS}_episodes.csv"
        pd.DataFrame(history).to_csv(ep_csv, index=False)
        log.info(f"    Episode CSV saved: {ep_csv.name}")

        # Evaluate
        log.info(f"    Evaluating ({config.PROTONET['test_episodes']} test episodes)...")
        t_eval = time.time()
        eval_result = evaluate_protonet(
            model, X_test_t, y_test_t,
            n_way=n_way, k_shot=k_shot,
            num_episodes=config.PROTONET["test_episodes"],
            device=device,
        )
        eval_time = time.time() - t_eval

        log.info(
            f"    {k_shot}-shot Accuracy: "
            f"{eval_result['mean_accuracy']:.4f} +/- {eval_result['std_accuracy']:.4f} "
            f"(95% CI: +/-{eval_result['ci_95']:.4f})"
        )

        # Save checkpoint — timestamped so runs never overwrite each other
        ckpt_path = config.CHECKPOINTS_DIR / "protonet" / f"protonet_{model_id}_{k_shot}shot_{RUN_TS}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "input_dim":  input_dim,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
            "k_shot":     k_shot,
            "n_way":      n_way,
            "run_ts":     RUN_TS,
            "train_history": history[-20:],
        }, ckpt_path)
        log.info(f"    Checkpoint: {ckpt_path.name}")

        model_results["shot_results"][f"{k_shot}-shot"] = {
            **eval_result,
            "train_time_sec":  round(train_time, 2),
            "eval_time_sec":   round(eval_time, 2),
            "total_params":    total_params,
            "checkpoint":      str(ckpt_path),
            "final_train_loss": round(history[-1]["loss"], 4),
            "final_train_acc":  round(history[-1]["accuracy"], 4),
        }

    return model_results


def print_summary_table(all_results: dict, shots: list[int]):
    """Print formatted few-shot comparison table."""
    try:
        from tabulate import tabulate
    except ImportError:
        return

    print(f"\n{'=' * 80}")
    print("📋 PROTONET FEW-SHOT RESULTS (Table 4 for Paper)")
    print(f"{'=' * 80}")

    headers = ["Foundation Model"] + [f"{k}-shot Acc" for k in shots]
    rows = []

    for model_id, result in all_results.items():
        row = [model_id.upper()]
        for k in shots:
            key = f"{k}-shot"
            if key in result["shot_results"]:
                r = result["shot_results"][key]
                row.append(f"{r['mean_accuracy']:.4f} ± {r['std_accuracy']:.4f}")
            else:
                row.append("—")
        rows.append(row)

    print(tabulate(rows, headers=headers, tablefmt="grid"))


def main():
    # Initialize logging and timestamp inside main() so importing this module
    # does not create log files or hijack the root logger (BUG 10 FIX).
    RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(RUN_TS)

    parser = argparse.ArgumentParser(description="ProtoNet few-shot classification")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--shots", nargs="+", type=int,
                        default=config.PROTONET["shots"])
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    log.info("=" * 60)
    log.info("Step 3: ProtoNet Meta-Learning (Method 3.2)")
    log.info(f"  Frozen embeddings -> Projection MLP -> ProtoNet")
    log.info(f"  Shots: {args.shots} | Device: {device} | Run: {RUN_TS}")
    log.info("=" * 60)

    # Auto-detect available embeddings
    if args.models:
        models = args.models
    else:
        models = []
        for f in config.EMBEDDINGS_DIR.rglob("*_train_X.npy"):
            models.append(f.stem.replace("_train_X", ""))
        if not models:
            print("\n❌ No embeddings found! Run 01_generate_embeddings.py first.")
            sys.exit(1)

    log.info(f"  Models: {models}")

    names_path = config.EMBEDDINGS_DIR / "class_names.json"

    all_results = {}

    for model_id in models:
        try:
            x_path = config.get_model_emb_dir(model_id) / f"{model_id}_train_X.npy"
            X = np.load(x_path)
            y = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy")
            with open(names_path) as f:
                class_names = json.load(f)

            min_len = min(len(X), len(y))
            X, y = X[:min_len], y[:min_len]

            result = run_protonet_experiment(
                model_id, X, y, class_names, args.shots, device
            )
            all_results[model_id] = result

        except Exception as e:
            log.error(f"Failed {model_id}: {e}", exc_info=True)

    # ── Save results ──────────────────────────────────────────────────────────
    results_path = config.RESULTS_JSON_DIR / "protonet_results.json"
    output = {
        "experiment": "Method 3.2 — ProtoNet Few-Shot Classification",
        "total_time_sec": round(time.time() - t_start, 2),
        "protonet_config": config.PROTONET,
        "device": device,
        "results": all_results,
    }
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"Results saved: {results_path}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print_summary_table(all_results, args.shots)

    log.info(f"{'=' * 60}")
    log.info(f"ProtoNet experiments complete! ({time.time() - t_start:.1f}s)")
    log.info(f"Log: {config.LOGS_DIR}/03_protonet_{RUN_TS}.log")  # noqa: RUN_TS is local
    log.info(f"{'=' * 60}")


if __name__ == "__main__":
    main()
