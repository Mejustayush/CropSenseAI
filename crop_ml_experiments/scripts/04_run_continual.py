#!/usr/bin/env python3
"""
04_run_continual.py
───────────────────
Method 3.3: Continual Learning Ablation (Experiment 4.2 — Table 3).

Simulates a class-incremental continual learning scenario on frozen
Foundation Model embeddings. Compares three strategies:

  1. Naive Fine-Tuning (FT): No forgetting mitigation
  2. EWC (Elastic Weight Consolidation): Fisher-penalty on important weights
  3. DER++ (Dark Experience Replay): Replay buffer + knowledge distillation

We implement DER++ and EWC from scratch in PyTorch instead of using the
mammoth library. Rationale:
  - We only train a tiny MLP head (~200K params) on frozen embeddings
  - mammoth is designed for end-to-end training of full ConvNets/ViTs
  - Custom implementation gives us full control over BWT calculation
  - ~150 lines each vs. a heavy framework dependency

Key Metric: Backward Transfer (BWT) — quantifies catastrophic forgetting.
  BWT = (1/T-1) * Σ_{i=1}^{T-1} (R_{T,i} - R_{i,i})
  where R_{t,i} = accuracy on task i after training on task t.

Output: Table 3 comparing BWT across all three strategies.

Usage:
    python scripts/04_run_continual.py
    python scripts/04_run_continual.py --models prithvi
"""
from __future__ import annotations
import sys
import os
import json
import time
import copy
import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

import logging
log = logging.getLogger(__name__)

def setup_logging(exp_name):
    log.setLevel(logging.INFO)
    if not log.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        log.addHandler(ch)
        
        log_file = config.LOGS_DIR / f"{exp_name}_{config.RUN_ID}.log"
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        log.addHandler(fh)

# ── Logging ───────────────────────────────────────────────────────────────────
from datetime import datetime
RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")



# ─────────────────────────────────────────────────────────────────────────────
# MLP Classifier Head
# ─────────────────────────────────────────────────────────────────────────────

class MLPClassifier(nn.Module):
    """
    Lightweight MLP classifier head for continual learning.
    Trained on frozen Foundation Model embeddings.
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Task Splitting — Class-Incremental Scenario
# ─────────────────────────────────────────────────────────────────────────────

def split_into_tasks(
    X: np.ndarray, y: np.ndarray, num_tasks: int
) -> list[dict]:
    """
    Split dataset into class-incremental tasks.
    Each task introduces a new subset of classes.

    Returns list of dicts with 'X_train', 'y_train', 'X_test', 'y_test',
    'classes' for each task.
    """
    unique_classes = sorted(np.unique(y))
    n_classes = len(unique_classes)
    classes_per_task = max(1, n_classes // num_tasks)

    tasks = []
    for t in range(num_tasks):
        start = t * classes_per_task
        if t == num_tasks - 1:
            # Last task gets all remaining classes
            task_classes = unique_classes[start:]
        else:
            task_classes = unique_classes[start:start + classes_per_task]

        # Filter samples belonging to this task's classes
        mask = np.isin(y, task_classes)
        X_task = X[mask]
        y_task = y[mask]

        # Train/test split within task
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_task, y_task,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_SEED,
            stratify=y_task,
        )

        tasks.append({
            "classes": list(task_classes),
            "X_train": X_tr, "y_train": y_tr,
            "X_test": X_te, "y_test": y_te,
        })

        log.info(f"  Task {t+1}: classes {task_classes} | "
                 f"train={len(X_tr)}, test={len(X_te)}")

    return tasks


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 1: Naive Fine-Tuning
# ─────────────────────────────────────────────────────────────────────────────

def train_naive_ft(
    model: MLPClassifier,
    tasks: list[dict],
    device: str,
) -> np.ndarray:
    """
    Naive fine-tuning: train on each task sequentially with no protection.
    Returns accuracy matrix R[t, i] = accuracy on task i after training task t.
    """
    num_tasks = len(tasks)
    R = np.zeros((num_tasks, num_tasks))
    cfg = config.CL_CONFIG

    for t, task in enumerate(tasks):
        log.info(f"  [Naive FT] Training on Task {t+1}/{num_tasks}...")

        X_tr = torch.from_numpy(task["X_train"]).float().to(device)
        y_tr = torch.from_numpy(task["y_train"]).long().to(device)

        dataset = TensorDataset(X_tr, y_tr)
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        model.train()

        X_val_np = task["X_test"]
        y_val_np = task["y_test"]
        X_val_t  = torch.from_numpy(X_val_np).float().to(device)

        for epoch in range(cfg["epochs_per_task"]):
            total_loss = 0
            for xb, yb in loader:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    val_preds = model(X_val_t).argmax(dim=1).cpu().numpy()
                model.train()
                val_acc   = round(accuracy_score(y_val_np, val_preds), 4)
                val_f1    = round(f1_score(y_val_np, val_preds, average="macro", zero_division=0), 4)
                val_kappa = round(cohen_kappa_score(y_val_np, val_preds) if len(np.unique(val_preds)) > 1 else 0.0, 4)
                log.info(
                    f"    [Naive FT] Task {t+1} Epoch {epoch+1:03d}/{cfg['epochs_per_task']} | "
                    f"loss={total_loss/len(loader):.4f} | val_acc={val_acc} | "
                    f"val_f1={val_f1} | val_kappa={val_kappa}"
                )

        # Evaluate on ALL tasks seen so far
        for i in range(t + 1):
            R[t, i] = evaluate_task(model, tasks[i], device)

    return R


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 2: EWC (Elastic Weight Consolidation)
# ─────────────────────────────────────────────────────────────────────────────

def compute_fisher_information(
    model: MLPClassifier,
    task: dict,
    device: str,
    num_samples: int = 200,
) -> dict[str, torch.Tensor]:
    """
    Estimate the diagonal of the Fisher Information Matrix.
    This tells us which weights are "important" for the current task.
    """
    model.eval()
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()
              if p.requires_grad}

    X = torch.from_numpy(task["X_train"][:num_samples]).float().to(device)
    y = torch.from_numpy(task["y_train"][:num_samples]).long().to(device)

    for i in range(len(X)):
        model.zero_grad()
        logits = model(X[i:i+1])
        loss = F.cross_entropy(logits, y[i:i+1])
        loss.backward()

        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.data.clone().pow(2)

    # Average over samples
    for n in fisher:
        fisher[n] /= len(X)

    return fisher


def train_ewc(
    model: MLPClassifier,
    tasks: list[dict],
    device: str,
) -> np.ndarray:
    """
    EWC: Penalize changes to weights that were important for previous tasks.
    Loss = CE(current_task) + λ * Σ F_i * (θ_i - θ*_i)^2
    """
    num_tasks = len(tasks)
    R = np.zeros((num_tasks, num_tasks))
    cfg = config.CL_CONFIG

    # Store Fisher matrices and optimal params from previous tasks
    prev_fishers = []
    prev_params = []

    for t, task in enumerate(tasks):
        log.info(f"  [EWC] Training on Task {t+1}/{num_tasks}...")

        X_tr = torch.from_numpy(task["X_train"]).float().to(device)
        y_tr = torch.from_numpy(task["y_train"]).long().to(device)

        dataset = TensorDataset(X_tr, y_tr)
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        model.train()

        X_val_np_ewc = task["X_test"]
        y_val_np_ewc = task["y_test"]
        X_val_t_ewc  = torch.from_numpy(X_val_np_ewc).float().to(device)

        for epoch in range(cfg["epochs_per_task"]):
            total_loss = 0
            for xb, yb in loader:
                logits = model(xb)
                ce_loss = F.cross_entropy(logits, yb)

                # EWC penalty: sum over all previous tasks
                ewc_loss = torch.tensor(0.0, device=device)
                for fisher, old_params in zip(prev_fishers, prev_params):
                    for n, p in model.named_parameters():
                        if n in fisher:
                            ewc_loss += (fisher[n] * (p - old_params[n]).pow(2)).sum()

                loss = ce_loss + (cfg["ewc_lambda"] / 2) * ewc_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    vp = model(X_val_t_ewc).argmax(dim=1).cpu().numpy()
                model.train()
                log.info(
                    f"    [EWC] Task {t+1} Epoch {epoch+1:03d}/{cfg['epochs_per_task']} | "
                    f"loss={total_loss/len(loader):.4f} | "
                    f"val_acc={round(accuracy_score(y_val_np_ewc, vp), 4)} | "
                    f"val_f1={round(f1_score(y_val_np_ewc, vp, average='macro', zero_division=0), 4)}"
                )

        # After training on this task, compute Fisher and save params
        fisher = compute_fisher_information(model, task, device,
                                            cfg["ewc_fisher_samples"])
        prev_fishers.append(fisher)
        prev_params.append({n: p.data.clone()
                           for n, p in model.named_parameters()})

        # Evaluate on ALL tasks seen so far
        for i in range(t + 1):
            R[t, i] = evaluate_task(model, tasks[i], device)

    return R


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 3: DER++ (Dark Experience Replay)
# ─────────────────────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Fixed-size replay buffer storing (x, y, logits) tuples."""

    def __init__(self, buffer_size: int, input_dim: int, num_classes: int,
                 device: str):
        self.buffer_size = buffer_size
        self.device = device
        self.count = 0

        # Pre-allocate buffer tensors
        self.buf_x = torch.zeros(buffer_size, input_dim, device=device)
        self.buf_y = torch.zeros(buffer_size, dtype=torch.long, device=device)
        self.buf_logits = torch.zeros(buffer_size, num_classes, device=device)

    def add(self, x: torch.Tensor, y: torch.Tensor, logits: torch.Tensor):
        """Add samples to buffer using reservoir sampling."""
        batch_size = x.shape[0]
        for i in range(batch_size):
            idx = self.count
            if idx < self.buffer_size:
                # Buffer not full — just add
                self.buf_x[idx] = x[i]
                self.buf_y[idx] = y[i]
                self.buf_logits[idx] = logits[i]
            else:
                # Reservoir sampling
                j = np.random.randint(0, idx + 1)
                if j < self.buffer_size:
                    self.buf_x[j] = x[i]
                    self.buf_y[j] = y[i]
                    self.buf_logits[j] = logits[i]
            self.count += 1

    def sample(self, batch_size: int):
        """Sample a random batch from the buffer."""
        n = min(self.count, self.buffer_size)
        if n == 0:
            return None, None, None
        indices = np.random.choice(n, min(batch_size, n), replace=False)
        return (self.buf_x[indices], self.buf_y[indices],
                self.buf_logits[indices])

    def __len__(self):
        return min(self.count, self.buffer_size)


def train_der_plus_plus(
    model: MLPClassifier,
    tasks: list[dict],
    device: str,
) -> np.ndarray:
    """
    DER++: Dark Experience Replay with knowledge distillation.

    Loss = CE(current_batch)
         + α * MSE(model(buf_x), buf_logits)     # knowledge distillation
         + β * CE(model(buf_x), buf_y)            # replay cross-entropy
    """
    num_tasks = len(tasks)
    R = np.zeros((num_tasks, num_tasks))
    cfg = config.CL_CONFIG

    # Determine total number of classes across all tasks
    all_classes = sorted(set(c for t in tasks for c in t["classes"]))
    num_classes = model.net[-1].out_features  # from model architecture

    buffer = ReplayBuffer(
        buffer_size=cfg["buffer_size"],
        input_dim=model.net[0].in_features,
        num_classes=num_classes,
        device=device,
    )

    for t, task in enumerate(tasks):
        log.info(f"  [DER++] Training on Task {t+1}/{num_tasks}... "
                 f"(buffer: {len(buffer)} samples)")

        X_tr = torch.from_numpy(task["X_train"]).float().to(device)
        y_tr = torch.from_numpy(task["y_train"]).long().to(device)

        dataset = TensorDataset(X_tr, y_tr)
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        model.train()

        X_val_np_der = task["X_test"]
        y_val_np_der = task["y_test"]
        X_val_t_der  = torch.from_numpy(X_val_np_der).float().to(device)

        for epoch in range(cfg["epochs_per_task"]):
            total_loss = 0
            for xb, yb in loader:
                # ── Current task loss ─────────────────────────────────────
                logits = model(xb)
                ce_loss = F.cross_entropy(logits, yb)

                # ── DER++ replay losses ───────────────────────────────────
                der_loss = torch.tensor(0.0, device=device)
                if len(buffer) > 0:
                    buf_x, buf_y, buf_logits = buffer.sample(cfg["batch_size"])
                    if buf_x is not None:
                        buf_pred = model(buf_x)
                        # α: Knowledge distillation (match old logits)
                        kd_loss = F.mse_loss(buf_pred, buf_logits)
                        # β: Replay cross-entropy (correct labels)
                        replay_ce = F.cross_entropy(buf_pred, buf_y)
                        der_loss = cfg["der_alpha"] * kd_loss + \
                                   cfg["der_beta"] * replay_ce

                loss = ce_loss + der_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

                # ── Store current batch in replay buffer ──────────────────
                with torch.no_grad():
                    buffer.add(xb.detach(), yb.detach(), logits.detach())

            if (epoch + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    vp = model(X_val_t_der).argmax(dim=1).cpu().numpy()
                model.train()
                log.info(
                    f"    [DER++] Task {t+1} Epoch {epoch+1:03d}/{cfg['epochs_per_task']} | "
                    f"loss={total_loss/len(loader):.4f} | "
                    f"val_acc={round(accuracy_score(y_val_np_der, vp), 4)} | "
                    f"val_f1={round(f1_score(y_val_np_der, vp, average='macro', zero_division=0), 4)}"
                )

        # Evaluate on ALL tasks seen so far
        for i in range(t + 1):
            R[t, i] = evaluate_task(model, tasks[i], device)

    return R


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation & Metrics
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_task(model: MLPClassifier, task: dict, device: str) -> float:
    """Evaluate model accuracy on a single task's test set."""
    from sklearn.metrics import accuracy_score
    model.eval()
    X_te = torch.from_numpy(task["X_test"]).float().to(device)
    y_te_np = task["y_test"]

    with torch.no_grad():
        logits = model(X_te)
        preds = logits.argmax(dim=1).cpu().numpy()

    return round(float(accuracy_score(y_te_np, preds)), 4)


def compute_bwt(R: np.ndarray) -> float:
    """
    Compute Backward Transfer (BWT).
    BWT = (1/(T-1)) * Σ_{i=1}^{T-1} (R_{T,i} - R_{i,i})

    Negative BWT = forgetting. More negative = worse forgetting.
    """
    T = R.shape[0]
    if T <= 1:
        return 0.0

    bwt = 0.0
    for i in range(T - 1):
        bwt += R[T - 1, i] - R[i, i]

    return round(bwt / (T - 1), 4)


def compute_average_accuracy(R: np.ndarray) -> float:
    """Average accuracy across all tasks after final training."""
    T = R.shape[0]
    return round(np.mean(R[T - 1, :]), 4)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_cl_experiment(
    model_id: str,
    X: np.ndarray,
    y: np.ndarray,
    class_names: list[str],
    device: str,
) -> dict:
    """Run full CL ablation for one foundation model."""

    print(f"\n{'─' * 60}")
    print(f"🔄 Continual Learning — Foundation Model: {model_id.upper()}")
    print(f"   X: {X.shape}  |  Classes: {len(class_names)}  |  Device: {device}")
    print(f"{'─' * 60}")

    input_dim = X.shape[1]
    num_classes = len(class_names)
    cfg = config.CL_CONFIG

    # ── Split into class-incremental tasks ────────────────────────────────────
    log.info(f"Splitting {num_classes} classes into {cfg['num_tasks']} tasks...")
    tasks = split_into_tasks(X, y, cfg["num_tasks"])

    results = {
        "model_id": model_id,
        "num_classes": num_classes,
        "num_tasks": cfg["num_tasks"],
        "classes_per_task": [t["classes"] for t in tasks],
        "strategies": {},
    }

    strategies = {
        "NaiveFT": train_naive_ft,
        "EWC": train_ewc,
        "DER++": train_der_plus_plus,
    }

    for strategy_name, train_fn in strategies.items():
        log.info(f"\n{'━' * 40}")
        log.info(f"Strategy: {strategy_name}")
        log.info(f"{'━' * 40}")

        # Fresh model for each strategy (fair comparison)
        model = MLPClassifier(input_dim, cfg["hidden_dim"], num_classes).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        log.info(f"  MLP: {total_params:,} parameters")

        t_start = time.time()
        R = train_fn(model, tasks, device)
        elapsed = time.time() - t_start

        bwt = compute_bwt(R)
        avg_acc = compute_average_accuracy(R)

        log.info(f"\n  📊 {strategy_name} Results:")
        log.info(f"     Accuracy Matrix R:")
        for t in range(len(tasks)):
            row = " | ".join(f"{R[t, i]:.4f}" for i in range(len(tasks)))
            log.info(f"       Task {t+1}: [{row}]")
        log.info(f"     BWT = {bwt:.4f} {'(forgetting!)' if bwt < 0 else '(no forgetting)'}")
        log.info(f"     Avg Accuracy = {avg_acc:.4f}")
        log.info(f"     Time = {elapsed:.1f}s")

        # Timestamped checkpoint so runs never overwrite each other
        ckpt_path = config.CHECKPOINTS_DIR / "continual" / f"cl_{model_id}_{strategy_name}_{RUN_TS}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "strategy": strategy_name,
            "accuracy_matrix": R.tolist(),
            "bwt": bwt,
            "avg_accuracy": avg_acc,
            "run_ts": RUN_TS,
        }, ckpt_path)

        results["strategies"][strategy_name] = {
            "accuracy_matrix": R.tolist(),
            "bwt": bwt,
            "avg_accuracy": avg_acc,
            "time_sec": round(elapsed, 2),
            "total_params": total_params,
            "checkpoint": str(ckpt_path),
        }

    # ── Print comparison ──────────────────────────────────────────────────────
    print(f"\n  {'Strategy':<15} {'BWT':>8} {'Avg Acc':>10}")
    print(f"  {'─'*35}")
    for s, r in results["strategies"].items():
        print(f"  {s:<15} {r['bwt']:>8.4f} {r['avg_accuracy']:>10.4f}")

    return results


def print_table3(all_results: dict):
    """Print Table 3: CL Ablation comparison."""
    try:
        from tabulate import tabulate
    except ImportError:
        return

    print(f"\n{'=' * 80}")
    print("📋 TABLE 3: Continual Learning Ablation — BWT Comparison")
    print(f"{'=' * 80}")

    headers = ["Foundation Model", "Strategy", "BWT ↑", "Avg Accuracy", "Time (s)"]
    rows = []

    for model_id, result in all_results.items():
        for strategy, metrics in result["strategies"].items():
            rows.append([
                model_id.upper(),
                strategy,
                f"{metrics['bwt']:.4f}",
                f"{metrics['avg_accuracy']:.4f}",
                f"{metrics['time_sec']:.1f}",
            ])

    print(tabulate(rows, headers=headers, tablefmt="grid"))

    # Highlight best
    best = min(
        ((m, s, r["strategies"][s]["bwt"])
         for m, r in all_results.items()
         for s in r["strategies"]),
        key=lambda x: abs(x[2]),  # Closest to 0 = least forgetting
    )
    print(f"\n🏆 Least Forgetting: {best[0].upper()} + {best[1]} → BWT = {best[2]:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Continual Learning Ablation (DER++ vs EWC vs Naive FT)")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("🚀 Step 4: Continual Learning Ablation (Method 3.3)")
    print(f"   Strategies: Naive FT | EWC | DER++")
    print(f"   Device: {device}")
    print("=" * 60)

    # Auto-detect available embeddings
    if args.models:
        models = args.models
    else:
        models = [f.stem.replace("_train_X", "")
                  for f in config.EMBEDDINGS_DIR.rglob("*_train_X.npy")]
        if not models:
            print("\n❌ No embeddings found! Run 01_generate_embeddings.py first.")
            sys.exit(1)

    print(f"\n   Models: {models}")

    all_results = {}

    for model_id in models:
        try:
            X = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_train_X.npy")
            y = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy")
            with open(config.EMBEDDINGS_DIR / "class_names.json") as f:
                class_names = json.load(f)

            min_len = min(len(X), len(y))
            X, y = X[:min_len], y[:min_len]

            result = run_cl_experiment(model_id, X, y, class_names, device)
            all_results[model_id] = result

        except Exception as e:
            log.error(f"❌ Failed {model_id}: {e}")
            import traceback
            traceback.print_exc()

    # ── Save results ──────────────────────────────────────────────────────────
    results_path = config.RESULTS_JSON_DIR / "continual_results.json"
    output = {
        "experiment": "Method 3.3 — Continual Learning Ablation",
        "total_time_sec": round(time.time() - t_start, 2),
        "cl_config": config.CL_CONFIG,
        "device": device,
        "results": all_results,
    }
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"Results saved: {results_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print_table3(all_results)

    log.info(f"{'=' * 60}")
    log.info(f"Continual Learning ablation complete! ({time.time() - t_start:.1f}s)")
    log.info(f"Log: {config.LOGS_DIR}/04_continual_{RUN_TS}.log")
    log.info(f"{'=' * 60}")


if __name__ == "__main__":
    setup_logging("04_run_continual")
    main()
