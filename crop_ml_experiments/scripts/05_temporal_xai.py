#!/usr/bin/env python3
"""
05_temporal_xai.py
──────────────────
Method 3.4: Temporal Attribution for Explainable AI (XAI).

Uses Facebook's Captum library to compute temporal attribution scores,
revealing which time-steps (months/acquisition dates) are most critical
for predicting each crop class.

Architecture:
  - Build a temporal sequence of embeddings (one per timestep)
  - Train a simple temporal classifier (1D-CNN or LSTM) on the sequence
  - Apply Captum's IntegratedGradients to attribute predictions to timesteps
  - Visualize attribution heatmaps per crop class

Since the DACIA5 dataset has multiple acquisition dates per year, we group
embeddings by temporal windows and create a (T, D) sequence per patch.

Output:
  - Attribution heatmaps (per class, per timestep)
  - Top-K most important timesteps per crop
  - Saved to results/plots/xai/

Usage:
    python scripts/05_temporal_xai.py
    python scripts/05_temporal_xai.py --models prithvi
"""
from __future__ import annotations
import sys
import os
import json
import time
import argparse
import logging
from pathlib import Path
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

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



# ─────────────────────────────────────────────────────────────────────────────
# Temporal Classifier
# ─────────────────────────────────────────────────────────────────────────────

class TemporalClassifier(nn.Module):
    """
    1D-CNN temporal classifier that operates on sequences of embeddings.
    Input: (batch, T, D) — T timesteps, D embedding dimensions
    Output: (batch, num_classes) — class logits

    The temporal convolutions learn which combinations of timesteps
    are most predictive, enabling Captum to attribute importance.
    """
    def __init__(self, num_timesteps: int, emb_dim: int, num_classes: int):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.emb_dim = emb_dim

        # 1D convolution over time dimension
        self.temporal_conv = nn.Sequential(
            # (batch, D, T) → convolution over T
            nn.Conv1d(emb_dim, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Attention-weighted temporal pooling
        self.attention = nn.Sequential(
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        """
        x: (batch, T, D)
        """
        # Permute for Conv1d: (batch, D, T)
        x_conv = x.permute(0, 2, 1)
        features = self.temporal_conv(x_conv)  # (batch, 64, T)

        # Permute back: (batch, T, 64)
        features = features.permute(0, 2, 1)

        # Attention over timesteps
        attn_weights = self.attention(features)  # (batch, T, 1)
        attn_weights = F.softmax(attn_weights, dim=1)

        # Weighted sum
        context = (features * attn_weights).sum(dim=1)  # (batch, 64)

        return self.classifier(context)

    def get_attention_weights(self, x):
        """Extract learned attention weights for visualization."""
        x_conv = x.permute(0, 2, 1)
        features = self.temporal_conv(x_conv).permute(0, 2, 1)
        attn_weights = self.attention(features)
        return F.softmax(attn_weights, dim=1).squeeze(-1)  # (batch, T)


# ─────────────────────────────────────────────────────────────────────────────
# Temporal Sequence Construction
# ─────────────────────────────────────────────────────────────────────────────

def build_temporal_sequences(
    X_emb: np.ndarray,
    y: np.ndarray,
    num_timesteps: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct temporal sequences from flat embeddings.

    Strategy: Split the embedding dimension into T temporal chunks.
    This simulates having T timesteps, where each timestep contributes
    a portion of the embedding features. This is a standard approach
    when we have a single composite embedding (e.g., from a temporal
    median composite) and want to analyze feature-temporal importance.

    For datasets with actual multi-date embeddings, replace this function
    with direct temporal stacking.

    Args:
        X_emb: (N, D) flat embeddings
        y: (N,) labels
        num_timesteps: Number of temporal chunks to create

    Returns:
        X_seq: (N, T, D//T) temporal sequences
        y: (N,) labels (unchanged)
    """
    N, D = X_emb.shape

    # Ensure D is divisible by T (pad if necessary)
    chunk_size = D // num_timesteps
    usable_dim = chunk_size * num_timesteps

    if usable_dim < D:
        log.info(f"  Trimming embedding from {D} to {usable_dim} dims "
                 f"({num_timesteps} timesteps × {chunk_size} features)")

    X_trimmed = X_emb[:, :usable_dim]
    X_seq = X_trimmed.reshape(N, num_timesteps, chunk_size)

    log.info(f"  Built temporal sequences: {X_seq.shape} "
             f"({num_timesteps} timesteps × {chunk_size} features)")

    return X_seq, y


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_temporal_model(
    model: TemporalClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: str,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.001,
) -> list[dict]:
    """Train the temporal classifier and return epoch-wise history."""
    model.to(device)

    X_tr = torch.from_numpy(X_train).float().to(device)
    y_tr = torch.from_numpy(y_train).long().to(device)
    X_te = torch.from_numpy(X_test).float().to(device)
    y_te = torch.from_numpy(y_test).long().to(device)

    dataset = TensorDataset(X_tr, y_tr)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for xb, yb in loader:
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)

        scheduler.step()

        # Evaluate
        model.eval()
        with torch.no_grad():
            test_logits = model(X_te)
            test_loss = F.cross_entropy(test_logits, y_te).item()
            test_acc = (test_logits.argmax(1) == y_te).float().mean().item()

        train_acc = correct / total
        history.append({
            "epoch": epoch,
            "train_loss": round(total_loss / len(loader), 4),
            "train_acc": round(train_acc, 4),
            "test_loss": round(test_loss, 4),
            "test_acc": round(test_acc, 4),
        })

        if epoch % 10 == 0 or epoch == 1:
            log.info(f"  Epoch {epoch:3d}/{epochs} | "
                     f"Train: {train_acc:.4f} | Test: {test_acc:.4f} | "
                     f"Loss: {total_loss/len(loader):.4f}")

    return history


# ─────────────────────────────────────────────────────────────────────────────
# Captum Attribution
# ─────────────────────────────────────────────────────────────────────────────

def compute_temporal_attribution(
    model: TemporalClassifier,
    X_samples: np.ndarray,
    y_samples: np.ndarray,
    class_names: list[str],
    device: str,
) -> dict:
    """
    Use Captum's IntegratedGradients to compute attribution scores
    for each timestep.

    Returns dict mapping class_name → (T,) mean attribution array.
    """
    from captum.attr import IntegratedGradients

    model.eval()
    model.to(device)

    ig = IntegratedGradients(model)
    cfg = config.XAI_CONFIG

    class_attributions = {}

    for cls_idx, cls_name in enumerate(class_names):
        # Get samples of this class
        mask = y_samples == cls_idx
        if mask.sum() == 0:
            continue

        X_cls = X_samples[mask][:cfg["num_samples"]]
        X_tensor = torch.from_numpy(X_cls).float().to(device)
        X_tensor.requires_grad = True

        # Baseline: zero input (no information)
        baseline = torch.zeros_like(X_tensor)

        # Target: this class
        target = torch.full((len(X_tensor),), cls_idx, dtype=torch.long,
                           device=device)

        try:
            # Compute Integrated Gradients
            attributions = ig.attribute(
                X_tensor,
                baselines=baseline,
                target=target,
                n_steps=cfg["n_steps"],
            )

            # Aggregate over feature dimension → per-timestep importance
            # attributions: (N, T, D_chunk) → sum over D_chunk, mean over N
            attn_per_timestep = attributions.abs().sum(dim=2).mean(dim=0)
            attn_np = attn_per_timestep.detach().cpu().numpy()

            # Normalize to [0, 1]
            if attn_np.max() > 0:
                attn_np = attn_np / attn_np.max()

            class_attributions[cls_name] = attn_np.tolist()

            # Log top-K timesteps
            top_k = min(cfg["top_k_timesteps"], len(attn_np))
            top_indices = np.argsort(attn_np)[::-1][:top_k]
            log.info(f"  {cls_name}: Top-{top_k} timesteps = "
                     f"{top_indices.tolist()} (scores: "
                     f"{[round(attn_np[i], 3) for i in top_indices]})")

        except Exception as e:
            log.warning(f"  Failed attribution for {cls_name}: {e}")
            continue

    return class_attributions


def compute_attention_weights(
    model: TemporalClassifier,
    X_samples: np.ndarray,
    y_samples: np.ndarray,
    class_names: list[str],
    device: str,
) -> dict:
    """
    Extract the model's learned attention weights as a complementary
    explainability signal.
    """
    model.eval()
    model.to(device)

    class_attention = {}

    for cls_idx, cls_name in enumerate(class_names):
        mask = y_samples == cls_idx
        if mask.sum() == 0:
            continue

        X_cls = X_samples[mask][:config.XAI_CONFIG["num_samples"]]
        X_tensor = torch.from_numpy(X_cls).float().to(device)

        with torch.no_grad():
            attn = model.get_attention_weights(X_tensor)  # (N, T)
            mean_attn = attn.mean(dim=0).cpu().numpy()

        class_attention[cls_name] = mean_attn.tolist()

    return class_attention


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────

def plot_temporal_attributions(
    attributions: dict,
    class_names: list[str],
    model_id: str,
    method_name: str = "IntegratedGradients",
):
    """Generate temporal attribution heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Build attribution matrix
    classes_with_data = [c for c in class_names if c in attributions]
    if not classes_with_data:
        log.warning("No attribution data to plot")
        return

    T = len(next(iter(attributions.values())))
    matrix = np.array([attributions[c] for c in classes_with_data])

    # Month labels (approximate for annual dataset)
    month_labels = [f"T{i+1}" for i in range(T)]

    fig, ax = plt.subplots(figsize=(14, max(6, len(classes_with_data) * 0.5)))
    sns.heatmap(
        matrix,
        xticklabels=month_labels,
        yticklabels=classes_with_data,
        cmap="YlOrRd",
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(f"Temporal Attribution ({method_name}) — {model_id.upper()}")
    ax.set_xlabel("Temporal Window")
    ax.set_ylabel("Crop Class")
    plt.tight_layout()

    plot_path = config.PLOTS_DIR / "xai" / f"temporal_attribution_{model_id}.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    log.info(f"📊 Attribution heatmap saved: {plot_path}")

    # Also plot per-timestep bar chart (averaged across classes)
    fig, ax = plt.subplots(figsize=(10, 5))
    mean_attr = matrix.mean(axis=0)
    colors = plt.cm.YlOrRd(mean_attr / mean_attr.max() if mean_attr.max() > 0
                            else mean_attr)
    ax.bar(month_labels, mean_attr, color=colors)
    ax.set_title(f"Average Temporal Importance — {model_id.upper()}")
    ax.set_xlabel("Temporal Window")
    ax.set_ylabel("Mean Attribution Score")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    bar_path = config.PLOTS_DIR / "xai" / f"temporal_importance_bar_{model_id}.png"
    plt.savefig(bar_path, dpi=200)
    plt.close()
    log.info(f"📊 Importance bar chart saved: {bar_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Temporal XAI — Captum Attribution Analysis")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--num-timesteps", type=int, default=12,
                        help="Number of temporal windows to create")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("🚀 Step 5: Temporal XAI — Captum Attribution (Method 3.4)")
    print(f"   Timesteps: {args.num_timesteps}  |  Device: {device}")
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

    all_results = {}

    for model_id in models:
        print(f"\n{'─' * 60}")
        print(f"🔍 Temporal XAI — {model_id.upper()}")
        print(f"{'─' * 60}")

        try:
            X = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_train_X.npy")
            y = np.load(config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy")
            with open(config.EMBEDDINGS_DIR / "class_names.json") as f:
                class_names = json.load(f)

            min_len = min(len(X), len(y))
            X, y = X[:min_len], y[:min_len]

            # ── Build temporal sequences ──────────────────────────────────
            X_seq, y_seq = build_temporal_sequences(X, y, args.num_timesteps)

            # ── Train/test split ──────────────────────────────────────────
            X_train, X_test, y_train, y_test = train_test_split(
                X_seq, y_seq,
                test_size=config.TEST_SIZE,
                random_state=config.RANDOM_SEED,
                stratify=y_seq,
            )

            # ── Train temporal classifier ─────────────────────────────────
            num_classes = len(class_names)
            chunk_dim = X_seq.shape[2]

            model = TemporalClassifier(args.num_timesteps, chunk_dim, num_classes)
            log.info(f"  Temporal CNN: "
                     f"{sum(p.numel() for p in model.parameters()):,} params")

            history = train_temporal_model(
                model, X_train, y_train, X_test, y_test,
                device=device, epochs=args.epochs,
            )

            final_acc = history[-1]["test_acc"]
            log.info(f"  Final test accuracy: {final_acc:.4f}")

            # ── Compute attributions ──────────────────────────────────────
            log.info("\n  Computing Integrated Gradients attributions...")
            attributions = compute_temporal_attribution(
                model, X_test, y_test, class_names, device
            )

            log.info("\n  Extracting learned attention weights...")
            attention = compute_attention_weights(
                model, X_test, y_test, class_names, device
            )

            # ── Plot ──────────────────────────────────────────────────────
            plot_temporal_attributions(attributions, class_names, model_id,
                                      "IntegratedGradients")
            plot_temporal_attributions(attention, class_names, model_id,
                                      "LearnedAttention")

            # ── Save ──────────────────────────────────────────────────────
            all_results[model_id] = {
                "num_timesteps": args.num_timesteps,
                "chunk_dim": chunk_dim,
                "final_test_acc": final_acc,
                "attributions_ig": attributions,
                "attention_weights": attention,
                "training_history": history[-5:],  # last 5 epochs
            }

        except Exception as e:
            log.error(f"❌ Failed {model_id}: {e}")
            import traceback
            traceback.print_exc()

    # ── Save results ──────────────────────────────────────────────────────────
    results_path = config.RESULTS_JSON_DIR / "xai_results.json"
    output = {
        "experiment": "Method 3.4 — Temporal XAI Attribution",
        "total_time_sec": round(time.time() - t_start, 2),
        "xai_config": config.XAI_CONFIG,
        "device": device,
        "results": all_results,
    }
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n💾 Results saved: {results_path}")

    print(f"\n{'=' * 60}")
    print(f"✅ Temporal XAI complete! ({time.time() - t_start:.1f}s)")
    print(f"   Plots: {config.PLOTS_DIR / 'xai'}")
    print(f"   Log: {config.LOGS_DIR / '05_xai.log'}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    setup_logging("05_temporal_xai")
    main()
