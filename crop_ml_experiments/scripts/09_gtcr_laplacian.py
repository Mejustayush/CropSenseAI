#!/usr/bin/env python3
"""
09_gtcr_laplacian.py
---------------------
Model Adaptation Step 1: Graph-based Trace Constraint Regularization (GTCR).

Context: EDL (script 08) confirmed that the 2024 spectral phenology is OOD for
CROMA and DOFA. The standard MLP projection head maps each FM embedding to a
class prediction independently. GTCR introduces *inter-patch structure* by
building a cosine-similarity adjacency graph in the FM latent space and applying
a Laplacian trace constraint on the projection head's hidden representations.

What GTCR does:
  1. Build Patch-Topology Manifest Graph:
     - For each training batch, compute pairwise cosine similarity between the
       raw FM embeddings (frozen, not learned). This gives an adjacency matrix W.
     - W_ij is high when patches i and j have similar spectral structure in
       the Foundation Model's eyes.

  2. Apply trace constraint Tr(Z^T L Z) on hidden representations Z:
     - L = D - W is the graph Laplacian (D = degree matrix).
     - Tr(Z^T L Z) = sum_ij W_ij * ||Z_i - Z_j||^2
     - Minimizing this forces the projection head to map patches with similar
       FM latent structure to *nearby* points in the hidden space.
     - This smooths out the 2024 spectral anomalies: patches that the FM still
       recognizes as structurally similar (despite shifted spectra) will be
       mapped to the same neighborhood, improving classifier robustness.

  3. Combined loss: L_total = CrossEntropy + lambda_gtcr * Tr(Z^T L Z)

Comparison (2 variants):
  1. Baseline MLP  (no GTCR, standard classification head)
  2. GTCR MLP      (graph-regularized, same classification head)

Note: The GTCR-Centroid approach (nearest centroid in the graph-smoothed hidden
space) was evaluated and dropped — 2023 centroids do not align with 2024 clusters
due to the severe temporal domain shift, causing catastrophic accuracy drops
(e.g., Prithvi: 39% → 15%, DOFA: 26% → 24%).

Reports:
  Model | Baseline MLP | GTCR MLP | Delta
  + per-class F1 breakdown
  + 60% accuracy threshold verdict (KEEP / DISCARD per technique)

Usage:
    cd crop_ml_experiments
    python scripts/09_gtcr_laplacian.py
    python scripts/09_gtcr_laplacian.py --models dofa croma
    python scripts/09_gtcr_laplacian.py --models prithvi --lambda-gtcr 0.05 --epochs 80
"""
from __future__ import annotations
import sys, os, json, time, logging, argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, cohen_kappa_score,
    classification_report,
)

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "09_gtcr_laplacian.log", mode="w"),
    ],
)

# ── 60% accuracy threshold (advisor requirement) ─────────────────────────────
DISCARD_THRESHOLD = 0.60   # techniques below this on 2024 test are marked DISCARD


# ── Data loading ──────────────────────────────────────────────────────────────

def load_embeddings_filtered(model_id: str):
    """Load train/test embeddings with 8-class filter applied."""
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


# ── GTCR: Graph Laplacian Trace Constraint ────────────────────────────────────

class GTCRLoss(nn.Module):
    """
    Graph Trace Criterion Regularization (GTCR) Loss Module for PyTorch.
    Adapted from the manager's code. Enforces spatial-phenological manifold
    consistency across patches using an RBF kernel and k-NN sparsity.
    
    *Adapted for MLP*: Since our inputs are (Batch, Dim) instead of (Batch, Nodes, Dim),
    the graph is constructed across the independent patch samples in the batch.
    Topology is built on the frozen FM embeddings (X_raw) and the trace
    constraint is applied to the learned projection (Z).
    """
    def __init__(self, k_neighbors=5, sigma=1.0):
        super(GTCRLoss, self).__init__()
        self.k_neighbors = k_neighbors
        self.sigma = sigma

    def forward(self, X_raw: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X_raw: (B, D_in) Frozen Foundation Model embeddings (used for adjacency)
            Z:     (B, D_out) Learned hidden representations (penalized by trace)
        """
        B = X_raw.size(0)
        
        # 1. Compute Cross-Patch Cosine Similarity Matrix
        # Normalize features to map strictly to hypersphere
        x_norm = F.normalize(X_raw, p=2, dim=1)
        similarity_matrix = torch.mm(x_norm, x_norm.t()) # Shape: (B, B)
        
        # 2. Enforce k-NN Sparsity to eliminate noise
        # k+1 because the node itself is always the 1st nearest neighbor
        k = min(self.k_neighbors + 1, B)
        topk_vals, topk_indices = torch.topk(similarity_matrix, k=k, dim=1)
        
        # Construct a sparse mask
        mask = torch.zeros_like(similarity_matrix)
        mask.scatter_(1, topk_indices, 1.0)
        
        # Apply RBF kernel styling to similarities
        # arccos requires clamp to avoid NaNs at exactly -1.0 or 1.0
        acos_term = torch.acos(torch.clamp(similarity_matrix, -1.0 + 1e-7, 1.0 - 1e-7))
        W = torch.exp(-(acos_term**2) / (2 * self.sigma**2))
        W = W * mask # Keep only k-NN edges
        W = (W + W.t()) / 2.0 # Force absolute symmetry
        W.fill_diagonal_(0.0) # Remove self-loops for Laplacian
        
        # 3. Derive the Graph Laplacian (L = D - W)
        D_vec = torch.sum(W, dim=1)
        D = torch.diag(D_vec)
        L = D - W # Shape: (B, B)
        
        # 4. Compute Tr(Z^T * L * Z)
        # Mathematically equivalent to: sum_{i,j} W_ij * ||z_i - z_j||^2
        trace_val = torch.trace(torch.mm(torch.mm(Z.t(), L), Z))
        
        return trace_val / (B * B)


# ── MLP Model ────────────────────────────────────────────────────────────────

class ProjectionMLP(nn.Module):
    """
    Projection MLP for classification with GELU + LayerNorm.
    Returns logits and optionally the hidden representation Z
    (needed for the GTCR trace constraint).

    Architecture change (Mam's suggestion):
      - ReLU → GELU: ReLU zeros out all negative activations, causing "dead
        neurons" whose gradients vanish permanently. GELU assigns smooth,
        non-zero weights to negative inputs (Gaussian gating), preserving
        gradient flow and accelerating convergence.
      - BatchNorm → LayerNorm: BatchNorm's running mean/var are computed on
        the training distribution (2020-2023). At test time on OOD 2024 data,
        these stale statistics cause a normalization mismatch. LayerNorm
        normalizes per-sample (no running stats), so train/eval behavior is
        identical — critical for domain-shifted inference.
    """
    def __init__(self, input_dim: int, hidden_dim: int, n_classes: int,
                 dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.ln   = nn.LayerNorm(hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, return_z=False):
        z = self.proj(x)                    # (B, H) - hidden representation
        z_act = self.act(self.ln(z))        # LayerNorm → GELU (smooth activation)
        z_drop = self.drop(z_act)
        logits = self.head(z_drop)          # (B, K)
        if return_z:
            return logits, z                # return pre-activation Z for GTCR
        return logits


# ── Training ──────────────────────────────────────────────────────────────────

def train_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    n_classes: int,
    device: str,
    lambda_gtcr: float = 0.0,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 128,
    patience: int = 20,
    tag: str = "",
) -> tuple[ProjectionMLP, list[float]]:
    """
    Train a ProjectionMLP with optional GTCR regularization.

    When lambda_gtcr == 0.0 -> standard MLP (baseline).
    When lambda_gtcr >  0.0 -> GTCR-regularized MLP.

    Returns the trained model and the list of validation accuracies per epoch.
    """
    model = ProjectionMLP(
        X_tr.shape[1], config.TRAIN_CONFIG["hidden_dim"],
        n_classes, config.TRAIN_CONFIG["dropout"],
    ).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss()
    gtcr_crit = GTCRLoss(k_neighbors=5, sigma=1.0).to(device)

    def make_loader(X, y, shuffle=True):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    tr_ld  = make_loader(X_tr, y_tr, shuffle=True)
    val_ld = make_loader(X_val, y_val, shuffle=False)

    best_val_acc, best_state, no_imp = 0.0, None, 0
    val_accs = []

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss_ce, ep_loss_gtcr = 0.0, 0.0

        for Xb, yb in tr_ld:
            Xb, yb = Xb.to(device), yb.to(device)

            if lambda_gtcr > 0:
                logits, Z = model(Xb, return_z=True)
                loss_ce   = crit(logits, yb)
                loss_gtcr = gtcr_crit(Xb, Z)
                loss      = loss_ce + lambda_gtcr * loss_gtcr
                ep_loss_gtcr += loss_gtcr.item()
            else:
                logits = model(Xb)
                loss_ce = crit(logits, yb)
                loss = loss_ce

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss_ce += loss_ce.item()

        sched.step()

        # Validation
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for Xb, yb in val_ld:
                preds = model(Xb.to(device)).argmax(1).cpu().numpy()
                all_preds.append(preds)
                all_true.append(yb.numpy())
        val_acc = accuracy_score(np.concatenate(all_true), np.concatenate(all_preds))
        val_accs.append(val_acc)

        if ep % 20 == 0 or ep == 1:
            gtcr_str = f" gtcr={ep_loss_gtcr/len(tr_ld):.4f}" if lambda_gtcr > 0 else ""
            log.info(f"    [{tag}] ep {ep:03d} | ce={ep_loss_ce/len(tr_ld):.4f}"
                     f"{gtcr_str} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            log.info(f"    [{tag}] Early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    log.info(f"    [{tag}] Best val acc: {best_val_acc:.4f}")
    return model, val_accs



# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(model: ProjectionMLP, X: np.ndarray, y: np.ndarray,
                   class_names: list[str], device: str) -> dict:
    """Evaluate a trained model and return accuracy, F1, kappa, and per-class report."""
    model.eval()
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    ld = DataLoader(ds, batch_size=256, shuffle=False)

    all_pred, all_true = [], []
    for Xb, yb in ld:
        preds = model(Xb.to(device)).argmax(1).cpu().numpy()
        all_pred.append(preds)
        all_true.append(yb.numpy())

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)

    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "f1_macro":  round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "kappa":     round(cohen_kappa_score(y_true, y_pred), 4),
        "per_class": {
            cn: {
                "precision": round(report[cn]["precision"], 4),
                "recall":    round(report[cn]["recall"], 4),
                "f1":        round(report[cn]["f1-score"], 4),
                "support":   int(report[cn]["support"]),
            }
            for cn in class_names if cn in report
        },
        "y_pred": y_pred,
        "y_true": y_true,
    }


# ── Plotting (2-way comparison) ──────────────────────────────────────────────

def plot_comparison(results_dict: dict, class_names: list[str], model_id: str):
    """
    Bar chart comparing Baseline MLP vs GTCR MLP:
      - Left panel: per-class F1 scores
      - Right panel: overall Accuracy, Macro-F1, Kappa
    """
    variants = list(results_dict.keys())
    colors = ["steelblue", "coral"][:len(variants)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

    # ── Per-class F1 ──
    x = np.arange(len(class_names))
    w = 0.8 / len(variants)
    for i, (var, color) in enumerate(zip(variants, colors)):
        f1s = [results_dict[var]["per_class"].get(cn, {}).get("f1", 0)
               for cn in class_names]
        ax1.bar(x + (i - len(variants)/2 + 0.5) * w, f1s, w,
                label=var, color=color, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("F1 Score")
    ax1.set_title(f"[{model_id.upper()}] Per-Class F1 (2024 Test)")
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # ── Overall metrics ──
    metrics = ["accuracy", "f1_macro", "kappa"]
    x2 = np.arange(len(metrics))
    for i, (var, color) in enumerate(zip(variants, colors)):
        vals = [results_dict[var][m] for m in metrics]
        bars = ax2.bar(x2 + (i - len(variants)/2 + 0.5) * w, vals, w,
                       label=var, color=color, alpha=0.8)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}",
                     ha="center", fontsize=7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Accuracy", "Macro-F1", "Kappa"])
    ax2.set_ylabel("Score")
    ax2.set_title(f"[{model_id.upper()}] Overall Metrics (2024 Test)")
    ax2.set_ylim(0, 1)
    # Draw 60% threshold line
    ax2.axhline(y=DISCARD_THRESHOLD, color="red", linestyle="--", linewidth=1,
                alpha=0.7, label=f"60% threshold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = config.PLOTS_DIR / f"gtcr_comparison_{model_id}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"  Comparison plot saved: {out}")


# ── Per-model pipeline ────────────────────────────────────────────────────────

def run_gtcr_for_model(model_id: str, lambda_gtcr: float, epochs: int) -> dict:
    log.info(f"\n{'='*60}")
    log.info(f"GTCR Laplacian -- {model_id.upper()}")
    log.info(f"{'='*60}")

    X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
    n_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    log.info(f"  Train: {X_tr.shape}, Test: {X_te.shape}, Classes: {n_classes}")

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    # Internal train/val split (80/20 to match baseline config TEST_SIZE=0.2)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_sc, y_tr, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED, stratify=y_tr,
    )

    # ══════════════════════════════════════════════════════════════════════
    # Variant 1: Baseline MLP (no GTCR)
    # ══════════════════════════════════════════════════════════════════════
    log.info("\n  Training Baseline MLP (no GTCR)...")
    baseline_model, _ = train_mlp(
        X_train, y_train, X_val, y_val,
        n_classes, device,
        lambda_gtcr=0.0, epochs=epochs,
        tag=f"Baseline-{model_id}",
    )

    # Internal eval (2020-2023 holdout)
    base_int = evaluate_model(baseline_model, X_val, y_val, class_names, device)
    log.info(f"  Baseline Internal: Acc={base_int['accuracy']:.4f} "
             f"F1={base_int['f1_macro']:.4f}")

    # 2024 test eval
    base_test = evaluate_model(baseline_model, X_te_sc, y_te, class_names, device)
    log.info(f"  Baseline 2024 Test: Acc={base_test['accuracy']:.4f} "
             f"F1={base_test['f1_macro']:.4f} Kappa={base_test['kappa']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # Variant 2: GTCR-Regularized MLP
    # ══════════════════════════════════════════════════════════════════════
    log.info(f"\n  Training GTCR MLP (lambda={lambda_gtcr})...")
    gtcr_model, _ = train_mlp(
        X_train, y_train, X_val, y_val,
        n_classes, device,
        lambda_gtcr=lambda_gtcr, epochs=epochs,
        tag=f"GTCR-{model_id}",
    )

    # Internal eval
    gtcr_int = evaluate_model(gtcr_model, X_val, y_val, class_names, device)
    log.info(f"  GTCR Internal: Acc={gtcr_int['accuracy']:.4f} "
             f"F1={gtcr_int['f1_macro']:.4f}")

    # 2024 test eval
    gtcr_test = evaluate_model(gtcr_model, X_te_sc, y_te, class_names, device)
    log.info(f"  GTCR 2024 Test: Acc={gtcr_test['accuracy']:.4f} "
             f"F1={gtcr_test['f1_macro']:.4f} Kappa={gtcr_test['kappa']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # Deltas and Per-class breakdown
    # ══════════════════════════════════════════════════════════════════════
    log.info(f"\n  {'─'*60}")
    log.info(f"  DELTA SUMMARY (vs Baseline):")
    da = gtcr_test["accuracy"] - base_test["accuracy"]
    df = gtcr_test["f1_macro"] - base_test["f1_macro"]
    log.info(f"    {'GTCR MLP':20s}: ΔAcc={da:+.4f}  ΔF1={df:+.4f}")

    # Per-class F1 comparison
    log.info(f"\n  Per-class F1 (Baseline → GTCR MLP):")
    for cn in class_names:
        bf1 = base_test["per_class"].get(cn, {}).get("f1", 0)
        gf1 = gtcr_test["per_class"].get(cn, {}).get("f1", 0)
        delta_f1 = gf1 - bf1
        log.info(f"    {cn:15s}: {bf1:.3f} → {gf1:.3f}  (Δ={delta_f1:+.3f})")

    # ══════════════════════════════════════════════════════════════════════
    # Verdicts (60% threshold + effectiveness)
    # ══════════════════════════════════════════════════════════════════════
    verdicts = {}
    for name, res in [("Baseline", base_test), ("GTCR MLP", gtcr_test)]:
        acc = res["accuracy"]
        f1  = res["f1_macro"]
        keep = acc >= DISCARD_THRESHOLD
        verdicts[name] = {
            "keep": keep,
            "acc": acc,
            "f1": f1,
            "label": "KEEP" if keep else "DISCARD",
        }
        emoji = "✓" if keep else "✗"
        log.info(f"  [{emoji}] {name:20s}: Acc={acc:.1%} F1={f1:.3f} → "
                 f"{'KEEP' if keep else 'DISCARD (below 60%)'}")

    # GTCR effectiveness verdict
    delta_acc = verdicts["GTCR MLP"]["acc"] - verdicts["Baseline"]["acc"]

    if delta_acc > 0.05:
        verdict = "GTCR_EFFECTIVE"
        msg = (f"GTCR MLP improved 2024 test accuracy by {delta_acc:+.1%}. "
               f"Graph smoothing successfully compensated for some spectral shift. "
               f"Proceed to add L2,1 Group Sparsity for further gains.")
    elif delta_acc > 0.01:
        verdict = "GTCR_MARGINAL"
        msg = (f"GTCR MLP gave a small improvement ({delta_acc:+.1%}). "
               f"Graph structure helps slightly but the shift is too large "
               f"for topology-only smoothing. Layer on nnPU and Fisher-LoRA.")
    elif delta_acc > -0.01:
        verdict = "GTCR_NEUTRAL"
        msg = (f"GTCR had no significant effect ({delta_acc:+.1%}). "
               f"The FM patch topology may already be smooth, or the shift "
               f"affects dimensions orthogonal to the graph structure.")
    else:
        verdict = "GTCR_HARMFUL"
        msg = (f"GTCR hurt performance ({delta_acc:+.1%}). "
               f"The graph constraint may be over-smoothing discriminative features. "
               f"Try reducing lambda_gtcr or skip GTCR for this model.")

    log.info(f"\n  {'*'*55}")
    log.info(f"  {verdict}: {msg}")
    log.info(f"  {'*'*55}")

    # ── Plot ──
    def strip_np(d):
        return {k: v for k, v in d.items() if k not in ("y_pred", "y_true")}

    plot_results = {
        "Baseline MLP":  strip_np(base_test),
        "GTCR MLP":      strip_np(gtcr_test),
    }
    plot_comparison(plot_results, class_names, model_id)

    return {
        "model_id":       model_id,
        "lambda_gtcr":    lambda_gtcr,
        "n_classes":      n_classes,
        "class_names":    class_names,
        "baseline_internal": strip_np(base_int),
        "baseline_2024":     strip_np(base_test),
        "gtcr_internal":     strip_np(gtcr_int),
        "gtcr_2024":         strip_np(gtcr_test),
        "delta_gtcr_acc":    round(gtcr_test["accuracy"] - base_test["accuracy"], 4),
        "delta_gtcr_f1":     round(gtcr_test["f1_macro"] - base_test["f1_macro"], 4),
        "verdict":           verdict,
        "verdict_msg":       msg,
        "verdicts_60pct":    verdicts,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="GTCR Laplacian: Graph-based Trace Constraint Regularization"
    )
    parser.add_argument("--models", nargs="+", default=None,
                        help="FM IDs to evaluate (default: auto-detect)")
    parser.add_argument("--lambda-gtcr", type=float, default=0.01,
                        help="Weight of the GTCR trace penalty (default: 0.01)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Max training epochs (default: 100)")
    args = parser.parse_args()

    config.set_seed()

    log.info("=" * 60)
    log.info("Step 9: GTCR Laplacian (Patch-Topology Graph Smoothing)")
    log.info(f"  lambda_gtcr = {args.lambda_gtcr}")
    log.info(f"  60% discard threshold = {DISCARD_THRESHOLD}")
    log.info("  Variants: Baseline MLP | GTCR MLP")
    log.info("  Note: Centroid approach dropped (2023 centroids misalign with 2024 clusters)")
    log.info("  Question: Does graph-based smoothing improve 2024 classification?")
    log.info("=" * 60)

    if args.models:
        models = args.models
    else:
        models = [f.stem.replace("_train_X", "")
                  for f in config.EMBEDDINGS_DIR.rglob("*_train_X.npy")]
        if not models:
            log.error("No embeddings found.")
            sys.exit(1)
        log.info(f"Auto-detected: {models}")

    all_results = {}
    for model_id in models:
        try:
            all_results[model_id] = run_gtcr_for_model(
                model_id, args.lambda_gtcr, args.epochs
            )
        except FileNotFoundError as e:
            log.warning(f"Skipping {model_id}: {e}")
        except Exception as e:
            log.error(f"Failed {model_id}: {e}", exc_info=True)

    if not all_results:
        log.error("No models processed.")
        sys.exit(1)

    # Save results
    out = config.RESULTS_JSON_DIR / "gtcr_laplacian_results.json"
    with open(out, "w") as f:
        json.dump({"experiment": "GTCR_Laplacian", "results": all_results}, f, indent=2)
    log.info(f"\nResults saved: {out}")

    # ── Summary table (Baseline vs GTCR MLP) ──
    print(f"\n{'='*100}")
    print("GTCR LAPLACIAN SUMMARY (2024 Test Set) — Centroid approach dropped")
    print(f"{'='*100}")
    header = (f"{'Model':<12} "
              f"{'Base Acc':>9} {'Base F1':>9} "
              f"{'GTCR Acc':>9} {'GTCR F1':>9} "
              f"{'Δ Acc':>8} {'Δ F1':>8} "
              f" {'60% Check':<12} {'Verdict'}")
    print(header)
    print("-" * 100)
    for m_id, r in all_results.items():
        # 60% threshold check
        v = r["verdicts_60pct"]
        check_str = f"GTCR:{'✓' if v['GTCR MLP']['keep'] else '✗'}"

        print(f"{m_id:<12} "
              f"{r['baseline_2024']['accuracy']:>9.4f} "
              f"{r['baseline_2024']['f1_macro']:>9.4f} "
              f"{r['gtcr_2024']['accuracy']:>9.4f} "
              f"{r['gtcr_2024']['f1_macro']:>9.4f} "
              f"{r['delta_gtcr_acc']:>+8.4f} "
              f"{r['delta_gtcr_f1']:>+8.4f} "
              f" {check_str:<12} "
              f"{r['verdict']}")
    print("=" * 100)
    print(f"lambda_gtcr = {args.lambda_gtcr} | 60% threshold = {DISCARD_THRESHOLD}")
    print("GTCR_EFFECTIVE : Δ Acc > +5%  -> graph smoothing helps, add L2,1 next")
    print("GTCR_MARGINAL  : Δ Acc 1-5%   -> helps slightly, needs more techniques")
    print("GTCR_NEUTRAL   : Δ Acc ≈ 0    -> no effect from topology smoothing")
    print("GTCR_HARMFUL   : Δ Acc < -1%  -> over-smoothing, reduce lambda or skip")
    print("60% check: ✓ = KEEP (above threshold) | ✗ = DISCARD (below threshold)")
    print("Note: Centroid approach was evaluated and dropped — 2023 centroids")
    print("      do not align with 2024 clusters due to temporal domain shift.")
    print("=" * 100)


if __name__ == "__main__":
    setup_logging("09_gtcr_laplacian")
    main()
