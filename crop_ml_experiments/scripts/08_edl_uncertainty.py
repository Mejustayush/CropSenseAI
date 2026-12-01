#!/usr/bin/env python3
"""
08_edl_uncertainty.py
----------------------
Post-hoc Diagnosis Step 2: Evidential Deep Learning (EDL) Uncertainty.

Context: MLLS (script 07) confirmed COVARIATE_SHIFT - the 2024 accuracy drop
is NOT a label prior shift but a genuine P(X|Y) failure. Now we must determine
*why* the classifier fails on 2024 data:

  Case A - Confidently wrong (low uncertainty, bad accuracy):
    Model is certain but systematically incorrect. Indicates a preprocessing
    error: wrong band scaling, sensor cross-calibration shift, or atmospheric
    correction differences between 2020-2023 and 2024 acquisitions.
    Fix: audit the data pipeline, not the model.

  Case B - Genuinely uncertain (high uncertainty, bad accuracy):
    Model "knows it does not know." 2024 spectral phenology is truly OOD -
    crops grown under different weather, planting dates, or crop varieties
    produce spectral signatures the frozen FM has never encountered.
    Fix: adapt the model (Fisher-LoRA, domain alignment).

Algorithm (Sensoy et al. 2018, "Evidential Deep Learning to Quantify
Classification Uncertainty"):
  - Replace final softmax with a ReLU head -> evidence e_k >= 0 per class
  - Dirichlet parameters: alpha_k = e_k + 1
  - Dirichlet strength:   S = sum_k(alpha_k)
  - Class probabilities:  p_k = alpha_k / S
  - Epistemic uncertainty: u = K / S  (0 = fully certain, 1 = max vacuity)
  - Loss: MSE Dirichlet NLL + KL regularization (annealed from 0 -> 1)

VERDICT:
  mean_u_2024 >> mean_u_internal  ->  Case B (OOD, proceed to Fisher-LoRA)
  mean_u_2024 ~= mean_u_internal  ->  Case A (confidently wrong, audit data)

Usage:
    cd crop_ml_experiments
    python scripts/08_edl_uncertainty.py
    python scripts/08_edl_uncertainty.py --models prithvi dofa croma
    python scripts/08_edl_uncertainty.py --models prithvi --epochs 150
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "08_edl_uncertainty.log", mode="w"),
    ],
)


# ── EDL head ──────────────────────────────────────────────────────────────────

class EDLHead(nn.Module):
    """
    Evidential Deep Learning classification head.

    Outputs evidence e_k >= 0 via ReLU (not softmax).
    Dirichlet strength S = sum(alpha) where alpha = evidence + 1.
    Epistemic uncertainty u = K / S: low S (weak evidence) -> high uncertainty.
    """
    def __init__(self, input_dim: int, n_classes: int,
                 hidden_dims: list[int] | None = None, dropout: float = 0.3):
        super().__init__()
        self.n_classes = n_classes
        if hidden_dims is None:
            hidden_dims = [256]

        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, n_classes))
        layers.append(nn.ReLU(inplace=True))   # evidence must be >= 0
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        evidence = self.net(x)              # (B, K)  all >= 0
        alpha    = evidence + 1.0           # Dirichlet parameters (> 0)
        S        = alpha.sum(dim=1, keepdim=True)
        prob     = alpha / S                # (B, K)  predictive probabilities
        u        = self.n_classes / S.squeeze(1)   # (B,) epistemic uncertainty [0, 1]
        return evidence, alpha, S.squeeze(1), prob, u


# ── EDL loss ──────────────────────────────────────────────────────────────────

def kl_divergence_dirichlet(alpha: torch.Tensor, n_classes: int) -> torch.Tensor:
    """
    KL divergence between Dirichlet(alpha) and Dirichlet(1,...,1) (uniform).
    Regularizes: pushes evidence for wrong classes toward zero.
    """
    ones   = torch.ones_like(alpha)
    sum_a  = alpha.sum(dim=1, keepdim=True)
    sum_1  = ones.sum(dim=1, keepdim=True)
    kl = (
        torch.lgamma(sum_a) - torch.lgamma(sum_1)
        - (torch.lgamma(alpha) - torch.lgamma(ones)).sum(dim=1, keepdim=True)
        + ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_a))).sum(dim=1, keepdim=True)
    )
    return kl.squeeze(1)


def edl_mse_loss(
    evidence: torch.Tensor,
    targets: torch.Tensor,
    epoch: int,
    n_classes: int,
    annealing_step: int = 10,
) -> torch.Tensor:
    """
    EDL MSE loss (Eq. 5, Sensoy et al. 2018) with annealed KL regularization.

    L = MSE_Dirichlet + anneal_coef * KL(Dir(alpha_tilde) || Dir(1))
    where alpha_tilde zeros out evidence for the correct class
    (so KL only penalizes wrong-class evidence).
    """
    y_oh   = F.one_hot(targets, n_classes).float()
    alpha  = evidence + 1.0
    S      = alpha.sum(dim=1, keepdim=True)
    p      = alpha / S

    # MSE term: expected squared error under the Dirichlet
    mse  = ((y_oh - p) ** 2).sum(dim=1)
    var  = (p * (1 - p) / (S + 1)).sum(dim=1)
    loss = (mse + var).mean()

    # Annealed KL regularization
    anneal = min(1.0, epoch / annealing_step)
    # Null out true class evidence for KL (we want to penalize only wrong-class evidence)
    alpha_tilde = y_oh + (1 - y_oh) * alpha
    kl   = kl_divergence_dirichlet(alpha_tilde, n_classes).mean()
    return loss + anneal * kl


# ── Training ───────────────────────────────────────────────────────────────────

def train_edl(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    n_classes: int, model_id: str,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 128,
    hidden_dims: list[int] | None = None,
    patience: int = 20,
    annealing_step: int = 10,
) -> EDLHead:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"  Training EDL head on {device} | layers={hidden_dims or [256]}")

    model = EDLHead(X_tr.shape[1], n_classes, hidden_dims).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def make_loader(X, y, shuffle=True):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    tr_ld  = make_loader(X_tr,  y_tr,  shuffle=True)
    val_ld = make_loader(X_val, y_val, shuffle=False)

    best_val_acc, best_state, no_imp = 0.0, None, 0
    ckpt_path = config.CHECKPOINTS_DIR / "baseline" / f"EDL_{model_id}_best.pt"

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for Xb, yb in tr_ld:
            Xb, yb = Xb.to(device), yb.to(device)
            ev, _, _, _, _ = model(Xb)
            loss = edl_mse_loss(ev, yb, ep, n_classes, annealing_step)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sched.step()

        # Validation
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for Xb, yb in val_ld:
                _, _, _, prob, _ = model(Xb.to(device))
                all_preds.append(prob.argmax(1).cpu().numpy())
                all_true.append(yb.numpy())
        val_acc = accuracy_score(np.concatenate(all_true), np.concatenate(all_preds))

        if ep % 20 == 0 or ep == 1:
            log.info(f"    ep {ep:03d} | loss={ep_loss/len(tr_ld):.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            log.info(f"    Early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    torch.save(best_state, ckpt_path)
    log.info(f"  Best val acc: {best_val_acc:.4f} | Saved: {ckpt_path.name}")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_edl(
    model: EDLHead,
    X: np.ndarray, y: np.ndarray,
    device: str = "cpu",
    batch_size: int = 256,
) -> dict:
    model.eval()
    model.to(device)
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    ld = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_pred, all_true, all_u, all_prob = [], [], [], []
    for Xb, yb in ld:
        ev, alpha, S, prob, u = model(Xb.to(device))
        all_pred.append(prob.argmax(1).cpu().numpy())
        all_true.append(yb.numpy())
        all_u.append(u.cpu().numpy())
        all_prob.append(prob.cpu().numpy())

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    u_arr  = np.concatenate(all_u)
    probs  = np.concatenate(all_prob)

    # Correct vs wrong uncertainty
    correct_mask = y_pred == y_true
    u_correct    = float(u_arr[correct_mask].mean())  if correct_mask.any()  else 0.0
    u_wrong      = float(u_arr[~correct_mask].mean()) if (~correct_mask).any() else 0.0

    return {
        "accuracy":   round(accuracy_score(y_true, y_pred), 4),
        "f1_macro":   round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "kappa":      round(cohen_kappa_score(y_true, y_pred), 4),
        "mean_uncertainty":     round(float(u_arr.mean()), 4),
        "std_uncertainty":      round(float(u_arr.std()), 4),
        "uncertainty_correct":  round(u_correct, 4),
        "uncertainty_wrong":    round(u_wrong,   4),
        "y_pred": y_pred,
        "y_true": y_true,
        "u_arr":  u_arr,
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_uncertainty_comparison(
    internal_u: np.ndarray,
    test_u: np.ndarray,
    model_id: str,
    n_classes: int,
):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Histogram overlay
    bins = np.linspace(0, 1, 40)
    axes[0].hist(internal_u, bins=bins, alpha=0.6, color="steelblue",
                 label=f"Internal (2020-23): mean={internal_u.mean():.3f}")
    axes[0].hist(test_u,     bins=bins, alpha=0.6, color="coral",
                 label=f"2024 Test: mean={test_u.mean():.3f}")
    axes[0].set_xlabel("Epistemic Uncertainty u = K/S")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"[{model_id.upper()}] Uncertainty Distribution")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # CDF
    for arr, label, color in [(internal_u, "Internal", "steelblue"),
                               (test_u, "2024 Test", "coral")]:
        x = np.sort(arr)
        y = np.linspace(0, 1, len(x))
        axes[1].plot(x, y, color=color, label=label, linewidth=1.5)
    axes[1].set_xlabel("Uncertainty u")
    axes[1].set_ylabel("CDF")
    axes[1].set_title("Cumulative Distribution")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Summary bar
    labels_bar = ["Internal\nmean u", "2024 Test\nmean u"]
    vals       = [internal_u.mean(), test_u.mean()]
    colors     = ["steelblue", "coral"]
    axes[2].bar(labels_bar, vals, color=colors, alpha=0.8, edgecolor="black")
    axes[2].axhline(0.5 * n_classes / (n_classes + 1),   # reference: moderate uncertainty
                    color="gray", linestyle="--", linewidth=1, label="moderate uncertainty")
    axes[2].set_ylabel("Mean Uncertainty u = K/S")
    axes[2].set_title("Uncertainty Summary")
    axes[2].set_ylim(0, 1)
    for i, v in enumerate(vals):
        axes[2].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    axes[2].grid(axis="y", alpha=0.3)

    plt.suptitle(f"EDL Epistemic Uncertainty: {model_id.upper()}", fontsize=12)
    plt.tight_layout()
    out = config.PLOTS_DIR / f"edl_uncertainty_{model_id}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"  Plot saved: {out}")


def plot_all_models_summary(all_results: dict):
    models = list(all_results.keys())
    u_int  = [all_results[m]["internal"]["mean_uncertainty"] for m in models]
    u_test = [all_results[m]["test2024"]["mean_uncertainty"] for m in models]
    acc_int  = [all_results[m]["internal"]["accuracy"] for m in models]
    acc_test = [all_results[m]["test2024"]["accuracy"] for m in models]

    x = np.arange(len(models))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(x - 0.2, u_int,  0.4, label="Internal (2020-23)", color="steelblue", alpha=0.8)
    ax1.bar(x + 0.2, u_test, 0.4, label="2024 Test",          color="coral",     alpha=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels([m.upper() for m in models])
    ax1.set_ylabel("Mean Epistemic Uncertainty")
    ax1.set_title("Uncertainty: Internal vs 2024 Test")
    ax1.legend(); ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - 0.2, acc_int,  0.4, label="Internal (2020-23)", color="steelblue", alpha=0.8)
    ax2.bar(x + 0.2, acc_test, 0.4, label="2024 Test",          color="coral",     alpha=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels([m.upper() for m in models])
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy: Internal vs 2024 Test")
    ax2.legend(); ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = config.PLOTS_DIR / "edl_summary_all_models.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"Summary plot: {out}")


# ── Per-model pipeline ────────────────────────────────────────────────────────

def run_edl_for_model(model_id: str, epochs: int, hidden_dims: list[int] | None = None) -> dict:
    log.info(f"\n{'='*60}")
    log.info(f"EDL Uncertainty -- {model_id.upper()}")
    log.info(f"{'='*60}")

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
        present  = np.array(sorted(config.PRESENT_CLASS_INDICES))
        old2new  = {int(o): n for n, o in enumerate(present)}
        tr_mask  = np.isin(y_tr_raw, present)
        te_mask  = np.isin(y_te_raw, present)
        X_tr     = X_tr_raw[tr_mask]
        y_tr     = np.array([old2new[l] for l in y_tr_raw[tr_mask]])
        X_te     = X_te_raw[te_mask]
        y_te     = np.array([old2new[l] for l in y_te_raw[te_mask]])
        class_names = [class_names_all[i] for i in present]
    else:
        X_tr, y_tr, X_te, y_te = X_tr_raw, y_tr_raw, X_te_raw, y_te_raw
        class_names = class_names_all

    n_classes = len(class_names)
    log.info(f"  Train: {X_tr.shape}, Test: {X_te.shape}, Classes: {n_classes}")

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    # 80/20 internal split for internal test reference
    X_int_tr, X_int_te, y_int_tr, y_int_te = train_test_split(
        X_tr_sc, y_tr, test_size=0.2,
        random_state=config.RANDOM_SEED, stratify=y_tr,
    )
    X_int_tr2, X_val, y_int_tr2, y_val = train_test_split(
        X_int_tr, y_int_tr, test_size=0.1,
        random_state=config.RANDOM_SEED, stratify=y_int_tr,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Train EDL head on internal training portion
    model = train_edl(
        X_int_tr2, y_int_tr2, X_val, y_val,
        n_classes=n_classes, model_id=model_id,
        epochs=epochs, hidden_dims=hidden_dims,
    )

    # Evaluate on internal holdout (should be low uncertainty, high acc)
    internal_res = evaluate_edl(model, X_int_te, y_int_te, device=device)
    log.info(f"  Internal (2020-23): Acc={internal_res['accuracy']:.4f} "
             f"u_mean={internal_res['mean_uncertainty']:.4f} "
             f"(correct={internal_res['uncertainty_correct']:.4f}, "
             f"wrong={internal_res['uncertainty_wrong']:.4f})")

    # Evaluate on 2024 test (should be higher uncertainty if OOD)
    test_res = evaluate_edl(model, X_te_sc, y_te, device=device)
    log.info(f"  2024 Test:          Acc={test_res['accuracy']:.4f} "
             f"u_mean={test_res['mean_uncertainty']:.4f} "
             f"(correct={test_res['uncertainty_correct']:.4f}, "
             f"wrong={test_res['uncertainty_wrong']:.4f})")

    # Uncertainty ratio is the key diagnostic number
    u_ratio = test_res["mean_uncertainty"] / max(internal_res["mean_uncertainty"], 1e-6)
    log.info(f"  Uncertainty ratio (2024/internal): {u_ratio:.2f}x")

    # Plot
    plot_uncertainty_comparison(
        internal_res["u_arr"], test_res["u_arr"], model_id, n_classes
    )

    # Verdict
    delta_u = test_res["mean_uncertainty"] - internal_res["mean_uncertainty"]
    if delta_u > 0.15:
        verdict = "OOD_CONFUSED"
        verdict_msg = (
            f"VERDICT: Genuine OOD. 2024 uncertainty ({test_res['mean_uncertainty']:.3f}) "
            f"is {u_ratio:.1f}x higher than internal ({internal_res['mean_uncertainty']:.3f}). "
            f"Model knows it doesn't know. Proceed to Fisher-LoRA adaptation (script 09)."
        )
    elif delta_u > 0.05:
        verdict = "MILD_OOD"
        verdict_msg = (
            f"VERDICT: Mild OOD signal. Uncertainty delta = {delta_u:.3f}. "
            f"Some spectral shift but model partially handles it. "
            f"Fisher-LoRA adaptation likely to help."
        )
    else:
        verdict = "CONFIDENTLY_WRONG"
        verdict_msg = (
            f"VERDICT: Confidently wrong. 2024 uncertainty ({test_res['mean_uncertainty']:.3f}) "
            f"not significantly higher than internal ({internal_res['mean_uncertainty']:.3f}). "
            f"Model predicts with false confidence. Check: band scaling, sensor cross-calibration, "
            f"atmospheric correction differences between 2020-23 and 2024."
        )

    log.info(f"\n  {'*'*55}")
    log.info(f"  {verdict_msg}")
    log.info(f"  {'*'*55}")

    return {
        "model_id":     model_id,
        "n_classes":    n_classes,
        "class_names":  class_names,
        "internal":     {k: v for k, v in internal_res.items() if k not in ("y_pred","y_true","u_arr")},
        "test2024":     {k: v for k, v in test_res.items()     if k not in ("y_pred","y_true","u_arr")},
        "uncertainty_ratio": round(float(u_ratio), 3),
        "uncertainty_delta": round(float(delta_u), 4),
        "verdict":      verdict,
        "verdict_msg":  verdict_msg,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="EDL uncertainty quantification")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-layers", nargs="+", type=int, default=None,
                        help="Hidden layer sizes for EDL head (default: [256]). "
                             "Use deeper networks for non-linear embeddings, "
                             "e.g. --hidden-layers 512 256 128 for Prithvi.")
    args = parser.parse_args()

    config.set_seed()

    log.info("=" * 60)
    log.info("Step 8: EDL Uncertainty Quantification (Post-hoc Diagnosis 2)")
    log.info("  Question: Is the model OOD-confused or confidently-wrong on 2024?")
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
            all_results[model_id] = run_edl_for_model(model_id, args.epochs, args.hidden_layers)
        except FileNotFoundError as e:
            log.warning(f"Skipping {model_id}: {e}")
        except Exception as e:
            log.error(f"Failed {model_id}: {e}", exc_info=True)

    if not all_results:
        sys.exit(1)

    if len(all_results) > 1:
        plot_all_models_summary(all_results)

    out = config.RESULTS_JSON_DIR / "edl_uncertainty_results.json"
    with open(out, "w") as f:
        json.dump({"experiment": "EDL_UncertaintyDiagnosis", "results": all_results}, f, indent=2)
    log.info(f"\nResults saved: {out}")

    # Summary table
    print(f"\n{'='*70}")
    print("EDL UNCERTAINTY SUMMARY")
    print(f"{'='*70}")
    print(f"{'Model':<12} {'Int Acc':>8} {'Int u':>7} {'T24 Acc':>8} {'T24 u':>7} {'u Ratio':>8} {'Verdict'}")
    print("-" * 70)
    for m, r in all_results.items():
        print(f"{m:<12} {r['internal']['accuracy']:>8.4f} {r['internal']['mean_uncertainty']:>7.4f} "
              f"{r['test2024']['accuracy']:>8.4f} {r['test2024']['mean_uncertainty']:>7.4f} "
              f"{r['uncertainty_ratio']:>8.2f}x  {r['verdict']}")
    print("=" * 70)
    print("OOD_CONFUSED  : 2024 u >> internal u -> genuine OOD, adapt model")
    print("CONFIDENTLY_WRONG : u similar -> check data pipeline")
    print("=" * 70)


if __name__ == "__main__":
    setup_logging("08_edl_uncertainty")
    main()
