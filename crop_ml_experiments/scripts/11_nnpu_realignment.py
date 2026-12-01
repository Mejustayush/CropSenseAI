#!/usr/bin/env python3
"""
11_nnpu_realignment.py
-----------------------
Model Adaptation Step 3: Non-Negative PU Loss Optimization.

Context: After GTCR smoothing and group sparsity, the feature space is cleaner
but the classification head's decision boundary is still calibrated for
2020-2023 data. We need to realign it on 2024 data WITHOUT ground-truth labels.

Strategy - Positive-Unlabeled (PU) Learning:
  - Positive (P): Select the most reliable crop class from SOURCE data
    (e.g., Corn/Maize, index 1010 in DACIA5) as the anchor.
  - Unlabeled (U): Treat the ENTIRE 2024 test set as unlabeled.
  - nnPU Loss (Kiryo et al. 2017):
      R_pu = pi_p * R_p^+ + max(0, R_u^- - pi_p * R_p^-)
    where:
      R_p^+ = expected loss on positive samples (anchor class)
      R_p^- = expected negative loss on positive samples
      R_u^- = expected negative loss on unlabeled samples
      pi_p  = class prior (proportion of anchor in unlabeled)
    The max(0, ...) is the non-negative correction that prevents
    overfitting when the estimated negative risk goes negative.

Pipeline:
  1. Pre-train MLP on full source data (2020-2023)
  2. Evaluate zero-shot on 2024 (baseline)
  3. Create PU dataloader: anchor-class source samples + all 2024 samples
  4. Adapt classification head with nnPU loss (low LR, few epochs)
  5. Evaluate adapted model on 2024

Usage:
    cd crop_ml_experiments
    python scripts/11_nnpu_realignment.py
    python scripts/11_nnpu_realignment.py --models dofa croma
    python scripts/11_nnpu_realignment.py --models prithvi --anchor-class 1010 --adapt-epochs 20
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
        logging.FileHandler(config.LOGS_DIR / "11_nnpu_realignment.log", mode="w"),
    ],
)

# ── 60% accuracy threshold (advisor requirement) ─────────────────────────────
DISCARD_THRESHOLD = 0.60


# ── Data loading ──────────────────────────────────────────────────────────────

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
        new_to_orig = {n: int(o) for n, o in enumerate(present)}
    else:
        X_tr, y_tr, X_te, y_te = X_tr_raw, y_tr_raw, X_te_raw, y_te_raw
        class_names = class_names_all
        new_to_orig = {i: i for i in range(len(class_names))}

    return X_tr, y_tr, X_te, y_te, class_names, new_to_orig


# ── MLP Model ────────────────────────────────────────────────────────────────

class ClassificationMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_classes, dropout=0.3):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.ln   = nn.LayerNorm(hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        z = self.proj(x)
        z_act = self.act(self.ln(z))
        z_drop = self.drop(z_act)
        return self.head(z_drop)


# ── nnPU Loss ─────────────────────────────────────────────────────────────────

def compute_nnpu_loss(
    logits: torch.Tensor,
    is_positive: torch.Tensor,
    anchor_idx: int,
    prior_p: float,
) -> torch.Tensor:
    """
    Non-Negative PU Risk Estimator (Kiryo et al. 2017).

    Parameters
    ----------
    logits      : (B, n_classes) raw logits from classification head
    is_positive : (B,) boolean mask - True for anchor class source samples
    anchor_idx  : int - index of the anchor class in the logits
    prior_p     : float - estimated class prior pi_p

    Returns
    -------
    nnpu_risk : scalar tensor

    The nnPU estimator decomposes binary risk as:
      R = pi_p * E_P[loss(g(x), +1)] + max(0, E_U[loss(g(x), -1)] - pi_p * E_P[loss(g(x), -1)])

    The max(0, ...) correction prevents the estimated negative risk from going
    negative, which would cause overfitting in the standard PU estimator.
    """
    # Sigmoid of anchor class logit = probability of being the anchor class
    p_anchor = torch.sigmoid(logits[:, anchor_idx])

    # Positive loss: -log(p) for anchor class samples
    loss_pos = -torch.log(p_anchor + 1e-8)
    # Negative loss: -log(1-p) for non-anchor prediction
    loss_neg = -torch.log(1 - p_anchor + 1e-8)

    pos_mask = is_positive.bool()
    unl_mask = ~pos_mask

    # Risk components
    n_pos = pos_mask.sum().float().clamp(min=1)
    n_unl = unl_mask.sum().float().clamp(min=1)

    # R_p^+ : expected positive loss on Positive samples
    risk_p_pos = loss_pos[pos_mask].sum() / n_pos if pos_mask.any() else torch.tensor(0.0, device=logits.device)
    # R_p^- : expected negative loss on Positive samples
    risk_p_neg = loss_neg[pos_mask].sum() / n_pos if pos_mask.any() else torch.tensor(0.0, device=logits.device)
    # R_u^- : expected negative loss on Unlabeled samples
    risk_u_neg = loss_neg[unl_mask].sum() / n_unl if unl_mask.any() else torch.tensor(0.0, device=logits.device)

    # nnPU formula
    estimated_neg_risk = risk_u_neg - prior_p * risk_p_neg

    if estimated_neg_risk < 0:
        # Non-negative correction: use gradient ascent trick
        # (negate so optimizer does gradient ascent on this term)
        nnpu_risk = prior_p * risk_p_pos - estimated_neg_risk
    else:
        nnpu_risk = prior_p * risk_p_pos + estimated_neg_risk

    return nnpu_risk


# ── Training ──────────────────────────────────────────────────────────────────

def pretrain_source(X_tr, y_tr, n_classes, device, epochs=100, patience=20):
    """Standard pretraining on source data with validation split."""
    # 80/20 split to match baseline config
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_tr,
    )

    model = ClassificationMLP(X_tr.shape[1], 256, n_classes).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss()

    def make_ld(X, y, shuf=True):
        return DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32),
                                        torch.tensor(y, dtype=torch.long)),
                          batch_size=128, shuffle=shuf)

    tr_ld = make_ld(X_train, y_train)
    va_ld = make_ld(X_val, y_val, shuf=False)

    best_acc, best_state, no_imp = 0.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for Xb, yb in tr_ld:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(Xb), yb).backward()
            opt.step()
        sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for Xb, yb in va_ld:
                preds.append(model(Xb.to(device)).argmax(1).cpu().numpy())
        val_acc = accuracy_score(y_val, np.concatenate(preds))

        if ep % 20 == 0 or ep == 1:
            log.info(f"    [Pretrain] ep {ep:03d} | val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            log.info(f"    [Pretrain] Early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    log.info(f"    [Pretrain] Best val acc: {best_acc:.4f}")
    return model


def adapt_nnpu(model, X_pos, X_unl, anchor_idx, prior_p, device,
               epochs=20, lr=1e-4):
    """Adapt the classification head using nnPU loss."""
    import copy
    model = copy.deepcopy(model)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    # Build PU dataloader
    X_pu = np.vstack([X_pos, X_unl])
    is_pos = np.concatenate([np.ones(len(X_pos), dtype=bool),
                             np.zeros(len(X_unl), dtype=bool)])
    # Shuffle
    idx = np.random.permutation(len(X_pu))
    X_pu, is_pos = X_pu[idx], is_pos[idx]

    ds = TensorDataset(torch.tensor(X_pu, dtype=torch.float32),
                       torch.tensor(is_pos, dtype=torch.bool))
    ld = DataLoader(ds, batch_size=128, shuffle=True)

    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        for Xb, is_pos_b in ld:
            Xb, is_pos_b = Xb.to(device), is_pos_b.to(device)
            logits = model(Xb)
            loss = compute_nnpu_loss(logits, is_pos_b, anchor_idx, prior_p)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        if ep % 5 == 0 or ep == 1:
            log.info(f"    [nnPU] ep {ep:02d} | loss={ep_loss/len(ld):.4f}")

    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(model, X, y, class_names, device):
    model.eval()
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    ld = DataLoader(ds, batch_size=256, shuffle=False)
    all_pred, all_true = [], []
    for Xb, yb in ld:
        all_pred.append(model(Xb.to(device)).argmax(1).cpu().numpy())
        all_true.append(yb.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "f1_macro":  round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "kappa":     round(cohen_kappa_score(y_true, y_pred), 4),
        "per_class": {
            cn: {"f1": round(report[cn]["f1-score"], 4), "support": int(report[cn]["support"])}
            for cn in class_names if cn in report
        },
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_nnpu_results(pre_res, post_res, class_names, model_id, anchor_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(class_names))
    w = 0.35
    pre_f1  = [pre_res["per_class"].get(cn, {}).get("f1", 0) for cn in class_names]
    post_f1 = [post_res["per_class"].get(cn, {}).get("f1", 0) for cn in class_names]

    ax1.bar(x - w/2, pre_f1,  w, label="Pre-Adaptation", color="steelblue", alpha=0.8)
    ax1.bar(x + w/2, post_f1, w, label="Post-nnPU",       color="coral",     alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("F1 Score")
    ax1.set_title(f"[{model_id.upper()}] Per-Class F1: Pre vs Post-nnPU (Anchor={anchor_name})")
    ax1.set_ylim(0, 1)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    metrics = ["accuracy", "f1_macro", "kappa"]
    pre_vals  = [pre_res[m] for m in metrics]
    post_vals = [post_res[m] for m in metrics]
    x2 = np.arange(len(metrics))
    ax2.bar(x2 - w/2, pre_vals,  w, label="Pre-Adaptation", color="steelblue", alpha=0.8)
    ax2.bar(x2 + w/2, post_vals, w, label="Post-nnPU",       color="coral",     alpha=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Accuracy", "Macro-F1", "Kappa"])
    ax2.set_ylabel("Score")
    ax2.set_title(f"[{model_id.upper()}] Overall: Pre vs Post-nnPU")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    for i, (pv, av) in enumerate(zip(pre_vals, post_vals)):
        ax2.text(i - w/2, pv + 0.01, f"{pv:.3f}", ha="center", fontsize=8)
        ax2.text(i + w/2, av + 0.01, f"{av:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    out = config.PLOTS_DIR / f"nnpu_realignment_{model_id}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"  Plot saved: {out}")


# ── Per-model pipeline ────────────────────────────────────────────────────────

def run_for_model(model_id, anchor_orig_idx, adapt_epochs):
    log.info(f"\n{'='*60}")
    log.info(f"nnPU Realignment -- {model_id.upper()}")
    log.info(f"{'='*60}")

    X_tr, y_tr, X_te, y_te, class_names, new_to_orig = load_embeddings_filtered(model_id)
    n_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Map anchor to internal index
    orig_to_new = {v: k for k, v in new_to_orig.items()}
    if anchor_orig_idx not in orig_to_new:
        log.error(f"Anchor class {anchor_orig_idx} not in filtered classes!")
        available = {v: class_names[k] for k, v in new_to_orig.items()}
        log.error(f"Available: {available}")
        return None
    anchor_idx = orig_to_new[anchor_orig_idx]
    anchor_name = class_names[anchor_idx]
    log.info(f"  Anchor: {anchor_name} (orig={anchor_orig_idx}, internal={anchor_idx})")
    log.info(f"  Train: {X_tr.shape}, Test: {X_te.shape}, Classes: {n_classes}")

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    # 1. Pre-train on source
    log.info("\n  Phase 1: Pre-training on source (2020-2023)...")
    model = pretrain_source(X_tr_sc, y_tr, n_classes, device)

    # 2. Evaluate pre-adaptation (zero-shot on 2024)
    pre_res = evaluate_model(model, X_te_sc, y_te, class_names, device)
    log.info(f"  Pre-Adaptation (2024): Acc={pre_res['accuracy']:.4f} "
             f"F1={pre_res['f1_macro']:.4f} Kappa={pre_res['kappa']:.4f}")

    # 3. Prepare PU data
    pos_mask = y_tr == anchor_idx
    X_pos = X_tr_sc[pos_mask]
    X_unl = X_te_sc
    prior_p = pos_mask.sum() / (pos_mask.sum() + len(X_unl))
    log.info(f"  PU setup: {len(X_pos)} positive (anchor), {len(X_unl)} unlabeled, prior={prior_p:.4f}")

    # 4. Adapt with nnPU
    log.info(f"\n  Phase 2: nnPU adaptation ({adapt_epochs} epochs)...")
    adapted_model = adapt_nnpu(model, X_pos, X_unl, anchor_idx, prior_p, device,
                               epochs=adapt_epochs)

    # 5. Evaluate post-adaptation
    post_res = evaluate_model(adapted_model, X_te_sc, y_te, class_names, device)
    log.info(f"  Post-Adaptation (2024): Acc={post_res['accuracy']:.4f} "
             f"F1={post_res['f1_macro']:.4f} Kappa={post_res['kappa']:.4f}")

    delta_acc = post_res["accuracy"] - pre_res["accuracy"]
    log.info(f"  Delta: Acc={delta_acc:+.4f}")

    # Per-class delta
    log.info("  Per-class F1 delta:")
    for cn in class_names:
        bf1 = pre_res["per_class"].get(cn, {}).get("f1", 0)
        af1 = post_res["per_class"].get(cn, {}).get("f1", 0)
        d = af1 - bf1
        arrow = "▲" if d > 0.01 else ("▼" if d < -0.01 else "─")
        log.info(f"    {cn:15s}: {bf1:.3f} -> {af1:.3f} ({d:+.3f}) {arrow}")

    plot_nnpu_results(pre_res, post_res, class_names, model_id, anchor_name)

    # Save checkpoint
    ckpt = config.CHECKPOINTS_DIR / "baseline" / f"nnPU_{model_id}.pt"
    torch.save(adapted_model.state_dict(), ckpt)

    return {
        "model_id": model_id,
        "anchor_class": anchor_name,
        "anchor_orig_idx": anchor_orig_idx,
        "prior_p": round(prior_p, 4),
        "pre_adaptation": pre_res,
        "post_adaptation": post_res,
        "delta_accuracy": round(delta_acc, 4),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="nnPU Decision Boundary Realignment")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--anchor-class", type=int, default=4,
                        help="Original class ID for PU positive anchor (default: 4 = Corn)")
    parser.add_argument("--adapt-epochs", type=int, default=20)
    args = parser.parse_args()

    config.set_seed()

    log.info("=" * 60)
    log.info("Step 11: nnPU Decision Boundary Realignment")
    log.info(f"  Anchor class: {args.anchor_class} | Adapt epochs: {args.adapt_epochs}")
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
            res = run_for_model(model_id, args.anchor_class, args.adapt_epochs)
            if res:
                all_results[model_id] = res
        except FileNotFoundError as e:
            log.warning(f"Skipping {model_id}: {e}")
        except Exception as e:
            log.error(f"Failed {model_id}: {e}", exc_info=True)

    if not all_results:
        sys.exit(1)

    out = config.RESULTS_JSON_DIR / "nnpu_realignment_results.json"
    with open(out, "w") as f:
        json.dump({"experiment": "nnPU_Realignment", "results": all_results}, f, indent=2)
    log.info(f"\nResults saved: {out}")

    print(f"\n{'='*100}")
    print("nnPU REALIGNMENT SUMMARY (2024 Test)")
    print(f"{'='*100}")
    print(f"{'Model':<12} {'Pre Acc':>8} {'Pre F1':>8} {'Post Acc':>9} {'Post F1':>9} "
          f"{'Δ Acc':>8} {'Anchor':<10} {'60% Check'}")
    print("-" * 100)
    for m_id, r in all_results.items():
        post_acc = r['post_adaptation']['accuracy']
        keep = '✓ KEEP' if post_acc >= DISCARD_THRESHOLD else '✗ DISCARD'
        print(f"{m_id:<12} "
              f"{r['pre_adaptation']['accuracy']:>8.4f} "
              f"{r['pre_adaptation']['f1_macro']:>8.4f} "
              f"{r['post_adaptation']['accuracy']:>9.4f} "
              f"{r['post_adaptation']['f1_macro']:>9.4f} "
              f"{r['delta_accuracy']:>+8.4f} "
              f"{r['anchor_class']:<10} "
              f"{keep}")
    print("=" * 100)
    print(f"60% threshold: techniques below {DISCARD_THRESHOLD:.0%} accuracy are marked DISCARD")


if __name__ == "__main__":
    setup_logging("11_nnpu_realignment")
    main()
