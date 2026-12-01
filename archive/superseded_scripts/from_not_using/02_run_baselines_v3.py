#!/usr/bin/env python3
"""
02_run_baselines_v3.py
───────────────────────
Method 3.1: Frozen feature extractor → classifiers.

────────────────────────────────────────────────────────────────────────────
APPROACH (v3)
────────────────────────────────────────────────────────────────────────────
Pipeline stage: takes the per-patch embeddings produced by
01_generate_embeddings_v3.py (mask-aware pooled FM features) and evaluates
them as frozen features under four linear/shallow probes — LogisticRegression
and KNN (sklearn), XGBoost, and a small custom CropMLP (PyTorch:
Linear → BatchNorm1d → ReLU → Dropout → Linear) — train on 2020-2023,
test on 2024. v2's epoch-wise diagnostic logging is unchanged (see below).
v3 adds two fixes on top of v2:

  1. XGBOOST PICKLE CRASH (the "❌ XGBoost failed: Can't pickle..." you hit):
     the per-round metrics callback was a class defined *inside* a function,
     which Python's pickle can't reference by name. joblib.dump(clf, ...)
     at the end of evaluation tried to serialize the fitted XGBoost model,
     which still carried that unpicklable callback as a live parameter, and
     crashed. Fixed by moving the callback to module level
     (`_XGBExtraMetricsCallback`, picklable) and explicitly clearing
     `callbacks=None` on the fitted model before saving it.

  2. 12-VS-8 CLASS MASKING (supervisor's note): your training set has 12
     crop classes but the 2024 test set only has 8 — the other 4 (e.g.
     Barley, Grass_mixtures, Fallow) never appear in 2024 at all, yet
     Macro-F1 was still being averaged over all 12, forcing F1=0 for
     classes that were never answerable in the first place. Every
     classifier (sklearn + CropMLP) now reports BOTH:
       - "masked" metrics — logits/probabilities for the classes absent
         from y_test are suppressed before scoring, so Macro-F1 reflects
         only the 8 classes that could actually be predicted correctly.
       - "raw" metrics — the normal, unmasked, full-12-class output (what
         a live deployment would see). Saved models are unmasked/full-
         capability checkpoints; masking is evaluation-only, controlled by
         config.MASK_ABSENT_TEST_CLASSES.

v2 epoch-wise diagnostic logging (unchanged):
  - LogisticRegression: warm-start iteration loop, val acc/F1/kappa each "epoch".
  - XGBoost: per-boosting-round val acc/F1/kappa (in addition to existing mlogloss).
  - KNN: has no training/epochs at all (it's a lazy, instance-based model) — instead
    we log a k-sweep (acc/F1/kappa vs. k) as the closest meaningful analogue, and
    say so explicitly in the logs so this isn't mistaken for a missing feature.
  - CropMLP: epoch metrics now also PRINT to console (previously only written to
    CSV — the config value controlling this existed but was never wired up).
Other v2 changes (carried forward):
  ★ CropMLP epoch budget cut from 300 → config.TRAIN_CONFIG["epochs"] (now 100 by default).
  ★ Best checkpoint saved at highest val_f1 (not val_acc).
  ★ Early stopping on val_f1.
  ★ Per-class report in confusion matrix.
  ★ Mode-aware (auto-detects if input_dim is 768 or 3072).

────────────────────────────────────────────────────────────────────────────
v3 NOTE on the val_acc=0.92 vs test Accuracy=0.26 gap you saw with XGBoost
────────────────────────────────────────────────────────────────────────────
This is NOT a bug — it's the temporal distribution shift your supervisor
flagged. The validation split (`X_val`/`y_val`) is carved out of the
*training* years (2020-2023) via a random stratified split, so it's easy:
same years, same climate, same phenology as what the model trained on. The
real test set is strictly 2024, a genuinely different year the model has
never seen. A 0.92-vs-0.26 gap like that is a textbook sign the model is
fitting year-specific patterns rather than transferable crop signatures —
exactly the "frozen model learns the exact color/texture of 2020-2023"
failure mode described in the supervisor's notes. Closing this gap needs
one of the supervisor's larger remedies (per-week anomaly normalization,
multi-temporal sequence modeling, or partial fine-tuning + auxiliary
indices) — none of which is a quick patch, so we haven't attempted it in
this revision; see the chat reply for a scoping question on which to do next.

Usage:
    python scripts/02_run_baselines_v3.py
    python scripts/02_run_baselines_v3.py --models prithvi
"""
from __future__ import annotations

import sys
import os
import json
import time
import argparse
import importlib
import warnings
from pathlib import Path

import numpy as np
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, cohen_kappa_score,
    classification_report, confusion_matrix, make_scorer,
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config_v3 as config

# ─────────────────────────────────────────────────────────────────────────────
# ★ NEW (v3): module-level XGBoost callback class.
# Must live at module scope (not inside a function) so it has a real,
# importable qualified name — pickle/joblib can't serialize a class defined
# inside a function's local scope, which is exactly what crashed last run.
# ─────────────────────────────────────────────────────────────────────────────
try:
    import xgboost as xgb

    class _XGBExtraMetricsCallback(xgb.callback.TrainingCallback):
        """Logs val acc/F1/kappa after every boosting round (module-level
        so the fitted estimator can be pickled by joblib.dump afterward)."""
        def __init__(self, X_val, y_val):
            self.X_val = X_val
            self.y_val = y_val
            self.rows = []

        def after_iteration(self, model, epoch, evals_log):
            preds = model.predict(xgb.DMatrix(self.X_val))
            preds = np.asarray(preds)
            if preds.ndim > 1:
                preds = preds.argmax(axis=1)
            self.rows.append({
                "epoch": epoch + 1,
                "val_acc": round(accuracy_score(self.y_val, preds), 4),
                "val_f1_macro": round(f1_score(self.y_val, preds, average="macro", zero_division=0), 4),
                "val_kappa": round(cohen_kappa_score(self.y_val, preds), 4),
            })
            return False
except ImportError:
    xgb = None
    _XGBExtraMetricsCallback = None


# ─────────────────────────────────────────────────────────────────────────────
# ★ NEW (v3): 12-vs-8 class masking helpers.
# ─────────────────────────────────────────────────────────────────────────────

def present_classes(y_test: np.ndarray) -> np.ndarray:
    """Sorted array of class indices that actually appear in this test split."""
    return np.unique(y_test)


def mask_proba(proba: np.ndarray, clf_classes: np.ndarray, present_idx: np.ndarray) -> np.ndarray:
    """
    Zero out (set to -inf) the probability columns for classes absent from
    `present_idx`, so an argmax over the result can never select them.
    `clf_classes` is `clf.classes_` — the label each column of `proba`
    corresponds to (not necessarily 0..N-1 in general, though it should be
    here since training sees the full 12-class set).
    """
    masked = proba.copy()
    absent_mask = ~np.isin(clf_classes, present_idx)
    masked[:, absent_mask] = -np.inf
    return masked


def masked_argmax_predict(proba: np.ndarray, clf_classes: np.ndarray, present_idx: np.ndarray) -> np.ndarray:
    masked = mask_proba(proba, clf_classes, present_idx)
    return clf_classes[masked.argmax(axis=1)]


def compute_metric_pair(y_test, y_pred_raw, y_pred_masked, present_idx, num_classes):
    """Returns (raw_metrics, masked_metrics) dicts of accuracy/f1_macro/kappa."""
    raw = {
        "accuracy": round(accuracy_score(y_test, y_pred_raw), 4),
        "f1_macro": round(f1_score(y_test, y_pred_raw, average="macro",
                                    labels=range(num_classes), zero_division=0), 4),
        "kappa": round(cohen_kappa_score(y_test, y_pred_raw), 4),
    }
    masked = {
        "accuracy": round(accuracy_score(y_test, y_pred_masked), 4),
        "f1_macro": round(f1_score(y_test, y_pred_masked, average="macro",
                                    labels=present_idx, zero_division=0), 4),
        "kappa": round(cohen_kappa_score(y_test, y_pred_masked), 4),
    }
    return raw, masked

# ── Logging ────────────────────────────────────────────────────────────────────
os.makedirs(config.LOGS_DIR, exist_ok=True)
log_file = config.LOGS_DIR / "02_baselines.log"
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_file, mode="w"),
    ],
)
log = logging.getLogger(__name__)

TC = config.TRAIN_CONFIG   # shorthand


# ─────────────────────────────────────────────────────────────────────────────
# CropMLP  (Linear → BN → ReLU → Dropout → Linear)
# ─────────────────────────────────────────────────────────────────────────────

class CropMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Training loop with full per-epoch tracking
# ─────────────────────────────────────────────────────────────────────────────

def train_torch_mlp(
    X_train:     np.ndarray,
    y_train:     np.ndarray,
    X_test:      np.ndarray,
    y_test:      np.ndarray,
    num_classes: int,
    model_id:    str,
) -> tuple[np.ndarray, dict]:

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim   = X_train.shape[1]
    hidden_dim  = TC["hidden_dim"]
    dropout     = TC["dropout"]
    lr          = TC["lr"]
    wd          = TC["weight_decay"]
    epochs      = TC["epochs"]
    batch_size  = TC["batch_size"]
    patience    = TC["early_stop_patience"]
    save_every  = TC["save_every_n_epochs"]
    log_every   = TC["log_every_n_epochs"]

    tag = f"{model_id}_grid"
    ckpt_dir  = config.CHECKPOINTS_DIR / "baseline"
    best_path = ckpt_dir / f"CropMLP_{tag}_best_f1.pt"

    log.info(
        f"  [CropMLP] device={device} | input_dim={input_dim} | "
        f"hidden={hidden_dim} | classes={num_classes} | epochs={epochs}"
    )

    cls_w = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    w_tensor = torch.tensor(cls_w, dtype=torch.float32, device=device)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1,
        random_state=config.RANDOM_SEED, stratify=y_train,
    )

    def make_loader(X, y, shuffle=True):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    tr_loader  = make_loader(X_tr,  y_tr,   shuffle=True)
    val_loader = make_loader(X_val, y_val,  shuffle=False)
    te_loader  = make_loader(X_test, y_test, shuffle=False)

    model     = CropMLP(input_dim, hidden_dim, num_classes, dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=w_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    if TC["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif TC["scheduler"] == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=TC["step_size"], gamma=TC["gamma"])
    else:
        scheduler = None

    epoch_rows = []
    best_val_f1    = -1.0
    best_state     = None
    no_improve_cnt = 0

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for Xb, yb in tr_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * len(Xb)
        if scheduler is not None:
            scheduler.step()
        tr_loss = tr_loss_sum / len(X_tr)

        model.eval()
        val_loss_sum = 0.0
        val_preds, val_true = [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                logits = model(Xb)
                val_loss_sum += criterion(logits, yb).item() * len(Xb)
                val_preds.append(logits.argmax(1).cpu().numpy())
                val_true.append(yb.cpu().numpy())
                
        val_loss = val_loss_sum / len(X_val)
        val_preds = np.concatenate(val_preds)
        val_true  = np.concatenate(val_true)
        val_acc   = accuracy_score(val_true, val_preds)
        val_f1    = f1_score(val_true, val_preds, average="macro", zero_division=0)
        val_kappa = cohen_kappa_score(val_true, val_preds)

        row = {
            "epoch":     ep,
            "tr_loss":   round(tr_loss,  5),
            "val_loss":  round(val_loss, 5),
            "val_acc":   round(val_acc,  4),
            "val_f1":    round(val_f1,   4),
            "val_kappa": round(val_kappa, 4),
            "lr":        round(optimizer.param_groups[0]["lr"], 8),
        }
        epoch_rows.append(row)

        # ★ FIX: log_every_n_epochs was loaded from config but never actually used —
        # epoch metrics were only ever visible in the CSV, never printed live.
        if ep % log_every == 0 or ep == 1 or ep == epochs:
            log.info(
                f"    [CropMLP][{tag}] epoch {ep:03d}/{epochs} | "
                f"tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
                f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_kappa={val_kappa:.4f}"
            )

        if val_f1 > best_val_f1:
            best_val_f1    = val_f1
            best_state     = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve_cnt = 0
            torch.save(
                {"epoch": ep, "state_dict": best_state, "val_f1": best_val_f1, "val_acc": val_acc},
                best_path,
            )
        else:
            no_improve_cnt += 1

        if ep % save_every == 0:
            torch.save(
                {"epoch": ep, "state_dict": model.state_dict(), "val_f1": val_f1, "val_acc": val_acc},
                ckpt_dir / f"CropMLP_{tag}_ep{ep:04d}.pt",
            )

        if no_improve_cnt >= patience:
            log.info(f"  Early stopping at epoch {ep} (no val_f1 improvement for {patience} epochs)")
            break

    csv_path = config.EPOCH_LOGS_DIR / f"epoch_log_{tag}_CropMLP.csv"
    pd.DataFrame(epoch_rows).to_csv(csv_path, index=False)

    # Plot
    df_ep = pd.DataFrame(epoch_rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(df_ep["epoch"], df_ep["tr_loss"],  label="train")
    axes[0].plot(df_ep["epoch"], df_ep["val_loss"], label="val")
    axes[0].set_title(f"Loss [{tag}]"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(df_ep["epoch"], df_ep["val_acc"], color="tab:orange")
    axes[1].set_title(f"Val Accuracy [{tag}]"); axes[1].set_xlabel("Epoch"); axes[1].set_ylim(0, 1); axes[1].grid(True)
    axes[2].plot(df_ep["epoch"], df_ep["val_f1"], color="tab:green")
    axes[2].set_title(f"Val F1-Macro [{tag}]"); axes[2].set_xlabel("Epoch"); axes[2].set_ylim(0, 1); axes[2].grid(True)
    plt.tight_layout()
    plt.savefig(config.PLOTS_DIR / f"lc_{tag}_CropMLP.png", dpi=150)
    plt.close()

    model.load_state_dict(best_state)
    model.eval()
    test_logits = []
    with torch.no_grad():
        for Xb, _ in te_loader:
            test_logits.append(model(Xb.to(device)).cpu().numpy())
    test_logits = np.concatenate(test_logits, axis=0)

    y_pred_raw = test_logits.argmax(axis=1)

    # ★ NEW (v3): same 12-vs-8 class masking as the sklearn classifiers —
    # suppress logits for classes absent from the 2024 test set before
    # taking argmax, so Macro-F1 isn't penalized for unanswerable classes.
    # The model itself is unchanged/still 12-class-capable; this only
    # affects which prediction gets reported for THIS test split.
    if config.MASK_ABSENT_TEST_CLASSES:
        present_idx = present_classes(y_test)
        masked_logits = test_logits.copy()
        absent_idx = np.setdiff1d(np.arange(num_classes), present_idx)
        masked_logits[:, absent_idx] = -np.inf
        y_pred_masked = masked_logits.argmax(axis=1)
    else:
        y_pred_masked = y_pred_raw

    return y_pred_masked, {
        "best_val_f1":     round(best_val_f1, 4),
        "best_checkpoint": str(best_path),
        "total_epochs_run": len(epoch_rows),
        "epoch_csv":       str(csv_path),
        "y_pred_raw":      y_pred_raw,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ★ NEW: epoch-wise diagnostic logging for LogisticRegression
# ─────────────────────────────────────────────────────────────────────────────

def log_logreg_training_curve(X_tr, y_tr, X_val, y_val, base_params, best_params, tag,
                               max_epochs: int = 50) -> Path:
    """
    LogisticRegression (lbfgs) doesn't have "epochs" in the SGD sense, but with
    warm_start=True + max_iter=1, repeated .fit() calls resume from the previous
    solution and advance the optimizer by ~1 step each time. That gives a genuine,
    monotonically-improving training curve we can log val acc/F1/kappa against,
    using the exact hyperparameters RandomizedSearchCV already selected as best.

    This is purely additive instrumentation — it does not change which model is
    used for the final test-set evaluation (that still comes from search.best_estimator_).
    """
    from sklearn.linear_model import LogisticRegression

    full_params = {**base_params, **best_params}
    full_params.pop("max_iter", None)

    clf_ep = LogisticRegression(max_iter=1, warm_start=True, **full_params)
    rows = []
    for ep in range(1, max_epochs + 1):
        clf_ep.fit(X_tr, y_tr)
        pred = clf_ep.predict(X_val)
        rows.append({
            "epoch": ep,
            "val_acc":     round(accuracy_score(y_val, pred), 4),
            "val_f1_macro": round(f1_score(y_val, pred, average="macro", zero_division=0), 4),
            "val_kappa":   round(cohen_kappa_score(y_val, pred), 4),
        })

    csv_path = config.EPOCH_LOGS_DIR / f"epoch_log_{tag}_LogisticRegression.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    log.info(
        f"     [LogisticRegression] epoch-wise curve ({max_epochs} warm-start steps) → "
        f"{csv_path.name} | final val_acc={rows[-1]['val_acc']} "
        f"val_f1={rows[-1]['val_f1_macro']} val_kappa={rows[-1]['val_kappa']}"
    )
    return csv_path


# ─────────────────────────────────────────────────────────────────────────────
# ★ NEW: k-sweep diagnostic for KNN (its closest analogue to "epoch-wise")
# ─────────────────────────────────────────────────────────────────────────────

def log_knn_k_sweep(X_tr, y_tr, X_val, y_val, tag,
                     ks=(1, 3, 5, 10, 15, 20, 25, 30)) -> Path:
    """
    KNN is a lazy, instance-based model — there is no training loss curve or
    "epoch" concept to log, it just memorizes the training set. The closest
    meaningful analogue is sweeping the one hyperparameter that actually changes
    its behavior: k. We log val acc/F1/kappa across a range of k values so you
    can see the trend instead of just the single configured k=20 result.
    """
    from sklearn.neighbors import KNeighborsClassifier

    rows = []
    for k in ks:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)
        knn.fit(X_tr, y_tr)
        pred = knn.predict(X_val)
        rows.append({
            "k": k,
            "val_acc":     round(accuracy_score(y_val, pred), 4),
            "val_f1_macro": round(f1_score(y_val, pred, average="macro", zero_division=0), 4),
            "val_kappa":   round(cohen_kappa_score(y_val, pred), 4),
        })

    csv_path = config.EPOCH_LOGS_DIR / f"k_sweep_{tag}_KNN.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    log.info(
        f"     [KNN] k-sweep → {csv_path.name}  "
        f"(KNN has no training epochs — this sweep over k is the closest analogue)."
    )
    return csv_path


# ─────────────────────────────────────────────────────────────────────────────
# Utils
# ─────────────────────────────────────────────────────────────────────────────

def load_embeddings(model_id: str):
    tag = model_id
    x_tr = config.EMBEDDINGS_DIR / f"{tag}_train_X.npy"
    x_te = config.EMBEDDINGS_DIR / f"{tag}_test_X.npy"
    y_tr = config.EMBEDDINGS_DIR / "train_labels_y.npy"
    y_te = config.EMBEDDINGS_DIR / "test_labels_y.npy"
    nm   = config.EMBEDDINGS_DIR / "class_names.json"

    for p in [x_tr, x_te, y_tr, y_te]:
        if not p.exists():
            log.error(f"❌ Missing {p.name}. Run 01_generate_embeddings_v3.py first.")
            sys.exit(1)

    X_train, X_test = np.load(x_tr), np.load(x_te)
    y_train, y_test = np.load(y_tr), np.load(y_te)
    with open(nm) as f:
        class_names = json.load(f)

    return X_train[:len(y_train)], X_test[:len(y_test)], y_train, y_test, class_names

def save_confusion_matrix(y_true, y_pred, class_names, title, save_path):
    cm      = confusion_matrix(y_true, y_pred)
    support = cm.sum(axis=1)
    labels  = [f"{n}\n(n={s})" for n, s in zip(class_names, support)]

    fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names))))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title); ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def _plot_xgb_lc(df: pd.DataFrame, tag: str, clf_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(df["epoch"], df["tr_loss"],  label="train")
    axes[0].plot(df["epoch"], df["val_loss"], label="val")
    axes[0].set_title(f"{clf_name} Loss [{tag}]"); axes[0].set_xlabel("Boosting round")
    axes[0].set_ylabel("mlogloss"); axes[0].legend(); axes[0].grid(True)
    if "val_acc" in df.columns:
        axes[1].plot(df["epoch"], df["val_acc"], label="val_acc")
        axes[1].plot(df["epoch"], df["val_f1_macro"], label="val_f1_macro")
        axes[1].plot(df["epoch"], df["val_kappa"], label="val_kappa")
        axes[1].set_title(f"{clf_name} Val Metrics [{tag}]"); axes[1].set_xlabel("Boosting round")
        axes[1].set_ylim(0, 1); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(config.PLOTS_DIR / f"lc_{tag}_{clf_name}.png", dpi=150)
    plt.close()

def run_sklearn_classifier(clf_name, clf_config, X_train_sc, X_test_sc, y_train, y_test, class_names, model_id, X_val_sc, y_val):
    tag = f"{model_id}_grid"
    log.info(f"\n  🔧 Training {clf_name}...")
    
    module = importlib.import_module(clf_config["module"])
    clf    = getattr(module, clf_config["class"])(**clf_config.get("params", {}))
    sw     = compute_sample_weight("balanced", y=y_train)
    t0     = time.time()
    best_params = clf_config.get("params", {})

    if "param_dist" in clf_config:
        scorer = make_scorer(f1_score, average="macro", zero_division=0)
        search = RandomizedSearchCV(
            clf, clf_config["param_dist"], n_iter=10, scoring=scorer, cv=3,
            verbose=0, random_state=config.RANDOM_SEED, n_jobs=-1,
        )
        if clf_name == "XGBoost":
            search.fit(X_train_sc, y_train, sample_weight=sw)
        else:
            search.fit(X_train_sc, y_train)
        clf         = search.best_estimator_
        best_params = search.best_params_

    if clf_name == "XGBoost":
        # ★ FIXED (v3): use the module-level _XGBExtraMetricsCallback, not a
        # locally-defined class — a class defined inside this function has no
        # importable qualified name, so joblib.dump(clf, ...) below would crash
        # trying to pickle the fitted model (it still carries the callback as
        # a live parameter). This is exactly the "Can't pickle ... <locals>"
        # error from the last run.
        cb = None
        if _XGBExtraMetricsCallback is not None:
            try:
                cb = _XGBExtraMetricsCallback(X_val_sc, y_val)
                clf.set_params(callbacks=[cb])
            except Exception as e:
                log.warning(f"     Could not attach per-round metrics callback to XGBoost "
                            f"(installed xgboost version may not support it): {e}")
                cb = None
        else:
            log.warning("     xgboost not importable at module load time — skipping per-round metrics callback.")

        clf.fit(
            X_train_sc, y_train, sample_weight=sw,
            eval_set=[(X_train_sc, y_train), (X_val_sc, y_val)], verbose=0,
        )

        # ★ NEW (v3): strip the callback before this model ever gets pickled.
        # It's training-time-only instrumentation and isn't needed for
        # inference; keeping it around is what crashed joblib.dump last time.
        clf.set_params(callbacks=None)

        er = clf.evals_result()
        df_lc = pd.DataFrame({
            "epoch":    range(1, len(er["validation_0"]["mlogloss"]) + 1),
            "tr_loss":  er["validation_0"]["mlogloss"],
            "val_loss": er["validation_1"]["mlogloss"],
        })
        extra_rows = cb.rows if cb is not None else []
        if extra_rows:
            df_lc = df_lc.merge(pd.DataFrame(extra_rows), on="epoch", how="left")
            log.info(
                f"     [XGBoost] per-round curve → epoch_log_{tag}_{clf_name}.csv | "
                f"final round val_acc={df_lc['val_acc'].iloc[-1]} "
                f"val_f1={df_lc['val_f1_macro'].iloc[-1]} val_kappa={df_lc['val_kappa'].iloc[-1]}"
            )
        df_lc.to_csv(config.EPOCH_LOGS_DIR / f"epoch_log_{tag}_{clf_name}.csv", index=False)
        _plot_xgb_lc(df_lc, tag, clf_name)

    elif clf_name == "LogisticRegression":
        # Final model for test-set eval already comes from search.best_estimator_
        # (RandomizedSearchCV refits on the full training set by default). We add
        # a separate warm-start loop purely to produce the epoch-wise diagnostic CSV.
        log_logreg_training_curve(
            X_train_sc, y_train, X_val_sc, y_val,
            base_params=clf_config.get("params", {}),
            best_params=best_params,
            tag=tag,
        )

    elif clf_name == "KNN_k20":
        log_knn_k_sweep(X_train_sc, y_train, X_val_sc, y_val, tag)

    elif "param_dist" not in clf_config:
        clf.fit(X_train_sc, y_train)

    train_t = time.time() - t0
    t_inf   = time.time()
    y_pred_raw = clf.predict(X_test_sc)
    inf_t   = time.time() - t_inf

    # ★ NEW (v3): mask classes absent from the 2024 test set before scoring,
    # so Macro-F1 isn't penalized for classes that literally can't be
    # answered (the 12-vs-8 mismatch the supervisor flagged). Raw/unmasked
    # predictions and the saved checkpoint remain fully 12-class-capable —
    # masking is evaluation-only and only happens here if config opts in.
    present_idx = present_classes(y_test)
    y_pred_for_report = y_pred_raw
    label_set_for_report = range(len(class_names))
    masked_metrics = None
    if config.MASK_ABSENT_TEST_CLASSES and hasattr(clf, "predict_proba"):
        try:
            proba = clf.predict_proba(X_test_sc)
            y_pred_masked = masked_argmax_predict(proba, clf.classes_, present_idx)
            raw_metrics, masked_metrics = compute_metric_pair(
                y_test, y_pred_raw, y_pred_masked, present_idx, len(class_names)
            )
            log.info(
                f"     [raw, 12-class]   Accuracy={raw_metrics['accuracy']:.4f}  "
                f"F1={raw_metrics['f1_macro']:.4f}  Kappa={raw_metrics['kappa']:.4f}"
            )
            log.info(
                f"     [masked, {len(present_idx)}-class] Accuracy={masked_metrics['accuracy']:.4f}  "
                f"F1={masked_metrics['f1_macro']:.4f}  Kappa={masked_metrics['kappa']:.4f}  "
                f"(classes absent from 2024 test set suppressed before scoring)"
            )
            y_pred_for_report = y_pred_masked
            label_set_for_report = present_idx
        except Exception as e:
            log.warning(f"     Could not compute masked metrics for {clf_name} ({e}); falling back to raw.")

    oa    = accuracy_score(y_test, y_pred_for_report)
    f1    = f1_score(y_test, y_pred_for_report, average="macro", labels=label_set_for_report, zero_division=0)
    kappa = cohen_kappa_score(y_test, y_pred_for_report)
    if masked_metrics is None:
        log.info(f"     Accuracy={oa:.4f}  F1={f1:.4f}  Kappa={kappa:.4f}")

    report = classification_report(
        y_test, y_pred_for_report, target_names=[class_names[i] for i in label_set_for_report],
        labels=label_set_for_report, output_dict=True, zero_division=0,
    )
    per_class = {
        n: {"f1": round(report[n]["f1-score"], 4), "precision": round(report[n]["precision"], 4),
            "recall": round(report[n]["recall"], 4), "support": int(report[n]["support"])}
        for n in class_names if n in report
    }

    # Confusion matrix uses RAW predictions across all 12 classes — useful
    # diagnostic to see whether the unmasked model ever guesses an
    # impossible-for-2024 class, which masking would otherwise hide.
    save_confusion_matrix(y_test, y_pred_raw, class_names, f"{clf_name} ({tag})", config.PLOTS_DIR / f"cm_{tag}_{clf_name}.png")

    with open(config.EPOCH_LOGS_DIR / f"{tag}_{clf_name}_report.txt", "w") as fout:
        fout.write(f"=== {clf_name} | model={model_id} ===\nParams: {best_params}\n\n")
        if masked_metrics is not None:
            fout.write(f"--- RAW (all 12 classes) ---\nAccuracy : {raw_metrics['accuracy']:.4f}\n"
                       f"F1 macro : {raw_metrics['f1_macro']:.4f}\nKappa    : {raw_metrics['kappa']:.4f}\n\n")
            fout.write(f"--- MASKED ({len(present_idx)} classes present in 2024 test set) ---\n")
        fout.write(f"Accuracy : {oa:.4f}\nF1 macro : {f1:.4f}\nKappa    : {kappa:.4f}\n\n")
        fout.write(classification_report(y_test, y_pred_for_report,
                                          target_names=[class_names[i] for i in label_set_for_report],
                                          labels=label_set_for_report, zero_division=0))

    joblib.dump(clf, config.CHECKPOINTS_DIR / "baseline" / f"{clf_name}_{tag}.pkl")

    result = {
        "best_params": best_params, "accuracy": round(oa, 4), "f1_macro": round(f1, 4),
        "kappa": round(kappa, 4), "per_class": per_class, "train_time_sec": round(train_t, 3),
        "inference_time_sec": round(inf_t, 4), "samples_per_sec": round(len(y_test) / max(inf_t, 1e-6), 1),
    }
    if masked_metrics is not None:
        result["accuracy_raw"], result["f1_macro_raw"], result["kappa_raw"] = (
            raw_metrics["accuracy"], raw_metrics["f1_macro"], raw_metrics["kappa"]
        )
        result["num_classes_present_in_test"] = int(len(present_idx))
    return result

def print_summary(all_results: dict) -> None:
    try:
        from tabulate import tabulate
    except ImportError:
        return
    rows = []
    for key, res in all_results.items():
        for clf, m in res["classifiers"].items():
            rows.append([key, clf, f"{m['accuracy']:.4f}", f"{m['f1_macro']:.4f}", f"{m['kappa']:.4f}"])
    print(f"\n{'='*72}\n📋 RESULTS SUMMARY\n" + tabulate(rows, headers=["Model+Mode","Classifier","Acc","F1-Mac","Kappa"], tablefmt="grid"))
    if rows:
        best = max(rows, key=lambda r: float(r[2]))
        print(f"\n🏆 Best: {best[0]} + {best[1]} → Acc={best[2]}  F1={best[3]}")

# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None,
                        help="Foundation model IDs to evaluate (auto-detects if not specified)")
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()
    
    print("=" * 65 + f"\n🚀 Step 2: Baseline Experiments\n" + "=" * 65)

    if args.models:
        models_to_run = args.models
    else:
        models_to_run = []
        for f in config.EMBEDDINGS_DIR.glob("*_X.npy"):
            model_id = f.stem.replace("_X", "")
            if not model_id.endswith("_train") and not model_id.endswith("_test"):
                models_to_run.append(model_id)
        if not models_to_run:
            log.error("\n❌ No embeddings found! Run 01_generate_embeddings_v3.py first.")
            sys.exit(1)
        log.info(f"  Auto-detected models: {models_to_run}")

    all_results: dict = {}
    for model_id in models_to_run:
        X_train, X_test, y_train, y_test, class_names = load_embeddings(model_id)

        # ── 8-class training filter ──────────────────────────────────────────
        # When FILTER_TO_PRESENT_CLASSES=True, drop the 4 classes that never
        # appear in the 2024 test set (Barley/Fallow/Grass_mixtures/Sunflower)
        # and remap the remaining 8 labels to a contiguous 0..7 range.
        # This gives the classifier a correctly-targeted 8-way problem rather
        # than a 12-way problem where 4 classes can never be evaluated.
        run_key = model_id
        if config.FILTER_TO_PRESENT_CLASSES:
            present = np.array(sorted(config.PRESENT_CLASS_INDICES))  # [0,2,3,4,7,8,9,11]
            old_to_new = {int(old): new for new, old in enumerate(present)}

            train_mask = np.isin(y_train, present)
            X_train = X_train[train_mask]
            y_train = np.array([old_to_new[lbl] for lbl in y_train[train_mask]])

            test_valid = np.isin(y_test, present)
            X_test = X_test[test_valid]
            y_test = np.array([old_to_new[lbl] for lbl in y_test[test_valid]])

            class_names = [class_names[i] for i in present]
            run_key = f"{model_id}_8cls"
            log.info(
                f"  [8-class filter] {model_id}: "
                f"train {sum(train_mask)} → {len(X_train)} | "
                f"test {sum(test_valid)} | classes={class_names}"
            )
        # ────────────────────────────────────────────────────────────────────

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_train)
        X_te_sc = scaler.transform(X_test)

        # Valid split
        X_tr2, X_val, y_tr2, y_val = train_test_split(X_tr_sc, y_train, test_size=0.1, random_state=config.RANDOM_SEED, stratify=y_train)

        results = {
            "model_id": run_key, "embedding_dim": int(X_train.shape[1]),
            "num_train": int(X_train.shape[0]), "num_test": int(X_test.shape[0]),
            "num_classes": len(class_names), "class_names": class_names, "classifiers": {},
        }

        # Sklearn models
        for clf_name, clf_cfg in config.BASELINES.items():
            try:
                results["classifiers"][clf_name] = run_sklearn_classifier(
                    clf_name, clf_cfg, X_tr_sc, X_te_sc, y_train, y_test, class_names, run_key, X_val, y_val
                )
            except Exception as e:
                log.error(f"  ❌ {clf_name} failed: {e}")

        # PyTorch MLP
        log.info(f"\n  🔧 Training CropMLP [PyTorch] ...")
        try:
            t0 = time.time()
            y_pred_mlp, mlp_hist = train_torch_mlp(X_tr_sc, y_train, X_te_sc, y_test, len(class_names), run_key)
            mlp_t = time.time() - t0

            present_idx_m = present_classes(y_test)
            y_pred_raw_m  = mlp_hist["y_pred_raw"]
            raw_m, masked_m = compute_metric_pair(y_test, y_pred_raw_m, y_pred_mlp, present_idx_m, len(class_names))

            if config.MASK_ABSENT_TEST_CLASSES:
                log.info(f"  [CropMLP][raw, 12-class]   Accuracy={raw_m['accuracy']:.4f}  F1={raw_m['f1_macro']:.4f}  Kappa={raw_m['kappa']:.4f}")
                log.info(f"  [CropMLP][masked, {len(present_idx_m)}-class] Accuracy={masked_m['accuracy']:.4f}  F1={masked_m['f1_macro']:.4f}  Kappa={masked_m['kappa']:.4f}")
                oa_m, f1_m, kappa_m = masked_m["accuracy"], masked_m["f1_macro"], masked_m["kappa"]
                report_labels, report_names = present_idx_m, [class_names[i] for i in present_idx_m]
            else:
                log.info(f"  [CropMLP] Accuracy={raw_m['accuracy']:.4f}  F1={raw_m['f1_macro']:.4f}  Kappa={raw_m['kappa']:.4f}")
                oa_m, f1_m, kappa_m = raw_m["accuracy"], raw_m["f1_macro"], raw_m["kappa"]
                report_labels, report_names = range(len(class_names)), class_names

            report_m = classification_report(y_test, y_pred_mlp, target_names=report_names, labels=report_labels, output_dict=True, zero_division=0)
            per_class_m = {n: {"f1": round(report_m[n]["f1-score"], 4), "support": int(report_m[n]["support"])} for n in report_names if n in report_m}
            # Confusion matrix uses raw (unmasked) predictions — see same note in run_sklearn_classifier.
            save_confusion_matrix(y_test, y_pred_raw_m, class_names, f"CropMLP ({model_id}_grid)", config.PLOTS_DIR / f"cm_{model_id}_grid_CropMLP.png")

            results["classifiers"]["CropMLP_PyTorch"] = {
                "accuracy": round(oa_m, 4), "f1_macro": round(f1_m, 4), "kappa": round(kappa_m, 4),
                "per_class": per_class_m, "train_time_sec": round(mlp_t, 2), "epochs_run": mlp_hist["total_epochs_run"],
                "accuracy_raw": raw_m["accuracy"], "f1_macro_raw": raw_m["f1_macro"], "kappa_raw": raw_m["kappa"],
                "num_classes_present_in_test": int(len(present_idx_m)),
            }
        except Exception as e:
            log.error(f"  ❌ CropMLP failed: {e}")



        all_results[run_key] = results

    result_path = config.RESULTS_JSON_DIR / f"baseline_results_grid.json"
    with open(result_path, "w") as f:
        json.dump({"experiment": "Method 3.1", "results": all_results}, f, indent=2)
    
    print_summary(all_results)

if __name__ == "__main__":
    main()