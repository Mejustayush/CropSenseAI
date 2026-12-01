#!/usr/bin/env python3
"""
02_run_baselines_v2.py
───────────────────────
Method 3.1: Frozen feature extractor → classifiers.

────────────────────────────────────────────────────────────────────────────
APPROACH (v2)
────────────────────────────────────────────────────────────────────────────
Pipeline stage: takes the per-patch embeddings produced by
01_generate_embeddings_v2.py (mask-aware pooled FM features) and evaluates
them as frozen features under four linear/shallow probes — LogisticRegression
and KNN (sklearn), XGBoost, and a small custom CropMLP (PyTorch:
Linear → BatchNorm1d → ReLU → Dropout → Linear) — train on 2020-2023,
test on 2024. Final test-set evaluation logic for every classifier is
unchanged from v1; what v2 adds is purely diagnostic per-"epoch" logging
so training behavior is visible instead of only the final metric:
  - LogisticRegression: warm-start iteration loop, val acc/F1/kappa each "epoch".
  - XGBoost: per-boosting-round val acc/F1/kappa (in addition to existing mlogloss).
  - KNN: has no training/epochs at all (it's a lazy, instance-based model) — instead
    we log a k-sweep (acc/F1/kappa vs. k) as the closest meaningful analogue, and
    say so explicitly in the logs so this isn't mistaken for a missing feature.
  - CropMLP: epoch metrics now also PRINT to console (previously only written to
    CSV — the config value controlling this existed but was never wired up).
Other v2 changes:
  ★ CropMLP epoch budget cut from 300 → config.TRAIN_CONFIG["epochs"] (now 100 by default).
  ★ Best checkpoint saved at highest val_f1 (not val_acc).
  ★ Early stopping on val_f1.
  ★ Per-class report in confusion matrix.
  ★ Mode-aware (auto-detects if input_dim is 768 or 3072).

Usage:
    python scripts/02_run_baselines_v2.py
    python scripts/02_run_baselines_v2.py --models prithvi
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
import config_v2 as config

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
    test_preds = []
    with torch.no_grad():
        for Xb, _ in te_loader:
            test_preds.append(model(Xb.to(device)).argmax(1).cpu().numpy())
    
    return np.concatenate(test_preds), {
        "best_val_f1":     round(best_val_f1, 4),
        "best_checkpoint": str(best_path),
        "total_epochs_run": len(epoch_rows),
        "epoch_csv":       str(csv_path),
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
            log.error(f"❌ Missing {p.name}. Run 01_generate_embeddings_v2.py first.")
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
        # ★ NEW: log val acc/F1/kappa every boosting round, not just mlogloss.
        extra_rows = []
        try:
            class _ExtraMetricsCallback(module.callback.TrainingCallback):
                def __init__(self, X_val, y_val):
                    self.X_val = X_val
                    self.y_val = y_val

                def after_iteration(self, model, epoch, evals_log):
                    preds = model.predict(module.DMatrix(self.X_val))
                    preds = np.asarray(preds)
                    if preds.ndim > 1:
                        preds = preds.argmax(axis=1)
                    extra_rows.append({
                        "epoch": epoch + 1,
                        "val_acc": round(accuracy_score(self.y_val, preds), 4),
                        "val_f1_macro": round(f1_score(self.y_val, preds, average="macro", zero_division=0), 4),
                        "val_kappa": round(cohen_kappa_score(self.y_val, preds), 4),
                    })
                    return False

            clf.set_params(callbacks=[_ExtraMetricsCallback(X_val_sc, y_val)])
        except Exception as e:
            log.warning(f"     Could not attach per-round metrics callback to XGBoost "
                        f"(installed xgboost version may not support it): {e}")

        clf.fit(
            X_train_sc, y_train, sample_weight=sw,
            eval_set=[(X_train_sc, y_train), (X_val_sc, y_val)], verbose=0,
        )
        er = clf.evals_result()
        df_lc = pd.DataFrame({
            "epoch":    range(1, len(er["validation_0"]["mlogloss"]) + 1),
            "tr_loss":  er["validation_0"]["mlogloss"],
            "val_loss": er["validation_1"]["mlogloss"],
        })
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
    y_pred  = clf.predict(X_test_sc)
    inf_t   = time.time() - t_inf

    oa    = accuracy_score(y_test, y_pred)
    f1    = f1_score(y_test, y_pred, average="macro", zero_division=0)
    kappa = cohen_kappa_score(y_test, y_pred)
    log.info(f"     Accuracy={oa:.4f}  F1={f1:.4f}  Kappa={kappa:.4f}")

    report = classification_report(
        y_test, y_pred, target_names=class_names,
        labels=range(len(class_names)), output_dict=True, zero_division=0,
    )
    per_class = {
        n: {"f1": round(report[n]["f1-score"], 4), "precision": round(report[n]["precision"], 4),
            "recall": round(report[n]["recall"], 4), "support": int(report[n]["support"])}
        for n in class_names if n in report
    }

    save_confusion_matrix(y_test, y_pred, class_names, f"{clf_name} ({tag})", config.PLOTS_DIR / f"cm_{tag}_{clf_name}.png")

    with open(config.EPOCH_LOGS_DIR / f"{tag}_{clf_name}_report.txt", "w") as fout:
        fout.write(f"=== {clf_name} | model={model_id} ===\nParams: {best_params}\n\n")
        fout.write(f"Accuracy : {oa:.4f}\nF1 macro : {f1:.4f}\nKappa    : {kappa:.4f}\n\n")
        fout.write(classification_report(y_test, y_pred, target_names=class_names, labels=range(len(class_names)), zero_division=0))

    joblib.dump(clf, config.CHECKPOINTS_DIR / "baseline" / f"{clf_name}_{tag}.pkl")

    return {
        "best_params": best_params, "accuracy": round(oa, 4), "f1_macro": round(f1, 4),
        "kappa": round(kappa, 4), "per_class": per_class, "train_time_sec": round(train_t, 3),
        "inference_time_sec": round(inf_t, 4), "samples_per_sec": round(len(y_test) / max(inf_t, 1e-6), 1),
    }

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
            log.error("\n❌ No embeddings found! Run 01_generate_embeddings_v2.py first.")
            sys.exit(1)
        log.info(f"  Auto-detected models: {models_to_run}")

    all_results: dict = {}
    for model_id in models_to_run:
        X_train, X_test, y_train, y_test, class_names = load_embeddings(model_id)
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_train)
        X_te_sc = scaler.transform(X_test)
        
        # Valid split
        X_tr2, X_val, y_tr2, y_val = train_test_split(X_tr_sc, y_train, test_size=0.1, random_state=config.RANDOM_SEED, stratify=y_train)

        results = {
            "model_id": model_id, "embedding_dim": int(X_train.shape[1]),
            "num_train": int(X_train.shape[0]), "num_test": int(X_test.shape[0]),
            "num_classes": len(class_names), "class_names": class_names, "classifiers": {},
        }

        # Sklearn models
        for clf_name, clf_cfg in config.BASELINES.items():
            try:
                results["classifiers"][clf_name] = run_sklearn_classifier(
                    clf_name, clf_cfg, X_tr_sc, X_te_sc, y_train, y_test, class_names, model_id, X_val, y_val
                )
            except Exception as e:
                log.error(f"  ❌ {clf_name} failed: {e}")

        # PyTorch MLP
        log.info(f"\n  🔧 Training CropMLP [PyTorch] ...")
        try:
            t0 = time.time()
            y_pred_mlp, mlp_hist = train_torch_mlp(X_tr_sc, y_train, X_te_sc, y_test, len(class_names), model_id)
            mlp_t = time.time() - t0

            oa_m, f1_m, kappa_m = accuracy_score(y_test, y_pred_mlp), f1_score(y_test, y_pred_mlp, average="macro", zero_division=0), cohen_kappa_score(y_test, y_pred_mlp)
            log.info(f"  [CropMLP] Accuracy={oa_m:.4f}  F1={f1_m:.4f}  Kappa={kappa_m:.4f}")

            report_m = classification_report(y_test, y_pred_mlp, target_names=class_names, labels=range(len(class_names)), output_dict=True, zero_division=0)
            per_class_m = {n: {"f1": round(report_m[n]["f1-score"], 4), "support": int(report_m[n]["support"])} for n in class_names if n in report_m}
            save_confusion_matrix(y_test, y_pred_mlp, class_names, f"CropMLP ({model_id}_grid)", config.PLOTS_DIR / f"cm_{model_id}_grid_CropMLP.png")

            results["classifiers"]["CropMLP_PyTorch"] = {
                "accuracy": round(oa_m, 4), "f1_macro": round(f1_m, 4), "kappa": round(kappa_m, 4),
                "per_class": per_class_m, "train_time_sec": round(mlp_t, 2), "epochs_run": mlp_hist["total_epochs_run"]
            }
        except Exception as e:
            log.error(f"  ❌ CropMLP failed: {e}")

        all_results[f"{model_id}"] = results

    result_path = config.RESULTS_JSON_DIR / f"baseline_results_grid.json"
    with open(result_path, "w") as f:
        json.dump({"experiment": "Method 3.1", "results": all_results}, f, indent=2)
    
    print_summary(all_results)

if __name__ == "__main__":
    main()