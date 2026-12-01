#!/usr/bin/env python3
"""
02_run_baselines_v4.py
-----------------------
Method 1: Frozen FM embeddings -> shallow classifiers.
Produces Table 2 metrics for the paper.

v4 changes over v3:
  - EVAL_ON_TRAIN_SPLIT (from config): if True, also evaluates each classifier
    on an 80/20 split within the 2020-2023 training data. This "internal" split
    shows the embeddings are discriminative (expected 60-90%+ accuracy) and
    separates the temporal-shift problem from the "does the pipeline work" question.
  - Results JSON keyed as {model}_internal and {model}_2024 so they're easy to
    compare in one place.
  - Single summary table at the end covers both splits side by side.
  - config_v4 import; all v3 logic carried forward.

Usage:
    python 02_run_baselines_v4.py
    python 02_run_baselines_v4.py --models prithvi
    python 02_run_baselines_v4.py --models prithvi --skip-mlp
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

from sklearn.model_selection import (
    train_test_split, RandomizedSearchCV, GroupShuffleSplit,
)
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

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

# ── Logging ────────────────────────────────────────────────────────────────────
import logging
os.makedirs(config.LOGS_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "02_baselines_v4.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)
TC  = config.TRAIN_CONFIG


# ── XGBoost callback (module-level for pickling) ───────────────────────────────
try:
    import xgboost as xgb

    class _XGBMetricsCallback(xgb.callback.TrainingCallback):
        """Per-round val acc/F1/kappa. Module-level so joblib.dump can pickle it."""
        def __init__(self, X_val, y_val):
            self.X_val, self.y_val = X_val, y_val
            self.rows: list[dict] = []

        def after_iteration(self, model, epoch, evals_log):
            preds = np.asarray(model.predict(xgb.DMatrix(self.X_val)))
            if preds.ndim > 1:
                preds = preds.argmax(axis=1)
            self.rows.append({
                "epoch":        epoch + 1,
                "val_acc":      round(accuracy_score(self.y_val, preds), 4),
                "val_f1_macro": round(f1_score(self.y_val, preds, average="macro",
                                               zero_division=0), 4),
                "val_kappa":    round(cohen_kappa_score(self.y_val, preds), 4),
            })
            return False

except ImportError:
    xgb = None
    _XGBMetricsCallback = None


# ── Masking helpers (12-class vs 8-class test set) ────────────────────────────

def present_classes(y_test: np.ndarray) -> np.ndarray:
    return np.unique(y_test)


def masked_argmax_predict(proba: np.ndarray, clf_classes: np.ndarray,
                           present_idx: np.ndarray) -> np.ndarray:
    masked = proba.copy()
    masked[:, ~np.isin(clf_classes, present_idx)] = -np.inf
    return clf_classes[masked.argmax(axis=1)]


def compute_metrics(y_true, y_pred, labels=None) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro",
                                   labels=labels, zero_division=0), 4),
        "kappa":    round(cohen_kappa_score(y_true, y_pred), 4),
    }


# ── CropMLP ───────────────────────────────────────────────────────────────────

class CropMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_torch_mlp(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
    num_classes: int, tag: str,
) -> tuple[np.ndarray, dict]:
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_train.shape[1]
    epochs    = TC["epochs"]
    patience  = TC["early_stop_patience"]

    log.info(f"  [CropMLP] {tag} | device={device} | dim={input_dim} | classes={num_classes}")

    cls_w  = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    w_t    = torch.tensor(cls_w, dtype=torch.float32, device=device)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1,
        random_state=config.RANDOM_SEED, stratify=y_train,
    )

    def loader(X, y, shuffle=True):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=TC["batch_size"], shuffle=shuffle)

    tr_ld = loader(X_tr,    y_tr,    shuffle=True)
    va_ld = loader(X_val,   y_val,   shuffle=False)
    te_ld = loader(X_test,  y_test,  shuffle=False)

    model  = CropMLP(input_dim, TC["hidden_dim"], num_classes, TC["dropout"]).to(device)
    crit   = nn.CrossEntropyLoss(weight=w_t)
    optim  = torch.optim.AdamW(model.parameters(), lr=TC["lr"], weight_decay=TC["weight_decay"])
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    best_f1, best_state, no_imp, rows = -1.0, None, 0, []
    ckpt_dir  = config.CHECKPOINTS_DIR / "baseline"
    best_path = ckpt_dir / f"CropMLP_{tag}_best.pt"

    for ep in range(1, epochs + 1):
        model.train()
        for Xb, yb in tr_ld:
            Xb, yb = Xb.to(device), yb.to(device)
            optim.zero_grad()
            crit(model(Xb), yb).backward()
            optim.step()
        sched.step()

        model.eval()
        val_p, val_t = [], []
        with torch.no_grad():
            for Xb, yb in va_ld:
                val_p.append(model(Xb.to(device)).argmax(1).cpu().numpy())
                val_t.append(yb.numpy())
        val_p = np.concatenate(val_p)
        val_t = np.concatenate(val_t)
        val_f1  = f1_score(val_t, val_p, average="macro", zero_division=0)
        val_acc = accuracy_score(val_t, val_p)
        rows.append({"epoch": ep, "val_acc": round(val_acc, 4), "val_f1": round(val_f1, 4),
                     "val_kappa": round(cohen_kappa_score(val_t, val_p), 4)})

        if ep % TC["log_every_n_epochs"] == 0 or ep == 1:
            log.info(f"    [CropMLP][{tag}] ep {ep:03d} | val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, best_state, no_imp = val_f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
            torch.save({"epoch": ep, "state_dict": best_state, "val_f1": best_f1}, best_path)
        else:
            no_imp += 1
        if no_imp >= patience:
            log.info(f"  Early stop at epoch {ep}")
            break

    csv_path = config.EPOCH_LOGS_DIR / f"epoch_log_{tag}_CropMLP.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Plot learning curve
    df_ep = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(df_ep["epoch"], df_ep["val_acc"])
    axes[0].set(title=f"Val Acc [{tag}]", xlabel="Epoch", ylim=(0, 1)); axes[0].grid(True)
    axes[1].plot(df_ep["epoch"], df_ep["val_f1"])
    axes[1].set(title=f"Val F1 [{tag}]", xlabel="Epoch", ylim=(0, 1)); axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(config.PLOTS_DIR / f"lc_{tag}_CropMLP.png", dpi=150)
    plt.close()

    # Test inference
    model.load_state_dict(best_state)
    model.eval()
    logits = []
    with torch.no_grad():
        for Xb, _ in te_ld:
            logits.append(model(Xb.to(device)).cpu().numpy())
    logits = np.concatenate(logits)
    y_pred = logits.argmax(axis=1)

    return y_pred, {"best_val_f1": round(best_f1, 4), "epochs_run": len(rows),
                    "logits": logits}


# ── Epoch-wise diagnostic for LogReg ──────────────────────────────────────────

def logreg_training_curve(X_tr, y_tr, X_val, y_val, base_params, best_params, tag, n=50):
    from sklearn.linear_model import LogisticRegression
    params = {**base_params, **best_params}
    params.pop("max_iter", None)
    clf = LogisticRegression(max_iter=1, warm_start=True, **params)
    rows = []
    for ep in range(1, n + 1):
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_val)
        rows.append({"epoch": ep,
                     "val_acc":      round(accuracy_score(y_val, pred), 4),
                     "val_f1_macro": round(f1_score(y_val, pred, average="macro", zero_division=0), 4)})
    csv = config.EPOCH_LOGS_DIR / f"epoch_log_{tag}_LogisticRegression.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)


# ── KNN k-sweep ────────────────────────────────────────────────────────────────

def knn_k_sweep(X_tr, y_tr, X_val, y_val, tag, ks=(1, 3, 5, 10, 15, 20, 25, 30)):
    from sklearn.neighbors import KNeighborsClassifier
    rows = []
    for k in ks:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)
        knn.fit(X_tr, y_tr)
        pred = knn.predict(X_val)
        rows.append({"k": k,
                     "val_acc":      round(accuracy_score(y_val, pred), 4),
                     "val_f1_macro": round(f1_score(y_val, pred, average="macro", zero_division=0), 4)})
    csv = config.EPOCH_LOGS_DIR / f"k_sweep_{tag}_KNN.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)


# ── Load embeddings ────────────────────────────────────────────────────────────

def load_embeddings(model_id: str):
    """Load one model's embeddings.

    v4.2 (2026-08-03) moved the store to one subdirectory per model, with the label
    vector written per model as `{model}_train_labels_y.npy`. This function still
    assumed the pre-v4.2 flat layout with a single shared `train_labels_y.npy`, so
    it could not find anything in the current store - it exited with
    "Missing terramind_train_X.npy" even though the file was present. Fixed
    2026-08-10. The flat layout is still accepted as a fallback so older stores and
    the local checkout keep working.
    """
    emb = config.EMBEDDINGS_DIR
    d = config.get_model_emb_dir(model_id)
    paths = {
        "x_tr": d / f"{model_id}_train_X.npy",
        "x_te": d / f"{model_id}_test_X.npy",
        "y_tr": d / f"{model_id}_train_labels_y.npy",
        "y_te": d / f"{model_id}_test_labels_y.npy",
        "names": emb / "class_names.json",
    }
    if not paths["x_tr"].exists():
        log.info(f"{model_id}: no per-model directory, falling back to the flat layout")
        paths = {
            "x_tr": emb / f"{model_id}_train_X.npy",
            "x_te": emb / f"{model_id}_test_X.npy",
            "y_tr": emb / "train_labels_y.npy",
            "y_te": emb / "test_labels_y.npy",
            "names": emb / "class_names.json",
        }
    for key, p in paths.items():
        if not p.exists():
            log.error(f"Missing {p.name} - run scripts/01_generate_embeddings_v5.py first")
            sys.exit(1)
    X_tr = np.load(paths["x_tr"])
    X_te = np.load(paths["x_te"])
    y_tr = np.load(paths["y_tr"])
    y_te = np.load(paths["y_te"])
    with open(paths["names"]) as f:
        names = json.load(f)
    return X_tr[:len(y_tr)], X_te[:len(y_te)], y_tr, y_te, names


def save_cm(y_true, y_pred, names, title, path):
    cm      = confusion_matrix(y_true, y_pred)
    support = cm.sum(axis=1)
    labels  = [f"{n}\n(n={s})" for n, s in zip(names, support)]
    fig, ax = plt.subplots(figsize=(max(8, len(names)), max(6, len(names))))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(title=title, ylabel="True", xlabel="Predicted")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ── Single classifier runner ──────────────────────────────────────────────────

def run_sklearn_clf(clf_name, clf_cfg, X_tr_sc, X_te_sc, y_tr, y_te,
                    class_names, tag, X_val_sc, y_val) -> dict:
    log.info(f"\n  Training {clf_name}...")
    module     = importlib.import_module(clf_cfg["module"])
    clf        = getattr(module, clf_cfg["class"])(**clf_cfg.get("params", {}))
    sw         = compute_sample_weight("balanced", y=y_tr)
    t0         = time.time()
    best_params = clf_cfg.get("params", {})

    if "param_dist" in clf_cfg:
        scorer = make_scorer(f1_score, average="macro", zero_division=0)
        search = RandomizedSearchCV(
            clf, clf_cfg["param_dist"], n_iter=10, scoring=scorer, cv=3,
            verbose=0, random_state=config.RANDOM_SEED, n_jobs=-1,
        )
        fit_kwargs = {"sample_weight": sw} if clf_name == "XGBoost" else {}
        search.fit(X_tr_sc, y_tr, **fit_kwargs)
        clf, best_params = search.best_estimator_, search.best_params_

    if clf_name == "XGBoost" and _XGBMetricsCallback is not None:
        cb = _XGBMetricsCallback(X_val_sc, y_val)
        try:
            clf.set_params(callbacks=[cb])
        except Exception:
            cb = None
        clf.fit(X_tr_sc, y_tr, sample_weight=sw,
                eval_set=[(X_tr_sc, y_tr), (X_val_sc, y_val)], verbose=0)
        clf.set_params(callbacks=None)   # strip callback before pickling

        er = clf.evals_result()
        df_lc = pd.DataFrame({
            "epoch":    range(1, len(er["validation_0"]["mlogloss"]) + 1),
            "tr_loss":  er["validation_0"]["mlogloss"],
            "val_loss": er["validation_1"]["mlogloss"],
        })
        if cb and cb.rows:
            df_lc = df_lc.merge(pd.DataFrame(cb.rows), on="epoch", how="left")
        df_lc.to_csv(config.EPOCH_LOGS_DIR / f"epoch_log_{tag}_{clf_name}.csv", index=False)

    elif clf_name == "LogisticRegression":
        logreg_training_curve(X_tr_sc, y_tr, X_val_sc, y_val,
                              base_params=clf_cfg.get("params", {}),
                              best_params=best_params, tag=tag)
    elif clf_name == "KNN_k20":
        knn_k_sweep(X_tr_sc, y_tr, X_val_sc, y_val, tag)
    elif "param_dist" not in clf_cfg:
        clf.fit(X_tr_sc, y_tr)

    train_t = time.time() - t0
    t_inf   = time.time()
    y_pred  = clf.predict(X_te_sc)
    inf_t   = time.time() - t_inf

    # Masked metrics (suppress absent classes before scoring)
    present_idx        = present_classes(y_te)
    y_for_report       = y_pred
    labels_for_report  = np.arange(len(class_names))
    masked_m           = None

    if config.MASK_ABSENT_TEST_CLASSES and hasattr(clf, "predict_proba"):
        try:
            proba      = clf.predict_proba(X_te_sc)
            y_masked   = masked_argmax_predict(proba, clf.classes_, present_idx)
            raw_m      = compute_metrics(y_te, y_pred)
            masked_m   = compute_metrics(y_te, y_masked, labels=present_idx)
            log.info(f"     raw    : Acc={raw_m['accuracy']:.4f} F1={raw_m['f1_macro']:.4f} "
                     f"Kappa={raw_m['kappa']:.4f}")
            log.info(f"     masked : Acc={masked_m['accuracy']:.4f} F1={masked_m['f1_macro']:.4f} "
                     f"Kappa={masked_m['kappa']:.4f}")
            y_for_report      = y_masked
            labels_for_report = present_idx
        except Exception as e:
            log.warning(f"Masked metrics failed ({e}); using raw")

    m = compute_metrics(y_te, y_for_report, labels=labels_for_report)
    if masked_m is None:
        log.info(f"     Acc={m['accuracy']:.4f} F1={m['f1_macro']:.4f} Kappa={m['kappa']:.4f}")

    report = classification_report(
        y_te, y_for_report,
        target_names=[class_names[i] for i in labels_for_report],
        labels=labels_for_report, output_dict=True, zero_division=0,
    )
    per_class = {
        class_names[i]: {
            "f1":        round(report.get(class_names[i], {}).get("f1-score", 0.0), 4),
            "precision": round(report.get(class_names[i], {}).get("precision", 0.0), 4),
            "recall":    round(report.get(class_names[i], {}).get("recall", 0.0), 4),
            "support":   int(report.get(class_names[i], {}).get("support", 0)),
        }
        for i in labels_for_report
    }

    save_cm(y_te, y_pred, class_names,
            f"{clf_name} ({tag})",
            config.PLOTS_DIR / "confusion_matrices" / f"cm_{tag}_{clf_name}.png")

    joblib.dump(clf, config.CHECKPOINTS_DIR / "baseline" / f"{clf_name}_{tag}.pkl")

    result = {**m, "best_params": best_params, "per_class": per_class,
              "train_time_sec": round(train_t, 3),
              "inference_time_sec": round(inf_t, 4),
              "samples_per_sec": round(len(y_te) / max(inf_t, 1e-9), 1)}
    if masked_m:
        result["masked_metrics"] = masked_m
    return result


# ── Summary printer ────────────────────────────────────────────────────────────

def print_summary(all_results: dict) -> None:
    rows = []
    for split_key, data in all_results.items():
        for clf, m in data["classifiers"].items():
            rows.append([split_key, clf,
                         f"{m['accuracy']:.4f}", f"{m['f1_macro']:.4f}", f"{m['kappa']:.4f}"])
    if not rows:
        return
    header = f"\n{'='*80}\nRESULTS SUMMARY\n{'='*80}"
    print(header)
    try:
        from tabulate import tabulate
        print(tabulate(rows, headers=["Split", "Classifier", "Acc", "F1-Macro", "Kappa"],
                       tablefmt="grid"))
    except ImportError:
        for r in rows:
            print("  " + " | ".join(r))
    best = max(rows, key=lambda r: float(r[2]))
    print(f"\nBest: {best[0]} + {best[1]} -> Acc={best[2]} F1={best[3]} Kappa={best[4]}\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run baselines on FM embeddings (v4)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="FM IDs to evaluate (auto-detects from embeddings/)")
    parser.add_argument("--skip-mlp", action="store_true",
                        help="Skip CropMLP (faster iteration without GPU)")
    args = parser.parse_args()

    config.set_seed()
    t_start = time.time()

    print("=" * 65)
    print("Step 2: Baseline Experiments (v4)")
    print("=" * 65)

    if args.models:
        models_to_run = args.models
    else:
        models_to_run = []
        # Per-model subdirectories (v4.2 layout), then the flat layout.
        for f in config.EMBEDDINGS_DIR.glob("*/*_train_X.npy"):
            models_to_run.append(f.stem.replace("_train_X", ""))
        for f in config.EMBEDDINGS_DIR.glob("*_train_X.npy"):
            model_id = f.stem.replace("_train_X", "")
            if model_id not in models_to_run:
                models_to_run.append(model_id)
        if not models_to_run:
            log.error("No embeddings found! Run scripts/01_generate_embeddings_v5.py first.")
            sys.exit(1)
        log.info(f"Auto-detected models: {models_to_run}")

    all_results: dict = {}

    # ── Field ids for the grouped internal split ──────────────────────────────
    # metadata_centroid_ids.npy is written by 12c_extract_centroid_metadata.py in
    # the same row order as the embeddings: train rows first, then test rows.
    centroid_ids_all = None
    _cpath = config.EMBEDDINGS_DIR / "metadata_centroid_ids.npy"
    if _cpath.exists():
        centroid_ids_all = np.load(_cpath)
        log.info(f"Loaded field ids for grouped CV: {len(centroid_ids_all)} rows, "
                 f"{len(np.unique(centroid_ids_all))} distinct fields")
    else:
        log.warning(f"{_cpath.name} not found - the internal split will fall back to a "
                    f"random split, which LEAKS across fields. Run "
                    f"12c_extract_centroid_metadata.py.")

    for model_id in models_to_run:
        X_train_raw, X_test, y_train_raw, y_test, class_names = load_embeddings(model_id)

        groups_raw = None
        if centroid_ids_all is not None and len(centroid_ids_all) >= len(y_train_raw):
            groups_raw = centroid_ids_all[:len(y_train_raw)]

        # ── 8-class filter ──────────────────────────────────────────────────
        if config.FILTER_TO_PRESENT_CLASSES:
            present = np.array(sorted(config.PRESENT_CLASS_INDICES))
            old2new = {int(o): n for n, o in enumerate(present)}

            tr_mask = np.isin(y_train_raw, present)
            X_train_f = X_train_raw[tr_mask]
            y_train_f = np.array([old2new[l] for l in y_train_raw[tr_mask]])
            groups_f = groups_raw[tr_mask] if groups_raw is not None else None

            te_valid  = np.isin(y_test, present)
            X_test_f  = X_test[te_valid]
            y_test_f  = np.array([old2new[l] for l in y_test[te_valid]])

            cls_names_f = [class_names[i] for i in present]
            run_key     = f"{model_id}_8cls"
            log.info(f"8-class filter: train {sum(tr_mask)}->{len(X_train_f)} | "
                     f"test {sum(te_valid)} | classes={cls_names_f}")
        else:
            X_train_f, y_train_f = X_train_raw, y_train_raw
            X_test_f,  y_test_f  = X_test, y_test
            cls_names_f = class_names
            run_key     = model_id
            groups_f    = groups_raw

        n_classes = len(cls_names_f)

        # ── Common setup ─────────────────────────────────────────────────────
        scaler   = StandardScaler()
        X_tr_sc  = scaler.fit_transform(X_train_f)
        X_te_sc  = scaler.transform(X_test_f)
        X_tr2, X_val, y_tr2, y_val = train_test_split(
            X_tr_sc, y_train_f, test_size=0.1,
            random_state=config.RANDOM_SEED, stratify=y_train_f,
        )

        def _run_all_clfs(X_tr_s, X_te_s, y_tr, y_te, cn, key, Xv, yv) -> dict:
            res = {
                "model_id": key, "embedding_dim": int(X_tr_s.shape[1]),
                "num_train": int(len(y_tr)), "num_test": int(len(y_te)),
                "num_classes": len(cn), "class_names": cn, "classifiers": {},
            }
            for clf_name, clf_cfg in config.BASELINES.items():
                try:
                    res["classifiers"][clf_name] = run_sklearn_clf(
                        clf_name, clf_cfg, X_tr_s, X_te_s, y_tr, y_te, cn, key, Xv, yv)
                except Exception as e:
                    log.error(f"  {clf_name} failed: {e}")

            if not args.skip_mlp:
                log.info(f"\n  Training CropMLP...")
                try:
                    t0 = time.time()
                    y_pred_mlp, mlp_info = train_torch_mlp(X_tr_s, y_tr, X_te_s, y_te,
                                                            n_classes, key)
                    present_idx = present_classes(y_te)
                    logits = mlp_info["logits"]
                    masked_l = logits.copy()
                    absent   = np.setdiff1d(np.arange(n_classes), present_idx)
                    masked_l[:, absent] = -np.inf
                    y_masked = masked_l.argmax(axis=1)

                    m_raw    = compute_metrics(y_te, y_pred_mlp)
                    m_masked = compute_metrics(y_te, y_masked, labels=present_idx)
                    log.info(f"  [CropMLP] raw: Acc={m_raw['accuracy']:.4f} F1={m_raw['f1_macro']:.4f}")
                    log.info(f"  [CropMLP] masked: Acc={m_masked['accuracy']:.4f} "
                             f"F1={m_masked['f1_macro']:.4f}")

                    save_cm(y_te, y_pred_mlp, cn, f"CropMLP ({key})",
                            config.PLOTS_DIR / "confusion_matrices" / f"cm_{key}_CropMLP.png")

                    res["classifiers"]["CropMLP"] = {
                        **m_masked, "best_val_f1": mlp_info["best_val_f1"],
                        "epochs_run": mlp_info["epochs_run"],
                        "train_time_sec": round(time.time() - t0, 2),
                        "raw_metrics": m_raw,
                    }
                except Exception as e:
                    log.error(f"  CropMLP failed: {e}")
            return res

        # ── Evaluation on 2024 test set ───────────────────────────────────────
        log.info(f"\n{'='*55}")
        log.info(f"Evaluating {run_key} on 2024 TEST set")
        log.info(f"{'='*55}")
        key_2024 = f"{run_key}_2024test"
        all_results[key_2024] = _run_all_clfs(
            X_tr_sc, X_te_sc, y_train_f, y_test_f, cls_names_f, key_2024, X_val, y_val,
        )

        # ── Internal evaluation (within training years) ───────────────────────
        if config.EVAL_ON_TRAIN_SPLIT:
            log.info(f"\n{'='*55}")
            log.info(f"Evaluating {run_key} on INTERNAL split (2020-2023 80/20)")
            log.info(f"{'='*55}")
            # 2026-08-10: this was a stratified RANDOM split, which is invalid here.
            # DACIA5's 5,431 training patches come from only ~116 field centroids, so
            # a random split puts patches of the SAME field on both sides. Neighbouring
            # patches of one field in one year are near-duplicates, so the classifier
            # recognises the field rather than the crop: TerraMind scored 0.9949
            # internally against 0.7009 on the held-out 2024 year. Splitting by field
            # keeps every patch of a field on one side and makes the number mean
            # "generalises to an unseen field" instead of "memorised this field".
            if groups_f is not None:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                        random_state=config.RANDOM_SEED)
                itr, ite = next(gss.split(X_train_f, y_train_f, groups=groups_f))
                X_int_tr, X_int_te = X_train_f[itr], X_train_f[ite]
                y_int_tr, y_int_te = y_train_f[itr], y_train_f[ite]
                n_shared = len(set(groups_f[itr]) & set(groups_f[ite]))
                log.info(f"  GROUPED by field: {len(set(groups_f[itr]))} train fields, "
                         f"{len(set(groups_f[ite]))} test fields, {n_shared} shared "
                         f"(must be 0) | rows {len(itr)}/{len(ite)}")
                if n_shared:
                    log.error("  Field leakage in the grouped split - investigate.")
            else:
                log.warning("  No field ids: falling back to a RANDOM split. "
                            "This number LEAKS across fields and must not be reported.")
                X_int_tr, X_int_te, y_int_tr, y_int_te = train_test_split(
                    X_train_f, y_train_f, test_size=0.2,
                    random_state=config.RANDOM_SEED, stratify=y_train_f,
                )
            sc_int    = StandardScaler()
            X_int_tr_sc = sc_int.fit_transform(X_int_tr)
            X_int_te_sc = sc_int.transform(X_int_te)
            X_iv, X_iq, y_iv, y_iq = train_test_split(
                X_int_tr_sc, y_int_tr, test_size=0.1,
                random_state=config.RANDOM_SEED, stratify=y_int_tr,
            )
            key_int = f"{run_key}_internal"
            all_results[key_int] = _run_all_clfs(
                X_int_tr_sc, X_int_te_sc, y_int_tr, y_int_te,
                cls_names_f, key_int, X_iv, y_iv,
            )

    result_path = config.RESULTS_JSON_DIR / "baseline_results_v4.json"
    with open(result_path, "w") as f:
        json.dump({"experiment": "Method1_baselines_v4", "results": all_results}, f, indent=2)
    log.info(f"\nResults saved: {result_path}")

    print_summary(all_results)
    log.info(f"Total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
