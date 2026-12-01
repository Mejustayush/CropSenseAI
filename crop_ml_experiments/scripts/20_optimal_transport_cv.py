#!/usr/bin/env python3
"""
20_optimal_transport_cv.py
--------------------------
Optimal Transport (OT) Domain Adaptation via Sinkhorn regularization.

Workflow:
1. Feature Extraction: Use raw foundational model embeddings (frozen).
2. OT Alignment: Compute a Sinkhorn optimal transport plan between the Source 
   distribution (2020-2023) and Target distribution (2024).
   * Note: Sub-samples (max 5000) are used to fit the transport plan to prevent OOM.
3. Distribution Projection: Transform the Source embeddings into the Target domain.
4. Training: Train a standard MLP classifier on the OT-aligned Source embeddings.
5. Evaluation: Evaluate directly on the raw Target embeddings.

Key hyperparameters (tunable via --tune):
    reg_e       : Sinkhorn entropic regularization (default 0.1)
    max_samples : Max samples for OT plan fitting (default 5000)

Dependencies:
    pip install POT optuna

Input: embeddings/{model}_train_X.npy, embeddings/{model}_test_X.npy
Output: results/results_json/optimal_transport_{RUN_ID}.json,
        results/logs/20_optimal_transport_{RUN_ID}.log,
        results/plots/cm_ot_*.png, checkpoints/ot_*.pt

Usage:
    cd crop_ml_experiments
    python scripts/20_optimal_transport_cv.py --models prithvi dofa croma
    python scripts/20_optimal_transport_cv.py --models croma --tune --n-trials 10
"""
from __future__ import annotations
import sys, json, time, logging, argparse, traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix

try:
    import ot
except ImportError:
    print("CRITICAL ERROR: POT library is not installed.")
    print("Please run: pip install POT")
    sys.exit(1)

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None  # Optuna is optional; --tune will fail gracefully if missing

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

# ── Checklist #19: 60% deployment threshold ──────────────────────────────────
DISCARD_THRESHOLD = 0.60


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Data Loading (self-contained, no importlib hack)
# ══════════════════════════════════════════════════════════════════════════════

def load_embeddings_filtered(model_id: str):
    """Load train/test embeddings and labels, filtering to present classes.

    Ported from 21_openmatch_socr_cv.py to avoid the unsafe importlib hack
    that previously imported this from 12_lora.py (which may lack the
    strict alignment guards added in the July 2026 audit).

    Returns:
        (X_tr, y_tr, X_te, y_te, class_names) — all filtered to present classes.
    """
    local_emb = config.EMBEDDINGS_DIR
    local_mdl = local_emb / model_id

    def get_candidates(filename_no_prefix):
        return [
            local_mdl / f"{model_id}_{filename_no_prefix}",
            local_mdl / filename_no_prefix,
            local_emb / f"{model_id}_{filename_no_prefix}",
            local_emb / filename_no_prefix
        ]

    def _find_file(candidates):
        for p in candidates:
            if p and Path(p).exists(): return Path(p)
        raise FileNotFoundError(f"Could not find file in any of: {[str(c) for c in candidates]}")

    X_tr_raw = np.load(_find_file(get_candidates("train_X.npy")))
    X_te_raw = np.load(_find_file(get_candidates("test_X.npy")))
    y_tr_raw = np.load(_find_file(get_candidates("train_labels_y.npy")))
    y_te_raw = np.load(_find_file(get_candidates("test_labels_y.npy")))

    try:
        with open(_find_file(get_candidates("class_names.json"))) as f:
            class_names_all = json.load(f)
    except FileNotFoundError:
        class_names_all = list(config.CROP_LEGEND.values())
        log.warning(f"class_names.json not found for '{model_id}'; "
                    f"falling back to config.CROP_LEGEND ({len(class_names_all)} classes).")

    # Alignment guard — refuse silent truncation (daily_changes.md 2026-06-30 rule)
    if len(X_tr_raw) != len(y_tr_raw):
        raise ValueError(
            f"[ALIGNMENT ERROR] {model_id}: train embeddings have {len(X_tr_raw)} rows "
            f"but train labels have {len(y_tr_raw)} rows. Re-run the embedding pipeline."
        )
    if len(X_te_raw) != len(y_te_raw):
        raise ValueError(
            f"[ALIGNMENT ERROR] {model_id}: test embeddings have {len(X_te_raw)} rows "
            f"but test labels have {len(y_te_raw)} rows. Re-run the embedding pipeline."
        )

    if config.FILTER_TO_PRESENT_CLASSES:
        present = np.array(sorted(config.PRESENT_CLASS_INDICES))
        old2new = {int(o): n for n, o in enumerate(present)}
        tr_mask, te_mask = np.isin(y_tr_raw, present), np.isin(y_te_raw, present)
        X_tr = X_tr_raw[tr_mask]
        y_tr = np.array([old2new[l] for l in y_tr_raw[tr_mask]])
        X_te = X_te_raw[te_mask]
        y_te = np.array([old2new[l] for l in y_te_raw[te_mask]])
        class_names = [class_names_all[i] for i in present]
    else:
        X_tr, y_tr, X_te, y_te = X_tr_raw, y_tr_raw, X_te_raw, y_te_raw
        class_names = class_names_all

    return X_tr, y_tr, X_te, y_te, class_names


def _load_metadata_for_model(model_id, X_all_len):
    """Load and present-class-filter metadata (years, patch_ids) for a single model.

    Uses per-model-prefixed files first, then falls back to generic files.
    Returns (years, patch_ids) arrays aligned to model's embeddings,
    or (None, None) if metadata is unavailable or misaligned.
    """
    local_emb = config.EMBEDDINGS_DIR
    local_mdl = local_emb / model_id

    year_cands = [
        local_mdl / f"{model_id}_metadata_years.npy",
        local_mdl / "metadata_years.npy",
        local_emb / "metadata_years.npy",
    ]
    patch_cands = [
        local_mdl / f"{model_id}_metadata_patch_ids.npy",
        local_mdl / "metadata_patch_ids.npy",
        local_emb / "metadata_patch_ids.npy",
    ]
    year_path  = next((p for p in year_cands  if p.exists()), None)
    patch_path = next((p for p in patch_cands if p.exists()), None)

    if year_path is None or patch_path is None:
        log.warning(f"  [metadata] No metadata_years/patch_ids found for '{model_id}'.")
        return None, None

    years     = np.load(year_path)
    patch_ids = np.load(patch_path)

    # Apply present-class filter to metadata (same mask as load_embeddings_filtered)
    if config.FILTER_TO_PRESENT_CLASSES:
        label_cands_tr = [
            local_mdl / f"{model_id}_train_labels_y.npy",
            local_mdl / f"{model_id}_train_y.npy",
            local_emb / f"{model_id}_train_labels_y.npy",
            local_emb / f"{model_id}_train_y.npy",
            local_emb / "train_labels_y.npy"
        ]
        label_cands_te = [
            local_mdl / f"{model_id}_test_labels_y.npy",
            local_mdl / f"{model_id}_test_y.npy",
            local_emb / f"{model_id}_test_labels_y.npy",
            local_emb / f"{model_id}_test_y.npy",
            local_emb / "test_labels_y.npy"
        ]
        tr_lp = next((p for p in label_cands_tr if p.exists()), None)
        te_lp = next((p for p in label_cands_te if p.exists()), None)
        if tr_lp and te_lp:
            y_tr_raw = np.load(tr_lp)
            y_te_raw = np.load(te_lp)
            all_mask = np.concatenate([
                np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES),
                np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)
            ], axis=0)
            if len(years) == len(all_mask):
                years     = years[all_mask]
                patch_ids = patch_ids[all_mask]
            else:
                log.warning(f"  [metadata] '{model_id}': len(years)={len(years)} != "
                            f"len(all_mask)={len(all_mask)}; skipping class filter on metadata.")

    # Strict alignment check — refuse to proceed on mismatch
    if len(years) != X_all_len:
        log.warning(
            f"  [metadata] '{model_id}': metadata has {len(years)} rows after filtering "
            f"but model has {X_all_len} embedding rows. "
            f"Cannot build CV masks — this model will be excluded."
        )
        return None, None

    log.info(f"  [metadata] '{model_id}': loaded {len(years)} rows (aligned OK)")
    return years, patch_ids


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Logging & Reproducibility
# ══════════════════════════════════════════════════════════════════════════════

def setup_logging(run_id):
    """Configure dual console+file logging. Returns the log file path (checklist #4, #5)."""
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers = []

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)

    log_file = config.LOGS_DIR / f"20_optimal_transport_{run_id}.log"
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")  # BUG 7 fix
    fh.setFormatter(formatter)
    log.addHandler(fh)
    return log_file  # BUG 8 fix


# Use config.set_seed which includes cudnn.deterministic=True (checklist #8, BUG 10 fix)
set_seed = config.set_seed


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: MLP Classifier
# ══════════════════════════════════════════════════════════════════════════════

class ClassificationMLP(nn.Module):
    """Simple 2-layer MLP classifier for frozen embeddings.

    Architecture: Linear → LayerNorm → GELU → Dropout → Linear (logits).
    Uses LayerNorm instead of BatchNorm for stability with small batches.
    """
    def __init__(self, input_dim, hidden_dim, n_classes, dropout=0.3):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.ln   = nn.LayerNorm(hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        return self.head(self.drop(self.act(self.ln(self.proj(x)))))


def train_mlp(X_tr, y_tr, n_classes, device, epochs=100, patience=20, run_id="", model_id=""):
    """Train an MLP classifier on (X_tr, y_tr) with early stopping on source val F1.

    Args:
        X_tr: scaled training embeddings (numpy array).
        y_tr: integer class labels (numpy array).
        n_classes: number of output classes.
        device: 'cuda' or 'cpu'.
        epochs: maximum training epochs.
        patience: early stopping patience on val F1.
        run_id: for logging context.
        model_id: for logging context.

    Returns:
        Trained model (best val F1 state restored).
    """
    t_start = time.time()

    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED,
            stratify=y_tr  # checklist #23
        )
    except ValueError:
        # Fallback without stratify if a class has < 2 samples in a small fold
        X_train, X_val, y_train, y_val = train_test_split(
            X_tr, y_tr, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED
        )

    model = ClassificationMLP(X_tr.shape[1], 256, n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    ds_tr = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                          torch.tensor(y_train, dtype=torch.long))
    ld_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)

    ds_va = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                          torch.tensor(y_val, dtype=torch.long))
    ld_va = DataLoader(ds_va, batch_size=256, shuffle=False)

    best_f1, best_state, no_imp = -1.0, None, 0
    epoch_logs = []
    
    for ep in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for Xb, yb in ld_tr:
            opt.zero_grad()
            loss = crit(model(Xb.to(device)), yb.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        sched.step()

        # Validation
        model.eval()
        with torch.no_grad():
            preds = [model(Xb.to(device)).argmax(1).cpu().numpy() for Xb, _ in ld_va]
        val_f1 = f1_score(y_val, np.concatenate(preds), average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, np.concatenate(preds))

        avg_loss = epoch_loss / max(n_batches, 1)
        lr_now = sched.get_last_lr()[0]
        
        epoch_logs.append({
            "epoch": ep, "train_loss": avg_loss, "val_acc": val_acc, "val_f1": val_f1, "lr": lr_now
        })

        # Epoch logging every 10 epochs (checklist #9)
        if ep % 10 == 0 or ep == 1:
            log.info(f"      Epoch {ep}/{epochs} | Loss: {avg_loss:.4f} | "
                     f"Val F1: {val_f1:.4f} | LR: {lr_now:.2e}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                log.info(f"      Early stopping at epoch {ep} (val F1 not improving)")
                break

    model.load_state_dict(best_state)
    
    if run_id and model_id:
        pd.DataFrame(epoch_logs).to_csv(
            config.EPOCH_LOGS_DIR / f"epoch_log_{model_id}_{run_id}.csv", index=False
        )
        
    elapsed = time.time() - t_start
    log.info(f"      Training completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")  # checklist #11
    return model


@torch.no_grad()
def evaluate_model(model, X, y, device, class_names=None, run_id="", model_id="",
                   fold_name="", method=""):
    """Evaluate a trained model and return metrics dict.

    Optionally saves a confusion matrix plot (checklist #17).

    Returns:
        dict with keys: accuracy, f1_macro, kappa
    """
    model.eval()
    t_start = time.time()
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
    ld = DataLoader(ds, batch_size=256, shuffle=False)
    preds = np.concatenate([model(Xb[0].to(device)).argmax(1).cpu().numpy() for Xb in ld])
    elapsed = time.time() - t_start

    metrics = {
        "accuracy": accuracy_score(y, preds),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y, preds)
    }
    # checklist #16: log inference time and samples/sec
    log.info(f"      Eval: {len(y)} samples in {elapsed:.2f}s "
             f"({len(y)/max(elapsed, 1e-6):.1f} samples/s)")

    # Save confusion matrix (checklist #17)
    if class_names and run_id and method:
        try:
            safe_fold = fold_name.replace(" ", "_")
            labels_sorted = sorted(set(y.tolist()) | set(preds.tolist()))
            tick_labels = [class_names[i] for i in labels_sorted] if class_names else labels_sorted
            cm = confusion_matrix(y, preds, labels=labels_sorted)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", xticklabels=tick_labels,
                        yticklabels=tick_labels, cmap="Blues")
            plt.title(f"OT {method}: {model_id} - {fold_name}")
            plot_path = config.PLOTS_DIR / f"cm_ot_{method}_{model_id}_{safe_fold}_{run_id}.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()  # checklist #28
            log.info(f"      Saved confusion matrix to {plot_path.name}")
        except Exception as e:
            log.warning(f"      Could not save confusion matrix: {e}")

    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3b: OT Helpers (stratified subsampling + transport factory)
# ══════════════════════════════════════════════════════════════════════════════

def _stratified_subsample(y, max_samples, rng_seed=42):
    """Return indices that subsample to at most `max_samples`, preserving class proportions.

    For the source side of OT fitting where we have labels. Ensures rare classes
    are not starved in the coupling estimation even with imbalanced crop data.

    Args:
        y: integer class labels array.
        max_samples: maximum total samples to return.
        rng_seed: random seed for reproducibility.

    Returns:
        np.ndarray of selected indices (sorted).
    """
    n = len(y)
    if n <= max_samples:
        return np.arange(n)

    rng = np.random.RandomState(rng_seed)
    classes, counts = np.unique(y, return_counts=True)
    # Proportional allocation: each class gets floor(proportion * max_samples),
    # remainder distributed round-robin to largest classes first
    proportions = counts / counts.sum()
    allocs = np.floor(proportions * max_samples).astype(int)
    # Ensure every class gets at least 1 sample
    allocs = np.maximum(allocs, 1)
    remainder = max_samples - allocs.sum()
    if remainder > 0:
        # Give extra samples to classes with the most remaining capacity
        capacity = counts - allocs
        order = np.argsort(-capacity)
        for i in range(min(remainder, len(order))):
            if capacity[order[i]] > 0:
                allocs[order[i]] += 1
    elif remainder < 0:
        # Over-allocated (many small classes); trim from largest
        order = np.argsort(-allocs)
        for i in range(abs(remainder)):
            if allocs[order[i % len(order)]] > 1:
                allocs[order[i % len(order)]] -= 1

    indices = []
    for cls, n_cls in zip(classes, allocs):
        cls_idx = np.where(y == cls)[0]
        chosen = rng.choice(cls_idx, size=min(n_cls, len(cls_idx)), replace=False)
        indices.append(chosen)
    return np.sort(np.concatenate(indices))


def _create_ot_transport(ot_method, reg_e, reg_cl=0.1):
    """Factory: create the appropriate POT transport object.

    Args:
        ot_method: one of 'sinkhorn', 'sinkhorn_lpl1', 'sinkhorn_l1l2'.
        reg_e: entropic regularization strength.
        reg_cl: class-aware regularization strength (only used by
                sinkhorn_lpl1 and sinkhorn_l1l2). Controls how strongly
                class structure is preserved during transport. POT default
                is 0.1.

    Returns:
        (transport_obj, needs_source_labels: bool)
            - transport_obj: POT SinkhornTransport or variant.
            - needs_source_labels: whether .fit() requires ys= argument.

    Note: method='sinkhorn_log' (for numerical stability on 768-dim cost
    matrices) is ONLY supported by the plain SinkhornTransport. The class-aware
    variants (SinkhornLpl1Transport, SinkhornL1l2Transport) use their own
    dedicated solvers (sinkhorn_lpl1_mm, sinkhorn_l1l2_gl) which do not expose
    a method= parameter.
    """
    if ot_method == "sinkhorn_lpl1":
        return ot.da.SinkhornLpl1Transport(reg_e=reg_e, reg_cl=reg_cl), True
    elif ot_method == "sinkhorn_l1l2":
        return ot.da.SinkhornL1l2Transport(reg_e=reg_e, reg_cl=reg_cl), True
    else:  # plain "sinkhorn"
        return ot.da.SinkhornTransport(reg_e=reg_e, method="sinkhorn_log"), False


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: CV Fold Runner
# ══════════════════════════════════════════════════════════════════════════════

def run_cv_fold(fold_name, X_tr, y_tr, X_te, y_te, n_classes, device,
                class_names=None, run_id="", model_id="",
                reg_e=0.1, max_samples=5000, ot_method="sinkhorn_lpl1",
                reg_cl=0.1):
    """Run a single CV fold: Baseline MLP + OT-Aligned MLP, averaged over 3 seed runs.

    Args:
        fold_name: human-readable fold identifier (e.g., 'Temporal_Year_2024').
        X_tr, y_tr: source (training) embeddings and labels (unscaled).
        X_te, y_te: target (test) embeddings and labels (unscaled).
        n_classes: number of classes.
        device: 'cuda' or 'cpu'.
        class_names: list of class name strings for confusion matrix labels.
        run_id: timestamp identifier for artifact filenames.
        model_id: foundation model name for artifact filenames.
        reg_e: Sinkhorn entropic regularization strength.
        max_samples: max samples used to fit OT plan (prevents OOM).
        ot_method: OT variant — 'sinkhorn', 'sinkhorn_lpl1', or 'sinkhorn_l1l2'.
        reg_cl: class-aware regularization strength (only for sinkhorn_lpl1/l1l2).

    Returns:
        dict with keys 'Baseline' and 'OptimalTransport', each containing
        averaged metrics (accuracy, f1_macro, kappa) over 3 runs.
    """
    log.info(f"\n{'='*40}\nStarting Fold: {fold_name}\n{'='*40}")
    log.info(f"  Train: {len(X_tr)} samples | Test: {len(X_te)} samples | Classes: {n_classes}")
    log.info(f"  OT params: reg_e={reg_e}, reg_cl={reg_cl}, max_samples={max_samples}, method={ot_method}")

    # Scale features per-fold (prevents data leakage across folds)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # ── OT Alignment (computed ONCE per fold, reused across all 3 runs) ──────
    # Source: stratified subsampling to preserve class proportions (Problem #4 fix)
    idx_s = _stratified_subsample(y_tr, max_samples, rng_seed=config.RANDOM_SEED)
    # Target: uniform random (no labels available — correct for unsupervised OT)
    np.random.seed(config.RANDOM_SEED)
    idx_t = np.random.choice(len(X_te_s), min(len(X_te_s), max_samples), replace=False)

    log.info(f"  -> Computing {ot_method} OT (reg_e={reg_e}) on "
             f"{len(idx_s)} source (stratified) / {len(idx_t)} target samples...")
    t_ot_start = time.time()

    ot_mapping, needs_ys = _create_ot_transport(ot_method, reg_e, reg_cl=reg_cl)
    # Fit with explicit error handling for convergence failures (Problem #3 fix)
    try:
        fit_kwargs = dict(Xs=X_tr_s[idx_s], Xt=X_te_s[idx_t])
        if needs_ys:
            fit_kwargs["ys"] = y_tr[idx_s]  # POT expects 1D array of labels
        ot_mapping.fit(**fit_kwargs)
        # Log convergence info if available
        if hasattr(ot_mapping, 'log_') and ot_mapping.log_:
            conv_log = ot_mapping.log_
            if 'logu' in conv_log or 'logv' in conv_log:
                log.info(f"     OT solver converged (log-domain).")
            elif 'err' in conv_log:
                final_err = conv_log['err'][-1] if conv_log['err'] else 'N/A'
                log.info(f"     OT solver final error: {final_err}")
    except Exception as e:
        log.error(f"  [OT FIT FAILED] {ot_method} with reg_e={reg_e}: {e}")
        log.info(traceback.format_exc())
        raise RuntimeError(f"OT fitting failed for fold '{fold_name}': {e}") from e

    log.info(f"  -> Projecting {len(X_tr_s)} Source samples to Target domain...")
    X_tr_aligned = ot_mapping.transform(Xs=X_tr_s)
    log.info(f"     OT Alignment completed in {time.time() - t_ot_start:.1f}s")

    # ── 3-run averaging (BUG 5 fix) ─────────────────────────────────────────
    metrics_keys = ["accuracy", "f1_macro", "kappa"]
    results_baseline = {m: [] for m in metrics_keys}
    results_ot = {m: [] for m in metrics_keys}
    n_runs = 3
    last_ot_model = None

    for run in range(n_runs):
        set_seed(config.RANDOM_SEED + run)
        fold_run_id = f"{run_id}_{fold_name}_run{run}"

        # 1. Baseline Model (no alignment)
        log.info(f"  -> Run {run+1}/{n_runs}: Training Baseline MLP (unaligned)...")
        model_base = train_mlp(X_tr_s, y_tr, n_classes, device,
                               run_id=fold_run_id, model_id=f"{model_id}_baseline")
        res_base = evaluate_model(model_base, X_te_s, y_te, device)
        log.info(f"     Baseline | Acc: {res_base['accuracy']:.4f}, "
                 f"F1: {res_base['f1_macro']:.4f}")
        for m in metrics_keys:
            results_baseline[m].append(res_base[m])

        # 2. OT-Aligned Model
        log.info(f"  -> Run {run+1}/{n_runs}: Training OT-Aligned MLP...")
        model_ot = train_mlp(X_tr_aligned, y_tr, n_classes, device,
                             run_id=fold_run_id, model_id=f"{model_id}_ot")
        res_ot = evaluate_model(model_ot, X_te_s, y_te, device,
                                class_names=class_names, run_id=fold_run_id,
                                model_id=model_id, fold_name=fold_name,
                                method="aligned")
        log.info(f"     OT-Aligned | Acc: {res_ot['accuracy']:.4f}, "
                 f"F1: {res_ot['f1_macro']:.4f}")
        for m in metrics_keys:
            results_ot[m].append(res_ot[m])
        last_ot_model = model_ot

    # Average across runs
    avg_baseline = {m: float(np.mean(v)) for m, v in results_baseline.items()}
    avg_ot = {m: float(np.mean(v)) for m, v in results_ot.items()}

    log.info(f"     Baseline [Avg of {n_runs}] | Acc: {avg_baseline['accuracy']:.4f}, "
             f"F1: {avg_baseline['f1_macro']:.4f}, Kappa: {avg_baseline['kappa']:.4f}")
    log.info(f"     OT-Aligned [Avg of {n_runs}] | Acc: {avg_ot['accuracy']:.4f}, "
             f"F1: {avg_ot['f1_macro']:.4f}, Kappa: {avg_ot['kappa']:.4f}")

    # Save checkpoint for last successful OT model (checklist #12)
    if last_ot_model is not None:
        safe_fold = fold_name.replace(" ", "_")
        ckpt_path = config.CHECKPOINTS_DIR / f"ot_{model_id}_{safe_fold}_{run_id}.pt"
        torch.save(last_ot_model.state_dict(), ckpt_path)
        log.info(f"     Saved checkpoint: {ckpt_path.name}")

    return {"Baseline": avg_baseline, "OptimalTransport": avg_ot}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Aggregation & Reporting
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_results(fold_results):
    """Collect per-fold dicts into aggregated metric lists for both methods."""
    metrics = ["Target_Acc", "Target_F1", "Target_Kappa"]
    methods = ["Baseline", "OptimalTransport"]
    agg = {m: {met: [] for met in metrics} for m in methods}
    for fold in fold_results.values():
        for m in methods:
            agg[m]["Target_Acc"].append(fold[m]["accuracy"])
            agg[m]["Target_F1"].append(fold[m]["f1_macro"])
            agg[m]["Target_Kappa"].append(fold[m]["kappa"])
    return agg


def print_master_table(agg_data, cv_type, model_id):
    """Print markdown-formatted summary table comparing Baseline vs OT-Aligned (checklist #18)."""
    log.info(f"\n### {cv_type.upper()} Domain Shift -- Optimal Transport: {model_id} ###\n")
    log.info(f"| Method | Avg Acc | Avg F1 | Avg Kappa | 60% Threshold |")
    log.info(f"|---|---|---|---|---|")
    for method_key, method_label in [("Baseline", "Baseline"), ("OptimalTransport", "OT-Aligned")]:
        vals_acc = agg_data[method_key]["Target_Acc"]
        vals_f1 = agg_data[method_key]["Target_F1"]
        vals_kap = agg_data[method_key]["Target_Kappa"]
        acc = np.mean(vals_acc) if vals_acc else float('nan')
        f1 = np.mean(vals_f1) if vals_f1 else float('nan')
        kap = np.mean(vals_kap) if vals_kap else float('nan')
        flag = "N/A" if np.isnan(acc) else ("Pass" if acc >= DISCARD_THRESHOLD else "X Fail")
        acc_s = f"{acc*100:.2f}%" if not np.isnan(acc) else "N/A"
        f1_s = f"{f1*100:.2f}%" if not np.isnan(f1) else "N/A"
        kap_s = f"{kap:.4f}" if not np.isnan(kap) else "N/A"
        log.info(f"| {method_label} | {acc_s} | {f1_s} | {kap_s} | {flag} |")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Optuna Hyperparameter Tuning
# ══════════════════════════════════════════════════════════════════════════════

def global_tune_ot_hyperparams(X_tr, y_tr, n_classes, device,
                                run_id, model_id, years_tr=None,
                                ot_method="sinkhorn_lpl1", n_trials=10):
    """Tune OT-specific hyperparameters (reg_e, max_samples) via Optuna.

    Problem #1 fix: Instead of splitting source data randomly (which creates
    two i.i.d. halves with NO distribution shift for OT to correct), we use
    a leave-one-year-out pseudo-target strategy. The most recent historical
    year is held out as the pseudo-target, and the remaining years serve as
    the pseudo-source. This introduces a genuine temporal shift for Optuna
    to optimize against, while keeping the real 2024 test data untouched.

    Falls back to random 70/30 split if year metadata is unavailable.

    Args:
        X_tr: source training embeddings (unscaled).
        y_tr: source training labels.
        n_classes: number of classes.
        device: 'cuda' or 'cpu'.
        run_id: for artifact naming.
        model_id: for artifact naming.
        years_tr: per-sample year array aligned to X_tr (or None).
        ot_method: OT variant to use during tuning.
        n_trials: number of Optuna trials.

    Returns:
        dict with keys 'reg_e', 'max_samples' (best params found).
    """
    if optuna is None:
        log.warning("  Optuna is not installed. Skipping tuning. Using defaults.")
        return {"reg_e": 0.1, "max_samples": 5000}

    log.info(f"  [Optuna] Tuning OT hyperparams ({n_trials} trials, method={ot_method})...")

    # ── Build pseudo-source / pseudo-target split ────────────────────────────
    # Problem #1 fix: use leave-one-year-out for genuine temporal shift
    use_year_split = False
    if years_tr is not None:
        unique_yrs = sorted([int(y) for y in np.unique(years_tr) if y > 0])
        if len(unique_yrs) >= 2:
            # Hold out the latest historical year as pseudo-target
            pseudo_target_year = unique_yrs[-1]
            pseudo_src_mask = (years_tr != pseudo_target_year) & (years_tr > 0)
            pseudo_tgt_mask = (years_tr == pseudo_target_year)
            if pseudo_src_mask.sum() >= 50 and pseudo_tgt_mask.sum() >= 50:
                use_year_split = True
                log.info(f"  [Optuna] Leave-one-year-out: pseudo-source=years "
                         f"{[y for y in unique_yrs if y != pseudo_target_year]}, "
                         f"pseudo-target=year {pseudo_target_year} "
                         f"({pseudo_src_mask.sum()}/{pseudo_tgt_mask.sum()} samples)")
            else:
                log.warning(f"  [Optuna] Year split too small "
                            f"(src={pseudo_src_mask.sum()}, tgt={pseudo_tgt_mask.sum()}). "
                            f"Falling back to random 70/30.")

    # Scale source data for tuning
    scaler = StandardScaler()

    if use_year_split:
        # Fit scaler on pseudo-source only (mirrors real CV fold behaviour)
        X_tune_tr = scaler.fit_transform(X_tr[pseudo_src_mask])
        X_tune_te = scaler.transform(X_tr[pseudo_tgt_mask])
        y_tune_tr = y_tr[pseudo_src_mask]
        y_tune_te = y_tr[pseudo_tgt_mask]
    else:
        if years_tr is not None:
            log.warning("  [Optuna] Cannot do year-based split (only 1 unique year or "
                        "insufficient samples). Using random 70/30 (NO temporal shift).")
        else:
            log.warning("  [Optuna] No year metadata available. "
                        "Using random 70/30 (NO temporal shift).")
        X_tr_s = scaler.fit_transform(X_tr)
        try:
            X_tune_tr, X_tune_te, y_tune_tr, y_tune_te = train_test_split(
                X_tr_s, y_tr, test_size=0.3, random_state=config.RANDOM_SEED, stratify=y_tr
            )
        except ValueError:
            X_tune_tr, X_tune_te, y_tune_tr, y_tune_te = train_test_split(
                X_tr_s, y_tr, test_size=0.3, random_state=config.RANDOM_SEED
            )

    def objective(trial):
        reg_e = trial.suggest_float("reg_e", 0.01, 1.0, log=True)
        if ot_method != "sinkhorn":
            reg_cl = trial.suggest_float("reg_cl", 0.01, 10.0, log=True)
        else:
            reg_cl = 0.1  # Not used by plain sinkhorn; don't waste search space
        max_samples = trial.suggest_int("max_samples",
                                        min(1000, len(X_tune_tr)),
                                        min(5000, len(X_tune_tr)))

        # Stratified source subsampling (Problem #4 fix)
        idx_s = _stratified_subsample(y_tune_tr, max_samples, rng_seed=config.RANDOM_SEED)
        np.random.seed(config.RANDOM_SEED)
        idx_t = np.random.choice(len(X_tune_te), min(len(X_tune_te), max_samples), replace=False)

        try:
            mapping, needs_ys = _create_ot_transport(ot_method, reg_e, reg_cl=reg_cl)
            fit_kwargs = dict(Xs=X_tune_tr[idx_s], Xt=X_tune_te[idx_t])
            if needs_ys:
                fit_kwargs["ys"] = y_tune_tr[idx_s]
            mapping.fit(**fit_kwargs)
            X_aligned = mapping.transform(Xs=X_tune_tr)

            model = train_mlp(X_aligned, y_tune_tr, n_classes, device,
                              epochs=50, patience=10,
                              run_id=f"{run_id}_optuna_t{trial.number}",
                              model_id=model_id)
            res = evaluate_model(model, X_tune_te, y_tune_te, device)
            return res["f1_macro"]
        except Exception as e:
            log.debug(f"  [Optuna] Trial {trial.number} failed: {e}")
            return 0.0  # Sinkhorn can diverge with bad reg_e; report 0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    log.info(f"  [Optuna] Best Params: {study.best_params} | Best F1: {study.best_value:.4f}")
    return study.best_params


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: Main Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Optimal Transport Domain Adaptation CV")
    parser.add_argument("--models", nargs="+",
                        default=list(config.MODELS_CONFIG.keys()),  # BUG 6 fix
                        help="Foundation models to evaluate.")
    parser.add_argument("--min-fold-samples", type=int, default=50,
                        help="Minimum test samples to run a temporal fold (checklist #26).")
    parser.add_argument("--tune", action="store_true",
                        help="Run Optuna tuning for OT hyperparameters before CV.")
    parser.add_argument("--n-trials", type=int, default=10,
                        help="Number of Optuna trials (only used with --tune).")
    parser.add_argument("--reg-e", type=float, default=0.1,
                        help="Sinkhorn entropic regularization (overridden by --tune).")
    parser.add_argument("--reg-cl", type=float, default=0.1,
                        help="Class-aware regularization for sinkhorn_lpl1/l1l2. "
                             "Controls how strongly class structure is preserved "
                             "during transport. Ignored for plain sinkhorn. "
                             "(overridden by --tune).")
    parser.add_argument("--max-samples", type=int, default=5000,
                        help="Max samples for OT plan fitting (overridden by --tune).")
    parser.add_argument("--ot-method", type=str, default="sinkhorn_lpl1",
                        choices=["sinkhorn", "sinkhorn_lpl1", "sinkhorn_l1l2"],
                        help="OT transport variant. 'sinkhorn_lpl1' (default) adds group-lasso "
                             "using source labels to preserve class structure. "
                             "'sinkhorn' is plain marginal matching (no labels). "
                             "'sinkhorn_l1l2' uses L1-L2 regularization on source labels.")
    args = parser.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = setup_logging(run_id)

    set_seed(config.RANDOM_SEED)  # BUG 4 fix
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Checklist #5 & #6: log run info and all hyperparameters at start
    log.info(f"Run ID: {run_id} | Log: {log_file} | Device: {device}")
    log.info(f"Models: {args.models}")
    log.info(f"Defaults: epochs=100, patience=20, lr=1e-3, hidden=256, dropout=0.3")
    log.info(f"OT params: reg_e={args.reg_e}, reg_cl={args.reg_cl}, "
             f"max_samples={args.max_samples}, ot_method={args.ot_method}")
    log.info(f"n_runs_per_fold=3 | DISCARD_THRESHOLD={DISCARD_THRESHOLD} | tune={args.tune}")

    t_run_start = time.time()
    master_results = {}
    out_json = config.RESULTS_JSON_DIR / f"optimal_transport_{run_id}.json"

    for model_idx, model_id in enumerate(args.models):
        log.info(f"\n{'#'*70}\n### [{model_idx+1}/{len(args.models)}] "
                 f"MODEL: {model_id.upper()}\n{'#'*70}")
        try:
            X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
            X_all = np.concatenate([X_tr, X_te], axis=0)
            y_all = np.concatenate([y_tr, y_te], axis=0)
            n_classes = len(class_names)
            log.info(f"  Loaded '{model_id}': train={len(X_tr)}, test={len(X_te)}, "
                     f"total={len(X_all)}, classes={n_classes}, "
                     f"class_names={class_names}")
        except Exception as e:
            log.error(f"  Failed to load embeddings for '{model_id}': {e}")
            continue

        # Per-model metadata loading (BUG 3 fix — no shared global metadata)
        years, patch_ids = _load_metadata_for_model(model_id, len(X_all))
        if years is None:
            log.error(f"  Cannot run CV for '{model_id}' (no aligned metadata). Skipping.")
            continue

        # ── Optuna Tuning (if --tune) ────────────────────────────────────────
        reg_e = args.reg_e
        reg_cl = args.reg_cl
        max_samples = args.max_samples
        # Extract source-only years for Optuna's leave-one-year-out split
        # Defensive: verify metadata is in train-then-test concat order
        assert len(years) == len(X_tr) + len(X_te), (
            f"Metadata length {len(years)} != train ({len(X_tr)}) + test ({len(X_te)})"
        )
        years_tr = years[:len(X_tr)]

        if args.tune:
            try:
                tuned = global_tune_ot_hyperparams(
                    X_tr, y_tr, n_classes, device, run_id, model_id,
                    years_tr=years_tr, ot_method=args.ot_method,
                    n_trials=args.n_trials
                )
                reg_e = tuned.get("reg_e", reg_e)
                reg_cl = tuned.get("reg_cl", reg_cl)
                max_samples = tuned.get("max_samples", max_samples)
                log.info(f"  [Optuna] Using tuned params: reg_e={reg_e:.4f}, "
                         f"reg_cl={reg_cl:.4f}, max_samples={max_samples}")
            except Exception as e:
                log.error(f"  [Optuna FAILED] {e}")
                log.info(traceback.format_exc())
                log.warning(f"  Falling back to CLI defaults: reg_e={reg_e}, "
                            f"reg_cl={reg_cl}, max_samples={max_samples}")

        # ── Temporal CV: Leave-One-Year-Out ──────────────────────────────────
        temporal_results = {}
        unique_years = sorted([y for y in np.unique(years) if y > 0])
        log.info(f"\n--- TEMPORAL CV for '{model_id}': {len(unique_years)} years: "
                 f"{unique_years} ---")

        for test_year in unique_years:
            train_mask = (years != test_year) & (years > 0)
            test_mask = (years == test_year)
            if test_mask.sum() < args.min_fold_samples:
                log.info(f"  Skipping year {test_year}: only {test_mask.sum()} test samples "
                         f"(min={args.min_fold_samples})")
                continue
            try:  # BUG 9 fix
                temporal_results[f"Year_{test_year}"] = run_cv_fold(
                    f"Temporal_Year_{test_year}",
                    X_all[train_mask], y_all[train_mask],
                    X_all[test_mask], y_all[test_mask],
                    n_classes, device,
                    class_names=class_names, run_id=run_id, model_id=model_id,
                    reg_e=reg_e, max_samples=max_samples,
                    ot_method=args.ot_method, reg_cl=reg_cl
                )
            except Exception as e:
                log.error(f"  [FOLD FAILED] Temporal_Year_{test_year}: {e}")
                log.info(traceback.format_exc())

        if temporal_results:
            agg_temporal = aggregate_results(temporal_results)
            print_master_table(agg_temporal, "Temporal", model_id)
        else:
            agg_temporal = None
            log.warning(f"  No successful temporal folds for '{model_id}'.")

        # ── Spatial CV: 5-fold GroupKFold ─────────────────────────────────────
        spatial_results = {}
        valid_mask = (patch_ids != -1)
        X_valid = X_all[valid_mask]
        y_valid = y_all[valid_mask]
        p_valid = patch_ids[valid_mask]

        log.info(f"\n--- SPATIAL CV for '{model_id}': 5-fold GroupKFold "
                 f"({valid_mask.sum()} valid patches) ---")
        gkf = GroupKFold(n_splits=5)

        for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_valid, y_valid, groups=p_valid)):
            try:  # BUG 9 fix
                spatial_results[f"Fold_{fold}"] = run_cv_fold(
                    f"Spatial_Fold_{fold}",
                    X_valid[tr_idx], y_valid[tr_idx],
                    X_valid[te_idx], y_valid[te_idx],
                    n_classes, device,
                    class_names=class_names, run_id=run_id, model_id=model_id,
                    reg_e=reg_e, max_samples=max_samples,
                    ot_method=args.ot_method, reg_cl=reg_cl
                )
            except Exception as e:
                log.error(f"  [FOLD FAILED] Spatial_Fold_{fold}: {e}")
                log.info(traceback.format_exc())

        if spatial_results:
            agg_spatial = aggregate_results(spatial_results)
            print_master_table(agg_spatial, "Spatial", model_id)
        else:
            agg_spatial = None
            log.warning(f"  No successful spatial folds for '{model_id}'.")

        master_results[model_id] = {
            "temporal_agg": agg_temporal,
            "spatial_agg": agg_spatial
        }

        # Incremental save after each model (crash-safe)
        with open(out_json, "w") as f:
            json.dump(master_results, f, indent=2)
        log.info(f"  [Incremental save] {model_idx+1}/{len(args.models)} models done "
                 f"-- results saved to {out_json}")

    # ── Final Summary ────────────────────────────────────────────────────────
    elapsed = time.time() - t_run_start
    log.info(f"\n[DONE] Total run time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    log.info(f"\n### MASTER SUMMARY: Baseline vs OT-Aligned ###\n")

    log.info(f"| Model | T-Base Acc | T-OT Acc | T-ΔAcc | T-Base F1 | T-OT F1 | "
             f"S-Base Acc | S-OT Acc | S-ΔAcc | S-Base F1 | S-OT F1 | Pass/Fail |")
    log.info(f"|---|---|---|---|---|---|---|---|---|---|---|---|")

    def _fmt_pct(v):
        return f"{v*100:.2f}%" if v is not None and not np.isnan(v) else "N/A"

    def _fmt_delta(a, b):
        if a is None or b is None or np.isnan(a) or np.isnan(b):
            return "N/A"
        return f"{(b-a)*100:+.2f}%"

    def _get(agg, method, met):
        if agg is None or not agg[method][met]:
            return float('nan')
        return float(np.mean(agg[method][met]))

    for mid in args.models:
        res = master_results.get(mid)
        if res is None:
            log.info(f"| {mid:<10} | (no results -- this model failed entirely) |")
            continue

        t_base_acc = _get(res["temporal_agg"], "Baseline", "Target_Acc")
        t_ot_acc   = _get(res["temporal_agg"], "OptimalTransport", "Target_Acc")
        t_base_f1  = _get(res["temporal_agg"], "Baseline", "Target_F1")
        t_ot_f1    = _get(res["temporal_agg"], "OptimalTransport", "Target_F1")
        s_base_acc = _get(res["spatial_agg"], "Baseline", "Target_Acc")
        s_ot_acc   = _get(res["spatial_agg"], "OptimalTransport", "Target_Acc")
        s_base_f1  = _get(res["spatial_agg"], "Baseline", "Target_F1")
        s_ot_f1    = _get(res["spatial_agg"], "OptimalTransport", "Target_F1")

        flag = "N/A"
        if not np.isnan(t_ot_acc):
            flag = "Pass" if t_ot_acc >= DISCARD_THRESHOLD else "Fail"

        log.info(
            f"| {mid:<10} | {_fmt_pct(t_base_acc):>9} | {_fmt_pct(t_ot_acc):>7} | "
            f"{_fmt_delta(t_base_acc, t_ot_acc):>7} | {_fmt_pct(t_base_f1):>8} | "
            f"{_fmt_pct(t_ot_f1):>6} | {_fmt_pct(s_base_acc):>9} | {_fmt_pct(s_ot_acc):>7} | "
            f"{_fmt_delta(s_base_acc, s_ot_acc):>7} | {_fmt_pct(s_base_f1):>8} | "
            f"{_fmt_pct(s_ot_f1):>6} | {flag} |"
        )

    log.info(f"\nFinal results file: {out_json}")


if __name__ == "__main__":
    main()
