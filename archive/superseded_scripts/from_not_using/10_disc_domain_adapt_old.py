#!/usr/bin/env python3
"""
10_disc_domain_adapt.py
------------------------
Model Adaptation Step 2: Domain-Invariant Subspace Projection (DISC-inspired).

Context: The embedding space learned by Prithvi/DOFA/CROMA contains two entangled
signals:
  (a) Crop-discriminative signal: stable across years (spectral identity of Wheat, Corn, ...)
  (b) Domain/temporal signal: year-specific (2020 vs 2021 vs ... vs 2024 phenology)

Standard linear classifiers see both. The 2024 accuracy drop happens because the
classifier is confused by signal (b) shifting, even when signal (a) is still there.

Strategy: Find and remove the domain direction from all embeddings, then retrain
and re-evaluate the classifier in the cleaned subspace.

Methods implemented (3 approaches, increasing complexity):
  1. LDA Null-Out: Compute Linear Discriminant Analysis direction separating
     2020-2023 vs 2024 embeddings (domain direction). Project both sets onto
     the subspace orthogonal to this direction. Retrain LogReg in projected space.

  2. Centroid Alignment: Translate 2024 test embeddings so their class centroids
     match source class centroids. Simple but surprisingly effective when P(X|Y)
     means "same crops, just shifted spectral center."

  3. Domain Adversarial (DANN-style): Train a head with a domain classifier
     regularizer (gradient reversal). Forces the shared representation to be
     domain-invariant while remaining class-discriminative.

All three methods operate on pre-computed embeddings - no FM backward pass needed.

Reported metrics (for Table 5 in paper):
  Model | Baseline | LDA Null-Out | Centroid Align | DANN

Usage:
    cd crop_ml_experiments
    python scripts/10_disc_domain_adapt.py
    python scripts/10_disc_domain_adapt.py --models prithvi dofa croma
    python scripts/10_disc_domain_adapt.py --models prithvi --method lda centroid dann
"""
from __future__ import annotations
import sys, json, logging, argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

sys.path.insert(0, str(Path(__file__).parent.parent))
import config_v4 as config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "10_disc_domain_adapt.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_embeddings_filtered(model_id: str):
    emb = config.EMBEDDINGS_DIR
    X_tr_raw = np.load(emb / f"{model_id}_train_X.npy")
    X_te_raw = np.load(emb / f"{model_id}_test_X.npy")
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

    return X_tr, y_tr, X_te, y_te, class_names


def eval_logreg(X_tr, y_tr, X_te, y_te, class_names):
    clf = LogisticRegression(**config.BASELINES["LogisticRegression"]["params"])
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    return {
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "f1_macro": round(f1_score(y_te, pred, average="macro", zero_division=0), 4),
        "kappa":    round(cohen_kappa_score(y_te, pred), 4),
        "clf":      clf,
    }


# ── Method 1: LDA Null-Out ────────────────────────────────────────────────────

def lda_null_out(
    X_src: np.ndarray,
    X_tgt: np.ndarray,
    n_domain_components: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find the LDA direction that separates source (domain=0) from target (domain=1).
    Project both sets onto the orthogonal complement (null-out that direction).

    The key idea: the direction maximally separating 2020-2023 from 2024 in
    embedding space is the "temporal shift direction." Removing it leaves only
    the crop-discriminative subspace.

    Returns: X_src_proj, X_tgt_proj, domain_direction (for visualization).
    """
    log.info(f"  LDA Null-Out: finding {n_domain_components} domain direction(s)...")
    n_src = len(X_src)
    X_all = np.vstack([X_src, X_tgt])
    d_all = np.concatenate([np.zeros(n_src), np.ones(len(X_tgt))])

    lda = LinearDiscriminantAnalysis(n_components=n_domain_components)
    lda.fit(X_all, d_all)

    # LDA scalings_ are the directions that maximize between-domain separation
    domain_dirs = lda.scalings_[:, :n_domain_components]  # (embed_dim, n_components)
    # Orthonormalize
    domain_dirs, _ = np.linalg.qr(domain_dirs)

    # Project out: X_proj = X - (X @ V) @ V^T
    def project_out(X):
        proj_coef = X @ domain_dirs           # (N, n_components)
        return X - proj_coef @ domain_dirs.T  # (N, embed_dim) - domain component removed

    X_src_proj = project_out(X_src)
    X_tgt_proj = project_out(X_tgt)

    # Measure domain separability before/after
    lda_after = LinearDiscriminantAnalysis(n_components=1)
    lda_after.fit(np.vstack([X_src_proj, X_tgt_proj]), d_all)
    domain_pred_before = lda.predict(X_all)
    domain_pred_after  = lda_after.predict(np.vstack([X_src_proj, X_tgt_proj]))
    sep_before = accuracy_score(d_all, domain_pred_before)
    sep_after  = accuracy_score(d_all, domain_pred_after)
    log.info(f"  Domain separability: {sep_before:.4f} -> {sep_after:.4f} (lower is better)")

    return X_src_proj, X_tgt_proj, domain_dirs


# ── Method 2: Centroid Alignment ─────────────────────────────────────────────

def centroid_alignment(
    X_src: np.ndarray, y_src: np.ndarray,
    X_tgt: np.ndarray, y_tgt: np.ndarray,
    class_names: list[str],
) -> np.ndarray:
    """
    Per-class centroid alignment: translate test embeddings so that the centroid
    of each class in the test set matches the corresponding centroid in the
    source set.

    Works if P(X|Y) shifts uniformly (same crop, shifted spectral mean).
    Fails if crops look qualitatively different (then LDA or DANN is needed).

    Returns X_tgt_aligned (same shape as X_tgt).
    """
    log.info("  Centroid Alignment...")
    n_classes = len(class_names)
    X_tgt_aligned = X_tgt.copy()

    aligned_count = 0
    for cls in range(n_classes):
        src_mask = y_src == cls
        tgt_mask = y_tgt == cls
        if src_mask.sum() < 2 or tgt_mask.sum() < 2:
            log.warning(f"    {class_names[cls]}: too few samples, skipping alignment")
            continue
        src_centroid = X_src[src_mask].mean(axis=0)
        tgt_centroid = X_tgt[tgt_mask].mean(axis=0)
        shift = src_centroid - tgt_centroid
        X_tgt_aligned[tgt_mask] += shift
        aligned_count += 1
        log.info(f"    {class_names[cls]:15s}: shift norm = {np.linalg.norm(shift):.4f}")

    log.info(f"  Aligned {aligned_count}/{n_classes} classes")
    return X_tgt_aligned


# ── Method 3: DANN (Domain Adversarial) ──────────────────────────────────────

class GradientReversalLayer(torch.autograd.Function):
    """Gradient reversal: forward pass identity, backward pass negates gradient."""
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class DANNModel(nn.Module):
    """
    Domain Adversarial Neural Network (Ganin et al. 2016) on top of frozen embeddings.

    Feature extractor: Linear(embed_dim, 256) -> ReLU (shared)
    Class classifier:  Linear(256, n_classes)
    Domain classifier: Linear(256, 2) with gradient reversal

    Training: maximize class accuracy, minimize ability to distinguish domain.
    """
    def __init__(self, input_dim: int, n_classes: int, hidden_dim: int = 256):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.class_clf  = nn.Linear(hidden_dim, n_classes)
        self.domain_clf = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, x, alpha=1.0):
        feat        = self.feature(x)
        class_logit = self.class_clf(feat)
        feat_rev    = GradientReversalLayer.apply(feat, alpha)
        domain_logit = self.domain_clf(feat_rev)
        return class_logit, domain_logit


def train_dann(
    X_src: np.ndarray, y_src: np.ndarray,
    X_tgt: np.ndarray,
    n_classes: int,
    device: str,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 5e-4,
) -> DANNModel:
    """Train DANN using labeled source + unlabeled target (standard setup)."""
    model = DANNModel(X_src.shape[1], n_classes).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    cls_crit    = nn.CrossEntropyLoss()
    domain_crit = nn.CrossEntropyLoss()

    # Source dataset with domain label 0
    src_ds = TensorDataset(
        torch.tensor(X_src, dtype=torch.float32),
        torch.tensor(y_src, dtype=torch.long),
        torch.zeros(len(X_src), dtype=torch.long),  # domain 0 = source
    )
    # Target dataset (unlabeled) with domain label 1
    tgt_ds = TensorDataset(
        torch.tensor(X_tgt, dtype=torch.float32),
        torch.full((len(X_tgt),), -1, dtype=torch.long),  # no class label
        torch.ones(len(X_tgt), dtype=torch.long),          # domain 1 = target
    )

    src_ld = DataLoader(src_ds, batch_size=batch_size, shuffle=True)
    tgt_ld = DataLoader(tgt_ds, batch_size=batch_size, shuffle=True)

    for ep in range(1, epochs + 1):
        model.train()
        p = ep / epochs
        # Alpha anneals from 0 to 1 (standard DANN schedule)
        alpha = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0

        tgt_iter = iter(tgt_ld)
        for Xb, yb, db in src_ld:
            Xb, yb, db = Xb.to(device), yb.to(device), db.to(device)

            cls_logit, dom_logit_src = model(Xb, alpha)
            loss_cls    = cls_crit(cls_logit, yb)
            loss_dom_src = domain_crit(dom_logit_src, db)

            # Adversarial on target batch (unlabeled - only domain loss)
            try:
                Xt, _, dt = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_ld)
                Xt, _, dt = next(tgt_iter)
            Xt, dt = Xt.to(device), dt.to(device)
            _, dom_logit_tgt = model(Xt, alpha)
            loss_dom_tgt = domain_crit(dom_logit_tgt, dt)

            loss = loss_cls + 0.5 * (loss_dom_src + loss_dom_tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()

        if ep % 20 == 0 or ep == 1:
            log.info(f"    [DANN] ep {ep:03d} | cls={loss_cls.item():.4f} "
                     f"dom={0.5*(loss_dom_src+loss_dom_tgt).item():.4f} alpha={alpha:.3f}")

    return model


@torch.no_grad()
def predict_dann(model: DANNModel, X: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    ld  = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32)),
                     batch_size=256, shuffle=False)
    return np.concatenate([model(Xb[0].to(device))[0].argmax(1).cpu().numpy() for Xb in ld])


# ── Visualization ─────────────────────────────────────────────────────────────

def plot_embedding_shift(
    X_src: np.ndarray, X_tgt_orig: np.ndarray, X_tgt_aligned: np.ndarray,
    y_src: np.ndarray, y_tgt: np.ndarray,
    model_id: str, class_names: list[str],
):
    """PCA visualization of source vs target before and after alignment."""
    pca = PCA(n_components=2, random_state=config.RANDOM_SEED)
    X_all = np.vstack([X_src, X_tgt_orig, X_tgt_aligned])
    pca.fit(X_all)

    n_src = len(X_src)
    n_tgt = len(X_tgt_orig)

    Xs_2d   = pca.transform(X_src)
    Xt_2d   = pca.transform(X_tgt_orig)
    Xta_2d  = pca.transform(X_tgt_aligned)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    cmap   = plt.get_cmap("tab10")
    n_cls  = len(class_names)

    for cls in range(n_cls):
        color = cmap(cls / n_cls)
        sm   = y_src == cls
        tm   = y_tgt == cls
        ax1.scatter(Xs_2d[sm, 0], Xs_2d[sm, 1], c=[color], alpha=0.3, s=8, marker="o")
        ax1.scatter(Xt_2d[tm, 0], Xt_2d[tm, 1], c=[color], alpha=0.6, s=12, marker="x",
                    label=class_names[cls])
    ax1.set_title(f"[{model_id.upper()}] Source(o) vs 2024 Test(x) - BEFORE alignment")
    ax1.legend(bbox_to_anchor=(1, 1), fontsize=7)
    ax1.set_xlabel("PC1"); ax1.set_ylabel("PC2")

    for cls in range(n_cls):
        color = cmap(cls / n_cls)
        sm   = y_src == cls
        tm   = y_tgt == cls
        ax2.scatter(Xs_2d[sm, 0],  Xs_2d[sm, 1],  c=[color], alpha=0.3, s=8,  marker="o")
        ax2.scatter(Xta_2d[tm, 0], Xta_2d[tm, 1], c=[color], alpha=0.6, s=12, marker="x",
                    label=class_names[cls])
    ax2.set_title(f"[{model_id.upper()}] Source(o) vs 2024 Test(x) - AFTER centroid alignment")
    ax2.legend(bbox_to_anchor=(1, 1), fontsize=7)
    ax2.set_xlabel("PC1"); ax2.set_ylabel("PC2")

    plt.tight_layout()
    out = config.PLOTS_DIR / f"disc_embedding_shift_{model_id}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Embedding shift plot: {out}")


def plot_method_comparison(results: dict, model_id: str):
    methods = list(results.keys())
    accs    = [results[m]["accuracy"] for m in methods]
    f1s     = [results[m]["f1_macro"] for m in methods]
    x = np.arange(len(methods))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.bar(x, accs, w, color="steelblue", alpha=0.8)
    ax2.bar(x, f1s,  w, color="coral",     alpha=0.8)
    for ax, vals, title in [(ax1, accs, "Accuracy"), (ax2, f1s, "Macro-F1")]:
        ax.set_xticks(x); ax.set_xticklabels(methods, rotation=15, ha="right")
        ax.set_ylabel(title)
        ax.set_title(f"[{model_id.upper()}] 2024 Test {title} by Method")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    out = config.PLOTS_DIR / f"disc_methods_{model_id}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"  Method comparison plot: {out}")


# ── Per-model pipeline ────────────────────────────────────────────────────────

def run_disc_for_model(model_id: str, methods: list[str]) -> dict:
    log.info(f"\n{'='*60}")
    log.info(f"DISC Domain Adaptation -- {model_id.upper()}")
    log.info(f"{'='*60}")

    X_tr, y_tr, X_te, y_te, class_names = load_embeddings_filtered(model_id)
    n_classes = len(class_names)
    device    = "cuda" if torch.cuda.is_available() else "cpu"

    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    method_results = {}

    # ── Baseline (no adaptation) ──────────────────────────────────────────
    log.info("  Baseline (no adaptation)...")
    base = eval_logreg(X_tr_sc, y_tr, X_te_sc, y_te, class_names)
    method_results["Baseline"] = {k: v for k, v in base.items() if k != "clf"}
    log.info(f"  Baseline:         Acc={base['accuracy']:.4f}  F1={base['f1_macro']:.4f}")

    # ── Method 1: LDA Null-Out ────────────────────────────────────────────
    if "lda" in methods:
        log.info("\n  Method 1: LDA Null-Out...")
        for n_comp in [1]:
            X_tr_proj, X_te_proj, _ = lda_null_out(X_tr_sc, X_te_sc, n_domain_components=n_comp)
            # Re-scale after projection
            sc2 = StandardScaler()
            X_tr_p2 = sc2.fit_transform(X_tr_proj)
            X_te_p2 = sc2.transform(X_te_proj)
            res_lda = eval_logreg(X_tr_p2, y_tr, X_te_p2, y_te, class_names)
            key = f"LDA-NullOut (k={n_comp})"
            method_results[key] = {k: v for k, v in res_lda.items() if k != "clf"}
            log.info(f"  {key}: Acc={res_lda['accuracy']:.4f}  F1={res_lda['f1_macro']:.4f}")

    # ── Method 2: Centroid Alignment ─────────────────────────────────────
    if "centroid" in methods:
        log.info("\n  Method 2: Centroid Alignment...")
        X_te_aligned = centroid_alignment(X_tr_sc, y_tr, X_te_sc, y_te, class_names)
        res_ca = eval_logreg(X_tr_sc, y_tr, X_te_aligned, y_te, class_names)
        method_results["Centroid-Align"] = {k: v for k, v in res_ca.items() if k != "clf"}
        log.info(f"  Centroid-Align: Acc={res_ca['accuracy']:.4f}  F1={res_ca['f1_macro']:.4f}")

        # Visualize embedding shift
        plot_embedding_shift(X_tr_sc, X_te_sc, X_te_aligned, y_tr, y_te, model_id, class_names)

    # ── Method 3: DANN ───────────────────────────────────────────────────
    if "dann" in methods:
        log.info("\n  Method 3: DANN (Domain Adversarial)...")
        dann_model = train_dann(X_tr_sc, y_tr, X_te_sc, n_classes, device)

        preds = predict_dann(dann_model, X_te_sc, device)
        dann_acc = accuracy_score(y_te, preds)
        dann_f1  = f1_score(y_te, preds, average="macro", zero_division=0)
        dann_k   = cohen_kappa_score(y_te, preds)
        method_results["DANN"] = {
            "accuracy": round(dann_acc, 4),
            "f1_macro": round(dann_f1,  4),
            "kappa":    round(dann_k,   4),
        }
        log.info(f"  DANN:           Acc={dann_acc:.4f}  F1={dann_f1:.4f}")

        ckpt = config.CHECKPOINTS_DIR / "baseline" / f"DANN_{model_id}.pt"
        torch.save(dann_model.state_dict(), ckpt)

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_method_comparison(method_results, model_id)

    # Best method
    best_method = max(method_results, key=lambda m: method_results[m]["accuracy"])
    best_acc    = method_results[best_method]["accuracy"]
    improvement = best_acc - base["accuracy"]
    log.info(f"\n  Best method: {best_method} -> Acc={best_acc:.4f} "
             f"(+{improvement:+.4f} over baseline)")

    if improvement > 0.10:
        verdict = "DOMAIN_SIGNAL_SEPARABLE"
        msg = (f"Domain adaptation improved accuracy by {improvement:.1%}. "
               f"The FM embeddings contain a separable temporal domain signal. "
               f"This is a publishable finding: explicit domain alignment recovers "
               f"{improvement:.1%} of the lost accuracy.")
    elif improvement > 0.03:
        verdict = "PARTIAL_SEPARABILITY"
        msg = (f"Modest improvement ({improvement:.1%}). Partial separability. "
               f"Both crop and domain signals are entangled in the embedding. "
               f"Consider Fisher-LoRA for stronger adaptation (script 09).")
    else:
        verdict = "NOT_SEPARABLE"
        msg = (f"Minimal improvement ({improvement:.1%}). Crop and domain signals "
               f"are deeply entangled in the FM embedding space. "
               f"Need backbone-level adaptation (Fisher-LoRA with actual model weights).")

    log.info(f"  VERDICT: {verdict}")
    log.info(f"  {msg}")

    return {
        "model_id":     model_id,
        "n_classes":    n_classes,
        "class_names":  class_names,
        "methods":      method_results,
        "best_method":  best_method,
        "improvement":  round(improvement, 4),
        "verdict":      verdict,
        "verdict_msg":  msg,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DISC domain-invariant adaptation")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--method", nargs="+",
                        choices=["lda", "centroid", "dann"],
                        default=["lda", "centroid", "dann"],
                        help="Which methods to run (default: all three)")
    args = parser.parse_args()

    config.set_seed()

    log.info("=" * 60)
    log.info("Step 10: DISC Domain-Invariant Adaptation")
    log.info(f"  Methods: {args.method}")
    log.info("  Question: How much accuracy recovers when domain shift is removed?")
    log.info("=" * 60)

    if args.models:
        models = args.models
    else:
        models = [f.stem.replace("_train_X", "")
                  for f in config.EMBEDDINGS_DIR.glob("*_train_X.npy")]
        log.info(f"Auto-detected: {models}")

    all_results = {}
    for model_id in models:
        try:
            all_results[model_id] = run_disc_for_model(model_id, args.method)
        except FileNotFoundError as e:
            log.warning(f"Skipping {model_id}: {e}")
        except Exception as e:
            log.error(f"Failed {model_id}: {e}", exc_info=True)

    out = config.RESULTS_JSON_DIR / "disc_domain_adapt_results.json"
    with open(out, "w") as f:
        json.dump({"experiment": "DISC_DomainAdaptation", "results": all_results}, f, indent=2)
    log.info(f"Results saved: {out}")

    # Summary
    print(f"\n{'='*80}")
    print("DISC DOMAIN ADAPTATION SUMMARY (2024 Test Accuracy)")
    print(f"{'='*80}")
    print(f"{'Model':<10} {'Baseline':>9} {'LDA (k=1)':>11} {'Centroid':>10} {'DANN':>8} {'Best Improv':>12}")
    print("-" * 80)
    for m_id, res in all_results.items():
        mr    = res["methods"]
        base  = mr.get("Baseline",            {}).get("accuracy", 0)
        lda1  = mr.get("LDA-NullOut (k=1)",   {}).get("accuracy", 0)
        ca    = mr.get("Centroid-Align",       {}).get("accuracy", 0)
        dann  = mr.get("DANN",                 {}).get("accuracy", 0)
        impr  = res["improvement"]
        print(f"{m_id:<10} {base:>9.4f} {lda1:>11.4f} {ca:>10.4f} {dann:>8.4f} {impr:>+12.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
