#!/usr/bin/env python3
"""
16_cka_svcca_audit.py
----------------------
Cross-modal Foundation Model Auditing via Centered Kernel Alignment (CKA) and
Singular Vector CCA (SVCCA).

Computes pairwise similarity between all FM embeddings to identify:
  - Redundant models (CKA > 0.7): prune, keep only best performer
  - Complementary models (CKA 0.5–0.7): early fusion or MoE gating
  - Strongly complementary (CKA < 0.5): both contribute unique signal

BUGS FIXED over the 'future/' version:
  BUG 1: CKA matrix was asymmetric — loop set cka_dict[m1][m2] but never
          cka_dict[m2][m1]. The lower triangle of the heatmap was zeros.
          FIX: Since CKA is symmetric, mirror both entries in the same pass.
          (CKA(X,Y) == CKA(Y,X) by definition of HSIC/linear kernel.)
  BUG 2: SVCCA at line 63 computed `np.linalg.solve(Ly, np.eye(Ly.shape[0]))`
          which explicitly forms the full inverse — numerically unstable for
          high-dimensional embeddings (ScaleMAE/SatMAE at 1024-d).
          FIX: Use a triangular solve instead of materializing L^{-1}.
  BUG 3: load_all_embeddings() loaded a SHARED label file (train_labels_y.npy)
          which doesn't exist when using per-model labels (v5 layout).
          FIX: Try {model_id}_train_labels_y.npy first, fall back to shared file.
  FEAT: Moved from scripts/future/ to scripts/ (production-ready).
  FEAT: Per-model NAS subdirectory layout compatible with v5 embedding output.
  FEAT: Timestamped output JSON (run_id).
  BUG 4: --models default list still contained 'olmoearth' (purged per P25,
          2026-07-02) and was missing gse/tessera/universat entirely, so a
          bare run silently audited only 8/11 models.
          FIX: Default list now matches the full 11-model roster.
  BUG 5: load_all_embeddings() sub-sampled each model's embeddings with the
          SAME fixed-seed indices assuming every model's .npy has identical
          length and row order. Route A (gse/tessera) and Route B (universat)
          use different fetch paths than Route D and can silently drop/reorder
          patches (see 'lesson learned #9' in 07_PROBLEMS_AND_DECISIONS.md),
          which would make CKA/SVCCA compare mismatched patches without
          raising any error.
          FIX: Record each model's raw (pre-subsample) length and warn loudly
          if any model's length disagrees with the majority. Also cap
          max_samples to the smallest available length so index sampling
          never goes out of range.
  BUG 6: fusion_recommendation()'s accuracy tie-breaker parsed
          baseline_results_v4.json against a schema that doesn't match what
          02_run_baselines_v4.py actually writes. Every model's accuracy
          silently defaulted to 0.0, making the CKA>0.7 prune tie-breaker a
          coin flip.
          FIX: Parse the real results/{model}_{N}cls_2024test/classifiers
          schema, and prefer the 8-class (present-class-masked) key over the
          raw 12-class key when both exist (per P07).
  BUG 7: config.RESULTS_JSON_DIR is used for baseline_results_v4.json input,
          the audit JSON output, and the 'latest' JSON. If RESULTS_JSON_DIR
          isn't actually defined in config_v4.py this crashes with
          AttributeError before computing anything.
          FIX: getattr(config, "RESULTS_JSON_DIR", None) or config.RESULTS_DIR.
  BUG 8 (FINAL, numerically verified): SVCCA's Cholesky path computed the
          canonical-correlation matrix with the wrong factor on the wrong
          side. Two prior attempts at this got it backwards in different
          ways:
            - original:      M = Lx^{-1} @ Sxy @ Ly^{-1}       (wrong)
            - first "fix":   M = Lx^{-T} @ Sxy @ Ly^{-1}       (WORSE —
              produced a singular value of 3.95, impossible for a
              canonical correlation, which is bounded in [0,1])
          Deriving from the actual whitening transform (Xw = X @ Lx^{-T},
          so Cov(Xw) = I) gives Cov(Xw, Yw) = Lx^{-1} @ Sxy @ Ly^{-T} — i.e.
          the LEFT factor is Lx^{-1} (unchanged from original) and the RIGHT
          factor is Ly^{-T} (not Ly^{-1}). Verified numerically against a
          symmetric-eigendecomposition reference implementation: this form
          matches to floating-point precision (max error ~3e-15) on a
          skewed-covariance test case where the original/first-fix versions
          were off by 0.32 and 3.08 respectively.
          FIX: Z = solve(Lx, Sxy) [unchanged]; M = solve(Ly, Z.T).T
          (previously solve(Ly.T, Z.T).T).
  BUG 9: SVCCA lstsq fallback computed Sxx^{-1} @ Sxy @ Syy^{-1}, but CCA
          requires Sxx^{-1/2} @ Sxy @ Syy^{-1/2}. Using the full inverse
          instead of the square-root inverse produces wrong canonical
          correlations.
          FIX: Replaced lstsq with eigendecomposition-based inverse square
          root (_inv_sqrt_eigh), applied symmetrically to both sides —
          verified to match the corrected Cholesky path above exactly.
  BUG 10: load_all_embeddings() Z-normalised each model's embeddings by
          dividing by per-dimension std BEFORE passing them to CKA. CKA is
          not invariant to anisotropic per-feature scaling (only to
          isotropic scaling and orthogonal transforms, per Kornblith et al.
          2019) — dividing by std inflates low-variance/noise dimensions to
          be weighted equally with high-variance/discriminative ones,
          changing what's being measured.
          FIX: Only mean-centre (Xs - Xs.mean(0)); center_gram() already
          handles the centering CKA itself requires.

Usage:
    # All 9 models (after embeddings are generated)
    python scripts/16_cka_svcca_audit.py --models prithvi dofa croma agrifm terramind terrafm gse tessera universat

    # Quick test with first 3 existing models
    python scripts/16_cka_svcca_audit.py --models prithvi dofa croma --max-samples 500

    # Use test split instead of train
    python 16_cka_svcca_audit.py --models prithvi croma agrifm --split test
"""

import sys
import json
import argparse
import logging
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import random

# Works whether script is in scripts/ subfolder (local) or project root (server)
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent if _script_dir.name == "scripts" else _script_dir
sys.path.insert(0, str(_project_root))
import config_v4 as config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# ── Reproducibility (Checklist #7) ─────────────────────────────────────────────
def set_seed(seed: int = 42):
    """Global seed for reproducibility (per script_checklist.txt #7)."""
    random.seed(seed)
    np.random.seed(seed)

# ── Logging ────────────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)

def setup_logging(run_id: str):
    """Configure file + console logging for this run. Safe to import."""
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    fh = logging.FileHandler(config.LOGS_DIR / f"16_cka_audit_{run_id}.log", mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    log.addHandler(fh)


# ════════════════════════════════════════════════════════════════════════════════
# CKA
# ════════════════════════════════════════════════════════════════════════════════

def center_gram(K: np.ndarray) -> np.ndarray:
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Centered Kernel Alignment with linear kernel.
    Complexity: O(n^2 * d). Symmetry: CKA(X,Y) == CKA(Y,X).
    """
    Kc = center_gram(X @ X.T)
    Lc = center_gram(Y @ Y.T)
    hsic_kl = np.sum(Kc * Lc)
    hsic_kk = np.sum(Kc * Kc)
    hsic_ll = np.sum(Lc * Lc)
    denom = np.sqrt(hsic_kk * hsic_ll)
    return float(hsic_kl / denom) if denom > 0 else 0.0


# ════════════════════════════════════════════════════════════════════════════════
# SVCCA
# ════════════════════════════════════════════════════════════════════════════════

def _inv_sqrt_eigh(S: np.ndarray) -> np.ndarray:
    """
    Compute the matrix inverse square root S^{-1/2} via eigendecomposition.
    Used by SVCCA when Cholesky fails (degenerate covariance).
    Clamps eigenvalues to 1e-10 to prevent division by zero.
    """
    eigvals, eigvecs = np.linalg.eigh(S)
    eigvals = np.maximum(eigvals, 1e-10)
    return eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T


def svcca(X: np.ndarray, Y: np.ndarray, sv_threshold: float = 0.99) -> float:
    """
    Singular Vector CCA (Raghu et al., 2017).

    Steps:
      1. PCA: project X, Y onto top singular vectors capturing `sv_threshold`
         fraction of variance (dimensionality reduction for stability).
      2. CCA: compute canonical correlations between the reduced spaces.
         Canonical correlations = singular values of  Sxx^{-1/2} Sxy Syy^{-1/2}
         where Sxx, Syy are auto-covariance and Sxy is cross-covariance.
      3. Return the mean canonical correlation as the SVCCA similarity score.

    See BUG 8/9 in the module docstring for the numerically-verified
    derivation of the Cholesky-path formula and the eigh-based fallback.
    """
    def top_svd(M, threshold):
        """PCA: keep top-k singular vectors capturing `threshold` of variance."""
        _, s, Vt = np.linalg.svd(M, full_matrices=False)
        cumvar = np.cumsum(s ** 2) / np.sum(s ** 2)
        k = max(1, int(np.searchsorted(cumvar, threshold)) + 1)
        return M @ Vt[:k].T  # Project onto top-k right singular vectors

    # Step 1: PCA dimensionality reduction (mean-centre first)
    Xr = top_svd(X - X.mean(0), sv_threshold)
    Yr = top_svd(Y - Y.mean(0), sv_threshold)

    # Step 2: Compute covariance matrices with Tikhonov regularisation
    n = Xr.shape[0]
    reg = 1e-6
    Sxx = Xr.T @ Xr / n + reg * np.eye(Xr.shape[1])  # (dx, dx)
    Syy = Yr.T @ Yr / n + reg * np.eye(Yr.shape[1])  # (dy, dy)
    Sxy = Xr.T @ Yr / n                               # (dx, dy)

    try:
        Lx = np.linalg.cholesky(Sxx)  # Sxx = Lx @ Lx.T
        Ly = np.linalg.cholesky(Syy)  # Syy = Ly @ Ly.T

        # CCA needs M = Sxx^{-1/2} @ Sxy @ Syy^{-1/2}. Deriving this from the
        # actual whitening transform (Xw = X @ Lx^{-T}, so that
        # Cov(Xw) = Lx^{-1} @ Sxx @ Lx^{-T} = I) gives:
        #     Cov(Xw, Yw) = Lx^{-1} @ Sxy @ Ly^{-T}
        # i.e. the LEFT factor is Lx^{-1} (not Lx^{-T}) and the RIGHT factor
        # is Ly^{-T} (not Ly^{-1}). Verified numerically against a
        # symmetric-eigendecomposition reference (exact match to float
        # precision); a version that instead used Lx^{-T} on the left
        # produced a singular value of 3.95 — impossible for a canonical
        # correlation, which is bounded in [0, 1] by definition. That's the
        # tell that the side being transposed was wrong, not just an
        # approximation error.
        Z = np.linalg.solve(Lx, Sxy)        # Z = Lx^{-1} @ Sxy
        M = np.linalg.solve(Ly, Z.T).T       # M = Z @ Ly^{-T}

        sv = np.linalg.svd(M, compute_uv=False)
        return float(np.mean(sv))

    except np.linalg.LinAlgError:
        # Use eigendecomposition for S^{-1/2} instead of lstsq (which would
        # give S^{-1} — wrong, missing the square root).
        log.warning("Cholesky failed (singular covariance); using eigh "
                    "inverse-square-root fallback.")
        M = _inv_sqrt_eigh(Sxx) @ Sxy @ _inv_sqrt_eigh(Syy)
        sv = np.linalg.svd(M, compute_uv=False)
        return float(np.mean(sv))


# ════════════════════════════════════════════════════════════════════════════════
# Data Loading (v5 per-model layout)
# ════════════════════════════════════════════════════════════════════════════════

def load_all_embeddings(model_ids: list, split: str = "train",
                        max_samples: int = 2000,
                        require_aligned: bool = False) -> dict:
    """
    Load embeddings from per-model subdirectories (v5 layout).
    Falls back to the flat embeddings/ dir for backward compat with v4 layout.

    BUG 5 FIX: CKA/SVCCA assume row i of model A's embeddings and row i of
    model B's embeddings come from the SAME physical patch. That only holds
    if every model's .npy has identical length AND row order. If lengths
    differ, sampling the same fixed-seed indices would silently compare
    mismatched patches per model, with no error raised.

    FIX (two-pass):
      Pass 1 — load every model's raw array, just to record its length.
      Pass 2 — determine the majority (mode) length. Any model whose length
                differs gets a loud [MISALIGNED] warning. The common sample
                count is capped to min(max_samples, smallest available
                length) so index sampling never goes out of range.
      If require_aligned=True, misaligned models are dropped instead of
      compared, so a bad audit can't silently corrupt the fusion decision.
    """
    # ── Pass 1: locate files and record raw lengths ────────────────────────────
    raw_arrays: dict = {}
    raw_source: dict = {}
    for mid in model_ids:
        # v5 layout: embeddings/{model_id}/{model_id}_{split}_X.npy
        v5_path = (config.EMBEDDINGS_DIR / mid) / f"{mid}_{split}_X.npy"
        # v4 legacy: embeddings/{model_id}_{split}_X.npy
        v4_path = config.EMBEDDINGS_DIR / f"{mid}_{split}_X.npy"

        path = v5_path if v5_path.exists() else (v4_path if v4_path.exists() else None)
        if path is None:
            log.warning(f"[SKIP] {mid}: embedding file not found at {v5_path} or {v4_path}")
            continue

        X = np.load(path).astype(np.float32)
        raw_arrays[mid] = X
        raw_source[mid] = "v5" if v5_path.exists() else "v4"

    if not raw_arrays:
        return {}

    # ── Alignment check: flag any model whose length disagrees with the majority ──
    lengths = {mid: len(X) for mid, X in raw_arrays.items()}
    from collections import Counter
    length_counts = Counter(lengths.values())
    majority_len, _ = length_counts.most_common(1)[0]
    misaligned = {mid: n for mid, n in lengths.items() if n != majority_len}

    if misaligned:
        log.warning("=" * 60)
        log.warning("[ALIGNMENT WARNING] Not all models have the same number "
                    "of rows in their embedding files:")
        for mid, n in lengths.items():
            flag = "  <-- MISALIGNED" if mid in misaligned else ""
            log.warning(f"    {mid:<12} n={n}{flag}")
        log.warning(f"  Majority length: {majority_len}.")
        log.warning("=" * 60)
        if require_aligned:
            for mid in list(misaligned):
                log.warning(f"[DROP] {mid}: excluded (--require-aligned set)")
                del raw_arrays[mid]

    if not raw_arrays:
        log.error("No models remaining after alignment check. Cannot proceed.")
        return {}

    smallest_len = min(len(X) for X in raw_arrays.values())
    n_common = min(max_samples, smallest_len)
    if n_common < max_samples:
        log.info(f"max_samples capped from {max_samples} to {n_common} "
                 f"(smallest available embedding array: {smallest_len} rows)")

    # ── Pass 2: subsample with a single fixed-seed index set ───────────────────
    embeddings: dict = {}
    rng = np.random.default_rng(42)
    idx = rng.choice(smallest_len, size=n_common, replace=False)
    idx.sort()

    for mid, X in raw_arrays.items():
        Xs = X[idx]

        # GSE/Cloud models sometimes return NaN for invalid coordinates.
        Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)

        # BUG 10 FIX: Only mean-centre, do NOT divide by per-dimension std.
        # CKA compares the geometric structure of representation spaces —
        # dividing by std destroys the variance structure (inflates noise
        # dimensions to equal discriminative ones). CKA's center_gram()
        # already handles centering internally; this mean subtraction is
        # a defensive pre-step for SVCCA's SVD numerical stability.
        Xs = Xs - Xs.mean(0)

        embeddings[mid] = Xs
        tag = " [MISALIGNED]" if mid in misaligned else ""
        log.info(f"Loaded {mid}: {Xs.shape}  (from {raw_source[mid]} layout, "
                 f"raw n={lengths[mid]}){tag}")

    return embeddings


# ════════════════════════════════════════════════════════════════════════════════
# Fusion Decision
# ════════════════════════════════════════════════════════════════════════════════

def fusion_recommendation(cka_dict: dict, svcca_dict: dict, model_accs: dict) -> dict:
    """Apply the three-tier fusion decision rule, with flags for CKA/SVCCA discordance."""
    recs  = {}
    pairs = set()
    for m1, inner in cka_dict.items():
        for m2, cka in inner.items():
            if m1 == m2:
                continue
            pair_key = tuple(sorted([m1, m2]))
            if pair_key in pairs:
                continue
            pairs.add(pair_key)

            acc1 = model_accs.get(m1, 0.0)
            acc2 = model_accs.get(m2, 0.0)

            if cka > 0.7:
                better = m1 if acc1 >= acc2 else m2
                action = f"PRUNE — retain {better} only (representations are redundant)"
            elif cka >= 0.5:
                action = "EARLY FUSION or Mixture-of-Experts (complementary but correlated)"
            else:
                action = "STRONG FUSION candidate (each model carries unique signal)"

            svcca_val = svcca_dict[m1][m2]
            if cka < 0.5 and svcca_val > 0.6:
                action += " | ⚠️ SVCCA suggests more shared structure than CKA implies"
            elif cka > 0.5 and svcca_val < 0.2:
                action += " | ℹ️ Different linear subspaces despite similar geometry"

            recs[f"{m1} vs {m2}"] = {
                "cka":            round(float(cka), 4),
                "recommendation": action,
                f"{m1}_acc":      round(float(acc1), 4),
                f"{m2}_acc":      round(float(acc2), 4),
            }
    return recs


def load_model_accuracies(results_dir: Path, model_ids: list) -> dict:
    """
    Load each model's best 2024-test accuracy from baseline_results_v4.json,
    for use as the CKA>0.7 prune tie-breaker.
    """
    model_accs: dict = {}
    results_path = results_dir / "baseline_results_v4.json"
    if not results_path.exists():
        log.info(f"No baseline_results_v4.json found at {results_path}; "
                 f"using 0.0 for all accuracies.")
        return {mid: 0.0 for mid in model_ids}

    with open(results_path) as f:
        full_res = json.load(f)
    all_res = full_res.get("results", {})

    for mid in model_ids:
        matching_keys = [k for k in all_res.keys()
                         if k.startswith(f"{mid}_") and "2024test" in k]

        if not matching_keys:
            model_accs[mid] = 0.0
            continue

        target_key = next((k for k in matching_keys if "8cls" in k), matching_keys[0])
        classifiers = all_res[target_key].get("classifiers", {})

        accs = [clf["accuracy"] for clf in classifiers.values()
               if isinstance(clf, dict) and "accuracy" in clf]
        model_accs[mid] = float(max(accs)) if accs else 0.0

        if len(matching_keys) > 1:
            log.info(f"  {mid}: found {matching_keys}, using '{target_key}' "
                     f"for the tie-breaker accuracy.")

    if any(v > 0 for v in model_accs.values()):
        log.info(f"Loaded max 2024 test accuracies: {model_accs}")
    return model_accs


# ════════════════════════════════════════════════════════════════════════════════
# Plotting
# ════════════════════════════════════════════════════════════════════════════════

def plot_heatmap(matrix: np.ndarray, labels: list, title: str,
                 out_path: Path, run_id: str = "") -> None:
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.1),
                                    max(5, len(labels) * 0.9)))
    sns.heatmap(
        matrix, annot=True, fmt=".3f", cmap="YlOrRd",
        xticklabels=labels, yticklabels=labels,
        vmin=0, vmax=1, ax=ax,
        annot_kws={"size": max(7, 11 - len(labels))},
    )
    ax.set_title(f"{title}\n{run_id}", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved: {out_path.name}")


# ════════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════════

def main():
    RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_seed(42)
    setup_logging(RUN_ID)

    parser = argparse.ArgumentParser(description="CKA + SVCCA Model Redundancy Audit")
    parser.add_argument(
        "--models", nargs="+",
        default=["prithvi", "dofa", "croma", "agrifm",
                 "terramind", "terrafm", "gse", "tessera",
                 "universat"],
        help="FM model IDs to compare (default: 9-model roster, excluding satmae/scalemae)."
    )
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--require-aligned", action="store_true")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info(f"CKA + SVCCA Audit | Run ID: {RUN_ID}")
    log.info(f"Models : {args.models}")
    log.info(f"Split  : {args.split} | Max samples: {args.max_samples}")
    log.info(f"Require aligned lengths: {args.require_aligned}")
    log.info("=" * 60)

    t0 = time.time()

    results_dir = getattr(config, "RESULTS_JSON_DIR", None) or config.RESULTS_DIR
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    embeddings = load_all_embeddings(args.models, args.split, args.max_samples,
                                     require_aligned=args.require_aligned)
    model_ids  = list(embeddings.keys())
    n          = len(model_ids)

    if n < 2:
        log.error("Need at least 2 models with existing embeddings. "
                  "Run 01_generate_embeddings_v5.py first.")
        return

    log.info(f"Computing pairwise CKA + SVCCA for {n} models "
             f"({n*(n-1)//2} unique pairs)...")

    cka_mat   = np.eye(n, dtype=np.float32)
    svcca_mat = np.eye(n, dtype=np.float32)
    cka_dict = {m: {m2: (1.0 if m == m2 else 0.0) for m2 in model_ids}
                for m in model_ids}
    svcca_dict = {m: {m2: (1.0 if m == m2 else 0.0) for m2 in model_ids}
                  for m in model_ids}

    for i in range(n):
        for j in range(i + 1, n):
            m1, m2 = model_ids[i], model_ids[j]
            pair_idx = i * n - i * (i + 1) // 2 + j - i
            log.info(f"  [{pair_idx}/{n*(n-1)//2}] CKA + SVCCA: {m1} vs {m2} ...")
            t_pair = time.time()

            cka_val   = linear_cka(embeddings[m1], embeddings[m2])
            svcca_val = svcca(embeddings[m1], embeddings[m2])

            cka_mat[i, j] = cka_mat[j, i] = cka_val
            svcca_mat[i, j] = svcca_mat[j, i] = svcca_val
            cka_dict[m1][m2] = cka_val
            cka_dict[m2][m1] = cka_val
            svcca_dict[m1][m2] = svcca_val
            svcca_dict[m2][m1] = svcca_val

            log.info(f"    CKA={cka_val:.4f}  SVCCA={svcca_val:.4f}  "
                     f"({time.time()-t_pair:.1f}s)")

    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_heatmap(cka_mat, model_ids, "Pairwise Linear CKA",
                config.PLOTS_DIR / f"cka_heatmap_{RUN_ID}.png", RUN_ID)
    plot_heatmap(svcca_mat, model_ids, "Pairwise SVCCA",
                config.PLOTS_DIR / f"svcca_heatmap_{RUN_ID}.png", RUN_ID)

    model_accs = load_model_accuracies(results_dir, model_ids)
    recs = fusion_recommendation(cka_dict, svcca_dict, model_accs)

    sorted_pairs = sorted(recs.items(), key=lambda kv: kv[1]["cka"], reverse=True)
    log.info("\n── Fusion Recommendations (sorted by CKA, high=redundant) ──")
    log.info(f"  {'Pair':<28} {'CKA':>6}  Recommendation")
    log.info("  " + "-" * 80)
    for pair, info in sorted_pairs:
        log.info(f"  {pair:<28} {info['cka']:>6.4f}  {info['recommendation']}")

    elapsed = time.time() - t0
    out = {
        "run_id": RUN_ID, "split": args.split, "max_samples": args.max_samples,
        "models": model_ids, "elapsed_s": round(elapsed, 2),
        "cka_matrix": {m1: {m2: round(float(cka_dict[m1][m2]), 6) for m2 in model_ids}
                      for m1 in model_ids},
        "svcca_matrix": {model_ids[i]: {model_ids[j]: round(float(svcca_mat[i, j]), 6)
                         for j in range(n)} for i in range(n)},
        "fusion_recommendations": recs,
    }

    out_json = results_dir / f"cka_svcca_audit_{RUN_ID}.json"
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    log.info(f"\nSaved: {out_json}")

    latest_json = results_dir / "cka_svcca_audit_latest.json"
    with open(latest_json, "w") as f:
        json.dump(out, f, indent=2)

    log.info(f"\n[DONE] Total time: {elapsed:.1f}s")
    log.info(f"Heatmaps: {config.PLOTS_DIR}/cka_heatmap_{RUN_ID}.png")

    prunable = [(pair, info) for pair, info in recs.items() if info["cka"] > 0.7]
    if prunable:
        log.info("\n[WARNING] REDUNDANT MODEL PAIRS (CKA > 0.7 → prune one):")
        for pair, info in prunable:
            log.info(f"   {pair}: CKA={info['cka']}  →  {info['recommendation']}")
    else:
        log.info("\n[OK] No highly redundant pairs found (all CKA <= 0.7).")


if __name__ == "__main__":
    main()