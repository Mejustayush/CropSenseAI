#!/usr/bin/env python3
"""
25_export_serving_bundle.py
───────────────────────────
Trains the head the web application serves and exports it as a versioned bundle.

This is the bridge between the research code and `backend/`. Everything the API
needs to make an honest prediction is written into one directory:

    backend/models/rabi_gse_v1/
    ├── head.joblib       fitted classifier with predict_proba
    ├── scaler.joblib     the StandardScaler its inputs were standardised with
    ├── classes.json      ordered class names + training counts
    ├── ood_stats.npz     training mean + inverse covariance, for the novelty score
    └── manifest.json     dims, CV scores, region bbox, provenance

Why the scaler ships alongside the head: serving unscaled embeddings to a head
trained on scaled ones does not raise, it just returns plausible wrong answers
forever. `backend/app/services/classifier.py` refuses to load a bundle without
one, and this script is the only thing that writes them.

Protocol: spatial GroupKFold over KMeans blocks. Rabi has no temporal split
(`config.RABI_HAS_TEMPORAL_SPLIT = False`), and a random split leaks neighbouring
pixels of the same field between train and test — which is the leakage the
register flags. Blocks are held out whole.

The reported CV scores are the honest ones. The exported model is then refit on
all rows, because at serving time there is no held-out set to protect.

Usage (on amgpus, where the Rabi embeddings live):
    cd /home/priyanka/weak_super
    ACTIVE_DATASET=rabi python 25_export_serving_bundle.py --model gse
    ACTIVE_DATASET=rabi python 25_export_serving_bundle.py --model gse --head mlp

Then copy the bundle to the machine running the API:
    scp -r backend_models/rabi_gse_v1 <host>:.../backend/models/
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config  # noqa: E402

sys.path.insert(0, str(_here))
import rabi_data  # noqa: E402

log = logging.getLogger("export_bundle")

#: The serving backbone. AlphaEarth/GSE is best on Rabi and is fetched from
#: Earth Engine by coordinate, so the API needs no GPU. See docs/EXECUTION_PLAN.md §1.
DEFAULT_MODEL = "gse"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _build_head(kind: str, seed: int):
    """The classifier itself.

    LogisticRegression is the default deliberately: on 64-dim AlphaEarth
    embeddings with a heavily imbalanced 10-class target, it is within noise of
    the alternatives, calibrates far better, and `predict_proba` is meaningful
    rather than an argmax dressed up as a distribution. Calibration matters here
    because the UI abstains on low confidence.

    `class_weight="balanced"` because Wheat is 13,590 rows against Fallow's 104.
    Without it the head collapses onto Wheat and macro-F1 goes to the floor.
    """
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            max_iter=5000, C=1.0, class_weight="balanced", random_state=seed
        )
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier

        return MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=600,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=seed,
        )
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"unknown head '{kind}'; use logreg, mlp or rf")


def cross_validate(X, y, coords, head_kind, n_blocks, n_splits, seed) -> dict:
    """Honest spatial CV. Returns per-fold and aggregate scores."""
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    blocks = rabi_data.spatial_blocks(
        coords, n_blocks=n_blocks, seed=seed, cache_dir=config.EMBEDDINGS_DIR
    )

    accs, f1s, kappas = [], [], []
    for fold, (tr, te) in enumerate(
        GroupKFold(n_splits=n_splits).split(X, y, groups=blocks), start=1
    ):
        # Refit the scaler inside every fold. Fitting it once on all rows leaks
        # test-set statistics into training and inflates every number below.
        scaler = StandardScaler().fit(X[tr])
        head = _build_head(head_kind, seed).fit(scaler.transform(X[tr]), y[tr])
        pred = head.predict(scaler.transform(X[te]))

        acc = accuracy_score(y[te], pred)
        f1 = f1_score(y[te], pred, average="macro", zero_division=0)
        kappa = cohen_kappa_score(y[te], pred)
        accs.append(acc)
        f1s.append(f1)
        kappas.append(kappa)
        log.info(
            "  fold %d/%d  acc %.4f  macroF1 %.4f  kappa %.4f  (n_test=%d)",
            fold,
            n_splits,
            acc,
            f1,
            kappa,
            len(te),
        )

    return {
        "protocol": f"spatial GroupKFold, {n_splits} folds over {n_blocks} KMeans blocks",
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s)), 4),
        "kappa_mean": round(float(np.mean(kappas)), 4),
        "per_fold_accuracy": [round(float(a), 4) for a in accs],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Export a serving bundle for the web API")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="backbone id (default: gse)")
    ap.add_argument(
        "--head", default="logreg", choices=["logreg", "mlp", "rf"], help="classifier"
    )
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--bundle-id", default=None, help="bundle name (default: rabi_{model}_v1)")
    ap.add_argument("--n-blocks", type=int, default=20)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-cv", action="store_true", help="export without scoring")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s"
    )

    if config.ACTIVE_DATASET != "rabi":
        log.error(
            "ACTIVE_DATASET is '%s'. This exports the UP Rabi head; re-run with "
            "ACTIVE_DATASET=rabi.",
            config.ACTIVE_DATASET,
        )
        return 1

    import joblib
    from sklearn.preprocessing import StandardScaler

    bundle_id = args.bundle_id or f"rabi_{args.model}_v1"
    out_dir = Path(args.out) if args.out else _here.parent / "backend_models" / bundle_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load ─────────────────────────────────────────────────────────────────
    # GSE carries NaN rows where the cloud fetch found no coverage, so it must be
    # restricted to the clean index — load_rabi_embeddings raises otherwise.
    restrict_idx = None
    clean_path = Path(config.EMBEDDINGS_DIR) / config.RABI_META_CLEAN_IDX
    if clean_path.exists():
        restrict_idx = np.load(clean_path)
        log.info("Restricting to the clean index: %d rows", len(restrict_idx))

    X, y, class_names = rabi_data.load_rabi_embeddings(
        args.model, config=config, restrict_idx=restrict_idx
    )
    coords = rabi_data.load_rabi_coords(config, restrict_idx=restrict_idx)

    if len(coords) != len(X):
        raise RuntimeError(
            f"coords ({len(coords)}) and embeddings ({len(X)}) disagree — the aligned "
            "index is stale."
        )

    counts = np.bincount(y, minlength=len(class_names)).tolist()
    log.info(
        "Loaded %s: %d rows, %d dims, %d classes", args.model, len(X), X.shape[1], len(class_names)
    )
    for name, count in zip(class_names, counts):
        log.info("    %-20s %6d", name, count)

    # ── Honest CV ────────────────────────────────────────────────────────────
    cv_scores = None
    if not args.skip_cv:
        log.info("Cross-validating (%s head, spatial protocol)…", args.head)
        cv_scores = cross_validate(
            X, y, coords, args.head, args.n_blocks, args.n_splits, args.seed
        )
        log.info(
            "  CV: acc %.4f ± %.4f | macroF1 %.4f | kappa %.4f",
            cv_scores["accuracy_mean"],
            cv_scores["accuracy_std"],
            cv_scores["macro_f1_mean"],
            cv_scores["kappa_mean"],
        )

    # ── Refit on everything for serving ──────────────────────────────────────
    # No held-out set to protect at inference time, so withholding rows here
    # would only make the deployed model worse than the one just measured.
    log.info("Refitting on all %d rows for deployment…", len(X))
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    head = _build_head(args.head, args.seed).fit(Xs, y)

    # ── OOD statistics, in the same space the head sees ──────────────────────
    mean = Xs.mean(axis=0)
    cov = np.cov(Xs, rowvar=False) + np.eye(Xs.shape[1]) * 1e-6
    np.savez(out_dir / "ood_stats.npz", mean=mean, inv_cov=np.linalg.inv(cov))

    joblib.dump(head, out_dir / "head.joblib")
    joblib.dump(scaler, out_dir / "scaler.joblib")

    (out_dir / "classes.json").write_text(
        json.dumps(
            {
                "classes": [
                    {"index": i, "name": name, "train_count": int(count)}
                    for i, (name, count) in enumerate(zip(class_names, counts))
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # The region the head is actually trained on, measured from the data rather
    # than assumed. The API refuses polygons outside it.
    lon_min, lat_min = coords.min(axis=0)
    lon_max, lat_max = coords.max(axis=0)

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model_id": bundle_id,
                "backbone": args.model,
                "embed_dim": int(X.shape[1]),
                "n_classes": len(class_names),
                "head": args.head,
                "version": datetime.now(timezone.utc).strftime("%Y.%m.%d"),
                "placeholder": False,
                "trained_on": f"UP Rabi ground truth, {len(X)} fields",
                "protocol": cv_scores["protocol"] if cv_scores else None,
                "cv_scores": cv_scores,
                "region_bbox": [
                    round(float(lon_min), 4),
                    round(float(lat_min), 4),
                    round(float(lon_max), 4),
                    round(float(lat_max), 4),
                ],
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "source_script": Path(__file__).name,
                "git_sha": _git_sha(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    log.info("Bundle written to %s", out_dir)
    log.info("  region bbox: %.3f,%.3f → %.3f,%.3f", lon_min, lat_min, lon_max, lat_max)
    log.info("")
    log.info("Next: copy to the API host and point ACTIVE_MODEL_ID at it:")
    log.info("    scp -r %s <host>:.../backend/models/", out_dir)
    log.info("    # backend/.env →  ACTIVE_MODEL_ID=%s", bundle_id)
    log.info("  Then align the region guard with the bbox above:")
    log.info("    REGION_MIN_LON=%.2f  REGION_MIN_LAT=%.2f", lon_min, lat_min)
    log.info("    REGION_MAX_LON=%.2f  REGION_MAX_LAT=%.2f", lon_max, lat_max)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
