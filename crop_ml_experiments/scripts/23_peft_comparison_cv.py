#!/usr/bin/env python3
"""
23_peft_comparison_cv.py
------------------------
Head-to-head comparison of the four PEFT methods under ONE identical protocol:

    lora         standard LoRA        (base frozen, fresh adapters, no EWC)
    fisher_lora  TRUE Fisher-LoRA     (base TRAINABLE + Fisher-EWC, fresh adapters)
    dora         standard DoRA        (base frozen, fresh adapters + magnitude)
    fisher_dora  TRUE Fisher-DoRA     (base TRAINABLE + Fisher-EWC, DoRA adapters)

Method implementations live in `peft_methods.py`; this file only supplies data,
folds and reporting. That separation is deliberate - see the module docstring of
peft_methods.py for why four separate scripts caused a real, quantified error
(+1.47 accuracy points of test-set leakage in the DoRA scripts, larger than the
~0.5 point effect being claimed for Fisher).

PROTOCOL
  Few-shot domain adaptation. For each CV fold:
    1. Pre-train the full model on the SOURCE split (all weights unfrozen) -> theta*
    2. Estimate the diagonal Fisher on the source split
    3. Sample `n_shot` labelled examples per class from the TARGET split (support)
    4. Adapt with each method on the support set only
    5. Evaluate ONCE on the remaining target rows (disjoint from the support set)
  `n_shot=0` is the frozen source model applied directly - the no-adaptation baseline.

  Model selection during adaptation uses the SUPPORT set only. `peft_methods.finetune`
  has no `X_eval` parameter at all, so the held-out split cannot reach it.

CROSS-VALIDATION
  DACIA (ACTIVE_DATASET=dacia, default):
    Temporal - leave-one-year-out over metadata_years.npy
    Spatial  - 5-fold GroupKFold over metadata_patch_ids.npy
  Rabi (ACTIVE_DATASET=rabi):
    Temporal - NOT AVAILABLE. Single season, so leave-one-year-out is undefined.
    Spatial  - 5-fold GroupKFold over KMeans blocks of the lon/lat centroids.

MODEL SELECTION FOR DACIA (why some models are excluded by default)
  Measured distinct-row counts on DACIA's 5,431 training patches:
    croma/dofa/prithvi/terrafm/universat 5431 (100%) | terramind 4040 (74.4%)
    gse 957 (17.6%) | agrifm 715 (13.2%) | tessera 373 (6.9%) | scalemae 1 (0.0%)
  DACIA's patches are dense sub-tiles of only ~108 field centroids, so a
  coordinate-keyed model cannot return more than ~373 distinct vectors - `tessera`
  returns exactly that. This is DATASET GEOMETRY, not an extraction bug, and
  re-extracting reproduces it. Scores for such models are meaningless (it is what
  produced GSE's fake 0.000 kappa, twice misdiagnosed as the model being incapable).
  `scalemae` returning ONE vector for all 5,431 patches is a genuine extraction
  failure. Defaults therefore exclude gse, tessera, agrifm, scalemae and satmae.

Input:
  DACIA: {model}_train_X.npy / _test_X.npy + metadata_years.npy + metadata_patch_ids.npy
  Rabi : aligned arrays via rabi_data.py

Output (all RUN_ID-stamped, nothing ever overwritten - checklist #12/#13/#15):
  results/results_json/peft_comparison_{exp}_{RUN_ID}.json
  results_tables/peft_comparison_{exp}_{RUN_ID}.md
  results/logs/23_peft_comparison_{exp}_{RUN_ID}.log
  results/plots/peft_{protocol}_{model}_{RUN_ID}.png

Usage:
    cd crop_ml_experiments
    # DACIA, all four methods, full grid
    python 23_peft_comparison_cv.py \
        --models croma dofa prithvi terrafm universat terramind \
        --methods lora fisher_lora dora fisher_dora \
        --ranks 4 8 16 --shots 0 1 5 10 15 20 --n-runs 3 --exp-name dacia_full

    # Rabi (spatial only)
    ACTIVE_DATASET=rabi python 23_peft_comparison_cv.py \
        --models croma dofa prithvi terrafm universat terramind \
        --methods lora fisher_lora dora fisher_dora --exp-name rabi_full
"""
import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _preparse_dataset():
    """
    Resolve `--dataset` BEFORE config_v4 is imported, and return it.

    config_v4 reads ACTIVE_DATASET from the environment AT IMPORT TIME and derives
    EMBEDDINGS_DIR from it on the spot, so a value argparse produces later would arrive
    after every path is already fixed. Translating the flag into the environment
    variable here keeps config_v4 the single source of truth for path logic instead of
    duplicating it in each script. argparse still declares `--dataset`, so it is
    validated, documented in --help, and recorded in the results JSON.

    Absent the flag, the ACTIVE_DATASET environment variable still works exactly as
    before, so `ACTIVE_DATASET=rabi python 23_...py` keeps functioning.
    """
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok == "--dataset" and i + 1 < len(argv):
            val = argv[i + 1].lower()
        elif tok.startswith("--dataset="):
            val = tok.split("=", 1)[1].lower()
        else:
            continue
        if val not in ("dacia", "rabi"):
            sys.exit(f"--dataset must be 'dacia' or 'rabi', got {val!r}")
        os.environ["ACTIVE_DATASET"] = val
        return val
    return None


_PREPARSED_DATASET = _preparse_dataset()

import config_v4 as config
import peft_methods as pm

RUN_ID = time.strftime("%Y%m%d_%H%M%S")
N_SPATIAL_FOLDS = 5
MIN_TEST_FOLD = 50
log = logging.getLogger(__name__)

# DACIA models whose embeddings are degenerate or broken - see module docstring.
DACIA_EXCLUDED = {
    "gse":      "17.6% distinct rows - coordinate-keyed model on ~108 DACIA centroids (unfixable)",
    "tessera":  "6.9% distinct rows (exactly 373 = the centroid x year count) - unfixable",
    "scalemae": "1 distinct row for all 5,431 patches - extraction failure",
    "satmae":   "dropped by project decision (superseded model)",
}

# agrifm was excluded here until 2026-08-10 with the note "13.2% distinct rows -
# unexpected for a pixel model, needs investigation". The investigation found the
# cause: `load_patches` hands the model reflectance in [0,1], but AgriFM (like
# TerraMind) standardises for raw Sentinel-2 DN, so 4,215 of 5,431 train rows and
# 1,022 of 1,023 test rows quantised to a single vector. Fixed by the "input_scale"
# key in MODELS_CONFIG; re-extracted 2026-08-10 and now 100% distinct on both
# splits, verified against CROMA's labels. The superseded arrays are kept at
# embeddings_dacia/_superseded_scaling_bug_20260810/.
#
# scalemae's "1 distinct row" has the same signature and may well be the same bug,
# but it takes a different extraction route and has NOT been retested - leave it
# excluded until it has.


def setup_logging(exp):
    for h in log.handlers[:]:
        log.removeHandler(h)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(); sh.setFormatter(fmt); log.addHandler(sh)
    p = config.LOGS_DIR / f"23_peft_comparison_{exp}_{RUN_ID}.log"
    fh = logging.FileHandler(p, mode="w", encoding="utf-8"); fh.setFormatter(fmt); log.addHandler(fh)
    log.info(f"Run ID: {RUN_ID} | Log: {p}")
    return p


def sample_shots(y, n_shot, n_classes, seed):
    """
    Draw `n_shot` labelled rows per class as the support set; the rest is evaluation.

    Returns (support_idx, eval_idx), always disjoint. An empty support set (n_shot=0)
    means "no adaptation" and the whole target split is used for evaluation.
    """
    rng = np.random.default_rng(seed)
    if n_shot == 0:
        return np.array([], dtype=int), np.arange(len(y))
    sup = []
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        sup.extend(rng.choice(idx, min(n_shot, len(idx)), replace=False).tolist())
    sup = np.array(sorted(set(sup)), dtype=int)
    mask = np.ones(len(y), dtype=bool)
    mask[sup] = False
    return sup, np.where(mask)[0]


def dacia_spatial_groups(key="blocks", n_blocks=20, seed=42):
    """Group key for the DACIA spatial protocol.

    Until 2026-08-10 this was `metadata_patch_ids.npy` (52 groups), which leaks:
    **89 of the 116 field centroids span more than one patch_id**, so GroupKFold
    over patch ids splits a single field across folds and its near-duplicate
    patches land on both sides. That is the mechanism behind register A6's
    measured 77-92% field leakage.

      "patch"    - legacy, 52 patch ids. Leaks. Kept only to reproduce old runs.
      "centroid" - 116 field ids. A whole field is always on one side.
      "blocks"   - KMeans blocks over the field centroids, held out whole.
                   Strictest, and the analogue of the Rabi protocol: the DACIA
                   site spans only ~3.4 x 7 km, so neighbouring fields are
                   metres apart and field-level grouping alone still allows a
                   test field to sit beside a training field.
    """
    emb = config.EMBEDDINGS_DIR
    if key == "patch":
        log.warning("spatial key = patch_id: this LEAKS fields across folds (A6). "
                    "Use it only to reproduce pre-2026-08-10 runs.")
        return np.load(emb / "metadata_patch_ids.npy")

    cid = np.load(emb / "metadata_centroid_ids.npy")
    if key == "centroid":
        log.info(f"spatial key = field centroid id ({len(np.unique(cid))} fields)")
        return cid

    co = np.load(emb / "metadata_centroids.npy")
    uniq = np.unique(cid)
    first = {int(f): int(np.flatnonzero(cid == f)[0]) for f in uniq}
    field_xy = np.array([co[first[int(f)]] for f in uniq])
    k = int(min(n_blocks, len(uniq)))
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(field_xy)
    f2b = {int(f): int(b) for f, b in zip(uniq, km.labels_)}
    groups = np.array([f2b[int(f)] for f in cid], dtype=np.int32)
    log.info(f"spatial key = KMeans blocks (k={k}) over {len(uniq)} field centroids")
    return groups


def apply_spatial_buffer(tr_mask, te_mask, coords, buffer_m):
    """Drop training rows whose field lies within `buffer_m` of any TEST field.

    GroupKFold plus the field-id assertion guarantees no field is on both sides,
    but blocks touch, so a test field can sit metres from a training field and
    the two see nearly the same ground. This is the standard buffered / spatially
    blocked CV remedy (Roberts et al. 2017, "Cross-validation strategies for data
    with temporal, spatial, hierarchical, or phylogenetic structure", Ecography).

    Used as a DIAGNOSTIC: if accuracy barely moves as the buffer grows, residual
    boundary leakage is ruled out and the plain blocked number can be reported
    with evidence rather than assertion.

    Distances use a local equirectangular approximation, which is exact enough
    over the DACIA site (~3.4 x 7 km).
    """
    if not buffer_m:
        return tr_mask, 0
    lat0 = float(np.mean(coords[:, 1]))
    mx = 111320.0 * float(np.cos(np.radians(lat0)))
    my = 111320.0
    P = np.column_stack([coords[:, 0] * mx, coords[:, 1] * my])
    T = np.unique(P[te_mask], axis=0)            # distinct test field centroids
    if len(T) == 0:
        return tr_mask, 0
    # Site is tiny (a few hundred distinct centroids), so brute force is fine.
    d2 = ((P[:, None, :] - T[None, :, :]) ** 2).sum(-1).min(axis=1)
    too_close = d2 < float(buffer_m) ** 2
    dropped = int((too_close & tr_mask).sum())
    return tr_mask & ~too_close, dropped


def load_dataset(models, rabi_clean_index=False, spatial_key="blocks",
                 n_blocks=20, seed=42):
    """
    Returns (X_dict, y, years, groups, class_names).
    `years` is None when the dataset has no temporal protocol.

    `rabi_clean_index` restricts Rabi to metadata_index_all_clean.npy (20,803 rows
    finite in EVERY model). Required whenever `gse` is in the roster: AlphaEarth has
    3,708 all-NaN rows where Google's annual layer has no coverage, and rabi_data
    correctly REFUSES to return them rather than letting NaNs reach StandardScaler.
    Restricting costs the other models ~15% of their rows, so it is opt-in.
    """
    dataset = getattr(config, "ACTIVE_DATASET", "dacia")
    if dataset == "rabi":
        import rabi_data
        restrict = None
        if rabi_clean_index:
            restrict = np.load(Path(config.EMBEDDINGS_DIR) / config.RABI_META_CLEAN_IDX)
            log.info(f"Using the all-clean index ({len(restrict)} rows) - required for gse.")
        X_dict, y, class_names = {}, None, None
        for m in models:
            X, y_m, cn = rabi_data.load_rabi_embeddings(m, config, restrict_idx=restrict)
            if y is None:
                y, class_names = y_m, cn
            elif not np.array_equal(y, y_m):
                raise RuntimeError(f"label mismatch for '{m}' - re-run build_aligned_index.py")
            X_dict[m] = X
        coords = rabi_data.load_rabi_coords(config, restrict_idx=restrict)
        groups = rabi_data.spatial_blocks(
            coords, 20, config.RANDOM_SEED, cache_dir=config.EMBEDDINGS_DIR,
            cache_tag="clean" if rabi_clean_index else "core")
        # Rabi centroids are all distinct, so a field IS a row: no field-level
        # assertion is meaningful, but coords are available for the buffer.
        return X_dict, y, None, groups, class_names, None, coords

    # DACIA
    import importlib.util
    fp = _HERE / "12_lora.py"
    if not fp.exists():
        fp = Path.cwd() / "12_lora.py"
    spec = importlib.util.spec_from_file_location("fisher_lora", fp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fisher_lora"] = mod
    spec.loader.exec_module(mod)

    X_dict, y, class_names = {}, None, None
    for m in models:
        X_tr, y_tr, X_te, y_te, cn = mod.load_embeddings_filtered(m)
        X_all = np.concatenate([X_tr, X_te], axis=0)
        y_all = np.concatenate([y_tr, y_te], axis=0)
        if y is None:
            y, class_names = y_all, cn
        elif not np.array_equal(y, y_all):
            raise RuntimeError(f"label vector for '{m}' differs from the reference model.")
        X_dict[m] = X_all

    years = np.load(config.EMBEDDINGS_DIR / "metadata_years.npy")
    groups = dacia_spatial_groups(spatial_key, n_blocks, seed)

    # Field ids and per-row centroids ride along through the SAME class filter as
    # `years`/`groups`. Without this they stay at the unfiltered length, and the
    # per-fold leakage assertion that consumes them silently does nothing.
    field_ids = np.load(config.EMBEDDINGS_DIR / "metadata_centroid_ids.npy")
    row_coords = np.load(config.EMBEDDINGS_DIR / "metadata_centroids.npy")

    if getattr(config, "FILTER_TO_PRESENT_CLASSES", False):
        ref = models[0]
        mdl_dir = config.get_model_emb_dir(ref)
        y_tr_raw = y_te_raw = None
        for a, b in [(mdl_dir / f"{ref}_train_labels_y.npy", mdl_dir / f"{ref}_test_labels_y.npy"),
                     (mdl_dir / "train_labels_y.npy", mdl_dir / "test_labels_y.npy")]:
            if a.exists() and b.exists():
                y_tr_raw, y_te_raw = np.load(a), np.load(b)
                break
        if y_tr_raw is None:
            raise FileNotFoundError(f"No raw label files for '{ref}' under {mdl_dir}")
        mask = np.concatenate([np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES),
                               np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)])
        # Must RAISE, never silently skip - a skipped filter leaves metadata indexed
        # against the wrong rows and every fold mask becomes wrong (see 2026-08-04).
        if len(years) != len(mask):
            raise RuntimeError(f"metadata length {len(years)} != raw label count {len(mask)}")
        years, groups = years[mask], groups[mask]
        field_ids, row_coords = field_ids[mask], row_coords[mask]
    if len(years) != len(y):
        raise RuntimeError(f"metadata length {len(years)} != embedding rows {len(y)}")
    for nm, arr in (("field_ids", field_ids), ("row_coords", row_coords)):
        if len(arr) != len(y):
            raise RuntimeError(f"{nm} length {len(arr)} != embedding rows {len(y)}")
    return X_dict, y, years, groups, class_names, field_ids, row_coords


def run_fold(fold_name, X_src, y_src, X_tgt, y_tgt, n_classes, methods, ranks,
             shots, n_runs, device, seed, adapt_steps=None, source_class_weight=None,
             lambda_ewc=1000.0):
    """One CV fold: pre-train per rank, then adapt with every method x shot x run."""
    log.info(f"\n{'='*64}\nFold: {fold_name} | source {len(y_src)} | target {len(y_tgt)}\n{'='*64}")
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for r in ranks:
        # One source model per (rank, layer-type). Each adapter type needs its own
        # layers, but a Fisher variant reuses its non-Fisher counterpart's source model
        # so the comparison differs ONLY by the adaptation step.
        src_cache, fisher_cache = {}, {}
        for layer in {pm.METHOD_SPECS[m]["layer"] for m in methods}:
            # Pass the layer directly. Source pre-training depends on nothing else in
            # the spec, and the old "pick a proxy method with this layer" form depended
            # on METHOD_SPECS insertion order to choose it.
            src_cache[layer] = pm.train_source(X_src, y_src, n_classes, device,
                                               layer=layer, lora_r=r, seed=seed,
                                               class_weight=source_class_weight)
            fisher_cache[layer] = pm.compute_fisher_diagonal(
                src_cache[layer], X_src, y_src, device, seed=seed)
            log.info(f"  [rank {r}] source model + Fisher ready ({layer})")

        for n_shot in shots:
            for run in range(n_runs):
                sup, ev = sample_shots(y_tgt, n_shot, n_classes, seed + run)
                if len(ev) < MIN_TEST_FOLD:
                    continue
                for meth in methods:
                    layer = pm.METHOD_SPECS[meth]["layer"]
                    src = src_cache[layer]
                    if n_shot == 0:
                        m = src                                   # frozen, no adaptation
                    else:
                        m = pm.finetune(
                            src, meth, X_tgt[sup], y_tgt[sup], device,
                            fisher=fisher_cache[layer],
                            lambda_ewc=(lambda_ewc if pm.METHOD_SPECS[meth]["ewc"] else 0.0),
                            seed=seed + run, silent=(run > 0),
                            adapt_steps=adapt_steps,
                        )
                    res = pm.evaluate(m, X_tgt[ev], y_tgt[ev], device)
                    out[r][n_shot][meth].append(res)
            for meth in methods:
                vals = [d["accuracy"] for d in out[r][n_shot][meth]]
                if vals:
                    log.info(f"  [rank {r}] {n_shot:>2}-shot {meth:<12} acc {np.mean(vals):.4f}")
    return out


def aggregate(folds, ranks, shots, methods):
    """Mean/std across folds and runs for every (rank, shot, method)."""
    agg = {}
    for r in ranks:
        agg[r] = {}
        for s in shots:
            agg[r][s] = {}
            for meth in methods:
                accs, f1s, kaps = [], [], []
                for f in folds.values():
                    for d in f.get(r, {}).get(s, {}).get(meth, []):
                        accs.append(d["accuracy"]); f1s.append(d["f1_macro"]); kaps.append(d["kappa"])
                agg[r][s][meth] = {
                    "accuracy": float(np.mean(accs)) if accs else float("nan"),
                    "accuracy_std": float(np.std(accs)) if accs else float("nan"),
                    "f1_macro": float(np.mean(f1s)) if f1s else float("nan"),
                    "kappa": float(np.mean(kaps)) if kaps else float("nan"),
                    "n": len(accs),
                }
    return agg


def print_table(agg, ranks, shots, methods, protocol, model_id):
    log.info(f"\n{'='*100}\n{protocol.upper()} — {model_id.upper()}\n{'='*100}")
    header = "| Rank | Shots | " + " | ".join(f"{m:<12}" for m in methods) + " |"
    log.info(header)
    log.info("|" + "-" * (len(header) - 2) + "|")
    for r in ranks:
        for s in shots:
            cells = []
            for meth in methods:
                d = agg[r][s][meth]
                cells.append("     N/A    " if np.isnan(d["accuracy"]) else f"{d['accuracy']:.4f} ±{d['accuracy_std']:.3f}")
            log.info(f"| {r:>4} | {s:>5} | " + " | ".join(cells) + " |")


def plot_shots(agg, ranks, shots, methods, title, path):
    plt.figure(figsize=(7.5, 5))
    for meth in methods:
        for r in ranks:
            ys = [agg[r][s][meth]["accuracy"] for s in shots]
            plt.plot(shots, ys, marker="o", label=f"{meth} r{r}", alpha=0.85)
    plt.xlabel("Shots per class from the target domain")
    plt.ylabel("Target accuracy")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved plot to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["dacia", "rabi"], default=None,
                    help="Which dataset to run. Replaces the ACTIVE_DATASET environment "
                         "variable (which still works if the flag is omitted). Consumed "
                         "before config_v4 is imported -- see _preparse_dataset().")
    ap.add_argument("--models", nargs="+",
                    default=["croma", "dofa", "prithvi", "terrafm", "universat", "terramind"])
    ap.add_argument("--methods", nargs="+", default=pm.CORE_METHODS, choices=pm.METHODS,
                    help="Default is the headline six (3 adapters x frozen/Fisher). Add "
                         "unfrozen_lora / unfrozen_dora / unfrozen_ia3 for the ablation "
                         "that separates 'Fisher helps' from 'a trainable base helps' -- "
                         "they are the lambda->0 arm, trainable base with NO penalty.")
    ap.add_argument("--lambda-ewc", type=float, default=1000.0,
                    help="EWC penalty strength for the Fisher methods. 1000.0 is the "
                         "value every result so far used, and it was asserted rather "
                         "than tuned. Run separate experiments with different values "
                         "(e.g. 100 / 1000 / 10000) and compare by --exp-name; the "
                         "value is recorded in the JSON so runs cannot be confused.")
    ap.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    ap.add_argument("--shots", nargs="+", type=int, default=[0, 1, 5, 10, 15, 20])
    ap.add_argument("--n-runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=getattr(config, "RANDOM_SEED", 42))
    ap.add_argument("--exp-name", default="peft")
    ap.add_argument("--rabi-clean-index", action="store_true",
                    help="Rabi only. Restrict to metadata_index_all_clean.npy (20,803 rows "
                         "finite in every model). REQUIRED when 'gse' is in --models, since "
                         "AlphaEarth has 3,708 all-NaN rows where Google's annual layer has "
                         "no coverage.")
    ap.add_argument("--dacia-spatial-key", choices=["blocks", "centroid", "patch"],
                    default="blocks",
                    help="Group key for the DACIA spatial protocol. 'blocks' (default) "
                         "holds out KMeans blocks of field centroids; 'centroid' groups "
                         "by field; 'patch' is the pre-2026-08-10 patch_id key, which "
                         "LEAKS - 89 of 116 fields span more than one patch id - and "
                         "exists only to reproduce old runs.")
    ap.add_argument("--n-blocks", type=int, default=20,
                    help="Number of spatial blocks when --dacia-spatial-key=blocks.")
    ap.add_argument("--protocols", nargs="+", default=["temporal", "spatial"],
                    choices=["temporal", "spatial", "joint"],
                    help="Which cross-validation protocols to run. The default pair "
                         "reproduces every run before 2026-08-14. 'joint' holds out an "
                         "unseen YEAR and an unseen REGION at once, which is the "
                         "deployment case neither single-axis protocol tests.")
    ap.add_argument("--joint-spatial-groups", type=int, default=2,
                    help="Spatial partitions crossed with the year in the joint protocol. "
                         "2 (halves) by default. Raising it shrinks each year x region "
                         "cell, and a 20-shot support set over 8 classes already consumes "
                         "160 rows, so fifths would leave a cell too small to evaluate on.")
    ap.add_argument("--spatial-drop-mode", choices=["buffer", "random"], default="buffer",
                    help="How to remove the training rows counted by --spatial-buffer-m. "
                         "'buffer' removes those actually within the distance; 'random' "
                         "removes the same NUMBER at random. Running both and comparing "
                         "separates removed leakage from plain loss of training data.")
    ap.add_argument("--spatial-buffer-m", type=float, default=0.0,
                    help="Diagnostic. Drop training rows within this many metres of any "
                         "TEST field. Blocked folds share boundaries, so a test field can "
                         "sit metres from a training field; a buffer removes that. If the "
                         "score barely moves from 0 m to 500 m, residual boundary leakage "
                         "is ruled out. Default 0 (off).")
    ap.add_argument("--allow-degenerate", action="store_true",
                    help="Permit DACIA models with degenerate embeddings (gse, tessera, "
                         "agrifm, scalemae, satmae). Their scores are not meaningful.")
    ap.add_argument("--adapt-steps", type=int, default=None,
                    help="Fixed number of gradient updates during adaptation, identical "
                         "for every shot count. Without it the budget is 50 epochs, and "
                         "since batch_size=min(32,n) that means 50 steps at 1-shot but "
                         "350 at 20-shot -- so 'more shots' also silently means 'more "
                         "drift from the source model', and the shot curve confounds the "
                         "two. Recommended: 200. Leave unset to reproduce pre-2026-08-05 "
                         "runs exactly.")
    ap.add_argument("--balanced-source-loss", action="store_true",
                    help="Train the source model with inverse-frequency class weights. "
                         "Matters on Rabi (56.8%% Wheat), where the measured 0-shot macro "
                         "F1 of 0.22-0.25 over 10 classes indicates the unweighted source "
                         "model is partly riding the majority prior rather than "
                         "classifying. Little effect on DACIA's more even 8 classes.")
    args = ap.parse_args()

    setup_logging(args.exp_name)
    dataset = getattr(config, "ACTIVE_DATASET", "dacia")

    # Fail loudly if the pre-parse did not take effect. Without this a --dataset that
    # silently failed to reach config_v4 would run the WRONG dataset under the right
    # --exp-name, which is unrecoverable confusion once the JSON is written.
    if args.dataset is not None and dataset != args.dataset:
        sys.exit(f"--dataset={args.dataset} but config_v4 resolved ACTIVE_DATASET="
                 f"{dataset!r}. config_v4 was imported before the flag was applied.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    models = list(args.models)
    if dataset == "dacia" and not args.allow_degenerate:
        for m in list(models):
            if m in DACIA_EXCLUDED:
                log.warning(f"EXCLUDING '{m}' on DACIA: {DACIA_EXCLUDED[m]}")
                models.remove(m)

    # ── Embedding-source guard (2026-08-04) ───────────────────────────────────
    # On 2026-06-29 a stale-config workaround injected
    #     config.EMBEDDINGS_DIR = config.EXP_ROOT / "embeddings"
    # into several scripts, pointing them at a LOCAL copy of the embeddings. That
    # copy holds a DIFFERENT croma extraction from the NAS one (same shape, different
    # values), which is what produced the unexplained 17-point croma gap between the
    # June and August DoRA runs - prithvi/dofa matched to 0.05 pt because their two
    # copies agree, croma's do not.
    # The project standard is the NAS directory. Refuse to run silently against the
    # stale local copy, and record the resolved path in the results so any future
    # number can be traced to its source.
    emb_dir = Path(config.EMBEDDINGS_DIR).resolve()
    local_stale = (Path(config.EXP_ROOT) / "embeddings").resolve()
    if emb_dir == local_stale:
        log.error(
            f"EMBEDDINGS_DIR resolves to the stale local copy at {emb_dir}. The project "
            "standard is the NAS directory; that local folder holds a different croma "
            "extraction and mixing the two produced a 17-point phantom discrepancy. "
            "Unset any EMBEDDINGS_DIR override and re-run."
        )
        sys.exit(1)
    log.info(f"Dataset: {dataset} | device: {device} | embeddings: {emb_dir}")
    log.info(f"Models: {models}")
    log.info(f"Methods: {args.methods} | ranks {args.ranks} | shots {args.shots} | runs {args.n_runs}")
    log.info(f"Scaler: fitted on the SOURCE split of each fold only | "
             f"adapt_steps: {args.adapt_steps or 'legacy (50 epochs, scales with shots)'} | "
             f"source loss: {'class-balanced' if args.balanced_source_loss else 'unweighted'} | "
             f"lambda_ewc: {args.lambda_ewc}")
    if not any(pm.METHOD_SPECS[m]["ewc"] is False and not pm.METHOD_SPECS[m]["freeze_base"]
               for m in args.methods):
        log.warning(
            "No unfrozen_* arm in --methods. Every fisher_* method differs from its "
            "plain counterpart in TWO ways (trainable base AND the EWC penalty), so any "
            "gap measured here cannot be attributed to Fisher alone. Add unfrozen_lora / "
            "unfrozen_dora / unfrozen_ia3 to separate the two."
        )
    for meth in args.methods:
        s = pm.METHOD_SPECS[meth]
        log.info(f"   {meth:<12} layer={s['layer']:<5} base_trainable={not s['freeze_base']} ewc={s['ewc']}")

    X_dict, y, years, groups, class_names, field_ids, row_coords = load_dataset(
        models, args.rabi_clean_index,
        spatial_key=args.dacia_spatial_key, n_blocks=args.n_blocks, seed=args.seed)
    if args.spatial_buffer_m and row_coords is None:
        raise RuntimeError("--spatial-buffer-m needs per-row centroids, which could not "
                           "be loaded. Refusing to run an unbuffered fold under a "
                           "buffered label.")
    n_classes = len(class_names)
    log.info(f"Samples: {len(y)} | classes: {n_classes} | {class_names}")
    log.info(f"Class distribution: {np.bincount(y, minlength=n_classes).tolist()}")

    master = {"run_id": RUN_ID, "dataset": dataset,
              "embeddings_dir": str(emb_dir),   # provenance: which extraction produced these numbers
              "rabi_clean_index": bool(args.rabi_clean_index),
              "dacia_spatial_key": args.dacia_spatial_key,
              "n_blocks": args.n_blocks,
              "spatial_buffer_m": args.spatial_buffer_m,
              "spatial_drop_mode": args.spatial_drop_mode,
              "models": models,
              "methods": args.methods, "ranks": args.ranks, "shots": args.shots,
              "n_runs": args.n_runs, "n_classes": n_classes,
              "class_names": class_names, "excluded": DACIA_EXCLUDED if dataset == "dacia" else {},
              # Protocol provenance: these three decide whether a JSON is comparable to
              # another one. Runs before 2026-08-05 have none of them and used a
              # globally-fitted scaler, so they must not be merged with these.
              "scaler_fit": "source_split_only",
              "adapt_steps": args.adapt_steps,
              "balanced_source_loss": bool(args.balanced_source_loss),
              "lambda_ewc": args.lambda_ewc,
              "results": {}}
    t0 = time.time()

    for model_id in models:
        log.info(f"\n{'#'*78}\n## MODEL: {model_id.upper()}\n{'#'*78}")
        # NOT standardised here. Until 2026-08-05 this line was
        #     X = StandardScaler().fit_transform(X_dict[model_id])
        # which fitted the scaler on EVERY row, source and target together, before the
        # folds were cut. The source model was therefore trained on features centred and
        # scaled using target-domain statistics -- transductive preprocessing, in an
        # experiment whose entire claim is about adapting ACROSS a domain gap. It
        # flatters the frozen baseline most, which is exactly the quantity the
        # "adapt / don't adapt" verdict turns on. The scaler is now fitted inside each
        # fold on the source split alone (see the `protocols` loop below).
        X_raw = X_dict[model_id]
        master["results"][model_id] = {}

        protocols = []
        if years is not None and "temporal" in args.protocols:
            uy = sorted(int(v) for v in np.unique(years) if v > 0)
            for ty in uy:
                tr, te = (years != ty) & (years > 0), (years == ty)
                if te.sum() >= MIN_TEST_FOLD:
                    protocols.append(("temporal", f"Year_{ty}", tr, te))
        elif years is None:
            log.info("Temporal CV skipped: dataset has a single season (undefined, not failed).")

        # JOINT temporal + spatial (2026-08-14). The temporal protocol holds fields
        # fixed and varies the year; the spatial protocol does the reverse. Neither
        # tests the actual deployment question, which is a new season in a new region.
        # Here the test rows must be BOTH an unseen year AND an unseen region, and the
        # training rows are neither.
        #
        # Spatial HALVES, not fifths. A year x fifth cell holds ~200 DACIA patches, and
        # a 20-shot support set over 8 classes takes 160 of them, leaving fewer than
        # MIN_TEST_FOLD rows to evaluate on. Halves give ~495 per cell, so ~335 survive
        # the support draw.
        if "joint" in args.protocols and years is not None:
            valid_j = groups != -1
            gj = np.where(valid_j)[0]
            halves = np.full(len(y), -1)
            gkf_j = GroupKFold(n_splits=args.joint_spatial_groups)
            for h, (_, idx) in enumerate(gkf_j.split(gj, y[gj], groups=groups[gj])):
                halves[gj[idx]] = h
            uy_j = sorted(int(v) for v in np.unique(years) if v > 0)
            for ty in uy_j:
                for h in range(args.joint_spatial_groups):
                    te = (years == ty) & (halves == h)
                    tr = (years != ty) & (years > 0) & (halves != h) & valid_j
                    if te.sum() < MIN_TEST_FOLD or tr.sum() < MIN_TEST_FOLD:
                        log.info(f"  joint Y{ty}_S{h}: skipped "
                                 f"(train {int(tr.sum())}, test {int(te.sum())})")
                        continue
                    if field_ids is not None:
                        shared = set(field_ids[tr]) & set(field_ids[te])
                        if shared:
                            raise RuntimeError(
                                f"joint Y{ty}_S{h}: {len(shared)} field(s) in both "
                                "splits; the joint score would be inflated.")
                    log.info(f"  joint Y{ty}_S{h}: train {int(tr.sum())}, "
                             f"test {int(te.sum())}")
                    protocols.append(("joint", f"Y{ty}_S{h}", tr, te))

        valid = groups != -1
        gkf = GroupKFold(n_splits=N_SPATIAL_FOLDS)
        vi = np.where(valid)[0]
        # Field-level leakage check. GroupKFold guarantees the GROUP key is disjoint,
        # but that only prevents field leakage if the key is at least as coarse as a
        # field - which patch_id is not (89 of 116 fields span several patch ids).
        # Verify against the field ids themselves, whatever key was used.
        splits = (gkf.split(vi, y[vi], groups=groups[vi])
                  if "spatial" in args.protocols else [])
        for k, (a, b) in enumerate(splits):
            tr = np.zeros(len(y), bool); tr[vi[a]] = True
            te = np.zeros(len(y), bool); te[vi[b]] = True
            if field_ids is not None:
                shared = set(field_ids[tr]) & set(field_ids[te])
                if shared:
                    raise RuntimeError(
                        f"spatial Fold_{k}: {len(shared)} field(s) appear in BOTH train "
                        f"and test. The spatial score would be inflated by near-duplicate "
                        f"patches of the same field. Use --dacia-spatial-key centroid or "
                        f"blocks (see register A6).")
            if args.spatial_buffer_m and row_coords is not None:
                before = int(tr.sum())
                tr_buf, dropped = apply_spatial_buffer(tr, te, row_coords,
                                                       args.spatial_buffer_m)
                if args.spatial_drop_mode == "random":
                    # CONTROL for the buffer. Widening a buffer also shrinks the
                    # training set, so a fall in accuracy could be plain data loss
                    # rather than removed leakage. Dropping the SAME number of rows
                    # uniformly at random holds sample size fixed and isolates the
                    # spatial component: if random costs as much as buffered, the
                    # effect is volume; if it costs less, the difference is leakage.
                    rng_d = np.random.default_rng(args.seed + 1000 + k)
                    tr_idx = np.flatnonzero(tr)
                    n_drop = min(dropped, len(tr_idx))
                    drop_idx = rng_d.choice(tr_idx, size=n_drop, replace=False)
                    tr = tr.copy()
                    tr[drop_idx] = False
                    log.info(f"  Fold_{k}: RANDOM control dropped {n_drop} of {before} "
                             f"training rows -> {int(tr.sum())} "
                             f"(matched to the {args.spatial_buffer_m} m buffer)")
                else:
                    tr = tr_buf
                    log.info(f"  Fold_{k}: buffer {args.spatial_buffer_m} m dropped "
                             f"{dropped} of {before} training rows -> {int(tr.sum())}")
                if tr.sum() < MIN_TEST_FOLD:
                    log.warning(f"  Fold_{k}: too few training rows after buffering, "
                                f"skipping this fold.")
                    continue
            protocols.append(("spatial", f"Fold_{k}", tr, te))

        by_proto = defaultdict(dict)
        for proto, name, tr, te in protocols:
            try:
                # Fit the scaler on the SOURCE split only, then apply it to the target.
                # The target's own mean/variance must not reach the source model.
                scaler = StandardScaler().fit(X_raw[tr])
                X_src_s = scaler.transform(X_raw[tr])
                X_tgt_s = scaler.transform(X_raw[te])
                by_proto[proto][name] = run_fold(
                    f"{model_id}/{proto}/{name}", X_src_s, y[tr], X_tgt_s, y[te],
                    n_classes, args.methods, args.ranks, args.shots, args.n_runs,
                    device, args.seed, adapt_steps=args.adapt_steps,
                    source_class_weight=("balanced" if args.balanced_source_loss else None),
                    lambda_ewc=args.lambda_ewc)
            except Exception as e:
                log.error(f"  fold {name} failed: {e}")

        for proto, folds in by_proto.items():
            agg = aggregate(folds, args.ranks, args.shots, args.methods)
            print_table(agg, args.ranks, args.shots, args.methods, proto, model_id)
            master["results"][model_id][proto] = agg
            plot_shots(agg, args.ranks, args.shots, args.methods,
                       f"{proto.title()} CV — {model_id.upper()}",
                       config.PLOTS_DIR / f"peft_{proto}_{model_id}_{RUN_ID}.png")

        # Write after every model so a long run is never lost to a late crash.
        out = config.RESULTS_JSON_DIR / f"peft_comparison_{args.exp_name}_{RUN_ID}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(master, f, indent=2, default=float)
        log.info(f"  [checkpoint] results written to {out}")

    # Markdown summary at the best rank, for pasting into the report.
    tables = config.EXP_ROOT / "results_tables"
    tables.mkdir(parents=True, exist_ok=True)
    lines = [f"# PEFT Method Comparison ({args.exp_name})", "",
             f"Dataset **{dataset}** | {len(models)} models | ranks {args.ranks} | "
             f"shots {args.shots} | {args.n_runs} runs | RUN_ID `{RUN_ID}`", "",
             "All four methods share one training function, one fold definition and one "
             "selection rule (support set only), so differences are attributable to the "
             "method alone.", ""]
    for model_id, protos in master["results"].items():
        for proto, agg in protos.items():
            lines += [f"## {model_id} — {proto}", "",
                      "| Rank | Shots | " + " | ".join(args.methods) + " |",
                      "|---:|---:|" + "---:|" * len(args.methods)]
            for r in args.ranks:
                for s in args.shots:
                    row = [f"{agg[r][s][m]['accuracy']:.2%}" if not np.isnan(agg[r][s][m]["accuracy"]) else "N/A"
                           for m in args.methods]
                    lines.append(f"| {r} | {s} | " + " | ".join(row) + " |")
            lines.append("")
    md = tables / f"peft_comparison_{args.exp_name}_{RUN_ID}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"Saved markdown to {md}")
    log.info(f"Total time {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
