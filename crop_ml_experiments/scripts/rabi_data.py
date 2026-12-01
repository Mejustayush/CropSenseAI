#!/usr/bin/env python3
"""
rabi_data.py
------------
Shared loader for the UP India Rabi 2023-24 dataset, so every CV / ensemble script
reads it the same way instead of each growing its own branch.

WHY THIS EXISTS
  The DACIA5 loaders (`load_embeddings_filtered` in 12_lora.py) assume a
  dataset shape Rabi does not have:
    - DACIA has two files per model (`_train_X.npy` + `_test_X.npy`); Rabi has ONE
      aligned split of 24,501 rows.
    - DACIA has `metadata_years.npy` for leave-one-year-out CV; Rabi is a single
      season (Nov 2023 - Mar 2024) so there is no second year to hold out.
    - DACIA groups spatial folds by `metadata_patch_ids.npy`; Rabi has no patch id
      and the shapefile carries no district field, only lon/lat centroids.
    - DACIA filters to PRESENT_CLASS_INDICES (8 of 12); Rabi filters to
      RABI_PRESENT_CLASS_INDICES (10 of 45, the classes with >=100 samples).

  The arrays this reads are the ALIGNED view written by `build_aligned_index.py`:
  `{model}/{model}_train_X.npy` has identical length, sample order and label vector
  across every model, keyed on the (lon, lat) centroid at 6 decimal places. That
  property is what makes row-by-row late/early fusion valid at all - see the
  2026-08-04 entry in docs/daily_changes.md for the bug that motivated it.

SPATIAL GROUPING (the important design choice)
  All 24,501 Rabi centroids are distinct, so GroupKFold has no natural group key.
  We build one with KMeans over the lon/lat centroids: `n_blocks` compact
  geographic blocks, held out whole. With the default 20 blocks a 5-fold split
  holds out ~4 contiguous regions at a time, so a test field is never a few metres
  from a training field.

  This is deliberately stricter than a fine grid. On DACIA the spatial protocol was
  found on 2026-08-04 to leak 77-92% of test rows' fields into the training fold,
  which inflated every absolute spatial accuracy in the AGU abstract. Blocking by
  region is the fix, applied here from the start rather than retrofitted.

  Block assignments are cached to `metadata_spatial_blocks_k{K}_seed{S}.npy` in the
  embeddings root, so a re-run reproduces the identical folds and other scripts can
  reuse the same partition.

Input (all under config.EMBEDDINGS_DIR, i.e. NAS/embeddings_rabi when
ACTIVE_DATASET=rabi):
    {model}/{model}_train_X.npy        aligned embeddings, 24,501 rows
    {model}/{model}_train_labels_y.npy aligned labels (cross-checked against the shared file)
    metadata_labels_y.npy              shared aligned label vector
    metadata_coords_lonlat.npy         shared aligned (lon, lat) centroids
    class_names.json                   45-class name list

Output: none written except the cached block-assignment .npy described above.

Usage (as a library):
    import rabi_data
    X, y, class_names = rabi_data.load_rabi_embeddings("prithvi")
    coords = rabi_data.load_rabi_coords()
    blocks = rabi_data.spatial_blocks(coords, n_blocks=20, seed=42)

Usage (as a self-check, prints shapes and the block partition):
    ACTIVE_DATASET=rabi python rabi_data.py --models prithvi dofa
"""
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Shared, model-independent metadata written by build_aligned_index.py.
# Names are mirrored in config_v4.py as RABI_META_* - read from config when
# present so there is one source of truth, with these as the fallback.
_DEFAULT_META = {
    "coords": "metadata_coords_lonlat.npy",
    "labels": "metadata_labels_y.npy",
    "clean_idx": "metadata_index_all_clean.npy",
    "manifest": "metadata_rabi_aligned.json",
}


def _meta_path(config, key):
    """Resolve a shared metadata filename from config if it defines one, else the default."""
    attr = {"coords": "RABI_META_COORDS", "labels": "RABI_META_LABELS",
            "clean_idx": "RABI_META_CLEAN_IDX", "manifest": "RABI_META_MANIFEST"}[key]
    return Path(config.EMBEDDINGS_DIR) / getattr(config, attr, _DEFAULT_META[key])


def load_class_names(config):
    """Return the full 45-entry Rabi class-name list from the embeddings root."""
    with open(Path(config.EMBEDDINGS_DIR) / "class_names.json", encoding="utf-8") as f:
        return json.load(f)


# Optional cap on how many classes to keep, set by a caller (e.g. the
# --rabi-top-classes flag of 18_ensemble_fusion_cv.py). None = keep all that pass
# the >=100-sample filter, which is the default and the primary configuration.
#
# WHY THIS EXISTS (2026-08-04): Rabi keeps 10 classes, DACIA 8. Matching the COUNT
# would not make the two datasets comparable - they share only Wheat, so the tasks
# differ regardless - and trimming the smallest classes to hit a round number reads
# as cherry-picking. The handicap claim is a WITHIN-dataset relationship (handicap
# vs fusion delta on the same folds), so class count cancels out of it entirely.
# This flag exists solely as a ROBUSTNESS CHECK: rerun at 8 classes and show the
# conclusion does not depend on the count. It is not the headline configuration.
TOP_N_CLASSES = None


def present_class_indices(config):
    """
    Indices (into the 45-class list) kept for modelling.

    Rabi's ground truth has an extreme tail: Wheat 13,590 and Mustard 5,381 against
    ~30 classes under 100 samples, several with 1-3. A class that cannot appear in
    every CV fold breaks stratification and makes its per-class F1 meaningless, so
    config's >=100-sample filter keeps 10 classes / 23,910 rows (97.3%).
    Returns None when filtering is disabled, meaning "keep all 45".

    When TOP_N_CLASSES is set, the surviving classes are further restricted to the N
    most frequent, ranked by their actual count in the shared label vector.
    """
    if not getattr(config, "RABI_FILTER_RARE_CLASSES", True):
        return None
    present = np.array(sorted(config.RABI_PRESENT_CLASS_INDICES))

    if TOP_N_CLASSES is None or TOP_N_CLASSES >= len(present):
        return present

    # Rank the surviving classes by frequency and keep the N largest. Sorted again at
    # the end so the old->new remap stays in ascending class-id order, which keeps the
    # reported class_names aligned with the label integers.
    y = np.load(_meta_path(config, "labels"))
    counts = {int(c): int((y == c).sum()) for c in present}
    keep = sorted(sorted(counts, key=lambda c: -counts[c])[:TOP_N_CLASSES])
    log.info(f"  [Rabi classes] TOP_N_CLASSES={TOP_N_CLASSES}: keeping {keep} "
             f"(counts { {c: counts[c] for c in keep} })")
    return np.array(keep)


def _class_mask(config, y_raw):
    """
    Boolean keep-mask over the raw aligned rows, plus the old->new label remap.

    The remap matters: downstream code (`_full_proba` in 18_ensemble_fusion_cv.py)
    indexes probability columns by class id, so labels must be contiguous 0..n-1
    after filtering. Raw Rabi ids are 10, 15, 23, 24, 29, 30, 32, 34, 38, 42.
    """
    present = present_class_indices(config)
    if present is None:
        return np.ones(len(y_raw), dtype=bool), None
    return np.isin(y_raw, present), {int(o): n for n, o in enumerate(present)}


def _shared_labels(config):
    """Load the shared aligned label vector (raw 45-class ids, unfiltered)."""
    return np.load(_meta_path(config, "labels"))


def load_rabi_embeddings(model_id, config=None, restrict_idx=None):
    """
    Load one model's ALIGNED Rabi embeddings, class-filtered and label-remapped.

    Args:
        model_id:     e.g. "prithvi"
        config:       config_v4 module (imported by the caller; injected so this
                      file does not have to guess the repo layout)
        restrict_idx: optional integer index array applied BEFORE class filtering,
                      e.g. metadata_index_all_clean.npy when a NaN-bearing model
                      (gse) must be in the run.

    Returns: (X, y, class_names) with y contiguous in 0..len(class_names)-1.

    Raises RuntimeError on any row-count disagreement rather than trimming, because
    a silent trim is exactly how misaligned fusion happened before.
    """
    if config is None:
        raise ValueError("load_rabi_embeddings requires the config_v4 module")

    emb_dir = Path(config.EMBEDDINGS_DIR)
    x_path = emb_dir / model_id / f"{model_id}_train_X.npy"
    if not x_path.exists():
        raise FileNotFoundError(
            f"No aligned Rabi embeddings for '{model_id}' at {x_path}. "
            "Run concat_chunks.py then build_aligned_index.py for this model."
        )
    X = np.load(x_path)

    y_shared = _shared_labels(config)
    if len(X) != len(y_shared):
        raise RuntimeError(
            f"'{model_id}' has {len(X)} rows but the shared aligned label vector has "
            f"{len(y_shared)}. The model is not in the aligned index - re-run "
            "build_aligned_index.py after adding it."
        )

    # Cross-check the per-model label copy against the shared one. They are written
    # by the same script, so a disagreement means the files are from different runs.
    y_model_path = emb_dir / model_id / f"{model_id}_train_labels_y.npy"
    if y_model_path.exists():
        y_model = np.load(y_model_path)
        if len(y_model) != len(y_shared) or not np.array_equal(y_model, y_shared):
            raise RuntimeError(
                f"'{model_id}' per-model labels disagree with {_meta_path(config, 'labels').name}. "
                "The aligned index is stale for this model; re-run build_aligned_index.py."
            )

    if restrict_idx is not None:
        X, y_shared = X[restrict_idx], y_shared[restrict_idx]

    # A model with non-finite rows would poison StandardScaler for every fold it
    # appears in, so surface it here instead of letting NaNs propagate silently.
    n_bad = int((~np.isfinite(X)).any(axis=1).sum())
    if n_bad:
        raise RuntimeError(
            f"'{model_id}' has {n_bad} non-finite row(s) of {len(X)}. Either exclude "
            "this model or pass restrict_idx=metadata_index_all_clean.npy."
        )

    keep, old2new = _class_mask(config, y_shared)
    X, y_raw = X[keep], y_shared[keep]

    names_all = load_class_names(config)
    if old2new is None:
        return X, y_raw, names_all

    y = np.array([old2new[int(v)] for v in y_raw], dtype=np.int64)
    class_names = [names_all[i] for i in present_class_indices(config)]
    return X, y, class_names


def load_rabi_coords(config, restrict_idx=None):
    """
    Load the (lon, lat) centroids for the SAME rows load_rabi_embeddings returns,
    i.e. after the identical restrict_idx and class filter. Used to build spatial
    blocks that line up row-for-row with the embeddings.
    """
    coords = np.load(_meta_path(config, "coords"))
    y_shared = _shared_labels(config)
    if len(coords) != len(y_shared):
        raise RuntimeError(
            f"coords length {len(coords)} != shared label length {len(y_shared)}; "
            "the aligned metadata is inconsistent."
        )
    if restrict_idx is not None:
        coords, y_shared = coords[restrict_idx], y_shared[restrict_idx]
    keep, _ = _class_mask(config, y_shared)
    return coords[keep]


def spatial_blocks(coords, n_blocks=20, seed=42, cache_dir=None, cache_tag=""):
    """
    Assign each centroid to one of `n_blocks` compact geographic blocks via KMeans,
    for use as the `groups` argument of GroupKFold.

    Why KMeans over lon/lat rather than a fixed grid: a grid puts a hard border
    through dense areas, so two fields 200 m apart can land in different cells and
    therefore in different folds - which is precisely the near-neighbour leakage the
    spatial protocol is supposed to exclude. KMeans blocks are contiguous, so
    holding one out removes a whole region.

    Longitude and latitude are used unscaled. Over UP's extent (lon 77.2-83.6,
    lat 24.2-30.1) one degree of longitude is ~0.9x one degree of latitude, so the
    distortion from not projecting is a few percent - far below the block size and
    irrelevant to which fold a field lands in.

    Cached to disk when cache_dir is given, so repeated runs use identical folds.

    Returns: int array of block ids, one per row of `coords`.
    """
    from sklearn.cluster import KMeans

    cache_path = None
    if cache_dir is not None:
        tag = f"_{cache_tag}" if cache_tag else ""
        cache_path = Path(cache_dir) / f"metadata_spatial_blocks_k{n_blocks}_seed{seed}{tag}.npy"
        if cache_path.exists():
            blocks = np.load(cache_path)
            if len(blocks) == len(coords):
                log.info(f"  [Spatial blocks] reusing cached partition {cache_path.name}")
                return blocks
            log.warning(f"  [Spatial blocks] cached {cache_path.name} has {len(blocks)} rows "
                        f"but {len(coords)} were requested - recomputing.")

    km = KMeans(n_clusters=n_blocks, random_state=seed, n_init=10)
    blocks = km.fit_predict(coords).astype(np.int64)

    if cache_path is not None:
        try:
            np.save(cache_path, blocks)
            log.info(f"  [Spatial blocks] cached partition to {cache_path}")
        except OSError as e:                       # NAS full / read-only: not fatal
            log.warning(f"  [Spatial blocks] could not cache partition: {e}")
    return blocks


def describe_blocks(coords, blocks):
    """Return a per-block summary (row count, centre, extent in km) for logging."""
    out = []
    for b in np.unique(blocks):
        m = blocks == b
        c = coords[m]
        # Rough km extent: 1 deg lat ~ 111 km; 1 deg lon ~ 111 * cos(lat).
        lat_mid = float(c[:, 1].mean())
        km_lon = (c[:, 0].max() - c[:, 0].min()) * 111.0 * np.cos(np.radians(lat_mid))
        km_lat = (c[:, 1].max() - c[:, 1].min()) * 111.0
        out.append({
            "block": int(b), "n": int(m.sum()),
            "lon": round(float(c[:, 0].mean()), 3), "lat": round(lat_mid, 3),
            "extent_km": (round(float(km_lon), 1), round(float(km_lat), 1)),
        })
    return out


def _self_check():
    """Standalone sanity run: load a few models, build blocks, print the partition."""
    import argparse
    import sys

    here = Path(__file__).resolve().parent
    for p in (here.parent, here):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import config_v4 as config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["prithvi", "dofa"])
    ap.add_argument("--n-blocks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if config.ACTIVE_DATASET != "rabi":
        raise SystemExit("Set ACTIVE_DATASET=rabi before running this self-check.")

    log.info(f"EMBEDDINGS_DIR: {config.EMBEDDINGS_DIR}")
    for m in args.models:
        X, y, names = load_rabi_embeddings(m, config)
        log.info(f"{m:<10} X={X.shape} y={y.shape} classes={len(names)} "
                 f"dist={np.bincount(y, minlength=len(names)).tolist()}")

    coords = load_rabi_coords(config)
    blocks = spatial_blocks(coords, args.n_blocks, args.seed,
                            cache_dir=config.EMBEDDINGS_DIR)
    log.info(f"coords={coords.shape} blocks={len(np.unique(blocks))}")
    for row in describe_blocks(coords, blocks):
        log.info(f"  block {row['block']:>2} | n={row['n']:>6} | "
                 f"centre ({row['lon']}, {row['lat']}) | extent {row['extent_km']} km")


if __name__ == "__main__":
    _self_check()
