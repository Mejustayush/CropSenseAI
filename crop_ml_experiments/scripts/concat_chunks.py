#!/usr/bin/env python3
"""
concat_chunks.py
-----------------
Concatenates GEE extraction chunks from 01_gee_shapefile_extraction.py
into a single merged file per model.

This script is used AFTER 01_gee_shapefile_extraction.py finishes (or is
interrupted and resumed). The extraction script saves embeddings in chunks
of 500 samples each. This script merges all those chunks into single .npy
files that the downstream baseline and CV scripts expect.

FIXES applied (2026-06-29):
  - BUG: Labels were saved as raw strings (y_raw). Downstream scripts expect
         integer-encoded labels. Now encodes using class_names.json.
  - FEAT: Validates output naming matches v5 pipeline convention.
  - FEAT: Prints sample count per class for sanity check.

FIXES applied (2026-07-01):
  - FEAT: Added --base-dir argument for Rabi and other non-DACIA datasets.
         Without this, the script would read class_names.json from the DACIA
         folder and silently produce wrong label encodings for Rabi crops.
  - FEAT: Generates {model}_metadata.json after concatenation (was missing
         for Rabi, causing the JSON gap seen in the folder structure).
  - FEAT: Reads class_names.json from the model-specific BASE_DIR, not from
         the global DACIA embeddings folder.

Usage:
    # For DACIA (uses config.EMBEDDINGS_DIR automatically):
    python concat_chunks.py --model gse

    # For Rabi (specify the Rabi embeddings folder on NAS):
    python concat_chunks.py --model gse --base-dir /home/priyanka/nas/crop_ml_experiments_extension/embeddings_rabi
    python concat_chunks.py --model prithvi --base-dir /home/priyanka/nas/crop_ml_experiments_extension/embeddings_rabi

    # Specify the split name (train, test, or all):
    python concat_chunks.py --model gse --split train
"""
import os
import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break

# Try importing config for default EMBEDDINGS_DIR; gracefully handle if not available
try:
    import config_v4 as config
    DEFAULT_EMBEDDINGS_DIR = str(config.EMBEDDINGS_DIR)
except ImportError:
    # If running on the server without config_v4 in path, fall back to --base-dir
    DEFAULT_EMBEDDINGS_DIR = None


def main():
    parser = argparse.ArgumentParser(description="Concatenate GEE extraction chunks.")
    parser.add_argument("--model", type=str, required=True,
                        help="Model ID (e.g., gse, tessera, prithvi)")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "test", "all"],
                        help="Which split this data belongs to (default: train)")
    parser.add_argument("--base-dir", type=str, default=None,
                        help="Root embeddings directory. If not provided, uses config.EMBEDDINGS_DIR. "
                             "For Rabi: /home/priyanka/nas/crop_ml_experiments_extension/embeddings_rabi")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite {model}_train_X.npy even when {model}_full_X.npy shows "
                             "that build_aligned_index.py has already run. Without this the "
                             "script refuses, because the aligned and unaligned merges share a "
                             "filename and the aligned one would be lost silently.")
    args = parser.parse_args()

    MODEL_ID = args.model
    SPLIT    = args.split

    # Determine the base embeddings directory:
    # Priority: --base-dir flag > config.EMBEDDINGS_DIR > error
    if args.base_dir is not None:
        EMBEDDINGS_ROOT = Path(args.base_dir)
    elif DEFAULT_EMBEDDINGS_DIR is not None:
        EMBEDDINGS_ROOT = Path(DEFAULT_EMBEDDINGS_DIR)
    else:
        print("ERROR: No --base-dir provided and config_v4 not importable.")
        print("Please specify --base-dir, e.g.:")
        print("  python concat_chunks.py --model gse --base-dir /path/to/embeddings_rabi")
        return

    BASE_DIR = EMBEDDINGS_ROOT / MODEL_ID

    if not BASE_DIR.exists():
        print(f"ERROR: Directory {BASE_DIR} does not exist.")
        return

    print(f"Searching for chunks in {BASE_DIR}...")

    # ── Find and PAIR chunk files by chunk id ────────────────────────────────
    # FIXED 2026-08-07. The previous version globbed X, y_raw and coords into
    # three INDEPENDENT sorted lists and zipped them by position, warning but
    # continuing on a length mismatch. If any chunk were ever missing one of its
    # three files, every subsequent row would pair the wrong embedding with the
    # wrong coordinate and the wrong label - silently, since the arrays would
    # still concatenate to a plausible shape. The audit of 2026-08-07 confirmed
    # no such gap exists in the current stores, so no published number is
    # affected, but the failure mode is unrecoverable after the chunks are
    # deleted, so it is now an abort rather than a warning.
    #
    # Pairing is by the chunk id parsed from the filename, never by sort
    # position, and a missing counterpart or a row-count disagreement is fatal.
    def _chunk_id(path):
        return int(path.stem.split("_chunk_")[1].split("_")[0])

    x_files = sorted(BASE_DIR.glob(f"{MODEL_ID}_chunk_*_X.npy"), key=_chunk_id)
    if not x_files:
        print("ERROR: No chunk files found!")
        return

    triples, problems = [], []
    for xp in x_files:
        cid = _chunk_id(xp)
        yp = BASE_DIR / f"{MODEL_ID}_chunk_{cid:04d}_y_raw.npy"
        cp = BASE_DIR / f"{MODEL_ID}_chunk_{cid:04d}_coords.npy"
        if not yp.exists():
            problems.append(f"chunk {cid:04d}: missing {yp.name}")
            continue
        if not cp.exists():
            problems.append(f"chunk {cid:04d}: missing {cp.name}")
            continue
        nx = np.load(xp, mmap_mode="r").shape[0]
        ny = np.load(yp, mmap_mode="r", allow_pickle=False).shape[0] \
            if yp.stat().st_size else 0
        nc = np.load(cp, mmap_mode="r").shape[0]
        if not (nx == ny == nc):
            problems.append(f"chunk {cid:04d}: row counts differ "
                            f"X={nx} y={ny} coords={nc}")
            continue
        triples.append((cid, xp, yp, cp))

    # Chunk ids must be contiguous from 0. A hole means the extraction died and
    # was resumed past the gap, so the merged file would be missing polygons
    # without any downstream symptom.
    ids = [t[0] for t in triples]
    missing = sorted(set(range(ids[0], ids[-1] + 1)) - set(ids)) if ids else []
    if missing:
        problems.append(f"missing chunk ids in the range {ids[0]}..{ids[-1]}: {missing}")
    if ids and ids[0] != 0:
        problems.append(f"chunk ids start at {ids[0]}, not 0 - polygons before "
                        f"{ids[0]} * CHUNK_SIZE are absent")

    if problems:
        print("\nERROR: chunk set is not safe to concatenate:")
        for p in problems:
            print("   -", p)
        print("\nRefusing to write a merged file. Fix or re-extract the chunks above.")
        sys.exit(1)

    # ── Refuse to clobber an ALREADY-ALIGNED store ───────────────────────────
    # Added 2026-08-07 after this script destroyed croma's aligned arrays.
    # build_aligned_index.py writes its ALIGNED output to the very same
    # {model}_train_X.npy name that this script writes its UNALIGNED merge to,
    # and keeps the pre-alignment copy as {model}_full_X.npy. So once alignment
    # has run, re-running concat silently replaces the aligned array with a
    # longer unaligned one, the row order stops matching every other model, and
    # nothing downstream errors - the arrays just quietly describe different
    # fields. Detect that state and require an explicit override.
    aligned_marker = BASE_DIR / f"{MODEL_ID}_full_X.npy"
    if aligned_marker.exists() and not args.force:
        existing = BASE_DIR / f"{MODEL_ID}_train_X.npy"
        n_now = np.load(existing, mmap_mode="r").shape[0] if existing.exists() else -1
        print(f"\nERROR: {aligned_marker.name} exists, which means "
              f"build_aligned_index.py has already run for '{MODEL_ID}'.")
        print(f"  {MODEL_ID}_train_X.npy currently holds the ALIGNED rows "
              f"({n_now}); overwriting it with the unaligned merge "
              f"({sum(np.load(t[1], mmap_mode='r').shape[0] for t in triples)}) "
              f"would break cross-model row correspondence.")
        print("  Re-run build_aligned_index.py after concatenating, or pass "
              "--force if you really intend to rebuild from chunks.")
        sys.exit(1)

    print(f"Found {len(triples)} chunks, ids {ids[0]}..{ids[-1]}, all triples "
          f"complete and row-consistent. Starting concatenation...")
    start_time = time.time()

    # Load in chunk-id order, all three arrays together, so a row can never
    # drift between the embedding, its label and its coordinate.
    X_list, y_list, coords_list = [], [], []
    for cid, xp, yp, cp in triples:
        X_list.append(np.load(xp))
        y_list.append(np.load(yp, allow_pickle=True))
        coords_list.append(np.load(cp))

    print("\nMerging arrays in memory...")
    X_merged      = np.concatenate(X_list, axis=0)
    y_raw_merged  = np.concatenate(y_list, axis=0)
    coords_merged = np.concatenate(coords_list, axis=0)

    print(f"\nFinal Merged Shapes:")
    print(f"   X          : {X_merged.shape}")
    print(f"   y_raw      : {y_raw_merged.shape}")
    print(f"   coords     : {coords_merged.shape}")

    # ── Encode labels to integers ──────────────────────────────────────────────
    # Look for class_names.json in the MODEL-SPECIFIC folder first (e.g., embeddings_rabi/gse/),
    # then in the EMBEDDINGS_ROOT (e.g., embeddings_rabi/), then build from data.
    # This prevents loading the DACIA class_names.json when processing Rabi data.
    class_names = None
    class_names_source = None

    # Priority 1: Model-specific folder (e.g., embeddings_rabi/gse/class_names.json)
    model_class_path = BASE_DIR / "class_names.json"
    if model_class_path.exists():
        with open(model_class_path, "r") as f:
            class_names = json.load(f)
        class_names_source = str(model_class_path)

    # Priority 2: Root embeddings folder (e.g., embeddings_rabi/class_names.json)
    if class_names is None:
        root_class_path = EMBEDDINGS_ROOT / "class_names.json"
        if root_class_path.exists():
            with open(root_class_path, "r") as f:
                class_names = json.load(f)
            class_names_source = str(root_class_path)

    # Priority 3: Build from the raw label data (safest for new datasets)
    if class_names is None:
        class_names = sorted(list(set(str(l) for l in y_raw_merged.tolist())))
        class_names_source = "Built from raw label data"
        # Save for future consistency
        save_path = EMBEDDINGS_ROOT / "class_names.json"
        with open(save_path, "w") as f:
            json.dump(class_names, f, indent=2)
        print(f"   Saved new class_names.json to: {save_path}")

    print(f"\nLoaded class_names ({len(class_names)} classes) from: {class_names_source}")
    print(f"   Classes: {class_names}")

    # Encode string labels to integer indices
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    y_encoded = np.array(
        [label_to_idx.get(str(l), -1) for l in y_raw_merged], dtype=np.int64
    )

    # Sanity check: report any labels that could not be mapped
    n_unmapped = int((y_encoded == -1).sum())
    if n_unmapped > 0:
        unmapped = set(str(l) for l, idx in zip(y_raw_merged, y_encoded) if idx == -1)
        print(f"WARNING: {n_unmapped} samples have unmapped labels: {unmapped}")

    # Print class distribution
    print(f"\nClass distribution:")
    for name in class_names:
        idx = label_to_idx[name]
        count = int((y_encoded == idx).sum())
        print(f"   [{idx:2d}] {name:20s}: {count}")

    # ── Save final files ───────────────────────────────────────────────────────
    # Naming convention matches v5 pipeline: {model_id}_{split}_X.npy
    x_out      = BASE_DIR / f"{MODEL_ID}_{SPLIT}_X.npy"
    y_out      = BASE_DIR / f"{MODEL_ID}_{SPLIT}_labels_y.npy"
    y_raw_out  = BASE_DIR / f"{MODEL_ID}_{SPLIT}_labels_raw.npy"
    coords_out = BASE_DIR / f"{MODEL_ID}_coords_lonlat.npy"

    print(f"\nSaving final merged files to {BASE_DIR}...")
    np.save(x_out, X_merged)
    np.save(y_out, y_encoded)             # integer-encoded labels (for pipeline)
    np.save(y_raw_out, y_raw_merged)       # raw string labels (for debugging)
    np.save(coords_out, coords_merged)

    print(f"   {x_out.name} {X_merged.shape}")
    print(f"   {y_out.name} {y_encoded.shape} (integer-encoded)")
    print(f"   {y_raw_out.name} {y_raw_merged.shape} (raw strings)")
    print(f"   {coords_out.name} {coords_merged.shape}")

    # ── Generate metadata JSON (was missing for Rabi) ──────────────────────────
    # This creates the same {model}_metadata.json that 01_generate_embeddings_v5.py
    # creates for DACIA. Downstream scripts may check for this file.
    elapsed = time.time() - start_time
    metadata = {
        "model_id": MODEL_ID,
        "split": SPLIT,
        "total_samples": int(X_merged.shape[0]),
        "embedding_dim": int(X_merged.shape[1]),
        "n_classes": len(class_names),
        "class_names": class_names,
        "class_names_source": class_names_source,
        "n_chunks_merged": len(triples),
        "chunk_id_range": [ids[0], ids[-1]] if ids else None,
        "concat_time_seconds": round(elapsed, 2),
        "timestamp": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "source_script": "concat_chunks.py",
        "base_dir": str(EMBEDDINGS_ROOT),
    }
    metadata_path = BASE_DIR / f"{MODEL_ID}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\n   {metadata_path.name} (metadata saved)")

    print(f"\nDone in {elapsed:.1f}s! You can now safely delete the individual chunk files:")
    print(f"   rm {BASE_DIR}/*_chunk_*.npy")

if __name__ == "__main__":
    main()
