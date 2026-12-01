#!/usr/bin/env python3
"""
01_olmoearth_extraction.py
--------------------------
Standalone script to extract embeddings using OlmoEarth.
Runs in a separate conda environment to avoid dependency conflicts with rs-embed and timm versions.

Usage (in separate environment with olmoearth-pretrain-minimal installed):
    python 01_olmoearth_extraction.py
    python 01_olmoearth_extraction.py --max-samples 50
"""
from __future__ import annotations
import sys
import os
import argparse
import time
import logging
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config_v4 as config

import rasterio
import pandas as pd
from glob import glob


def load_patches(patches_dir, csv_path, max_samples=None, band_indices=None):
    """
    Load S2 patches from disk.
    Copied from 01_generate_embeddings_v5.py to avoid importing that module
    (which has module-level side effects: creates log files, overwrites logger).

    Returns:
        X:         np.ndarray [N, C, 32, 32] float32, normalised to [0,1]
        y_labels:  np.ndarray [N,] str  (crop name strings)
        filenames: list[str]
    """
    from pathlib import Path

    patches_dir = Path(patches_dir)
    csv_path    = Path(csv_path)

    df = pd.read_csv(csv_path)

    labels_map = {}
    for _, row in df.iterrows():
        tif_name    = str(row["filenameS2"]).replace(".mat", ".tif")
        target_code = int(row["target"])
        labels_map[tif_name] = config.CROP_LEGEND.get(target_code, f"Unknown_{target_code}")

    tiff_files = sorted(
        glob(str(patches_dir / "*.tif")) + glob(str(patches_dir / "*.tiff"))
    )
    tiff_files = [f for f in tiff_files if Path(f).name in labels_map]

    if not tiff_files:
        raise FileNotFoundError(f"No matching .tif files in {patches_dir}")

    if max_samples and len(tiff_files) > max_samples:
        rng       = np.random.default_rng(config.RANDOM_SEED)
        idxs      = rng.choice(len(tiff_files), max_samples, replace=False)
        tiff_files = [tiff_files[i] for i in sorted(idxs)]

    patches, y_labels, filenames = [], [], []
    skipped = 0

    for tf in tqdm(tiff_files, desc=f"Loading {patches_dir.parent.name}"):
        fname = Path(tf).name
        label = labels_map.get(fname)
        if label is None:
            skipped += 1
            continue
        try:
            with rasterio.open(tf) as src:
                patch = src.read().astype(np.float32)
            if band_indices is not None:
                patch = patch[band_indices]
            c, h, w = patch.shape
            if h != config.PATCH_SIZE or w != config.PATCH_SIZE:
                new = np.zeros((c, config.PATCH_SIZE, config.PATCH_SIZE), dtype=np.float32)
                new[:, :min(h, 32), :min(w, 32)] = patch[:, :min(h, 32), :min(w, 32)]
                patch = new
            patch = np.clip(patch / config.S2_SCALE_FACTOR, 0.0, 1.0)

            patches.append(patch)
            y_labels.append(label)
            filenames.append(tf)
        except Exception as e:
            log.warning(f"Failed {fname}: {e}")
            skipped += 1

    if skipped:
        log.warning(f"Skipped {skipped} patches")

    X = np.stack(patches)
    return X, np.array(y_labels), filenames


def encode_labels(y_str, class_names):
    """Encode string labels to integer indices using class_names list."""
    lbl_to_idx = {n: i for i, n in enumerate(class_names)}
    return np.array([lbl_to_idx.get(l, -1) for l in y_str], dtype=np.int64)


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Standalone OlmoEarth extraction")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Using device: {device}")

    # PyTorch 2.5+ removed/refactored 'fully_shard' and FSDP policies, but OlmoEarth 
    # minimal strictly imports them. We don't need FSDP for inference, so we mock them.
    import torch.distributed.fsdp as _fsdp
    if not hasattr(_fsdp, 'fully_shard'):
        _fsdp.fully_shard = lambda *args, **kwargs: (args[0] if args else None)
    
    class _MockFSDPClass:
        pass
        
    for _missing in ['MixedPrecisionPolicy', 'BackwardPrefetch', 'ShardingStrategy', 
                     'CPUOffload', 'StateDictType', 'FullStateDictConfig', 'LocalStateDictConfig']:
        if not hasattr(_fsdp, _missing):
            setattr(_fsdp, _missing, _MockFSDPClass)

    # Removed try/except to expose true ImportError (e.g. missing einops, huggingface_hub, etc)
    from olmoearth_pretrain_minimal import ModelID, load_model_from_id

    model_id = "olmoearth"
    emb_dir = config.get_model_emb_dir(model_id)
    train_X_path = emb_dir / f"{model_id}_train_X.npy"
    train_y_path = emb_dir / f"{model_id}_train_labels_y.npy"
    test_X_path = emb_dir / f"{model_id}_test_X.npy"
    test_y_path = emb_dir / f"{model_id}_test_labels_y.npy"

    log.info("Loading OlmoEarth Base Model (v1_base)...")
    model = load_model_from_id(ModelID.OLMOEARTH_V1_BASE, load_weights=True)
    model = model.to(device)
    model.eval()

    class_names_json = config.EMBEDDINGS_DIR / "class_names.json"
    if class_names_json.exists():
        with open(class_names_json, "r") as f:
            class_names = json.load(f)
    else:
        class_names = []
        log.warning("class_names.json not found. Run main v5 script first if possible.")

    # ── Build the input batch properly for OlmoEarth ─────────────────────
    # OlmoEarth accesses modalities via getattr(batch, modality_name).
    # It also may call batch.get_masked_modality_name() — if that returns None,
    # it crashes with "attribute name must be string, not 'NoneType'".
    #
    # DACIA5 S2 band order: [B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12]
    # OlmoEarth sentinel2_l2a expects: [B02, B03, B04, B08 | B05, B06, B07, B8A, B11, B12 | B01, B09]
    # That maps to DACIA5 indices:    [1,    2,    3,    7  | 4,    5,    6,    8,   10,  11 | 0,    9]
    S2_BAND_ORDER = [1, 2, 3, 7, 4, 5, 6, 8, 10, 11, 0, 9]  # reorder to OlmoEarth convention

    # Try to use the library's own batch class
    SatelliteSample = None
    try:
        from olmoearth_pretrain_minimal.data import SatelliteSample as _SS
        SatelliteSample = _SS
        log.info("Using olmoearth SatelliteSample for input construction.")
    except ImportError:
        pass

    # Check if model has an encoder we can use directly
    encoder = getattr(model, 'encoder', None)
    if encoder is not None:
        log.info("Found model.encoder — will use it for embedding extraction.")
    else:
        log.info("No model.encoder found — will use full model forward pass.")

    def make_batch(patch_tensor):
        """Create an input batch that OlmoEarth can consume."""
        # Reorder bands to OlmoEarth convention
        if patch_tensor.shape[1] == 12:
            patch_tensor = patch_tensor[:, S2_BAND_ORDER, :, :]

        # Add time dimension: [B, C, H, W] -> [B, T=1, C, H, W]
        data = patch_tensor.unsqueeze(1)

        if SatelliteSample is not None:
            try:
                return SatelliteSample(modalities={"sentinel2_l2a": data})
            except Exception:
                pass

        # Fallback: build a simple namespace with modalities as attributes
        class Batch:
            pass
        batch = Batch()
        batch.sentinel2_l2a = data
        batch.modalities = {"sentinel2_l2a": data}
        return batch

    def run_inference(X_patches, y_str):
        embeddings = []
        failed = []
        for i in tqdm(range(len(X_patches)), desc="olmoearth"):
            try:
                patch = torch.from_numpy(X_patches[i]).unsqueeze(0).to(device)  # [1, C, H, W]
                batch = make_batch(patch)

                with torch.no_grad():
                    if encoder is not None:
                        try:
                            # OlmoEarth's new version requires patch_size as a positional argument.
                            # We pass 1 (meaning min_patch_size) or 8. We'll pass 1 as the default.
                            out = encoder(batch, 1)
                        except TypeError:
                            out = encoder(batch)
                    else:
                        try:
                            out = model(batch, 1)
                        except TypeError:
                            out = model(batch)

                    # Extract embedding from output
                    if isinstance(out, dict):
                        # Some models return dict with 'embedding' or 'cls_token'
                        for key in ['embedding', 'cls_token', 'pooled_output', 'last_hidden_state']:
                            if key in out:
                                emb_tensor = out[key]
                                break
                        else:
                            emb_tensor = list(out.values())[0]
                    elif isinstance(out, tuple):
                        emb_tensor = out[0]
                    elif hasattr(out, 'last_hidden_state'):
                        emb_tensor = out.last_hidden_state.mean(dim=1)
                    else:
                        emb_tensor = out

                    # Flatten to 1D embedding
                    if emb_tensor.ndim == 3:
                        emb = emb_tensor.mean(dim=1).cpu().numpy()[0]
                    elif emb_tensor.ndim == 2:
                        emb = emb_tensor.cpu().numpy()[0]
                    elif emb_tensor.ndim == 1:
                        emb = emb_tensor.cpu().numpy()
                    else:
                        emb = emb_tensor.reshape(1, -1).cpu().numpy()[0]

                embeddings.append(emb)
            except Exception as e:
                failed.append(i)
                if len(failed) <= 5:
                    log.warning(f"Failed patch {i}: {e}")
                    if len(failed) == 1:
                        import traceback
                        traceback.print_exc()

        y_ok = y_str
        if failed:
            log.warning(f"Total failed: {len(failed)} / {len(X_patches)}")
            ok = np.ones(len(X_patches), dtype=bool)
            ok[failed] = False
            y_ok = np.array(y_str)[ok].tolist()

        return np.array(embeddings, dtype=np.float32), y_ok

    log.info("Loading TRAIN patches...")
    X_train, y_tr_str, _ = load_patches(config.TRAIN_S2_DIR, config.TRAIN_CSV, args.max_samples, None)
    
    if not class_names:
        class_names = sorted(list(set(y_tr_str)))
        
    X_emb_tr, y_tr_str_ok = run_inference(X_train, y_tr_str)
    y_emb_tr = encode_labels(y_tr_str_ok, class_names)
    
    np.save(train_X_path, X_emb_tr)
    np.save(train_y_path, y_emb_tr)
    log.info(f"Saved {train_X_path.name} {X_emb_tr.shape}")

    if not args.train_only:
        max_test = args.max_samples // 4 if args.max_samples else None
        log.info("Loading TEST patches...")
        X_test, y_te_str, _ = load_patches(config.TEST_S2_DIR, config.TEST_CSV, max_test, None)
        X_emb_te, y_te_str_ok = run_inference(X_test, y_te_str)
        y_emb_te = encode_labels(y_te_str_ok, class_names)
        
        np.save(test_X_path, X_emb_te)
        np.save(test_y_path, y_emb_te)
        log.info(f"Saved {test_X_path.name} {X_emb_te.shape}")

    log.info("OlmoEarth extraction complete.")

if __name__ == "__main__":
    main()
