#!/usr/bin/env python3
"""
01d_generate_rabi_pixel_embeddings.py
--------------------------------------
CROMA and UniverSat embeddings for the UP Rabi dataset.

WHY THIS EXISTS
---------------
`01_gee_shapefile_extraction.py` gets embeddings by handing a coordinate to
rs-embed and letting rs-embed fetch pixels and run the model. That works only for
models rs-embed registers. It does not register CROMA or UniverSat:

    >>> rs_embed.core.registry.MODEL_SPECS.keys()
    agrifm anysat copernicus dofa fomo galileo gse prithvi remoteclip satmae
    satmaepp satmaepp_s2_10b satvision scalemae terrafm terramind tessera thor wildsat

so on 2026-07-02 both runs died at `get_embedder_cls()` with
"Unknown model 'croma'" / "Unknown model 'universat'" and produced zero chunks.

On DACIA these two ran from LOCAL .tif patches (`01_generate_embeddings_v5.py`
route `direct_croma`, and `01c_generate_universat_embeddings.py`). Rabi has no
local patches - it is a shapefile - so the missing piece is raw pixels from GEE.
This script fetches them using rs-embed's own provider helpers, then runs the two
models locally with exactly the same code paths DACIA used.

TWO STAGES, ON PURPOSE
----------------------
  fetch  - one GEE pass, caching raw S2 (12-band) and S1 (VV/VH) patches to disk
  embed  - runs CROMA and/or UniverSat over the cached patches, on GPU, in minutes

The GEE pass is the expensive part (~4-5 h for 24,695 polygons at 8 workers, based
on the gse and prithvi runs of 2026-07-02). Splitting the stages means both models
share ONE fetch, and re-running a model later costs no GEE quota at all.

TEMPORAL WINDOW
---------------
CROMA and UniverSat are single-image models, so the Rabi season is collapsed to a
MEDIAN COMPOSITE over config.RABI_TEMPORAL start..end (2023-11-01 to 2024-03-31) -
the same window the other 8 models received, so cross-model comparison stays fair.
Use --peak to composite over the peak vegetative window instead.

OUTPUT
------
Chunk files named exactly like 01_gee_shapefile_extraction.py writes them:
    {model}_chunk_XXXX_X.npy / _y_raw.npy / _coords.npy
so `concat_chunks.py` and `build_aligned_index.py` consume them unchanged.

Usage:
    # stage 1 - fetch pixels once (long)
    python 01d_generate_rabi_pixel_embeddings.py --stage fetch --workers 8

    # stage 2 - embed (fast, repeatable)
    python 01d_generate_rabi_pixel_embeddings.py --stage embed --models croma universat

    # both, and a 20-polygon smoke test first
    python 01d_generate_rabi_pixel_embeddings.py --stage both --limit 20

PREREQUISITE:
    Earth Engine credentials must be live. Check with:
        python -c "import ee; ee.Initialize()"
    If it tells you to authorize, run `earthengine authenticate --auth_mode=notebook`.
"""
import os
import sys
import time
import json
import logging
import argparse
from glob import glob
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import geopandas as gpd
from tqdm import tqdm

_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
CHUNK_SIZE = 500

# buffer_m=160 at scale_m=10 gives a 32x32 patch, matching config.PATCH_SIZE and
# the buffer the other 8 rabi models were extracted with.
BUFFER_M = 160
SCALE_M = 10
PATCH = config.PATCH_SIZE          # 32
CLOUDY_PCT = 30

RABI_ROOT = Path("/home/priyanka/nas/crop_ml_experiments_extension/embeddings_rabi")

# Raw-patch cache location.
#
# WHY THIS IS OVERRIDABLE (2026-08-04): /home on amgpus is a 4 TB partition shared by
# ~28 users and it hit 100% mid-run. The raw S2+S1 cache is ~1.4 GB for the full
# shapefile - small, but writing the last few hundred MB of a full shared partition
# starves everyone else and gets the job killed with [Errno 28] anyway. The root
# partition (/) had 329 GB free, so --cache-dir points the cache there.
# The same workaround is recorded for 01_gee_shapefile_extraction.py on 2026-06-25.
#
# Pre-2026-08-04 line - always wrote the cache under the full /home partition:
#PATCH_CACHE = RABI_ROOT / "_raw_patches"
PATCH_CACHE = RABI_ROOT / "_raw_patches"   # default; replaced in main() by --cache-dir

log = logging.getLogger("01d")
log.setLevel(logging.INFO)


def setup_logging():
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    f = config.LOGS_DIR / f"01d_rabi_pixels_{datetime.now():%Y%m%d}.log"
    if not log.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        sh = logging.StreamHandler(); sh.setFormatter(fmt); log.addHandler(sh)
        fh = logging.FileHandler(f, mode="a"); fh.setFormatter(fmt); log.addHandler(fh)
    return f


def init_gee():
    import ee
    try:
        ee.Initialize(opt_url="https://earthengine.googleapis.com")
        log.info("Google Earth Engine initialised.")
    except Exception as e:
        log.error(f"GEE init failed: {e}")
        log.error("Run: earthengine authenticate --auth_mode=notebook")
        sys.exit(1)


def _center_crop_or_pad(chw: np.ndarray, size: int) -> np.ndarray:
    """Force a CHW patch to exactly size x size. GEE occasionally returns +-1 pixel."""
    c, h, w = chw.shape
    out = np.zeros((c, size, size), dtype=chw.dtype)
    hh, ww = min(h, size), min(w, size)
    sh, sw = (h - hh) // 2, (w - ww) // 2
    dh, dw = (size - hh) // 2, (size - ww) // 2
    out[:, dh:dh + hh, dw:dw + ww] = chw[:, sh:sh + hh, sw:sw + ww]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 - fetch raw pixels from GEE
# ══════════════════════════════════════════════════════════════════════════════
def fetch_one(row, provider, temporal, bands):
    """Return (s2_chw, s1_chw, label, [lon, lat]) or (None, None, err, [lon, lat])."""
    from rs_embed.core.specs import PointBuffer
    from rs_embed.embedders.runtime_utils import (
        fetch_s2_multiframe_raw_tchw,
        fetch_s1_vvvh_raw_chw,
    )

    lon = lat = None
    try:
        label = row.get("name") or row.get("crop_name") or row.get("label") or "Unknown"
        c = row.geometry.centroid
        lon, lat = c.x, c.y
        spatial = PointBuffer(lon=lon, lat=lat, buffer_m=BUFFER_M)

        # n_frames=1 + composite="median" collapses the season to one image.
        s2 = fetch_s2_multiframe_raw_tchw(
            provider, spatial=spatial, temporal=temporal, bands=bands,
            n_frames=1, collection="COPERNICUS/S2_SR_HARMONIZED",
            scale_m=SCALE_M, cloudy_pct=CLOUDY_PCT, composite="median", fill_value=0.0,
        )[0]                                            # (12, H, W) raw DN [0,10000]

        s1 = fetch_s1_vvvh_raw_chw(
            provider, spatial=spatial, temporal=temporal, scale_m=SCALE_M,
            use_float_linear=True, composite="median", fill_value=0.0,
            require_iw=True, relax_iw_on_empty=True,
        )                                               # (2, H, W) raw linear power

        s2 = _center_crop_or_pad(np.asarray(s2, np.float32), PATCH)
        s1 = _center_crop_or_pad(np.asarray(s1, np.float32), PATCH)
        return s2, s1, label, [lon, lat]
    except Exception as e:
        return None, None, str(e), [lon, lat]


def save_patch_chunk(s2s, s1s, labels, coords, cid):
    PATCH_CACHE.mkdir(parents=True, exist_ok=True)
    np.save(PATCH_CACHE / f"rabi_patches_chunk_{cid:04d}_s2.npy", np.stack(s2s))
    np.save(PATCH_CACHE / f"rabi_patches_chunk_{cid:04d}_s1.npy", np.stack(s1s))
    np.save(PATCH_CACHE / f"rabi_patches_chunk_{cid:04d}_y_raw.npy", np.array(labels))
    np.save(PATCH_CACHE / f"rabi_patches_chunk_{cid:04d}_coords.npy", np.array(coords))
    log.info(f"Saved patch chunk {cid:04d}: s2={np.stack(s2s).shape}")


def stage_fetch(args):
    from rs_embed.providers import get_provider
    from rs_embed.core.specs import TemporalSpec
    from rs_embed.embedders.onthefly_terrafm import _S2_SR_12_BANDS

    init_gee()
    provider = get_provider("gee")

    if args.peak:
        start, end = config.RABI_TEMPORAL["peak_start"], config.RABI_TEMPORAL["peak_end"]
    else:
        start, end = config.RABI_TEMPORAL["start"], config.RABI_TEMPORAL["end"]
    temporal = TemporalSpec.range(start, end)
    log.info(f"Temporal: RANGE({start} -> {end}) median composite")
    log.info(f"S2 bands ({len(_S2_SR_12_BANDS)}): {list(_S2_SR_12_BANDS)}")

    gdf = gpd.read_file(config.RABI_SHAPEFILE)
    if gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    log.info(f"Polygons: {len(gdf)}")

    # resume from whatever is already cached
    existing = sorted(glob(str(PATCH_CACHE / "rabi_patches_chunk_*_s2.npy")))
    if existing:
        cid = max(int(Path(p).stem.split("_chunk_")[1].split("_")[0]) for p in existing) + 1
        start_idx = cid * CHUNK_SIZE
        log.info(f"Resuming: {len(existing)} chunks cached, from polygon {start_idx}")
    else:
        cid, start_idx = 0, 0

    rows = [gdf.iloc[i] for i in range(start_idx, len(gdf))]
    if args.limit:
        rows = rows[: args.limit]
        log.info(f"--limit {args.limit}: smoke test only")

    s2s, s1s, labels, coords = [], [], [], []
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(fetch_one, r, provider, temporal, tuple(_S2_SR_12_BANDS))
                   for r in rows]
        for i, fut in enumerate(tqdm(futures, desc="GEE pixel fetch")):
            s2, s1, lbl, crd = fut.result()
            if s2 is None:
                failed += 1
                if failed <= 5:
                    log.warning(f"idx {start_idx+i} ({crd}) failed: {lbl}")
                continue
            s2s.append(s2); s1s.append(s1); labels.append(lbl); coords.append(crd)
            if len(s2s) >= CHUNK_SIZE:
                save_patch_chunk(s2s, s1s, labels, coords, cid)
                cid += 1
                s2s, s1s, labels, coords = [], [], [], []

    if s2s:
        save_patch_chunk(s2s, s1s, labels, coords, cid)
    log.info(f"Fetch done. attempted={len(rows)} failed={failed} cache={PATCH_CACHE}")


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 - run CROMA / UniverSat over the cached patches
# ══════════════════════════════════════════════════════════════════════════════
def load_croma(device):
    """Same construction 01_generate_embeddings_v5.py::_run_croma uses for DACIA."""
    import torch
    from use_croma import PretrainedCROMA

    ckpt = _here / "CROMA_base.pt"
    if not ckpt.exists():
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download(
            repo_id=config.MODELS_CONFIG["croma"]["hf_repo"],
            filename=config.MODELS_CONFIG["croma"]["hf_filename"],
        )
    log.info(f"CROMA checkpoint: {ckpt}")
    m = PretrainedCROMA(pretrained_path=str(ckpt), size="base",
                        modality="optical", image_resolution=PATCH)
    return m.to(device).eval()


def load_universat(device):
    """Same torch.hub load 01c_generate_universat_embeddings.py uses for DACIA."""
    import torch
    repo = config.MODELS_CONFIG["universat"]["hub_repo"]
    name = config.MODELS_CONFIG["universat"]["hub_name"]
    log.info(f"UniverSat via torch.hub: {repo} / {name}")
    # No kwargs - _UniverSatHub.__init__ rejects `pretrained`. This is the exact
    # call 01c_generate_universat_embeddings.py uses for DACIA.
    m = torch.hub.load(repo, name)
    return m.to(device).eval()


def embed_croma(model, s2_batch, device):
    """s2_batch raw DN (B,12,H,W) -> (B,768)."""
    import torch
    x = np.clip(s2_batch / config.S2_SCALE_FACTOR, 0.0, 1.0).astype(np.float32)
    with torch.no_grad():
        out = model(optical_images=torch.from_numpy(x).to(device))
    return out["optical_GAP"].float().cpu().numpy()


def embed_universat(model, s2_batch, s1_batch, device):
    """S1-first 14-band fusion, matching FUSED_WAVELENGTHS_UM. -> (B,768)."""
    import torch
    s2 = np.clip(s2_batch / config.S2_SCALE_FACTOR, 0.0, 1.0).astype(np.float32)
    s1 = np.stack([config.normalize_s1_band(p) for p in s1_batch]).astype(np.float32)
    fused = np.concatenate([s1, s2], axis=1)          # (B, 14, H, W), S1 FIRST
    wl = ["VV", "VH", 0.443, 0.490, 0.560, 0.665, 0.705, 0.740,
          0.783, 0.842, 0.865, 0.945, 1.610, 2.190]
    with torch.no_grad():
        feats, _ = model.encode(
            {"fused": torch.from_numpy(fused).to(device)},
            wavelengths={"fused": wl},
            input_res={"fused": SCALE_M},
            patch_size=PATCH * SCALE_M,
        )
    return feats.mean(dim=1).float().cpu().numpy()


def stage_embed(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Device: {device}")

    chunks = sorted(glob(str(PATCH_CACHE / "rabi_patches_chunk_*_s2.npy")))
    if not chunks:
        log.error(f"No cached patches in {PATCH_CACHE}. Run --stage fetch first.")
        sys.exit(1)
    log.info(f"Cached patch chunks: {len(chunks)}")

    models = {}
    if "croma" in args.models:
        models["croma"] = load_croma(device)
    if "universat" in args.models:
        models["universat"] = load_universat(device)

    for mid, model in models.items():
        out_dir = RABI_ROOT / mid
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        n_done = 0

        for cpath in tqdm(chunks, desc=f"{mid} embed"):
            cid = int(Path(cpath).stem.split("_chunk_")[1].split("_")[0])
            xo = out_dir / f"{mid}_chunk_{cid:04d}_X.npy"
            if xo.exists() and not args.overwrite:
                continue

            s2 = np.load(cpath)
            s1 = np.load(str(cpath).replace("_s2.npy", "_s1.npy"))
            y = np.load(str(cpath).replace("_s2.npy", "_y_raw.npy"), allow_pickle=True)
            co = np.load(str(cpath).replace("_s2.npy", "_coords.npy"))

            embs = []
            for s in range(0, len(s2), args.batch_size):
                b2 = s2[s:s + args.batch_size]
                b1 = s1[s:s + args.batch_size]
                if mid == "croma":
                    embs.append(embed_croma(model, b2, device))
                else:
                    embs.append(embed_universat(model, b2, b1, device))
            X = np.concatenate(embs, axis=0).astype(np.float32)

            np.save(xo, X)
            np.save(out_dir / f"{mid}_chunk_{cid:04d}_y_raw.npy", y)
            np.save(out_dir / f"{mid}_chunk_{cid:04d}_coords.npy", co)
            n_done += len(X)

        log.info(f"{mid}: {n_done} embeddings in {time.time()-t0:.1f}s -> {out_dir}")
        log.info(f"  next: python concat_chunks.py --model {mid} --base-dir {RABI_ROOT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fetch", "embed", "both"], default="both")
    ap.add_argument("--models", nargs="+", default=["croma", "universat"],
                    choices=["croma", "universat"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None,
                    help="Fetch only N polygons (smoke test).")
    ap.add_argument("--peak", action="store_true",
                    help="Composite over RABI_TEMPORAL peak window instead of the "
                         "full season.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-embed chunks that already have output.")
    ap.add_argument("--cache-dir", default=None,
                    help="Directory for the raw S2/S1 patch cache. Defaults to "
                         "embeddings_rabi/_raw_patches on the NAS. Point it at a roomier "
                         "partition (e.g. /tmp/rabi_patch_backup) when /home is full - the "
                         "cache is ~1.4 GB for the full shapefile and /home on amgpus is "
                         "shared by ~28 users. Both stages must be given the SAME value, "
                         "since --stage embed reads what --stage fetch wrote.")
    args = ap.parse_args()

    # Rebind the module-level cache path before any stage runs, so save_patch_chunk(),
    # the resume scan and stage_embed() all agree on one location.
    global PATCH_CACHE
    if args.cache_dir:
        PATCH_CACHE = Path(args.cache_dir)
        PATCH_CACHE.mkdir(parents=True, exist_ok=True)

    lf = setup_logging()
    log.info(f"Patch cache: {PATCH_CACHE}")
    log.info("=" * 60)
    log.info(f"01d rabi pixel embeddings | Run {RUN_ID} | log {lf}")
    log.info(f"stage={args.stage} models={args.models}")
    log.info("=" * 60)

    if args.stage in ("fetch", "both"):
        stage_fetch(args)
    if args.stage in ("embed", "both"):
        stage_embed(args)


if __name__ == "__main__":
    main()
