#!/usr/bin/env python3
"""
18_benchmark_speed.py
-----------------------
Measures the exact inference time (ms/patch) and trainable parameter counts
for the Frozen Baseline, IA3, and Fisher-LoRA (Rank 8) adaptation methods
across Prithvi, DOFA, and CROMA foundation models.

Generates the final speed comparison table needed for the research paper.

Input:
  - Foundation model weights (downloaded automatically by rs-embed or use_croma.py)
  - No embedding files needed (uses randomly generated dummy inputs)

Output:
  - results/speed_benchmark_{RUN_ID}.json
  - Console PrettyTable with latency and parameter counts

Prerequisites:
  - pip install peft prettytable
  - CROMA weights: checkpoints/CROMA_base.pt (downloaded from HuggingFace)
  - rs-embed with prithvi and dofa support

Usage:
    cd crop_ml_experiments
    python scripts/18_benchmark_speed.py
    python scripts/18_benchmark_speed.py --models prithvi dofa
    python scripts/18_benchmark_speed.py --models croma --iterations 200
"""

import sys
import os
import json
import time
import argparse
import logging
import warnings
from pathlib import Path
from datetime import datetime

import torch

# Works whether script is in scripts/ subfolder (local) or project root (server)
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent if _script_dir.name == "scripts" else _script_dir
sys.path.insert(0, str(_project_root))
import config_v4 as config

# ── Logging ────────────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)

def setup_logging(run_id: str):
    """Configure file + console logging for this run."""
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    log.addHandler(sh)
    fh = logging.FileHandler(config.LOGS_DIR / f"18_benchmark_{run_id}.log", mode="w")
    fh.setFormatter(formatter)
    log.addHandler(fh)


def measure_latency(model, dummy_input, iterations=100):
    """Measure average forward-pass latency in milliseconds per sample.
    Includes GPU warmup to avoid cold-start bias."""
    model.eval()

    # GPU Warmup (10 iterations to stabilize CUDA kernels)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t1 = time.perf_counter()
    return ((t1 - t0) / iterations) * 1000.0  # Convert to milliseconds


def get_param_counts(model):
    """Return (trainable_params, total_params) counts for a model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# ── DOFA and CROMA Wrappers ───────────────────────────────────────────────────
# These wrappers standardize the forward() signature to accept a single tensor,
# because DOFA requires a wavelist and CROMA returns a dict, not a tensor.

class DofaWrapper(torch.nn.Module):
    """Wraps DOFA model to accept standard (B, C, H, W) input by pre-binding wavelengths."""
    def __init__(self, model, wavelist):
        super().__init__()
        self.model = model
        self.wavelist = wavelist

    def forward(self, x):
        xtok, _ = self.model.patch_embed(x, self.wavelist)
        xtok = xtok + self.model.pos_embed[:, 1:, :]
        cls_token = self.model.cls_token + self.model.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(xtok.shape[0], -1, -1)
        xseq = torch.cat((cls_tokens, xtok), dim=1)
        for blk in self.model.blocks:
            xseq = blk(xseq)
        if getattr(self.model, "global_pool", True):
            pooled = xseq[:, 1:, :].mean(dim=1)
            return self.model.fc_norm(pooled)
        else:
            return self.model.norm(xseq)[:, 0]


class CromaWrapper(torch.nn.Module):
    """Wraps CROMA model to return a single tensor instead of a dict."""
    def __init__(self, croma):
        super().__init__()
        self.croma = croma

    def forward(self, x):
        # CROMA forward returns a dict with 'SAR_GAP' and/or 'optical_GAP'
        return self.croma(optical_images=x)['optical_GAP']


def load_model(mid, device):
    """Load a foundation model and create its matching dummy input tensor.
    Returns (model, dummy_input) tuple."""
    if mid == "prithvi":
        try:
            from rs_embed.embedders.onthefly_prithvi import _load_prithvi
        except ImportError:
            log.error("Cannot import _load_prithvi from rs-embed. "
                      "Make sure rs-embed is installed with Prithvi support.")
            return None, None
        log.info("Loading Prithvi-100M via rs-embed internal loader...")
        base_model, _, _ = _load_prithvi(
            "prithvi_eo_v2_100_tl",
            pretrained=True,
            bands=("B02", "B03", "B04", "B8A", "B11", "B12"),
            num_frames=1,
            coords_encoding=("time", "location"),
            device=device
        )
        # Prithvi expects (B, C, T, H, W) -> 6 bands, 1 timestep, 224x224
        dummy_input = torch.randn(1, 6, 1, 224, 224).to(device)
        return base_model.to(device), dummy_input

    elif mid == "dofa":
        try:
            from rs_embed.embedders.onthefly_dofa import _load_dofa_model
        except ImportError:
            log.error("Cannot import _load_dofa_model from rs-embed. "
                      "Make sure rs-embed is installed with DOFA support.")
            return None, None
        log.info("Loading DOFA Base via rs-embed internal loader...")
        dofa_base, _ = _load_dofa_model(variant="base", device=device)
        # DOFA expects 12 bands, 224x224 with wavelength conditioning
        wavelist = torch.ones(12, device=device).float() * 0.5
        base_model = DofaWrapper(dofa_base, wavelist).to(device)
        dummy_input = torch.randn(1, 12, 224, 224).to(device)
        return base_model, dummy_input

    elif mid == "croma":
        # BUG 13 FIX: Use config path for CROMA weights instead of relative path
        croma_weights = Path(config.EXP_ROOT) / "checkpoints" / "CROMA_base.pt"
        if not croma_weights.exists():
            # Fallback to current directory (legacy behavior)
            croma_weights = "CROMA_base.pt"
            log.warning(f"CROMA weights not found at checkpoints/CROMA_base.pt, "
                        f"trying current directory...")

        try:
            _croma_dir = Path(__file__).resolve().parent
            for _c in (_croma_dir, _croma_dir.parent):
                if (_c / "use_croma.py").exists():
                    sys.path.insert(0, str(_c))
                    break
            from use_croma import PretrainedCROMA
        except ImportError:
            log.error("Cannot import PretrainedCROMA from use_croma.py.")
            return None, None

        log.info("Loading CROMA Base...")
        croma_base = PretrainedCROMA(
            pretrained_path=str(croma_weights),
            size='base', modality='optical', image_resolution=120
        )
        base_model = CromaWrapper(croma_base).to(device)
        # CROMA optical expects 12 bands, 120x120
        dummy_input = torch.randn(1, 12, 120, 120).to(device)
        return base_model, dummy_input

    else:
        log.error(f"Unknown model: {mid}. Supported: prithvi, dofa, croma")
        return None, None


def main():
    RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(RUN_ID)

    parser = argparse.ArgumentParser(description="Benchmark FM inference speed and parameter counts")
    # BUG 13 FIX: Added --models argument instead of hardcoding
    parser.add_argument("--models", nargs="+", default=["prithvi", "dofa", "croma"],
                        help="Foundation models to benchmark (default: prithvi dofa croma)")
    parser.add_argument("--iterations", type=int, default=100,
                        help="Number of forward passes for latency measurement (default: 100)")
    args = parser.parse_args()

    # Suppress verbose peft/transformers warnings
    warnings.filterwarnings("ignore")
    logging.getLogger("rs_embed").setLevel(logging.ERROR)

    log.info("=" * 60)
    log.info(" BENCHMARK: Inference Speed & Parameter Counts")
    log.info("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Hardware Target: {device.upper()}")
    log.info(f"Models: {args.models}")
    log.info(f"Iterations: {args.iterations}")

    # Try importing peft (BUG 13 FIX: graceful error if not installed)
    try:
        from peft import LoraConfig, IA3Config, get_peft_model
        peft_available = True
    except ImportError:
        log.warning("peft library not installed. Only Frozen Baseline will be benchmarked.")
        log.warning("Install with: pip install peft")
        peft_available = False

    try:
        from prettytable import PrettyTable
    except ImportError:
        log.error("prettytable not installed. Install with: pip install prettytable")
        return

    table = PrettyTable()
    table.field_names = ["Foundation Model", "Adaptation Method", "Trainable Params",
                         "Total Params", "Latency (ms/patch)"]
    table.align = "r"
    table.align["Foundation Model"] = "l"
    table.align["Adaptation Method"] = "l"

    # BUG 13 FIX: Store results for JSON output instead of only printing
    all_results = []

    # Target modules heuristic based on standard transformer block naming
    target_modules = ["qkv", "q_proj", "v_proj", "query", "value", "to_q", "to_v"]

    for mid in args.models:
        log.info(f"\nBenchmarking {mid.upper()}...")

        # 1. Load frozen backbone
        base_model, dummy_input = load_model(mid, device)
        if base_model is None:
            log.warning(f"Skipping {mid} (failed to load)")
            continue

        # Freeze all parameters for baseline measurement
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad = False

        t_params, total_params = get_param_counts(base_model)
        latency = measure_latency(base_model, dummy_input, iterations=args.iterations)
        table.add_row([mid.upper(), "Frozen Baseline",
                       f"{t_params:,}", f"{total_params:,}", f"{latency:.2f} ms"])

        result_entry = {
            "model": mid,
            "frozen_baseline": {
                "trainable_params": t_params,
                "total_params": total_params,
                "latency_ms": round(latency, 2)
            }
        }

        if peft_available:
            # -- IA3 ADAPTATION --
            try:
                ia3_cfg = IA3Config(
                    target_modules=target_modules,
                    feedforward_modules=["fc1", "fc2", "mlp.fc1", "mlp.fc2"]
                )
                ia3_model = get_peft_model(base_model, ia3_cfg)
                t_params_ia3, _ = get_param_counts(ia3_model)
                latency_ia3 = measure_latency(ia3_model, dummy_input, iterations=args.iterations)
                table.add_row(["", "IA3",
                               f"{t_params_ia3:,}", f"{total_params:,}", f"{latency_ia3:.2f} ms"])
                result_entry["ia3"] = {
                    "trainable_params": t_params_ia3,
                    "latency_ms": round(latency_ia3, 2)
                }
            except Exception as e:
                table.add_row(["", "IA3", "N/A (Arch Mismatch)", "-", "-"])
                result_entry["ia3"] = {"error": str(e)}

            # -- FISHER-LORA (Rank 8) --
            # Reload the base model to clear IA3 modifications
            base_model, dummy_input = load_model(mid, device)
            if base_model is not None:
                base_model.eval()
                for p in base_model.parameters():
                    p.requires_grad = False

                try:
                    lora_cfg = LoraConfig(
                        r=8, lora_alpha=16,
                        target_modules=target_modules,
                        lora_dropout=0.1
                    )
                    lora_model = get_peft_model(base_model, lora_cfg)
                    t_params_lora, _ = get_param_counts(lora_model)
                    latency_lora = measure_latency(lora_model, dummy_input, iterations=args.iterations)
                    table.add_row(["", "Fisher-LoRA (r=8)",
                                   f"{t_params_lora:,}", f"{total_params:,}", f"{latency_lora:.2f} ms"])
                    result_entry["fisher_lora_r8"] = {
                        "trainable_params": t_params_lora,
                        "latency_ms": round(latency_lora, 2)
                    }
                except Exception as e:
                    table.add_row(["", "Fisher-LoRA (r=8)", "N/A", "-", "-"])
                    result_entry["fisher_lora_r8"] = {"error": str(e)}

        all_results.append(result_entry)
        table.add_row(["-"*16, "-"*17, "-"*16, "-"*12, "-"*18])

    print(table)
    log.info(f"\n{table}")

    log.info("\nNote: ProtoNet utilizes the Frozen Baseline backbone without adding parameters.")
    log.info("Therefore, its feature extraction latency is identical to the Frozen Baseline.")

    # BUG 13 FIX: Save results to JSON with timestamp (was only printing to console)
    output = {
        "run_id": RUN_ID,
        "device": device,
        "iterations": args.iterations,
        "models_tested": args.models,
        "timestamp": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "results": all_results,
    }
    out_json = config.RESULTS_JSON_DIR / f"speed_benchmark_{RUN_ID}.json"
    with open(out_json, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"\nResults saved: {out_json}")


if __name__ == "__main__":
    main()
