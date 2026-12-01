#!/usr/bin/env python3
"""
03_finetune_prithvi_lora.py
────────────────────────────────────────────────────────────────────────────────
Fine-tunes Prithvi-100M on DACIA5 crop classification.

Two methods:
  --method linear  Freeze entire backbone, train only a linear head
  --method lora    Inject LoRA (r=8) into attention qkv projections, train
                   LoRA weights + head only (~2% of parameters)

Fixes vs. previous version
────────────────────────────────────────────────────────────────────────────────
1. Band indices: was [1,2,3,7,11,12] — index 12 is out-of-range for a 12-band
   patch (0-indexed 0..11), causing the silent except-fallback to use bands
   [0..5] instead of the correct Prithvi bands. Now uses config.PRITHVI_BAND_INDICES
   = [1,2,3,8,10,11] (B02,B03,B04,B8A,B11,B12).

2. Checkpoint path: was config.MODELS_DIR (doesn't exist). Now saves to
   config.CHECKPOINTS_DIR / "prithvi" with a timestamped filename so runs
   never overwrite each other.

3. Class weighting: DACIA5 is heavily imbalanced (Soybean 329, Corn 16).
   CrossEntropyLoss now uses per-class weights so minority crops are not
   ignored.

4. LR scheduler: cosine annealing added. Flat LR caused poor convergence.

5. Metrics: kappa now logged alongside acc + F1 every epoch.

6. Epoch CSV: all per-epoch metrics written to results/logs/
   03_lora_<timestamp>_epochs.csv — not just the log file.

7. Periodic checkpoints: saved every save_every_n_epochs so training is
   recoverable if the job dies. Best checkpoint (by val F1) also saved
   separately and never overwritten.

8. 12-vs-8 evaluation: at the end, evaluation is reported both raw (12-class)
   and masked (suppressing the 4 classes absent from the 2024 test set),
   consistent with 02_run_baselines_v3.py.

9. Label encoding: uses config.CROP_LEGEND names sorted alphabetically,
   matching the encoding in 02_run_baselines_v3.py so results are comparable.

10. Early stopping on val F1 (patience=10 by default, overridable via --patience).

Usage:
    python 03_finetune_prithvi_lora.py --method lora  --epochs 20 --batch_size 32
    python 03_finetune_prithvi_lora.py --method linear --epochs 30
"""
from __future__ import annotations

import os
import sys
import glob
import logging
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).parent))
import config_v3 as config

# ── Logging (append mode so re-runs accumulate, not overwrite) ─────────────────
RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_DIR = Path(config.LOGS_DIR)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "03_finetune_prithvi_lora.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Class label helpers (consistent with 02_run_baselines_v3.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_label_encoding() -> tuple[list[str], dict[str, int]]:
    """
    Returns (class_names, label_to_idx) using human-readable names from
    config.CROP_LEGEND, sorted alphabetically — the same encoding used by
    01_generate_embeddings_v3 and 02_run_baselines_v3.
    """
    class_names = sorted(config.CROP_LEGEND.values())
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    return class_names, label_to_idx

# Build once at module load so Dataset and training functions share it.
CLASS_NAMES, LABEL_TO_IDX = build_label_encoding()
NUM_CLASSES = len(CLASS_NAMES)

# Classes absent from the 2024 DACIA5 test set (from master_docs/06).
# Masking these at eval time makes F1 comparable to baselines.
ABSENT_TEST_CLASSES = {"Barley", "Grass_mixtures", "Sunflower", "Fallow"}
PRESENT_TEST_CLASS_INDICES = sorted(
    LABEL_TO_IDX[n] for n in CLASS_NAMES if n not in ABSENT_TEST_CLASSES
)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class DACIA5Dataset(Dataset):
    def __init__(self, patches_dir: str, csv_path: str, max_samples: int | None = None):
        self.patches_dir = Path(patches_dir)
        self.csv_path    = Path(csv_path)

        if not self.patches_dir.exists():
            raise FileNotFoundError(f"Patches dir not found: {self.patches_dir}")
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path)
        log.info(f"Loaded CSV: {self.csv_path} ({len(df)} rows)")

        # CSV has .mat filenames; tiff dir uses .tif
        labels_map: dict[str, int] = {}
        skipped_unknown = 0
        for _, row in df.iterrows():
            tif_name    = str(row["filenameS2"]).replace(".mat", ".tif")
            target_code = int(row["target"])
            crop_name   = config.CROP_LEGEND.get(target_code)
            if crop_name is None:
                skipped_unknown += 1
                continue
            labels_map[tif_name] = LABEL_TO_IDX[crop_name]

        if skipped_unknown:
            log.warning(f"  {skipped_unknown} rows had unknown target codes (skipped)")

        tiff_files = sorted(glob.glob(str(self.patches_dir / "*.tif")))
        matched    = [f for f in tiff_files if Path(f).name in labels_map]

        if not matched:
            raise RuntimeError(f"No tiff files matched the CSV in {self.patches_dir}")

        if max_samples and len(matched) > max_samples:
            rng = np.random.default_rng(config.RANDOM_SEED)
            idx = rng.choice(len(matched), max_samples, replace=False)
            matched = [matched[i] for i in sorted(idx)]

        self.samples = matched
        self.labels  = [labels_map[Path(f).name] for f in matched]
        log.info(f"Dataset ready: {len(self.samples)} samples | {NUM_CLASSES} classes")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        with rasterio.open(self.samples[idx]) as src:
            patch = src.read()  # (C, H, W)

        # Use config band indices — [1,2,3,8,10,11] for B02,B03,B04,B8A,B11,B12
        patch = patch[config.PRITHVI_BAND_INDICES]       # (6, H, W)
        patch = patch.astype(np.float32) / config.S2_SCALE_FACTOR
        patch = np.clip(patch, 0.0, 1.0)

        # Prithvi expects (C, T, H, W): add a single temporal frame
        patch = np.expand_dims(patch, axis=1)            # (6, 1, 32, 32)

        return (
            torch.tensor(patch, dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class PrithviClassifier(nn.Module):
    def __init__(self, num_classes: int, method: str = "lora", lora_r: int = 8):
        super().__init__()
        log.info("Loading Prithvi-100M from HuggingFace (downloads ~400 MB on first run)...")
        self.backbone = AutoModel.from_pretrained(
            "ibm-nasa-geospatial/Prithvi-100M",
            trust_remote_code=True,
        )

        if method == "linear":
            log.info("Method A: Freezing 100% of backbone (linear probe).")
            for p in self.backbone.parameters():
                p.requires_grad = False

        elif method == "lora":
            log.info(f"Method B: LoRA r={lora_r} on attention qkv projections.")
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_r * 2,   # alpha = 2r (standard heuristic)
                target_modules=["qkv"],
                lora_dropout=0.1,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, lora_cfg)
            self.backbone.print_trainable_parameters()

        else:
            raise ValueError(f"Unknown method '{method}'. Use 'linear' or 'lora'.")

        self.head = nn.Linear(768, num_classes)
        log.info(f"Classification head: 768 -> {num_classes} classes")

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values)

        if hasattr(out, "last_hidden_state"):
            tokens = out.last_hidden_state      # (B, N, D)
        elif isinstance(out, (tuple, list)):
            tokens = out[0]
        else:
            tokens = out

        pooled = tokens.mean(dim=1)             # (B, D)
        return self.head(pooled)                # (B, num_classes)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, loader, criterion, device) -> tuple[float, float, float, float]:
    """Returns (loss, acc, macro_f1, kappa)."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            logits  = model(Xb)
            total_loss += criterion(logits, yb).item() * len(yb)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(yb.cpu().numpy())

    n    = len(all_labels)
    loss = total_loss / n
    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    kappa = cohen_kappa_score(all_labels, all_preds)
    return loss, acc, f1, kappa


def evaluate_masked(model, loader, device) -> tuple[float, float, float]:
    """
    Re-evaluates suppressing logits for classes absent from the 2024 test
    set, so Macro-F1 is not penalized for unrepresentable crops.
    Returns (acc_masked, f1_masked, kappa_masked).
    """
    model.eval()
    all_logits, all_labels = [], []

    with torch.no_grad():
        for Xb, yb in loader:
            all_logits.append(model(Xb.to(device)).cpu().numpy())
            all_labels.extend(yb.numpy())

    logits = np.concatenate(all_logits, axis=0)
    absent = [i for i in range(NUM_CLASSES) if i not in PRESENT_TEST_CLASS_INDICES]
    logits[:, absent] = -np.inf

    y_pred = logits.argmax(axis=1)
    acc    = accuracy_score(all_labels, y_pred)
    f1     = f1_score(all_labels, y_pred, average="macro",
                      labels=PRESENT_TEST_CLASS_INDICES, zero_division=0)
    kappa  = cohen_kappa_score(all_labels, y_pred)
    return acc, f1, kappa


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_model(args) -> None:
    config.set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Run timestamp : {RUN_TS}")
    log.info(f"Method        : {args.method}")
    log.info(f"Device        : {device}")
    log.info(f"Epochs        : {args.epochs}")
    log.info(f"Batch size    : {args.batch_size}")
    log.info(f"LR            : {args.lr}")
    log.info(f"LoRA r        : {args.lora_r}")
    log.info(f"Patience      : {args.patience}")

    # ── Data ──────────────────────────────────────────────────────────────────
    log.info("Loading training dataset...")
    train_ds = DACIA5Dataset(config.TRAIN_S2_DIR, config.TRAIN_CSV)
    val_ds   = DACIA5Dataset(config.TEST_S2_DIR,  config.TEST_CSV)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)

    # ── Class weights (fix majority-class collapse) ────────────────────────────
    label_counts = np.bincount(train_ds.labels, minlength=NUM_CLASSES).astype(float)
    label_counts = np.where(label_counts == 0, 1, label_counts)  # avoid div/0
    class_weights = torch.tensor(
        1.0 / label_counts / (1.0 / label_counts).sum() * NUM_CLASSES,
        dtype=torch.float32,
    ).to(device)
    log.info("Class weights computed from training label distribution.")

    # ── Model, loss, optimizer ────────────────────────────────────────────────
    model     = PrithviClassifier(NUM_CLASSES, method=args.method, lora_r=args.lora_r)
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total     = sum(p.numel() for p in model.parameters())
    log.info(f"Trainable params: {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.2f}%)")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── Checkpoint directory: timestamped, never overwrites old runs ───────────
    ckpt_dir  = Path(config.CHECKPOINTS_DIR) / "prithvi"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"prithvi_{args.method}_best_{RUN_TS}.pth"

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_f1    = -1.0
    no_improve_cnt = 0
    epoch_rows: list[dict] = []

    log.info("=" * 60)
    log.info("Starting training")
    log.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]", leave=False)
        for Xb, yb in pbar:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(yb)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()
        epoch_train_loss = running_loss / len(train_ds)

        val_loss, val_acc, val_f1, val_kappa = evaluate(model, val_loader, criterion, device)
        lr_now = optimizer.param_groups[0]["lr"]
        ep_time = time.time() - t0

        row = {
            "epoch":      epoch,
            "train_loss": round(epoch_train_loss, 5),
            "val_loss":   round(val_loss, 5),
            "val_acc":    round(val_acc,  4),
            "val_f1":     round(val_f1,   4),
            "val_kappa":  round(val_kappa, 4),
            "lr":         round(lr_now,   8),
            "time_s":     round(ep_time,  1),
        }
        epoch_rows.append(row)

        log.info(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={epoch_train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_f1={val_f1:.4f} | "
            f"val_kappa={val_kappa:.4f} | "
            f"lr={lr_now:.2e}"
        )

        # Best checkpoint (new file per run, never overwrite)
        if val_f1 > best_val_f1:
            best_val_f1    = val_f1
            no_improve_cnt = 0
            torch.save(
                {
                    "epoch":      epoch,
                    "method":     args.method,
                    "state_dict": model.state_dict(),
                    "val_f1":     best_val_f1,
                    "val_acc":    val_acc,
                    "val_kappa":  val_kappa,
                    "run_ts":     RUN_TS,
                },
                best_path,
            )
            log.info(f"  ★ New best saved → {best_path.name}  (val_f1={best_val_f1:.4f})")
        else:
            no_improve_cnt += 1

        # Periodic checkpoint (epoch-stamped, non-overwriting)
        if epoch % args.save_every == 0:
            ep_path = ckpt_dir / f"prithvi_{args.method}_{RUN_TS}_ep{epoch:04d}.pth"
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "val_f1": val_f1}, ep_path)

        if no_improve_cnt >= args.patience:
            log.info(f"Early stopping at epoch {epoch} "
                     f"(no val_f1 improvement for {args.patience} epochs)")
            break

    # ── Save epoch CSV ────────────────────────────────────────────────────────
    csv_path = LOG_DIR / f"03_{args.method}_{RUN_TS}_epochs.csv"
    pd.DataFrame(epoch_rows).to_csv(csv_path, index=False)
    log.info(f"Epoch log saved → {csv_path}")

    # ── Final evaluation with masking ─────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("Final evaluation (loading best checkpoint)")
    log.info("=" * 60)

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])

    val_loss_f, val_acc_f, val_f1_f, val_kappa_f = evaluate(model, val_loader, criterion, device)
    acc_m, f1_m, kappa_m = evaluate_masked(model, val_loader, device)

    log.info(f"[raw, {NUM_CLASSES}-class]  Acc={val_acc_f:.4f}  F1={val_f1_f:.4f}  "
             f"Kappa={val_kappa_f:.4f}")
    log.info(f"[masked, {len(PRESENT_TEST_CLASS_INDICES)}-class]  "
             f"Acc={acc_m:.4f}  F1={f1_m:.4f}  Kappa={kappa_m:.4f}  "
             f"(suppressed 4 classes absent from 2024 test set)")

    summary = {
        "run_ts":       RUN_TS,
        "method":       args.method,
        "epochs_run":   len(epoch_rows),
        "best_epoch":   int(ckpt["epoch"]),
        "best_val_f1":  best_val_f1,
        "final_raw":    {"acc": val_acc_f, "f1": val_f1_f, "kappa": val_kappa_f},
        "final_masked": {"acc": acc_m,     "f1": f1_m,     "kappa": kappa_m},
        "checkpoint":   str(best_path),
        "epoch_csv":    str(csv_path),
    }
    summary_path = LOG_DIR / f"03_{args.method}_{RUN_TS}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Summary saved → {summary_path}")
    log.info("Training complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune Prithvi-100M with LoRA or Linear Probing on DACIA5"
    )
    parser.add_argument("--method",     type=str,   choices=["linear", "lora"],
                        default="lora",  help="Fine-tuning method")
    parser.add_argument("--epochs",     type=int,   default=20,
                        help="Max training epochs")
    parser.add_argument("--batch_size", type=int,   default=32,
                        help="Batch size")
    parser.add_argument("--lr",         type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--lora_r",     type=int,   default=8,
                        help="LoRA rank r (ignored for --method linear)")
    parser.add_argument("--patience",   type=int,   default=10,
                        help="Early stopping patience (epochs with no val_f1 gain)")
    parser.add_argument("--save_every", type=int,   default=5,
                        help="Save periodic checkpoint every N epochs")
    args = parser.parse_args()
    train_model(args)
