"""Measure the diagonal Fisher's actual magnitude, per dataset and per backbone.

Written because the paper states a mean Fisher of 2.8e-3 on Rabi and a max/mean
ratio of 227, and those two numbers carry the whole argument for why lambda is
1000 rather than 1. A number that load-bearing should be reproducible on demand
rather than quoted from a run nobody can point at.

Reports, over exactly the tensors the EWC penalty actually touches (the same name
filter `finetune()` uses to build `ewc_names`, so adapter and LayerNorm parameters
are excluded):

    mean(F), median(F), max(F), max/mean, and the fraction of the total Fisher mass
    held by the top 1% of weights

plus the derived per-weight coefficient lambda*mean(F)/2 at the lambda values in
play. One source model per (dataset, backbone) on a single representative fold, at
rank 4, using the same `train_source` and `compute_fisher_diagonal` the experiment
uses, so the numbers are the experiment's numbers and not a re-implementation.

Run (server, web_ui env, from /home/priyanka/crop_ml_experiments):
    python 27_fisher_scale_audit.py --dataset rabi  --models prithvi croma dofa
    python 27_fisher_scale_audit.py --dataset dacia --models prithvi croma dofa
"""
import argparse
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def _load_sibling(name, filename):
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(name, here / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["dacia", "rabi"], required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--layer", default="lora", choices=["lora", "dora", "ia3"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lambdas", nargs="+", type=float, default=[1, 1000, 1e6])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    # config_v4 fixes EMBEDDINGS_DIR from ACTIVE_DATASET at import time, so the
    # dataset has to be in the environment before anything imports it.
    os.environ["ACTIVE_DATASET"] = a.dataset

    here = Path(__file__).resolve().parent
    for cand in (here, here.parent, here.parent.parent):
        if (cand / "config_v4.py").exists():
            sys.path.insert(0, str(cand))
            break
    import config_v4 as config  # noqa: E402
    import torch  # noqa: E402
    from sklearn.model_selection import GroupKFold  # noqa: E402
    from sklearn.preprocessing import StandardScaler  # noqa: E402

    pm = _load_sibling("peft_methods", "peft_methods.py")
    cv = _load_sibling("peft_cv", "23_peft_comparison_cv.py")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"dataset {a.dataset} | embeddings {config.EMBEDDINGS_DIR} | device {device}")

    X_dict, y, years, groups, class_names, _fid, _rc = cv.load_dataset(
        a.models, rabi_clean_index=(a.dataset == "rabi"), seed=a.seed)
    n_classes = len(class_names)

    # One representative fold: the first spatial fold, which both datasets have.
    valid = groups != -1
    vi = np.where(valid)[0]
    tr_i, te_i = next(iter(GroupKFold(n_splits=5).split(vi, y[vi], groups=groups[vi])))
    tr = np.zeros(len(y), bool); tr[vi[tr_i]] = True
    print(f"fold: source {int(tr.sum())} rows | {n_classes} classes")

    rows = []
    for m in a.models:
        scaler = StandardScaler().fit(X_dict[m][tr])
        X_src = scaler.transform(X_dict[m][tr])
        src = pm.train_source(X_src, y[tr], n_classes, device,
                              layer=a.layer, lora_r=a.rank, seed=a.seed)
        fisher = pm.compute_fisher_diagonal(src, X_src, y[tr], device, seed=a.seed)

        # The same filter finetune() applies when it builds ewc_names. Averaging over
        # every tensor instead would fold in adapter parameters the penalty never
        # touches and quietly change the reported mean.
        keep = {n: v for n, v in fisher.items()
                if "lora" not in n.lower() and "magnitude" not in n.lower()
                and "ia3" not in n.lower() and not n.startswith("ln.")}
        vals = torch.cat([v.flatten() for v in keep.values()]).double().cpu()
        k = max(1, int(0.01 * vals.numel()))
        top1 = torch.topk(vals, k).values.sum().item() / max(vals.sum().item(), 1e-30)
        r = dict(model=m, n_params=int(vals.numel()), n_tensors=len(keep),
                 mean=vals.mean().item(), median=vals.median().item(),
                 max=vals.max().item(), min=vals.min().item(),
                 max_over_mean=vals.max().item() / max(vals.mean().item(), 1e-30),
                 top1pct_mass=top1)
        rows.append(r)
        print(f"  {m:10s} n={r['n_params']:7d} mean={r['mean']:.4e} "
              f"median={r['median']:.4e} max={r['max']:.4e} "
              f"max/mean={r['max_over_mean']:7.1f} top1%mass={top1:.3f}")

    mean_all = float(np.mean([r["mean"] for r in rows]))
    print(f"\nmean over {len(rows)} backbones: F_bar = {mean_all:.4e}")
    print("per-weight penalty coefficient lambda*F_bar/2:")
    for lam in a.lambdas:
        print(f"  lambda={lam:>9g} -> {lam * mean_all / 2:.4e}")
    print("\nNote this is the coefficient on ONE weight's squared displacement. The "
          "penalty in finetune() SUMS over all "
          f"{rows[0]['n_params']} anchored weights, so the total is that coefficient "
          "times the summed squared displacement, not times one weight's.")

    out = Path(a.out) if a.out else (config.RESULTS_JSON_DIR /
                                     f"fisher_scale_{a.dataset}_"
                                     f"{datetime.now():%Y%m%d_%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(dataset=a.dataset, layer=a.layer, rank=a.rank, seed=a.seed,
                   fold="spatial_fold_0", per_model=rows, mean_F=mean_all),
              open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
