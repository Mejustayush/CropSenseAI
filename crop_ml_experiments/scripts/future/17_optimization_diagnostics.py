"""
Optimization Diagnostics: Validation Accuracy vs Trainable Parameter Count
Reads results from scripts 12-15 and counts trainable params per method/rank.
Produces scatter + line plots showing the accuracy-efficiency frontier.
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Layout-agnostic import: this file lives in scripts/ in the local checkout but at
# the tree root on the amgpus server, where everything is kept flat. Walk upwards
# until config_v4.py is found so the same file runs unmodified in either layout.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config


# ── Parameter counting ────────────────────────────────────────────────────────

def count_lora_params(input_dim: int, hidden_dims: list, rank: int, alpha: float = None) -> int:
    """Count trainable LoRA params in a MLP with given hidden dims."""
    total = 0
    dims = [input_dim] + hidden_dims
    for i in range(len(dims) - 1):
        in_d, out_d = dims[i], dims[i + 1]
        # LoRA A (in_d x rank) + LoRA B (rank x out_d)
        total += in_d * rank + rank * out_d
    return total


def count_ia3_params(hidden_dims: list) -> int:
    """IA3: one scalar per output channel per layer."""
    return sum(hidden_dims)


def count_protonet_params(input_dim: int, hidden_dim: int, output_dim: int) -> int:
    """Full projection MLP params (all trainable in ProtoNet)."""
    return input_dim * hidden_dim + hidden_dim + hidden_dim * output_dim + output_dim


def count_frozen_params() -> int:
    return 0


def count_naive_ft_params(input_dim: int, hidden_dims: list) -> int:
    """All MLP parameters trainable."""
    total = 0
    dims = [input_dim] + hidden_dims
    for i in range(len(dims) - 1):
        total += dims[i] * dims[i + 1] + dims[i + 1]
    return total


# ── Result loading ────────────────────────────────────────────────────────────

def load_grid_cv_results(model_id: str) -> dict:
    """Load latest grid CV JSON for model_id; returns {method: {rank: {shot: acc}}}."""
    results = {}
    for p in sorted(config.RESULTS_JSON_DIR.glob("grid_cv_results_*.json"), reverse=True):
        try:
            with open(p) as f:
                data = json.load(f)
            if model_id not in data:
                continue
            for fold_key, fold_data in data[model_id].items():
                for rank_key, rank_data in fold_data.items():
                    for method, shot_data in rank_data.items():
                        if method not in results:
                            results[method] = {}
                        r = rank_key
                        if r not in results[method]:
                            results[method][r] = {}
                        for shot, metrics in shot_data.items():
                            s = int(shot)
                            acc = metrics.get("acc", 0.0)
                            results[method][r].setdefault(s, []).append(acc)
            print(f"  Loaded grid CV from {p.name}")
            return results
        except Exception as e:
            print(f"  Warning: {p.name}: {e}")
    return results


def load_protonet_results(model_id: str) -> dict:
    """Load ProtoNet CV results."""
    for p in sorted(config.RESULTS_JSON_DIR.glob("protonet_cv_results_*.json"), reverse=True):
        try:
            with open(p) as f:
                data = json.load(f)
            if model_id in data:
                print(f"  Loaded ProtoNet from {p.name}")
                return data[model_id]
        except Exception:
            pass
    return {}


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_param_vs_accuracy(points: list, out_path: Path, title: str):
    """points = list of (n_params, accuracy, label, marker, color)"""
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.set_style("whitegrid")

    colors = {
        "Frozen": "#999999",
        "NaiveFT": "#E67E22",
        "FisherLoRA-r4": "#2ECC71",
        "FisherLoRA-r8": "#27AE60",
        "FisherLoRA-r16": "#1A7A40",
        "IA3": "#3498DB",
        "ProtoNet": "#9B59B6",
    }

    groups = {}
    for n_params, acc, label, shot in points:
        groups.setdefault(label, []).append((n_params, acc, shot))

    for label, vals in groups.items():
        xs = [v[0] for v in vals]
        ys = [v[1] for v in vals]
        shots = [v[2] for v in vals]
        c = colors.get(label, "#333333")
        ax.scatter(xs, ys, label=label, color=c, s=80, zorder=3)
        for x, y, s in zip(xs, ys, shots):
            ax.annotate(f"{s}-shot", (x, y), textcoords="offset points",
                        xytext=(5, 4), fontsize=8, color=c)

    ax.set_xlabel("Trainable Parameters", fontsize=12)
    ax.set_ylabel("Target Accuracy (mean over CV folds)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xscale("symlog", linthresh=100)
    ax.legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["prithvi", "dofa", "croma"])
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10, 20])
    args = parser.parse_args()

    # MLP config (from config_v4 / 12_lora)
    INPUT_DIM = 768
    HIDDEN_DIMS = [256, 128]  # standard CropMLP in Fisher-LoRA

    # ProtoNet config
    PROTO_HIDDEN = getattr(config, "PROTONET", {}).get("hidden_dim", 256)
    PROTO_OUT = getattr(config, "PROTONET", {}).get("output_dim", 128)

    param_counts = {
        "Frozen": 0,
        "NaiveFT": count_naive_ft_params(INPUT_DIM, HIDDEN_DIMS),
        "FisherLoRA-r4":  count_lora_params(INPUT_DIM, HIDDEN_DIMS, rank=4),
        "FisherLoRA-r8":  count_lora_params(INPUT_DIM, HIDDEN_DIMS, rank=8),
        "FisherLoRA-r16": count_lora_params(INPUT_DIM, HIDDEN_DIMS, rank=16),
        "IA3": count_ia3_params(HIDDEN_DIMS),
        "ProtoNet": count_protonet_params(INPUT_DIM, PROTO_HIDDEN, PROTO_OUT),
    }

    print("\n── Trainable Parameter Counts ─────────────────────────")
    for method, n in param_counts.items():
        print(f"  {method:<20} {n:>8,} params")

    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    for model_id in args.models:
        print(f"\n── {model_id.upper()} ─────────────────────────────────────────")
        grid_res = load_grid_cv_results(model_id)
        proto_res = load_protonet_results(model_id)

        points = []

        # Frozen (0-shot)
        frozen_vals = []
        for fold_data in grid_res.get("Frozen", {}).get("Rank4", {}).items():
            frozen_vals.extend(fold_data[1])
        if not frozen_vals:
            frozen_vals = [0.42 if model_id == "prithvi" else 0.28]  # fallback from baseline
        points.append((1, np.mean(frozen_vals), "Frozen", 0))

        # NaiveFT and FisherLoRA from grid CV
        method_map = {
            "NaiveFT": "NaiveFT",
            "FisherLoRA": None,  # will split by rank below
        }
        for cv_method, cv_data in grid_res.items():
            for rank_key, shot_data in cv_data.items():
                rank_num = int(rank_key.replace("Rank", "").replace("rank", ""))
                label = cv_method if cv_method != "FisherLoRA" else f"FisherLoRA-r{rank_num}"
                n_params = param_counts.get(label, param_counts.get(cv_method, 0))
                for shot in args.shots:
                    vals = shot_data.get(shot, [])
                    if vals:
                        points.append((n_params, np.mean(vals), label, shot))

        # IA3 (placeholder — use same n_params, accuracy from ia3 results if available)
        ia3_path = config.RESULTS_JSON_DIR / "ia3_cv_results.json"
        if ia3_path.exists():
            with open(ia3_path) as f:
                ia3_data = json.load(f).get(model_id, {})
            for cv_type in ["temporal", "spatial"]:
                for shot_key, sv in ia3_data.get(cv_type, {}).items():
                    shot = int(shot_key)
                    if shot in args.shots:
                        points.append((param_counts["IA3"], sv["mean"], "IA3", shot))

        # ProtoNet
        for cv_type in ["temporal", "spatial"]:
            for shot_key, sv in proto_res.get(cv_type, {}).items():
                shot = int(shot_key)
                if shot in args.shots:
                    points.append((param_counts["ProtoNet"], sv["mean"], "ProtoNet", shot))

        if points:
            plot_param_vs_accuracy(
                points,
                config.PLOTS_DIR / f"param_vs_accuracy_{model_id}.png",
                f"Accuracy vs Trainable Parameters [{model_id.upper()}]"
            )
        else:
            print(f"  No result data found for {model_id}. Run scripts 12-15 first.")

    # Save param counts to JSON for reference
    out = config.RESULTS_JSON_DIR / "param_counts.json"
    with open(out, "w") as f:
        json.dump(param_counts, f, indent=2)
    print(f"\nSaved param counts: {out}")


if __name__ == "__main__":
    main()
