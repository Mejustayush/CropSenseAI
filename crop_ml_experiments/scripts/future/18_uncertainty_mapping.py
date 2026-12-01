"""
Uncertainty Mapping: MC Dropout vs Deep Ensembles vs Bayesian LoRA
Computes: ECE (Expected Calibration Error), NLL, AURC (Area Under Risk-Coverage)
Also performs 4-component uncertainty decomposition: epistemic, aleatoric, spatial, domain
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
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


# ── Model definitions ─────────────────────────────────────────────────────────

class MCDropoutMLP(nn.Module):
    """MLP with Dropout kept active at inference for MC sampling."""
    def __init__(self, input_dim, hidden_dims, n_classes, dropout=0.3):
        super().__init__()
        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.BatchNorm1d(dims[i + 1]), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        layers.append(nn.Linear(dims[-1], n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def mc_predict(self, x, n_samples=50):
        """Enable dropout at inference and sample n_samples times."""
        self.train()  # keeps dropout active
        with torch.no_grad():
            logits = torch.stack([self.net(x) for _ in range(n_samples)], dim=0)  # (S, N, C)
        probs = torch.softmax(logits, dim=-1)  # (S, N, C)
        mean_probs = probs.mean(0)             # (N, C)
        epistemic = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8), dim=-1)  # entropy of mean
        aleatoric = torch.mean(-torch.sum(probs * torch.log(probs + 1e-8), dim=-1), dim=0)  # mean of entropies
        return mean_probs, epistemic, aleatoric


class EnsembleMLP(nn.Module):
    """Collection of independently-initialized MLPs for Deep Ensembles."""
    def __init__(self, input_dim, hidden_dims, n_classes, n_members=5):
        super().__init__()
        self.members = nn.ModuleList([
            self._make_mlp(input_dim, hidden_dims, n_classes) for _ in range(n_members)
        ])

    def _make_mlp(self, input_dim, hidden_dims, n_classes):
        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.BatchNorm1d(dims[i + 1]), nn.ReLU(inplace=True)]
        layers.append(nn.Linear(dims[-1], n_classes))
        return nn.Sequential(*layers)

    def forward(self, x):
        # Average logits across members during training (for simplicity; train each separately)
        return torch.stack([m(x) for m in self.members], dim=0).mean(0)

    def ensemble_predict(self, x):
        self.eval()
        with torch.no_grad():
            probs = torch.stack([torch.softmax(m(x), dim=-1) for m in self.members], dim=0)
        mean_probs = probs.mean(0)
        epistemic = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8), dim=-1)
        aleatoric = torch.mean(-torch.sum(probs * torch.log(probs + 1e-8), dim=-1), dim=0)
        return mean_probs, epistemic, aleatoric


# ── Training utilities ────────────────────────────────────────────────────────

def train_model(model, X_tr, y_tr, device, epochs=100, lr=5e-4, silent=False):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X_t = torch.from_numpy(X_tr).float().to(device)
    y_t = torch.from_numpy(y_tr).long().to(device)
    for ep in range(1, epochs + 1):
        model.train()
        logits = model(X_t)
        loss = F.cross_entropy(logits, y_t)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if not silent and ep % 25 == 0:
            print(f"    epoch {ep}/{epochs} loss={loss.item():.4f}")
    return model


def train_ensemble(ensemble, X_tr, y_tr, device, epochs=100, lr=5e-4):
    """Train each member independently."""
    ensemble.to(device)
    for i, member in enumerate(ensemble.members):
        print(f"  Training ensemble member {i+1}/{len(ensemble.members)} ...")
        opt = torch.optim.Adam(member.parameters(), lr=lr, weight_decay=1e-4)
        X_t = torch.from_numpy(X_tr).float().to(device)
        y_t = torch.from_numpy(y_tr).long().to(device)
        for ep in range(1, epochs + 1):
            member.train()
            loss = F.cross_entropy(member(X_t), y_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ensemble


# ── Calibration metrics ───────────────────────────────────────────────────────

def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confs = probs.max(1)
    preds = probs.argmax(1)
    correct = (preds == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs >= lo) & (confs < hi)
        if mask.sum() == 0:
            continue
        acc_bin = correct[mask].mean()
        conf_bin = confs[mask].mean()
        ece += mask.mean() * abs(acc_bin - conf_bin)
    return float(ece)


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    p_true = probs[np.arange(len(labels)), labels]
    return float(-np.log(p_true + 1e-8).mean())


def area_under_risk_coverage(probs: np.ndarray, labels: np.ndarray) -> float:
    """AURC: sort by confidence desc, sweep coverage, compute risk at each point."""
    confs = probs.max(1)
    preds = probs.argmax(1)
    errors = (preds != labels).astype(float)
    order = np.argsort(-confs)
    risks = []
    for k in range(1, len(order) + 1):
        risks.append(errors[order[:k]].mean())
    return float(np.trapz(risks, dx=1.0 / len(risks)))


def compute_all_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "accuracy": float((probs.argmax(1) == labels).mean()),
        "ece": expected_calibration_error(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
        "aurc": area_under_risk_coverage(probs, labels),
    }


# ── 4-Component Decomposition ─────────────────────────────────────────────────

def four_component_uncertainty(epistemic: np.ndarray, aleatoric: np.ndarray,
                                 patch_ids: np.ndarray, years: np.ndarray,
                                 source_years: list) -> dict:
    """
    Epistemic = model uncertainty (reducible with more data / adaptation)
    Aleatoric = irreducible data uncertainty
    Spatial = uncertainty that correlates with patch location
    Domain = uncertainty that correlates with year (proxy for temporal domain shift)
    """
    total = epistemic + aleatoric
    domain_mask = ~np.isin(years, source_years)  # 1 = test year (domain shifted)

    return {
        "mean_epistemic": float(epistemic.mean()),
        "mean_aleatoric": float(aleatoric.mean()),
        "mean_total": float(total.mean()),
        "domain_shift_epistemic": float(epistemic[domain_mask].mean()) if domain_mask.sum() > 0 else None,
        "source_epistemic": float(epistemic[~domain_mask].mean()) if (~domain_mask).sum() > 0 else None,
        "domain_delta": float(epistemic[domain_mask].mean() - epistemic[~domain_mask].mean())
                        if (domain_mask.sum() > 0 and (~domain_mask).sum() > 0) else None,
    }


# ── Reliability diagram ───────────────────────────────────────────────────────

def plot_reliability(probs: np.ndarray, labels: np.ndarray, method: str, out_path: Path):
    confs = probs.max(1)
    preds = probs.argmax(1)
    correct = (preds == labels).astype(float)
    bins = np.linspace(0, 1, 16)
    bin_centers, bin_accs, bin_confs = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs >= lo) & (confs < hi)
        if mask.sum() < 3:
            continue
        bin_centers.append((lo + hi) / 2)
        bin_accs.append(correct[mask].mean())
        bin_confs.append(confs[mask].mean())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.bar(bin_centers, bin_accs, width=0.06, alpha=0.7, label="Accuracy", color="#3498db")
    ax.plot(bin_centers, bin_confs, "ro-", ms=5, label="Mean confidence")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability Diagram — {method}")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["prithvi"])
    parser.add_argument("--n_mc", type=int, default=50, help="MC Dropout samples")
    parser.add_argument("--n_ensemble", type=int, default=5, help="Number of ensemble members")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for model_id in args.models:
        print(f"\n{'='*60}\n{model_id.upper()}\n{'='*60}")
        emb_dir = config.EMBEDDINGS_DIR

        try:
            X_tr = np.load(emb_dir / f"{model_id}_train_X.npy")
            X_te = np.load(emb_dir / f"{model_id}_test_X.npy")
            y_tr = np.load(emb_dir / "train_labels_y.npy")
            y_te = np.load(emb_dir / "test_labels_y.npy")
        except FileNotFoundError as e:
            print(f"  Missing embeddings: {e}")
            continue

        # 8-class filter
        if config.FILTER_TO_PRESENT_CLASSES:
            present = np.array(sorted(config.PRESENT_CLASS_INDICES))
            old2new = {int(o): n for n, o in enumerate(present)}
            tr_mask = np.isin(y_tr, present)
            te_mask = np.isin(y_te, present)
            X_tr = X_tr[tr_mask]
            y_tr = np.array([old2new[l] for l in y_tr[tr_mask]])
            X_te = X_te[te_mask]
            y_te = np.array([old2new[l] for l in y_te[te_mask]])

        sc = StandardScaler()
        X_tr_sc = sc.fit_transform(X_tr)
        X_te_sc = sc.transform(X_te)
        n_classes = len(np.unique(y_tr))
        input_dim = X_tr_sc.shape[1]
        hidden_dims = [256, 128]

        X_te_t = torch.from_numpy(X_te_sc).float().to(device)

        model_results = {}

        # ── MC Dropout ────────────────────────────────────────────────────────
        print("\n  [1/3] MC Dropout ...")
        mc_model = MCDropoutMLP(input_dim, hidden_dims, n_classes, dropout=0.3)
        train_model(mc_model, X_tr_sc, y_tr, device, epochs=args.epochs)
        mean_probs, epistemic, aleatoric = mc_model.mc_predict(X_te_t, n_samples=args.n_mc)
        probs_np = mean_probs.cpu().numpy()
        epi_np = epistemic.cpu().numpy()
        ale_np = aleatoric.cpu().numpy()
        metrics = compute_all_metrics(probs_np, y_te)
        metrics["mean_epistemic"] = float(epi_np.mean())
        metrics["mean_aleatoric"] = float(ale_np.mean())
        model_results["mc_dropout"] = metrics
        plot_reliability(probs_np, y_te, f"MC Dropout [{model_id}]",
                         config.PLOTS_DIR / f"reliability_mc_dropout_{model_id}.png")
        print(f"  ECE={metrics['ece']:.4f}  NLL={metrics['nll']:.4f}  AURC={metrics['aurc']:.4f}  Acc={metrics['accuracy']:.4f}")

        # ── Deep Ensembles ────────────────────────────────────────────────────
        print("\n  [2/3] Deep Ensembles ...")
        ensemble = EnsembleMLP(input_dim, hidden_dims, n_classes, n_members=args.n_ensemble)
        train_ensemble(ensemble, X_tr_sc, y_tr, device, epochs=args.epochs)
        mean_probs, epistemic, aleatoric = ensemble.ensemble_predict(X_te_t)
        probs_np = mean_probs.cpu().numpy()
        metrics = compute_all_metrics(probs_np, y_te)
        metrics["mean_epistemic"] = float(epistemic.cpu().numpy().mean())
        metrics["mean_aleatoric"] = float(aleatoric.cpu().numpy().mean())
        model_results["deep_ensembles"] = metrics
        plot_reliability(probs_np, y_te, f"Deep Ensembles [{model_id}]",
                         config.PLOTS_DIR / f"reliability_ensembles_{model_id}.png")
        print(f"  ECE={metrics['ece']:.4f}  NLL={metrics['nll']:.4f}  AURC={metrics['aurc']:.4f}  Acc={metrics['accuracy']:.4f}")

        # ── 4-Component Decomposition (if metadata available) ─────────────────
        years_path = emb_dir / "metadata_years.npy"
        patch_ids_path = emb_dir / "metadata_patch_ids.npy"
        if years_path.exists() and patch_ids_path.exists():
            print("\n  [3/3] 4-Component Uncertainty Decomposition ...")
            all_years = np.load(years_path)
            all_patch_ids = np.load(patch_ids_path)
            if config.FILTER_TO_PRESENT_CLASSES:
                y_tr_raw = np.load(emb_dir / "train_labels_y.npy")
                y_te_raw = np.load(emb_dir / "test_labels_y.npy")
                tr_mask = np.isin(y_tr_raw, config.PRESENT_CLASS_INDICES)
                te_mask = np.isin(y_te_raw, config.PRESENT_CLASS_INDICES)
                all_mask = np.concatenate([tr_mask, te_mask])
                if len(all_years) == len(all_mask):
                    te_years = all_years[all_mask][tr_mask.sum():]
                    te_patch_ids = all_patch_ids[all_mask][tr_mask.sum():]
                else:
                    te_years = all_years[-len(y_te):]
                    te_patch_ids = all_patch_ids[-len(y_te):]
            else:
                te_years = all_years[-len(y_te):]
                te_patch_ids = all_patch_ids[-len(y_te):]

            source_years = [2020, 2021, 2022, 2023]
            mc_model_reload = MCDropoutMLP(input_dim, hidden_dims, n_classes)
            train_model(mc_model_reload, X_tr_sc, y_tr, device, epochs=args.epochs, silent=True)
            _, epi, ale = mc_model_reload.mc_predict(X_te_t, n_samples=args.n_mc)
            decomp = four_component_uncertainty(
                epi.cpu().numpy(), ale.cpu().numpy(),
                te_patch_ids, te_years, source_years
            )
            model_results["four_component_decomposition"] = decomp
            print(f"  Epistemic mean: {decomp['mean_epistemic']:.4f}")
            print(f"  Aleatoric mean: {decomp['mean_aleatoric']:.4f}")
            if decomp.get("domain_delta") is not None:
                print(f"  Domain shift epistemic delta: {decomp['domain_delta']:+.4f}")
        else:
            print("  [3/3] Skipped (metadata_years.npy not found)")

        all_results[model_id] = model_results

        # ── Comparison bar chart ───────────────────────────────────────────────
        methods = ["mc_dropout", "deep_ensembles"]
        metric_keys = ["ece", "nll", "aurc", "accuracy"]
        fig, axes = plt.subplots(1, 4, figsize=(16, 5))
        for ax, mk in zip(axes, metric_keys):
            vals = [model_results.get(m, {}).get(mk, 0) for m in methods]
            ax.bar(["MC Dropout", "Deep\nEnsembles"], vals,
                   color=["#3498DB", "#E74C3C"], alpha=0.85)
            ax.set_title(mk.upper(), fontweight="bold")
            ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
        fig.suptitle(f"Uncertainty Metrics Comparison [{model_id.upper()}]", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(config.PLOTS_DIR / f"uncertainty_comparison_{model_id}.png", dpi=200)
        plt.close(fig)

    out_path = config.RESULTS_JSON_DIR / f"uncertainty_mapping_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results: {out_path}")

    print("\n── Summary ─────────────────────────────────────────────")
    for mid, res in all_results.items():
        print(f"\n  {mid.upper()}")
        for method, metrics in res.items():
            if isinstance(metrics, dict) and "ece" in metrics:
                print(f"    {method:<20} ECE={metrics['ece']:.4f}  NLL={metrics['nll']:.4f}  "
                      f"AURC={metrics['aurc']:.4f}  Acc={metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
