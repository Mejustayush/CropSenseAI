#!/usr/bin/env python3
"""
peft_methods.py
---------------
The four PEFT methods under comparison, in ONE module so they cannot drift apart.

    1. lora         - standard LoRA          (Hu et al. 2021)
    2. fisher_lora  - TRUE Fisher-LoRA       (LoRA + EWC on the base weights)
    3. dora         - standard DoRA          (Liu et al. 2024)
    4. fisher_dora  - TRUE Fisher-DoRA       (DoRA + EWC on the base weights)
    5. ia3          - standard IA3           (Liu et al. 2022)
    6. fisher_ia3   - IA3 + EWC on the base weights

  A 3x2 grid: three adapters of very different capacity (IA3 has `out_features`
  parameters per layer, LoRA has r*(in+out), DoRA adds a magnitude vector on top)
  crossed with Fisher on/off. Reading the Fisher effect across all three capacities is
  what separates "Fisher regularises adaptation" from "Fisher compensates for too much
  adapter capacity".

WHY ONE MODULE INSTEAD OF FOUR SCRIPTS
  The four methods differ by exactly three booleans (freeze_base, reset_adapters,
  lambda_ewc>0) and by which layer class is used. Everything else - source
  pre-training, Fisher estimation, the fine-tuning loop, checkpoint selection,
  evaluation - MUST be identical or the comparison is meaningless.

  That is not hypothetical. On 2026-08-04 an audit found that `17_dora_cv.py`
  selected its checkpoint on the HELD-OUT test split while `12_lora.py`
  selected on the support split. DoRA was therefore tuned on test and LoRA was not,
  and the resulting "DoRA strictly outperformed Fisher-LoRA" claim was measuring the
  protocol difference, not the methods. A controlled re-run put that inflation at
  +1.47 accuracy points on average - larger than the ~0.5 point effect being claimed.

  Four separate files means four chances for that to happen again. One shared
  training function makes protocol drift structurally impossible.

WHAT WAS WRONG WITH "FISHER-LORA" BEFORE
  `12_lora.py` labels a method "FisherLoRA", but it calls finetune() with
  `freeze_base=True`, which sets `requires_grad=False` on every base weight. Its EWC
  target set is then built with a `p.requires_grad` filter, so the set comes out
  EMPTY and the penalty is mathematically 0.0. That method is standard LoRA wearing
  a Fisher label - as the script's own 2026-08-01 note admits.

  Fisher/EWC only means something when the protected parameters can actually move.
  So TRUE Fisher-LoRA here UNFREEZES the base weights and constrains them with the
  Fisher-weighted EWC penalty instead of hard-freezing them:

      L = CE(y, f(x)) + (lambda/2) * sum_i F_i * (theta_i - theta*_i)^2

  where F_i is the diagonal Fisher from the SOURCE task and theta* the source
  weights. Hard-freezing is the limit of this as lambda -> infinity; EWC is the soft,
  importance-weighted version, which is the whole point of the method. Fresh adapters
  are re-initialised on top to supply new capacity, and are NOT penalised - they exist
  precisely to change.

  To make the historical failure impossible to repeat silently, `finetune()` asserts
  that a requested EWC penalty is actually non-zero and logs its magnitude.

Usage (as a library):
    import peft_methods as pm
    src = pm.train_source(X_tr, y_tr, n_classes, device, method="dora", lora_r=16)
    fisher = pm.compute_fisher_diagonal(src, X_tr, y_tr, device)
    model = pm.finetune(src, "fisher_dora", X_ft, y_ft, fisher=fisher,
                        lambda_ewc=1000.0, device=device)
"""
import copy
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

log = logging.getLogger(__name__)

# The four methods, and the three switches that define each one.
#   freeze_base    : are the pretrained base weights held fixed?
#   ewc            : is a Fisher-weighted EWC penalty applied to the base weights?
#   layer          : which adapter layer class to build the MLP from
METHOD_SPECS = {
    "lora":          {"layer": "lora", "freeze_base": True,  "ewc": False},
    "unfrozen_lora": {"layer": "lora", "freeze_base": False, "ewc": False},
    "fisher_lora":   {"layer": "lora", "freeze_base": False, "ewc": True},
    "dora":          {"layer": "dora", "freeze_base": True,  "ewc": False},
    "unfrozen_dora": {"layer": "dora", "freeze_base": False, "ewc": False},
    "fisher_dora":   {"layer": "dora", "freeze_base": False, "ewc": True},
    # IA3 (2026-08-05): a rank-free adapter, included as the low-capacity end of the
    # sweep. Its Fisher variant is built the same way as the others so the grid
    # (adapter x base treatment) is complete and the Fisher effect can be read across
    # three very different adapter capacities.
    "ia3":           {"layer": "ia3",  "freeze_base": True,  "ewc": False},
    "unfrozen_ia3":  {"layer": "ia3",  "freeze_base": False, "ewc": False},
    "fisher_ia3":    {"layer": "ia3",  "freeze_base": False, "ewc": True},
    # ISOTROPIC CONTROL (2026-08-14). Identical to the fisher_* arm except that every
    # F_i is replaced by 1, so the base weights are anchored to theta* with a plain
    # quadratic penalty and no importance weighting. This is the only comparison that
    # separates "the Fisher weighting matters" from "any anchor would do", which the
    # paper had until now listed as future work.
    #
    # lambda is NOT comparable between the two arms. The Fisher entries average
    # ~2.8e-3, so lambda=1000 with Fisher has an effective strength of ~1.4, whereas
    # lambda=1000 with F=1 is ~360x stronger and would pin the base weights, making
    # the isotropic arm collapse into the frozen-base arm and the comparison
    # circular. Sweep lambda for these methods around the magnitude-matched value
    # (lambda_iso ~ lambda_fisher * mean(F)) instead of reusing 1000.
    "l2_lora":       {"layer": "lora", "freeze_base": False, "ewc": True, "iso": True},
    "l2_dora":       {"layer": "dora", "freeze_base": False, "ewc": True, "iso": True},
    "l2_ia3":        {"layer": "ia3",  "freeze_base": False, "ewc": True, "iso": True},
}
METHODS = list(METHOD_SPECS)

# The headline six: three adapters x {frozen base, Fisher-constrained base}.
CORE_METHODS = ["lora", "fisher_lora", "dora", "fisher_dora", "ia3", "fisher_ia3"]

# THE ABLATION THAT DECIDES WHAT "FISHER" IS WORTH (added 2026-08-05)
#   `fisher_lora` differs from `lora` in TWO ways at once: the base weights become
#   trainable AND an EWC penalty is applied. Attributing the whole gap to "Fisher" is
#   therefore unsound - part of it may be nothing more than having a trainable base.
#   `unfrozen_*` is that missing third arm: trainable base, NO penalty (the lambda -> 0
#   limit). Reading the three together separates the two effects:
#       lora  ->  unfrozen_lora   = the value of a trainable base
#       unfrozen_lora -> fisher_lora = the value of the Fisher penalty itself
#   If unfrozen_* matches fisher_*, the reported Fisher gain is capacity, not
#   regularisation. This is the first question a reviewer will ask.
ABLATION_METHODS = ["unfrozen_lora", "unfrozen_dora", "unfrozen_ia3"]


# ══════════════════════════════════════════════════════════════════════════════
# Adapter layers
# ══════════════════════════════════════════════════════════════════════════════
class LoRALinear(nn.Module):
    """
    Linear layer with a low-rank adapter (Hu et al. 2021).

        y = (W + (alpha/r) * A B) x + b

    A ~ N(0, 0.02) and B = 0, so the adapter contributes exactly nothing at
    initialisation and adaptation starts from the pretrained function.
    """

    def __init__(self, in_features, out_features, r=8, lora_alpha=16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.r, self.lora_alpha = r, lora_alpha
        self.scaling = lora_alpha / r
        self.lora_A = nn.Parameter(torch.zeros(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        return self.linear(x) + (x @ self.lora_A @ self.lora_B) * self.scaling

    def reset_adapters(self):
        """Re-initialise the adapter so target adaptation starts from a clean slate."""
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)

    def set_base_trainable(self, flag):
        self.linear.weight.requires_grad = flag
        self.linear.bias.requires_grad = flag


class DoRALinear(nn.Module):
    """
    Weight-Decomposed Low-Rank Adaptation (Liu et al. 2024).

        W' = m * (W + (alpha/r) * (A B)^T) / ||W + (alpha/r) * (A B)^T||

    The weight is split into a magnitude m and a unit-norm direction; LoRA adapts the
    direction while m is learned separately. That decoupling is DoRA's entire point
    over LoRA, which can only move the two together.

    NORM CONVENTION: the norm is taken over dim=1 and m has `out_features` entries.
    The paper writes the decomposition column-wise, which looks like dim=0, but that
    is a transpose-convention difference - PyTorch stores `weight` as (out, in).
    Verified against HuggingFace PEFT's `_get_weight_norm`, which also uses dim=1.

    IDENTITY AT INIT: B = 0 so W_adapted = W, and m = ||W|| gives
    m * (W / ||W||) = W exactly. Adaptation therefore starts from the pretrained
    function, as DoRA requires.
    """

    def __init__(self, in_features, out_features, r=8, lora_alpha=16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.r, self.lora_alpha = r, lora_alpha
        self.scaling = lora_alpha / r
        self.lora_A = nn.Parameter(torch.zeros(in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features))
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)
        with torch.no_grad():
            self.magnitude = nn.Parameter(self.linear.weight.data.norm(dim=1).clone())

    def forward(self, x):
        lora_delta = (self.lora_A @ self.lora_B).T            # (out, in)
        W_adapted = self.linear.weight + self.scaling * lora_delta
        W_dir = W_adapted / W_adapted.norm(dim=1, keepdim=True).clamp(min=1e-8)
        return F.linear(x, self.magnitude.unsqueeze(1) * W_dir, self.linear.bias)

    def reset_adapters(self):
        """
        Re-initialise A/B AND re-sync the magnitude to the current base weight norms.

        Re-syncing matters: after source pre-training the base weight has moved, so a
        magnitude left over from initialisation would no longer reconstruct it and the
        layer would not start adaptation at the pretrained function.
        """
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)
        with torch.no_grad():
            self.magnitude.copy_(self.linear.weight.data.norm(dim=1))

    def set_base_trainable(self, flag):
        self.linear.weight.requires_grad = flag
        self.linear.bias.requires_grad = flag


class IA3Linear(nn.Module):
    """
    Infused Adapter by Inhibiting and Amplifying Inner Activations (Liu et al. 2022).

        y = (W x + b) * l

    A single learned scaling vector `l` over the output features - no low-rank matrices
    at all. That makes it by far the cheapest of the three adapters: `out_features`
    parameters per layer against LoRA's r*(in+out). IA3 is included precisely because
    it is the weakest-capacity option, so it bounds how much of the PEFT gain is
    capacity and how much is having ANY trainable path into the frozen model.

    IDENTITY AT INIT: l = 1, so the layer starts as the pretrained function, matching
    the same requirement LoRA (B=0) and DoRA (m=||W||) satisfy.
    """

    def __init__(self, in_features, out_features, r=8, lora_alpha=16):
        # r / lora_alpha are accepted and ignored so AdapterMLP can build any layer
        # type from one call signature. IA3 has no rank.
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.ia3 = nn.Parameter(torch.ones(out_features))

    def forward(self, x):
        return self.linear(x) * self.ia3

    def reset_adapters(self):
        with torch.no_grad():
            self.ia3.fill_(1.0)

    def set_base_trainable(self, flag):
        self.linear.weight.requires_grad = flag
        self.linear.bias.requires_grad = flag


ADAPTER_CLASSES = (LoRALinear, DoRALinear, IA3Linear)
LAYER_CLASSES = {"lora": LoRALinear, "dora": DoRALinear, "ia3": IA3Linear}


class AdapterMLP(nn.Module):
    """
    LayerNorm + GELU MLP whose two Linear layers carry adapters.

    LayerNorm not BatchNorm, GELU not ReLU: BatchNorm's running statistics are
    estimated on source data and mismatch under distribution shift, and ReLU produced
    dead neurons here. Both were established in this project on 2026-06-21/22 and the
    corrected pair is used by every current script (DISC, OpenMatch SOCR). DACIA's
    `02_run_baselines_v4.py` CropMLP still uses the old BatchNorm+ReLU pair; it is
    deliberately NOT copied.
    """

    def __init__(self, input_dim, hidden_dim, n_classes, dropout=0.3, r=8, layer="lora"):
        super().__init__()
        # Dict lookup, not `LoRALinear if layer == "lora" else DoRALinear`: with the
        # two-way conditional, adding IA3 would have silently built DoRA layers for it.
        if layer not in LAYER_CLASSES:
            raise ValueError(f"unknown adapter layer '{layer}'; expected one of {list(LAYER_CLASSES)}")
        Layer = LAYER_CLASSES[layer]
        self.proj = Layer(input_dim, hidden_dim, r=r)
        self.ln = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = Layer(hidden_dim, n_classes, r=min(r, n_classes))

    def forward(self, x):
        return self.head(self.drop(self.act(self.ln(self.proj(x)))))

    def set_base_trainable(self, flag):
        self.proj.set_base_trainable(flag)
        self.head.set_base_trainable(flag)

    def reset_adapters(self):
        for m in self.modules():
            if isinstance(m, ADAPTER_CLASSES):
                m.reset_adapters()


# ══════════════════════════════════════════════════════════════════════════════
# Shared training pieces
# ══════════════════════════════════════════════════════════════════════════════
def make_loader(X, y, batch_size=128, shuffle=True):
    ds = TensorDataset(torch.tensor(np.asarray(X), dtype=torch.float32),
                       torch.tensor(np.asarray(y), dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_source(X_tr, y_tr, n_classes, device, method="lora", lora_r=8,
                 hidden_dim=256, epochs=100, patience=20, seed=42, silent=True,
                 class_weight=None, layer=None):
    """
    Phase 1 - train the full model on the SOURCE domain with everything unfrozen.

    This produces theta*, the reference point the Fisher penalty later anchors to.
    Selection is on a stratified split of the source data, by macro F1.

    Only the ADAPTER LAYER TYPE matters here - `freeze_base` and `ewc` describe the
    adaptation step, not this one, so every method sharing a layer shares one source
    model. Pass `layer=` directly to say so; `method=` is kept for callers that only
    have a method name. The caller used to pick a "proxy" method to stand in for the
    layer, which silently depended on METHOD_SPECS insertion order.

    `class_weight="balanced"` applies inverse-frequency weights to the CE loss. This
    matters on Rabi, where Wheat is 56.8% of the data: under unweighted CE the cheapest
    way for the source model to lower its loss is to ride the majority prior, and the
    measured 0-shot macro F1 of 0.22-0.25 across 10 classes says it partly does. A
    source model that is really a prior predictor makes the whole "adaptation destroys
    source knowledge" comparison hard to interpret - there is little knowledge to
    destroy. DACIA's 8 classes are far more even, so the flag matters much less there.
    Default None keeps the pre-2026-08-05 behaviour.
    """
    torch.manual_seed(seed)
    if layer is None:
        layer = METHOD_SPECS[method]["layer"]
    X_a, X_v, y_a, y_v = train_test_split(
        X_tr, y_tr, test_size=0.2, random_state=seed, stratify=y_tr)

    model = AdapterMLP(X_tr.shape[1], hidden_dim, n_classes, r=lora_r, layer=layer).to(device)
    model.set_base_trainable(True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    w_t = None
    if class_weight == "balanced":
        from sklearn.utils.class_weight import compute_class_weight
        present = np.unique(y_a)
        w = np.zeros(n_classes, dtype=np.float32)
        # Classes absent from this split get weight 0 rather than inf.
        w[present] = compute_class_weight("balanced", classes=present, y=y_a).astype(np.float32)
        w_t = torch.tensor(w, dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w_t)
    tr_ld, va_ld = make_loader(X_a, y_a), make_loader(X_v, y_v, shuffle=False)

    best_f1, best_state, no_imp = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for Xb, yb in tr_ld:
            opt.zero_grad()
            crit(model(Xb.to(device)), yb.to(device)).backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(Xb.to(device)).argmax(1) for Xb, _ in va_ld]).cpu().numpy()
        f1 = f1_score(y_v, pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, no_imp = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    if not silent:
        log.info(f"    [source/{method}] best val macro-F1 {best_f1:.4f}")
    return model


def compute_fisher_diagonal(model, X, y, device, n_samples=500, seed=42):
    """
    Diagonal empirical Fisher: F_i = E[ (d log p(y|x) / d theta_i)^2 ].

    This is the standard EWC estimator (Kirkpatrick et al. 2017) and is what the
    penalty below expects. Note a stricter alternative exists - the gradient VARIANCE
    E[g^2] - (E[g])^2 - which some recent work argues is the correct importance
    measure; we keep the classical form so the method matches the EWC literature it
    claims to implement.

    Computed with everything trainable, so the base weights (which is what
    fisher_lora / fisher_dora actually protect) are present in the returned dict.
    """
    model.eval().to(model_device(model))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_samples, len(X)), replace=False)
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}

    total = 0
    for Xb, yb in make_loader(X[idx], y[idx], batch_size=64, shuffle=False):
        Xb, yb = Xb.to(device), yb.to(device)
        logp = F.log_softmax(model(Xb), dim=1).gather(1, yb.unsqueeze(1)).squeeze(1)
        for ll in logp:
            model.zero_grad()
            ll.backward(retain_graph=True)
            for n, p in model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.detach().pow(2)
            total += 1
    for n in fisher:
        fisher[n] /= max(total, 1)
    model.zero_grad()
    return fisher


def model_device(model):
    return next(model.parameters()).device


def finetune(source_model, method, X_ft, y_ft, device, fisher=None, lambda_ewc=0.0,
             epochs=50, lr=5e-4, seed=42, silent=True, select_frac=0.0,
             adapt_steps=None):
    """
    Phase 2 - adapt a copy of the source model to the target domain.

    MODEL SELECTION IS ON THE SUPPORT SET, NEVER ON THE EVALUATION SPLIT.
    The caller passes only (X_ft, y_ft); there is deliberately no `X_eval` parameter,
    because the previous signature had one and every call site passed the held-out
    test split into it, producing best-of-N-epochs-on-test. Removing the parameter
    makes that error unrepresentable rather than merely discouraged.
    `select_frac > 0` carves an inner validation split out of the support set; with
    the default 0 the final epoch is used, which is honest and avoids overfitting
    checkpoint choice to 160 samples.

    CONSTANT OPTIMISATION BUDGET (`adapt_steps`, added 2026-08-05)
      Training for a fixed number of EPOCHS makes the number of gradient updates scale
      with the support-set size: batch_size = min(32, n), so 1-shot x 10 classes = 10
      rows = 1 step/epoch = 50 steps, while 20-shot = 200 rows = 7 steps/epoch = 350
      steps. "More shots" therefore silently also meant "7x more drift away from the
      source model", and the two effects cannot be separated in the results.

      That confound is not academic - it is the best explanation of the Rabi collapse.
      Accuracy there falls monotonically with shots (58.2 -> 33.9), and so do macro F1
      and kappa. A pure prior mismatch from balanced support sampling would RAISE macro
      F1 while lowering accuracy; both falling means source knowledge is being
      destroyed, which is what an unbounded, shot-scaled step count does.

      With `adapt_steps=N` every shot count gets exactly N updates and the shot curve
      measures the value of DATA rather than the amount of adaptation. `None` keeps the
      old epoch-based behaviour so pre-2026-08-05 runs remain reproducible.

    Returns the adapted model.
    """
    spec = METHOD_SPECS[method]
    torch.manual_seed(seed)
    model = copy.deepcopy(source_model).to(device)

    # Base weights: frozen for plain LoRA/DoRA, trainable (but EWC-constrained) for
    # the Fisher variants. This is applied unconditionally and BEFORE the adapter
    # reset, so the two settings can never accidentally become entangled - in
    # 17_dora_cv.py the reset was nested inside `if freeze_base:` and was silently
    # skipped whenever the base was left trainable.
    model.set_base_trainable(not spec["freeze_base"])
    model.reset_adapters()

    # theta* - the source-domain reference the EWC penalty pulls back toward.
    ref = {n: p.detach().clone() for n, p in model.named_parameters()}

    # EWC applies ONLY to base weights. Adapters exist to change and must not be
    # anchored; LayerNorm must track the new domain's statistics.
    ewc_names = set()
    if spec["ewc"]:
        # Guard the INPUTS first. Checking only `if fisher is not None and
        # lambda_ewc > 0` (the pre-2026-08-05 form) meant a caller that forgot either
        # argument silently got plain LoRA/DoRA with an unfrozen base, reported under
        # a Fisher label -- the exact 2026-08-01 failure re-entering through the door
        # the guard was written to close.
        if fisher is None:
            raise RuntimeError(
                f"method='{method}' is a Fisher method but fisher=None was passed, so "
                "the penalty would be exactly 0.0 and this would silently reduce to "
                "plain LoRA/DoRA. Pass the dict from compute_fisher_diagonal()."
            )
        if lambda_ewc <= 0:
            raise RuntimeError(
                f"method='{method}' is a Fisher method but lambda_ewc={lambda_ewc}, so "
                "the penalty would be exactly 0.0 and this would silently reduce to "
                "plain LoRA/DoRA."
            )
        # Isotropic control: same anchor, no importance weighting. Substituting the
        # Fisher with ones HERE, after the guards and before the target set is built,
        # means the l2_* methods travel every line of the fisher_* path and differ in
        # exactly one number per parameter. A separate code path would not have that
        # guarantee.
        if spec.get("iso"):
            fisher = {n: torch.ones_like(v) for n, v in fisher.items()}
        ewc_names = {
            n for n, p in model.named_parameters()
            if p.requires_grad and n in fisher
            and "lora" not in n.lower() and "magnitude" not in n.lower()
            and "ia3" not in n.lower()
            and not n.startswith("ln.")
        }
        # A silently EMPTY target set gives penalty 0.0 while still being reported as
        # "Fisher". Fail loudly instead.
        if not ewc_names:
            raise RuntimeError(
                f"method='{method}' requested EWC (lambda={lambda_ewc}) but the target "
                "set is EMPTY, so the penalty would be exactly 0.0 and this would "
                "silently reduce to plain LoRA/DoRA. Base weights must be trainable "
                "and present in the Fisher dict."
            )

    if select_frac > 0 and len(X_ft) > 20:
        X_a, X_s, y_a, y_s = train_test_split(
            X_ft, y_ft, test_size=select_frac, random_state=seed, stratify=y_ft)
    else:
        X_a, y_a, X_s, y_s = X_ft, y_ft, None, None

    tr_ld = make_loader(X_a, y_a, batch_size=min(32, max(2, len(X_a))))
    steps_per_epoch = max(1, len(tr_ld))

    # Total gradient updates. Under `adapt_steps` this is a constant, so a 1-shot and a
    # 20-shot run adapt equally hard; otherwise it is epochs * steps_per_epoch, i.e. the
    # legacy behaviour where the budget grows with the support set.
    if adapt_steps is not None:
        total_steps = int(adapt_steps)
        n_epochs = int(np.ceil(total_steps / steps_per_epoch))
    else:
        n_epochs = epochs
        total_steps = epochs * steps_per_epoch

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-5)
    # Under a constant step budget, anneal over STEPS: the epoch count then varies with
    # the support size, so an epoch-indexed schedule would hand different shot counts
    # different learning-rate trajectories - reintroducing the confound the step budget
    # exists to remove.
    # Under the legacy budget, keep annealing per EPOCH. Per-step annealing agrees with
    # per-epoch only AT epoch boundaries and decays continuously in between, so
    # switching it unconditionally would have changed every legacy number slightly while
    # this docstring claimed exact reproduction.
    step_wise_lr = adapt_steps is not None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(total_steps if step_wise_lr else n_epochs, 1))
    crit = nn.CrossEntropyLoss()

    best_f1, best_state, ewc_seen = -1.0, None, []
    steps_done = 0

    for ep in range(1, n_epochs + 1):
        model.train()
        for Xb, yb in tr_ld:
            if steps_done >= total_steps:
                break
            Xb, yb = Xb.to(device), yb.to(device)
            loss = crit(model(Xb), yb)
            if ewc_names:
                pen = torch.zeros((), device=device)
                for n, p in model.named_parameters():
                    if n in ewc_names:
                        pen = pen + (fisher[n].to(device) * (p - ref[n].to(device)).pow(2)).sum()
                ewc_seen.append(float(pen.detach()))
                loss = loss + (lambda_ewc / 2.0) * pen
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step_wise_lr:
                sched.step()
            steps_done += 1
        if not step_wise_lr:
            sched.step()

        if X_s is not None:
            model.eval()
            with torch.no_grad():
                pred = model(torch.tensor(X_s, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
            f1 = f1_score(y_s, pred, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if steps_done >= total_steps:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    if not silent:
        log.info(f"    [{method}] {steps_done} gradient steps "
                 f"({steps_per_epoch}/epoch over {len(X_a)} support rows)")

    if ewc_names and not silent:
        log.info(f"    [{method}] mean EWC penalty {np.mean(ewc_seen):.6g} "
                 f"over {len(ewc_names)} base tensors (non-zero confirms real Fisher)")
    if ewc_names and ewc_seen and np.mean(ewc_seen) == 0.0:
        log.warning(f"    [{method}] EWC penalty is exactly 0.0 -- this is NOT Fisher.")
    return model


@torch.no_grad()
def evaluate(model, X, y, device):
    """Accuracy / macro-F1 / kappa on a held-out split. Called ONCE per fold."""
    from sklearn.metrics import cohen_kappa_score
    model.eval()
    pred = torch.cat([model(Xb.to(device)).argmax(1)
                      for Xb, _ in make_loader(X, y, 256, shuffle=False)]).cpu().numpy()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y, pred)),
    }
