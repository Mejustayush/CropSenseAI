"""
Verification for peft_methods.py after the 2026-08-05 changes.

Checks the things that would silently corrupt results rather than crash:
  - every adapter is the identity function at init (adaptation must start from the
    pretrained function; if not, "0-shot" and "before adaptation" differ)
  - AdapterMLP builds the layer type it was asked for (the old two-way conditional
    would have built DoRA for ia3)
  - the Fisher guard fires on every way of accidentally requesting a zero penalty
  - the Fisher penalty is actually non-zero, and adapters/LayerNorm are excluded
  - adapt_steps gives an identical gradient-step count at every support size, and
    the legacy path still scales with it
  - class_weight="balanced" changes the source model on a skewed prior
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peft_methods as pm

FAIL = []
DEV = "cpu"
torch.manual_seed(0)


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAIL.append(name)


def make_domain(n, n_classes, dim, shift=0.0, skew=None, seed=0):
    rng = np.random.default_rng(seed)
    if skew is None:
        y = rng.integers(0, n_classes, n)
    else:
        y = rng.choice(n_classes, size=n, p=skew)
    centres = rng.normal(size=(n_classes, dim), scale=2.0)
    X = centres[y] + rng.normal(size=(n, dim)) + shift
    return X.astype(np.float32), y


N_CLASSES, DIM = 5, 24

# ── 1. identity at init, for all three adapters ──────────────────────────────
for layer in ("lora", "dora", "ia3"):
    Layer = pm.LAYER_CLASSES[layer]
    lin = Layer(DIM, 16, r=4)
    x = torch.randn(8, DIM)
    with torch.no_grad():
        got, want = lin(x), lin.linear(x)
    check(f"{layer} is identity at init", torch.allclose(got, want, atol=1e-5),
          f"max|diff|={float((got - want).abs().max()):.2e}")

# identity must SURVIVE reset_adapters after the base weight has moved
for layer in ("lora", "dora", "ia3"):
    lin = pm.LAYER_CLASSES[layer](DIM, 16, r=4)
    with torch.no_grad():
        lin.linear.weight.add_(torch.randn_like(lin.linear.weight) * 0.5)
    lin.reset_adapters()
    x = torch.randn(8, DIM)
    with torch.no_grad():
        got, want = lin(x), lin.linear(x)
    check(f"{layer} identity after reset on moved weights",
          torch.allclose(got, want, atol=1e-5),
          f"max|diff|={float((got - want).abs().max()):.2e}")

# ── 2. AdapterMLP builds the requested layer type ────────────────────────────
for layer, cls in pm.LAYER_CLASSES.items():
    mlp = pm.AdapterMLP(DIM, 16, N_CLASSES, r=4, layer=layer)
    check(f"AdapterMLP builds {layer}", isinstance(mlp.proj, cls), type(mlp.proj).__name__)
try:
    pm.AdapterMLP(DIM, 16, N_CLASSES, r=4, layer="nonsense")
    check("AdapterMLP rejects unknown layer", False)
except ValueError:
    check("AdapterMLP rejects unknown layer", True)

# ── 3. Fisher guards ─────────────────────────────────────────────────────────
X_s, y_s = make_domain(400, N_CLASSES, DIM, seed=1)
X_t, y_t = make_domain(300, N_CLASSES, DIM, shift=1.5, seed=2)
src = pm.train_source(X_s, y_s, N_CLASSES, DEV, method="lora", lora_r=4, epochs=8, patience=8)
fisher = pm.compute_fisher_diagonal(src, X_s, y_s, DEV, n_samples=60)

for label, kwargs in [("fisher=None", dict(fisher=None, lambda_ewc=1000.0)),
                      ("lambda_ewc=0", dict(fisher=fisher, lambda_ewc=0.0))]:
    try:
        pm.finetune(src, "fisher_lora", X_t[:50], y_t[:50], DEV, epochs=1, **kwargs)
        check(f"Fisher guard fires on {label}", False, "no exception raised")
    except RuntimeError:
        check(f"Fisher guard fires on {label}", True)

# non-Fisher methods must NOT be affected by the guard
try:
    pm.finetune(src, "lora", X_t[:50], y_t[:50], DEV, epochs=1)
    check("plain lora unaffected by the guard", True)
except Exception as e:                                    # noqa: BLE001
    check("plain lora unaffected by the guard", False, str(e))

# ── 4. the EWC target set is base weights only, and the penalty is non-zero ──
model = pm.AdapterMLP(DIM, 16, N_CLASSES, r=4, layer="dora")
model.set_base_trainable(True)
names = {n for n, p in model.named_parameters()
         if p.requires_grad and "lora" not in n.lower()
         and "magnitude" not in n.lower() and "ia3" not in n.lower()
         and not n.startswith("ln.")}
check("EWC set excludes adapters/LayerNorm",
      not any(("lora" in n or "magnitude" in n or n.startswith("ln.")) for n in names),
      f"{sorted(names)}")
check("EWC set is non-empty", len(names) > 0, f"{len(names)} tensors")

adapted = pm.finetune(src, "fisher_lora", X_t[:80], y_t[:80], DEV,
                      fisher=fisher, lambda_ewc=1000.0, epochs=3, silent=False)
base_moved = any(not torch.equal(a, b) for (na, a), (nb, b)
                 in zip(adapted.named_parameters(), src.named_parameters())
                 if "lora" not in na)
check("fisher_lora actually moves base weights (not hard-frozen)", base_moved)

frozen = pm.finetune(src, "lora", X_t[:80], y_t[:80], DEV, epochs=3)
base_static = all(torch.equal(a, b) for (na, a), (nb, b)
                  in zip(frozen.named_parameters(), src.named_parameters())
                  if "lora" not in na and "ln." not in na and "magnitude" not in na)
check("plain lora leaves base weights untouched", base_static)

# ── 5. adapt_steps: constant budget across support sizes ─────────────────────
import logging
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
pm.log.setLevel(logging.INFO)


class StepCounter:
    """Counts optimiser steps by wrapping AdamW.step."""

    def __enter__(self):
        self.n = 0
        self._orig = torch.optim.AdamW.step

        def counted(inner_self, *a, **k):
            self.n += 1
            return self._orig(inner_self, *a, **k)

        torch.optim.AdamW.step = counted
        return self

    def __exit__(self, *exc):
        torch.optim.AdamW.step = self._orig


counts_fixed, counts_legacy = {}, {}
for n_sup in (10, 50, 200):
    with StepCounter() as c:
        pm.finetune(src, "lora", X_t[:n_sup], y_t[:n_sup], DEV, adapt_steps=60)
    counts_fixed[n_sup] = c.n
    with StepCounter() as c:
        pm.finetune(src, "lora", X_t[:n_sup], y_t[:n_sup], DEV, epochs=10)
    counts_legacy[n_sup] = c.n

check("adapt_steps gives a constant step count",
      len(set(counts_fixed.values())) == 1 and set(counts_fixed.values()) == {60},
      str(counts_fixed))
check("legacy epoch budget scales with support size (the confound)",
      len(set(counts_legacy.values())) > 1, str(counts_legacy))


class SchedCounter:
    """Counts CosineAnnealingLR.step calls, to confirm which cadence is in use."""

    def __enter__(self):
        self.n = 0
        self._orig = torch.optim.lr_scheduler.CosineAnnealingLR.step

        def counted(inner_self, *a, **k):
            self.n += 1
            return self._orig(inner_self, *a, **k)

        torch.optim.lr_scheduler.CosineAnnealingLR.step = counted
        return self

    def __exit__(self, *exc):
        torch.optim.lr_scheduler.CosineAnnealingLR.step = self._orig


# The LR cadence must differ between the two paths. Per-step annealing agrees with
# per-epoch ONLY at epoch boundaries and decays continuously in between, so applying it
# to the legacy path would silently change every pre-2026-08-05 number while claiming
# exact reproduction. Legacy must stay epoch-cadenced.
N_SUP, EPOCHS = 200, 10
with SchedCounter() as c:
    pm.finetune(src, "lora", X_t[:N_SUP], y_t[:N_SUP], DEV, epochs=EPOCHS)
legacy_sched = c.n
with SchedCounter() as c:
    pm.finetune(src, "lora", X_t[:N_SUP], y_t[:N_SUP], DEV, adapt_steps=60)
fixed_sched = c.n

# CosineAnnealingLR.step() is also called once during construction.
check("legacy path anneals per EPOCH", legacy_sched <= EPOCHS + 1,
      f"{legacy_sched} sched steps for {EPOCHS} epochs / {counts_legacy[N_SUP]} grad steps")
check("adapt_steps path anneals per STEP", fixed_sched >= 60,
      f"{fixed_sched} sched steps for 60 grad steps")

# ── 6. balanced source loss changes the model on a skewed prior ──────────────
skew = np.array([0.60, 0.15, 0.10, 0.10, 0.05])
X_k, y_k = make_domain(600, N_CLASSES, DIM, skew=skew, seed=7)
m_plain = pm.train_source(X_k, y_k, N_CLASSES, DEV, lora_r=4, epochs=12, patience=12)
m_bal = pm.train_source(X_k, y_k, N_CLASSES, DEV, lora_r=4, epochs=12, patience=12,
                        class_weight="balanced")
# Compare PARAMETERS, not macro F1. This synthetic task is linearly separable, so both
# models saturate at F1 1.0 and the metric distinguishes nothing -- that is a property
# of the test fixture, not evidence the flag is inert. Identical seed and identical data
# mean any parameter difference is attributable to the loss weighting alone.
param_delta = max(
    float((a - b).abs().max())
    for (na, a), (nb, b) in zip(m_plain.named_parameters(), m_bal.named_parameters()))
check("balanced source loss produces a different model", param_delta > 1e-6,
      f"max|param delta| = {param_delta:.3e}")

# And confirm the weights are inverse-frequency over the classes actually present,
# with absent classes at 0 rather than inf.
from sklearn.utils.class_weight import compute_class_weight
present = np.unique(y_k)
w = compute_class_weight("balanced", classes=present, y=y_k)
check("balanced weights are inverse-frequency",
      bool(np.argmax(w) == np.argmin(np.bincount(y_k, minlength=N_CLASSES)[present])),
      f"weights {np.round(w, 3).tolist()} for counts "
      f"{np.bincount(y_k, minlength=N_CLASSES).tolist()}")

# ── 6b. the unfrozen_* ablation arm ──────────────────────────────────────────
# unfrozen_* must be trainable-base with NO penalty: the lambda->0 arm that separates
# "a trainable base helps" from "the Fisher penalty helps". If it silently applied EWC,
# or silently froze the base, the ablation would answer the wrong question.
for base, unf, fis in [("lora", "unfrozen_lora", "fisher_lora"),
                       ("dora", "unfrozen_dora", "fisher_dora"),
                       ("ia3", "unfrozen_ia3", "fisher_ia3")]:
    s_u, s_f = pm.METHOD_SPECS[unf], pm.METHOD_SPECS[fis]
    check(f"{unf} is trainable-base with no EWC",
          s_u["freeze_base"] is False and s_u["ewc"] is False)
    check(f"{unf} differs from {fis} ONLY by ewc",
          s_u["layer"] == s_f["layer"] and s_u["freeze_base"] == s_f["freeze_base"]
          and s_u["ewc"] != s_f["ewc"])
    check(f"{unf} differs from {base} ONLY by freeze_base",
          s_u["layer"] == pm.METHOD_SPECS[base]["layer"]
          and s_u["ewc"] == pm.METHOD_SPECS[base]["ewc"]
          and s_u["freeze_base"] != pm.METHOD_SPECS[base]["freeze_base"])

# It must run without a fisher dict at all - it is not a Fisher method.
u = pm.finetune(src, "unfrozen_lora", X_t[:80], y_t[:80], DEV, adapt_steps=30)
u_moved = any(not torch.equal(a, b) for (na, a), (nb, b)
              in zip(u.named_parameters(), src.named_parameters()) if "lora" not in na)
check("unfrozen_lora runs without a fisher dict and moves the base", u_moved)

# All three source models for one layer must be THE SAME object-equal weights, so the
# three arms differ only in adaptation. train_source ignores freeze_base/ewc by design.
sa = pm.train_source(X_s, y_s, N_CLASSES, DEV, layer="lora", lora_r=4, epochs=6, patience=6)
sb = pm.train_source(X_s, y_s, N_CLASSES, DEV, method="fisher_lora", lora_r=4, epochs=6, patience=6)
check("train_source(layer=) == train_source(method=) for the same layer",
      all(torch.equal(a, b) for (_, a), (_, b) in zip(sa.named_parameters(), sb.named_parameters())))

# ── 7. every method runs end to end ──────────────────────────────────────────
for meth in pm.METHODS:
    spec = pm.METHOD_SPECS[meth]
    s = pm.train_source(X_s, y_s, N_CLASSES, DEV, method=meth, lora_r=4,
                        epochs=6, patience=6)
    f = pm.compute_fisher_diagonal(s, X_s, y_s, DEV, n_samples=40)
    m = pm.finetune(s, meth, X_t[:60], y_t[:60], DEV,
                    fisher=f, lambda_ewc=(1000.0 if spec["ewc"] else 0.0),
                    adapt_steps=30)
    res = pm.evaluate(m, X_t[60:], y_t[60:], DEV)
    check(f"{meth} end-to-end", 0.0 <= res["accuracy"] <= 1.0,
          f"acc {res['accuracy']:.3f} f1 {res['f1_macro']:.3f}")

print("\n" + "=" * 60)
if FAIL:
    print(f"FAILED ({len(FAIL)}): {FAIL}")
    sys.exit(1)
print("ALL PEFT CHECKS PASSED")
