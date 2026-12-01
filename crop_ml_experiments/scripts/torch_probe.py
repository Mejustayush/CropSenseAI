#!/usr/bin/env python3
"""
torch_probe.py
--------------
A class-weighted torch MLP with a scikit-learn interface, usable as a drop-in probe
anywhere `LogisticRegression` / `MLPClassifier` is used.

WHY THIS EXISTS
  `18_ensemble_fusion_cv.py` probed frozen embeddings with sklearn's `MLPClassifier`,
  which has **no `class_weight` parameter**. On Rabi that is a serious handicap: Wheat
  is 56.8% of the data, so the cheapest way for the network to lower its loss is to
  predict Wheat. Measured on agrifm, blocked spatial CV:

      MLPClassifier (unweighted)      acc 59.94%   balanced acc 20.32%
      LogReg  class_weight=balanced   acc 38.83%   balanced acc 38.19%

  Balanced accuracy nearly doubles once classes are weighted, which says the
  embeddings carry far more class-discriminative signal than raw accuracy suggests -
  the probe was throwing it away, not the features.

  DACIA's own baseline (`02_run_baselines_v4.py`) already does this correctly, with a
  torch `CropMLP` trained under
  `nn.CrossEntropyLoss(weight=compute_class_weight("balanced", ...))`. So the ensemble
  script was using a *weaker* probe than the baseline it is compared against. This
  module closes that gap.

ARCHITECTURE NOTE - deliberately NOT a copy of DACIA's CropMLP
  DACIA's CropMLP uses `BatchNorm1d` + `ReLU`. Both were later found harmful in this
  project and replaced everywhere else (see docs/daily_changes.md, 2026-06-21/22):
    - BatchNorm stores running statistics from training data; under distribution shift
      those stale statistics cause a normalisation mismatch at eval time. LayerNorm
      normalises per sample and behaves identically in train and eval.
    - ReLU zeroes all negative activations, producing dead neurons and vanishing
      gradients. GELU keeps a smooth non-zero response.
  So this probe takes DACIA's *class weighting* and the project's *corrected*
  architecture, rather than reproducing a known-bad combination for consistency's sake.

Usage:
    from torch_probe import WeightedMLPProbe
    clf = WeightedMLPProbe(n_classes=10, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)     # (n, n_classes), column j == class j
"""
import logging

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

log = logging.getLogger(__name__)


class WeightedMLPProbe(ClassifierMixin, BaseEstimator):
    """
    LayerNorm + GELU MLP trained with class-weighted cross-entropy, exposing the
    scikit-learn surface the CV code relies on: `fit`, `predict`, `predict_proba`
    and a `classes_` attribute.

    `classes_` matters: `_full_proba()` in 18_ensemble_fusion_cv.py scatters
    predict_proba into the full class space using it, so a fold missing a rare class
    still produces correctly-labelled columns.

    WHY IT SUBCLASSES BaseEstimator / ClassifierMixin (2026-08-05)
      Duck-typing `fit`/`predict`/`predict_proba` is enough for a plain
      `clf.fit(...)` call, but NOT for any sklearn meta-estimator. Anything that
      wraps an estimator (`CalibratedClassifierCV`, `GridSearchCV`, bagging, ...)
      first calls `sklearn.base.clone()`, which needs `get_params`/`set_params`, and
      `is_classifier()`, which needs the classifier tag. Without these,
      `CalibratedClassifierCV(WeightedMLPProbe(...))` fails with
      "Cannot clone object ... does not seem to be a scikit-learn estimator" -- which
      is exactly what silently disabled CalibratedTopK under `--probe torchmlp`.

      `get_params` is introspected from `__init__`'s signature, so every argument must
      be stored under its own name and left UNMODIFIED (no `int()` coercion here --
      `clone` verifies the round-trip is identity). Coercion happens in `fit`/`_build`.

      BASE ORDER MATTERS: `ClassifierMixin` must come BEFORE `BaseEstimator`. Tags are
      resolved by walking the MRO, and `BaseEstimator.__sklearn_tags__` returns the
      default `estimator_type=None` without ever reaching the mixin, so the reversed
      order makes `is_classifier()` return False. That is not cosmetic - sklearn then
      calls `check_cv(..., classifier=False)` and calibrates over plain KFold instead
      of StratifiedKFold, which on this dataset can leave a rare class out of a
      calibration fold entirely.

    Args:
        n_classes:     size of the FULL label space (not just classes seen in this fold)
        hidden_dim:    width of the hidden layer
        dropout:       dropout probability
        lr, weight_decay, epochs, batch_size, patience: standard training settings
        class_weight:  "balanced" (inverse-frequency) or None
        random_state:  seed for reproducibility
        device:        "cuda" / "cpu" / None to auto-detect
    """

    def __init__(self, n_classes, hidden_dim=256, dropout=0.3, lr=1e-3,
                 weight_decay=1e-4, epochs=100, batch_size=128, patience=15,
                 class_weight="balanced", random_state=42, device=None,
                 val_fraction=0.1, verbose=False):
        # Stored verbatim -- see the cloning note in the class docstring.
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.class_weight = class_weight
        self.random_state = random_state
        self.device = device
        self.val_fraction = val_fraction
        self.verbose = verbose
        # NOTE: no `classes_` / `_model` are set here on purpose. Attributes ending in
        # an underscore are sklearn's "this object is fitted" signal, and setting them
        # in __init__ makes check_is_fitted() pass on an untrained estimator.

    # ── model definition ────────────────────────────────────────────────────────
    def _build(self, input_dim):
        """LayerNorm + GELU MLP. See the architecture note in the module docstring."""
        import torch.nn as nn
        return nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),      # not BatchNorm - see module docstring
            nn.GELU(),                          # not ReLU - see module docstring
            nn.Dropout(p=self.dropout),
            nn.Linear(self.hidden_dim, int(self.n_classes)),
        )

    def fit(self, X, y):
        """
        Train with class-weighted cross-entropy, selecting the checkpoint with the best
        validation MACRO F1 rather than accuracy.

        Macro F1 is the right selection criterion here precisely because accuracy is the
        metric the imbalance corrupts: a Wheat-only predictor scores 56.8% accuracy and
        7.3% macro F1, so selecting on accuracy would reward the collapse this probe
        exists to prevent.
        """
        import torch
        import torch.nn as nn
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import f1_score
        from sklearn.utils.class_weight import compute_class_weight

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64)

        n_cls = int(self.n_classes)

        # Full label space, so predict_proba always returns n_classes columns and the
        # caller's column->class mapping stays valid even when a fold lacks a class.
        self.classes_ = np.arange(n_cls)

        # Inverse-frequency weights over the classes PRESENT in this split; absent
        # classes get weight 0 so they contribute nothing rather than producing inf.
        weights = np.zeros(n_cls, dtype=np.float32)
        if self.class_weight == "balanced":
            present = np.unique(y)
            w = compute_class_weight("balanced", classes=present, y=y)
            weights[present] = w.astype(np.float32)
        else:
            weights[:] = 1.0
        w_t = torch.tensor(weights, dtype=torch.float32, device=dev)

        # Stratified validation split for early stopping. Falls back to unstratified
        # when some class has a single member, which stratify cannot handle.
        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=self.val_fraction,
                random_state=self.random_state, stratify=y)
        except ValueError:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=self.val_fraction, random_state=self.random_state)

        model = self._build(X.shape[1]).to(dev)
        crit = nn.CrossEntropyLoss(weight=w_t)
        optim = torch.optim.AdamW(model.parameters(), lr=self.lr,
                                  weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=self.epochs)

        Xtr_t = torch.tensor(X_tr, device=dev)
        ytr_t = torch.tensor(y_tr, device=dev)
        Xva_t = torch.tensor(X_val, device=dev)

        n = len(Xtr_t)
        best_f1, best_state, no_imp = -1.0, None, 0

        for ep in range(1, self.epochs + 1):
            model.train()
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                # LayerNorm handles a batch of 1 fine, but skip it anyway so the
                # last ragged batch cannot destabilise the gradient estimate.
                if len(idx) < 2:
                    continue
                optim.zero_grad()
                crit(model(Xtr_t[idx]), ytr_t[idx]).backward()
                optim.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                val_pred = model(Xva_t).argmax(1).cpu().numpy()
            val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= self.patience:
                    if self.verbose:
                        log.info(f"    [WeightedMLP] early stop at epoch {ep}, best macro F1 {best_f1:.4f}")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        self._model = model
        self._device = dev
        return self

    def predict_proba(self, X):
        """Softmax probabilities, shape (n_samples, n_classes), column j == class j."""
        import torch
        if getattr(self, "_model", None) is None:
            raise RuntimeError("WeightedMLPProbe.predict_proba called before fit().")
        model, dev = self._model, self._device
        model.eval()
        X = np.asarray(X, dtype=np.float32)
        out = []
        with torch.no_grad():
            # Chunked so a large test fold cannot exhaust GPU memory.
            for i in range(0, len(X), 4096):
                xb = torch.tensor(X[i:i + 4096], device=dev)
                out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)

    def predict(self, X):
        """Hard class predictions."""
        return np.argmax(self.predict_proba(X), axis=1)
