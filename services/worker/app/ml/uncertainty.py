"""Per-prediction uncertainty and reliability score (FR-10, KD-05).

For a correction model M (e.g. ``twin_gbm``) and a run, we estimate how far M's
predicted distribution will be from the real one: the *expected error*
E[TVD(prediction, reference)], plus an *upper bound* that holds for a chosen share of
runs (default 90%).

How it is trained, so that it is honest on devices it has never seen:

1. **Out-of-fold errors.** The training runs are split by device into inner folds; M
   is fitted on the other devices and predicts the held-out ones. Their real errors
   are the training targets, so the uncertainty model sees errors as they look on an
   unseen device, not the (smaller) in-sample errors.
2. **Error model.** A gradient-boosted regressor with a gamma loss (positive target,
   log link: predicts a mean) maps run features plus "disagreement" features (how
   far the prediction moved from its starting point, the analytic fix and the twin)
   to the expected error.
3. **Conformal upper bound.** The error model is cross-fitted over the same inner
   folds, giving scores ``s = true / expected`` on runs it did not train on. The
   ``ceil((n+1)(1-alpha))/n`` quantile of ``s`` scales the expected error into an
   upper bound with ~(1-alpha) coverage (split-conformal, normalised scores).
   Coverage holds if test devices are exchangeable with the training devices; under
   a misspecified family it may drop, which the evaluation reports.
4. **Device-level bound.** The bound above holds on average over runs, not for every
   device: a device whose hidden errors are unusual can be badly under-covered. The
   device bound takes each calibration device's own (1-alpha) score quantile and then
   the ``ceil((G+1)(1-beta))/G`` quantile of those over the G devices. A new device
   exchangeable with them then gets at least (1-alpha) coverage *within the device*
   with probability ~(1-beta). It is wider; with few devices it is the worst device's.

``reliability`` is a 0-1 score for the user: 1 at the shot-noise floor, falling as
the expected error grows (``floor / expected``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from app.ml.features import RUN_FEATURES, RunView
from quant_core.distributions import Distribution
from quant_core.metrics import tvd

DISAGREEMENT_FEATURES = [
    "d_pred_start",     # TVD(prediction, starting point the model corrected, e.g. twin)
    "d_pred_fix",       # TVD(prediction, analytic readout fix)
    "d_start_fix",      # TVD(starting point, analytic readout fix)
    "floor_pred",       # expected shot-noise TVD if the prediction were exact
    "entropy_pred",     # bits
    "support_pred",     # log2 of outcomes with p > 1e-3
]
FEATURE_NAMES = list(RUN_FEATURES) + DISAGREEMENT_FEATURES


def shot_noise_floor(d: Distribution, shots: int) -> float:
    """Expected TVD of an N-shot sample from d (normal approximation)."""
    return 0.5 * sum(math.sqrt(2 * p * (1 - p) / (math.pi * shots)) for p in d.probs.values())


def _entropy(d: Distribution) -> float:
    return -sum(p * math.log2(p) for p in d.probs.values() if p > 0)


def features(view: RunView, pred: Distribution, fix: Distribution) -> np.ndarray:
    """``view`` is what the model consumed (its ``fix`` is the starting point);
    ``fix`` is the analytic readout fix of the same run."""
    support = sum(1 for p in pred.probs.values() if p > 1e-3)
    extra = [
        tvd(pred, view.fix),
        tvd(pred, fix),
        tvd(view.fix, fix),
        shot_noise_floor(pred, view.run.shots),
        _entropy(pred),
        math.log2(max(support, 1)),
    ]
    return np.concatenate([view.run_features, extra])


def out_of_fold(
    views: list[RunView],
    factory: Callable[[], object],
    n_folds: int = 3,
) -> list[Distribution]:
    """Predictions for every view from a model that never saw its device."""
    groups = np.array([v.run.device_id for v in views])
    k = min(n_folds, len(set(groups)))
    if k < 2:
        raise ValueError("Out-of-fold predictions need at least 2 devices.")
    out: list[Distribution | None] = [None] * len(views)
    for tr, te in GroupKFold(n_splits=k).split(np.zeros(len(views)), groups=groups):
        model = factory().fit([views[i] for i in tr])
        for i, d in zip(te, model.predict([views[i] for i in te])):
            out[i] = d
    return out  # type: ignore[return-value]


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def _regressor(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="gamma", max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=40, l2_regularization=1.0, random_state=seed,
    )


@dataclass
class UncertaintyModel:
    seed: int = 0
    alpha: float = 0.1
    beta: float = 0.1      # device-level bound: share of devices allowed to be under-covered
    n_folds: int = 3
    calibration_scores_: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def fit(self, X: np.ndarray, errors: np.ndarray, groups: np.ndarray) -> "UncertaintyModel":
        """X: ``features`` rows of out-of-fold predictions; errors: their true TVDs;
        groups: device ids (the conformal scores are cross-fitted by device)."""
        y = np.maximum(np.asarray(errors, dtype=float), 1e-6)
        k = min(self.n_folds, len(set(groups)))
        scores = np.empty(len(y))
        for tr, te in GroupKFold(n_splits=k).split(X, groups=groups):
            m = _regressor(self.seed).fit(X[tr], y[tr])
            scores[te] = y[te] / np.maximum(m.predict(X[te]), 1e-6)
        self.calibration_scores_ = scores
        self.quantile_ = _conformal_quantile(scores, self.alpha)
        groups = np.asarray(groups)
        self.device_quantiles_ = {
            str(g): _conformal_quantile(scores[groups == g], self.alpha) for g in sorted(set(groups))
        }
        self.quantile_device_ = _conformal_quantile(np.array(list(self.device_quantiles_.values())), self.beta)
        self.model_ = _regressor(self.seed).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (expected error, upper bound with ~(1 - alpha) coverage)."""
        expected, upper, _ = self.predict_bounds(X)
        return expected, upper

    def predict_bounds(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (expected error, run-level upper bound, device-level upper bound)."""
        expected = np.clip(self.model_.predict(X), 0.0, 1.0)
        return (
            expected,
            np.clip(expected * self.quantile_, 0.0, 1.0),
            np.clip(expected * self.quantile_device_, 0.0, 1.0),
        )


def fit_from_out_of_fold(originals, consumed, factory, seed: int = 0, alpha: float = 0.1) -> UncertaintyModel:
    """Train the uncertainty model for the model built by ``factory``.

    ``consumed``: the views that model trains on (e.g. rebased on the twin);
    ``originals``: the same runs as plain views (their ``fix`` is the analytic fix).
    """
    oof = out_of_fold(consumed, factory)
    X = np.vstack([features(v, p, o.fix) for v, p, o in zip(consumed, oof, originals)])
    errors = np.array([tvd(p, v.run.reference) for p, v in zip(oof, consumed)])
    groups = np.array([v.run.device_id for v in consumed])
    return UncertaintyModel(seed=seed, alpha=alpha).fit(X, errors, groups)


def score(model: UncertaintyModel, originals, consumed, preds) -> dict[str, np.ndarray]:
    """Uncertainty of ``preds`` (predictions for ``consumed``)."""
    X = np.vstack([features(v, p, o.fix) for v, p, o in zip(consumed, preds, originals)])
    expected, upper, upper_device = model.predict_bounds(X)
    floor = X[:, len(RUN_FEATURES) + DISAGREEMENT_FEATURES.index("floor_pred")]
    return {
        "X": X,
        "expected": expected,
        "upper": upper,
        "upper_device": upper_device,
        "floor": floor,
        "reliability": reliability(expected, floor),
    }


def reliability(expected: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """1 at the shot-noise floor, ~0.5 when the expected error is twice the floor."""
    return np.clip(np.asarray(floor) / np.maximum(expected, 1e-9), 0.0, 1.0)


def spearman(a, b) -> float:
    from scipy.stats import spearmanr

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else float("nan")


def summarize(rows: list[dict]) -> dict:
    """rows: per-run dicts with ``expected``, ``upper``, ``upper_device``, ``true``,
    ``floor``, ``naive``."""
    if not rows:
        return {}
    true = np.array([r["true"] for r in rows])
    exp = np.array([r["expected"] for r in rows])
    upper = np.array([r["upper"] for r in rows])
    upper_dev = np.array([r["upper_device"] for r in rows])
    order = np.argsort(exp)  # most confident first
    retained = {}
    for share in (0.5, 0.8):
        n = max(1, int(round(share * len(rows))))
        retained[f"{int(share * 100)}%"] = float(true[order[:n]].mean())
    best = np.sort(true)
    return {
        "runs": len(rows),
        "mean_true": float(true.mean()),
        "mean_expected": float(exp.mean()),
        "mae": float(np.abs(exp - true).mean()),
        "spearman": spearman(exp, true),
        "spearman_naive": {k: spearman([r["naive"][k] for r in rows], true) for k in rows[0]["naive"]},
        "coverage": float((true <= upper).mean()),
        "mean_upper": float(upper.mean()),
        "coverage_device_bound": float((true <= upper_dev).mean()),
        "mean_upper_device_bound": float(upper_dev.mean()),
        # Mean true error of the most confident share of runs (selective prediction);
        # "ideal" ranks by the true error itself.
        "retained_mean_tvd": retained,
        "retained_mean_tvd_ideal": {
            k: float(best[: max(1, int(round(int(k[:-1]) / 100 * len(rows))))].mean()) for k in retained
        },
    }
