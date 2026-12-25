"""Models (KD-05).

* ``CorrectionModel`` — gradient boosting on (run, bitstring) rows; predicts the
  log-ratio left on top of the analytic readout correction, then rebuilds and
  normalises the distribution.
* ``ErrorLevelModel`` — one scalar per run: the TVD between the ideal and the real
  (reference) output. It answers the user's "how much does this circuit degrade on
  this device".

scikit-learn only; no extra dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from app.ml.features import FEATURE_NAMES, RUN_FEATURES, RunView, outcome_matrix
from quant_core.distributions import Distribution
from quant_core.metrics import tvd


def _gbm(seed: int, **overrides) -> HistGradientBoostingRegressor:
    params = dict(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
    )
    params.update(overrides)
    return HistGradientBoostingRegressor(**params)


@dataclass
class CorrectionModel:
    seed: int = 0
    params: dict = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    drop: tuple[str, ...] = ()     # feature names left out (ablation study)

    def _x(self, X: np.ndarray) -> np.ndarray:
        if not self.drop:
            return X
        unknown = set(self.drop) - set(self.feature_names)
        if unknown:
            raise ValueError(f"Unknown features: {sorted(unknown)}")
        return X[:, [i for i, n in enumerate(self.feature_names) if n not in self.drop]]

    def fit(self, views: list[RunView]) -> "CorrectionModel":
        X, y, idx = outcome_matrix(views)
        X = self._x(X)
        # High-probability bitstrings contribute more to the TVD.
        w = np.concatenate(
            [np.maximum(np.exp(v.outcome_features[:, 1]), np.exp(v.outcome_features[:, 0])) for v in views]
        ) + 1e-3
        self.model_ = _gbm(self.seed, **self.params).fit(X, y, sample_weight=w)
        return self

    def predict(self, views: list[RunView]) -> list[Distribution]:
        X, _, idx = outcome_matrix(views, with_target=False)
        pred = self.model_.predict(self._x(X))
        return [views[i].distribution_from_log_ratio(pred[idx == i]) for i in range(len(views))]


@dataclass
class ErrorLevelModel:
    """Learns the ideal→real TVD as the gap left on top of the analytic estimate
    (ideal→readout_fix TVD); learning it directly does worse on this small dataset."""

    seed: int = 0

    @staticmethod
    def _prior(views: list[RunView]) -> np.ndarray:
        return np.array([tvd(v.run.ideal, v.fix) for v in views])

    def fit(self, views: list[RunView], targets: np.ndarray) -> "ErrorLevelModel":
        X = np.vstack([v.run_features for v in views])
        residual = np.asarray(targets) - self._prior(views)
        self.model_ = _gbm(self.seed, min_samples_leaf=20, max_iter=150, learning_rate=0.03).fit(X, residual)
        return self

    def predict(self, views: list[RunView]) -> np.ndarray:
        X = np.vstack([v.run_features for v in views])
        return np.clip(self._prior(views) + self.model_.predict(X), 0.0, 1.0)


RUN_FEATURE_NAMES = list(RUN_FEATURES)
