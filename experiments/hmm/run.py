from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import RobustScaler

from core.config import FEATURE_GROUPS


class GaussianHMMRegimeExperiment:
    """Infer sequential regimes with a train-fitted diagonal Gaussian HMM."""

    def __init__(
        self,
        *,
        feature_columns: list[str],
        volatility_feature: str,
        direction_feature: str,
        n_components: int,
        n_iter: int,
        tol: float,
        seed: int,
    ) -> None:
        if len(feature_columns) < 2 or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("Gaussian HMM requires at least two unique features")
        if volatility_feature not in feature_columns or direction_feature not in feature_columns:
            raise ValueError("Canonicalization features must be selected features")
        if volatility_feature == direction_feature:
            raise ValueError("Direction and volatility features must differ")
        if n_components < 2 or n_iter < 1 or tol <= 0:
            raise ValueError("n_components, n_iter, and tol must be positive")

        self.feature_columns = feature_columns
        self.volatility_feature = volatility_feature
        self.direction_feature = direction_feature
        self.n_components = n_components
        self.n_iter = n_iter
        self.tol = tol
        self.seed = seed

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(data.columns)
        if missing:
            raise ValueError(f"Gaussian HMM features are missing: {sorted(missing)}")
        matrix = data.loc[:, self.feature_columns]
        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError("Gaussian HMM features must be finite")
        return matrix

    def fit(self, train: pd.DataFrame) -> "GaussianHMMRegimeExperiment":
        matrix = self._matrix(train)
        if len(matrix) < self.n_components:
            raise ValueError("Training data has fewer rows than states")

        self.scaler_ = RobustScaler()
        scaled = self.scaler_.fit_transform(matrix)
        self.model_ = GaussianHMM(
            n_components=self.n_components,
            covariance_type="diag",
            n_iter=self.n_iter,
            tol=self.tol,
            random_state=self.seed,
        ).fit(scaled)

        raw_means = self.scaler_.inverse_transform(self.model_.means_)
        direction_position = self.feature_columns.index(self.direction_feature)
        volatility_position = self.feature_columns.index(self.volatility_feature)
        self.canonical_order_ = np.lexsort(
            (raw_means[:, direction_position], raw_means[:, volatility_position])
        )
        self.label_mapping_ = np.empty(self.n_components, dtype=int)
        self.label_mapping_[self.canonical_order_] = np.arange(self.n_components)
        self.state_means_ = raw_means[self.canonical_order_]
        self.fit_indices_ = train.index.copy()
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "model_"):
            raise RuntimeError("The Gaussian HMM experiment must be fitted before predict")

    def predict(self, data: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        raw_labels = self.model_.predict(self.scaler_.transform(self._matrix(data)))
        return pd.Series(self.label_mapping_[raw_labels], index=data.index, name="regime")

    def predict_confidence(self, data: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        probabilities = self.model_.predict_proba(self.scaler_.transform(self._matrix(data)))
        return probabilities.max(axis=1)

    def get_state(self) -> dict[str, Any]:
        self._check_fitted()
        order = self.canonical_order_
        monitor = self.model_.monitor_
        return {
            "feature_columns": self.feature_columns,
            "scaler_center": self.scaler_.center_.tolist(),
            "scaler_scale": self.scaler_.scale_.tolist(),
            "state_means": self.state_means_.tolist(),
            "transition_matrix": self.model_.transmat_[order][:, order].tolist(),
            "start_probabilities": self.model_.startprob_[order].tolist(),
            "covariance_type": self.model_.covariance_type,
            "canonical_order": "volatility_then_direction_ascending",
            "converged": bool(monitor.converged),
            "n_iter": int(monitor.iter),
            "log_likelihood_history": [float(value) for value in monitor.history],
        }


def build_experiment(config: dict[str, Any], seed: int) -> GaussianHMMRegimeExperiment:
    if config.get("preprocessing", {}).get("scaler") != "robust_train_only":
        raise ValueError("Gaussian HMM requires scaler: robust_train_only")
    if float(config.get("fit", {}).get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("Gaussian HMM currently requires sample_fraction: 1.0")

    params = config.get("model", {}).get("params", {})
    selection = config.get("features", {})
    feature_columns: list[str] = []
    for group_name in selection.get("groups", []):
        feature_columns.extend(FEATURE_GROUPS[str(group_name)])
    feature_columns.extend(str(column) for column in selection.get("include", []))
    excluded = {str(column) for column in selection.get("exclude", [])}
    feature_columns = [column for column in feature_columns if column not in excluded]
    return GaussianHMMRegimeExperiment(
        feature_columns=feature_columns,
        volatility_feature=str(params["volatility_feature"]),
        direction_feature=str(params["direction_feature"]),
        n_components=int(params.get("n_components", 4)),
        n_iter=int(params.get("n_iter", 200)),
        tol=float(params.get("tol", 1e-3)),
        seed=seed,
    )
