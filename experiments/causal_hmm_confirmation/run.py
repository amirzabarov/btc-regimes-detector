from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import RobustScaler

from core.config import FEATURE_GROUPS


class CausalGaussianHMMConfirmationExperiment:
    """A train-fitted HMM decoded online, then gated by causal confirmation."""

    def __init__(self, *, feature_columns: list[str], volatility_feature: str,
                 direction_feature: str, n_components: int, n_iter: int,
                 tol: float, confirmation_bars: int, seed: int) -> None:
        if len(feature_columns) < 2 or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("Gaussian HMM requires at least two unique features")
        if volatility_feature not in feature_columns or direction_feature not in feature_columns:
            raise ValueError("Canonicalization features must be selected features")
        if volatility_feature == direction_feature:
            raise ValueError("Direction and volatility features must differ")
        if n_components < 2 or n_iter < 1 or tol <= 0:
            raise ValueError("n_components, n_iter, and tol must be positive")
        if confirmation_bars < 1:
            raise ValueError("confirmation_bars must be at least 1")
        self.feature_columns = feature_columns
        self.volatility_feature = volatility_feature
        self.direction_feature = direction_feature
        self.n_components = n_components
        self.n_iter = n_iter
        self.tol = tol
        self.confirmation_bars = int(confirmation_bars)
        self.seed = seed

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(data.columns)
        if missing:
            raise ValueError(f"Gaussian HMM features are missing: {sorted(missing)}")
        matrix = data.loc[:, self.feature_columns]
        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError("Gaussian HMM features must be finite")
        return matrix

    def fit(self, train: pd.DataFrame) -> "CausalGaussianHMMConfirmationExperiment":
        matrix = self._matrix(train)
        if len(matrix) < self.n_components:
            raise ValueError("Training data has fewer rows than states")
        self.scaler_ = RobustScaler()
        scaled = self.scaler_.fit_transform(matrix)
        self.model_ = GaussianHMM(n_components=self.n_components, covariance_type="diag",
                                  n_iter=self.n_iter, tol=self.tol,
                                  random_state=self.seed).fit(scaled)
        raw_means = self.scaler_.inverse_transform(self.model_.means_)
        direction_position = self.feature_columns.index(self.direction_feature)
        volatility_position = self.feature_columns.index(self.volatility_feature)
        self.canonical_order_ = np.lexsort(
            (raw_means[:, direction_position], raw_means[:, volatility_position]))
        self.label_mapping_ = np.empty(self.n_components, dtype=int)
        self.label_mapping_[self.canonical_order_] = np.arange(self.n_components)
        self.state_means_ = raw_means[self.canonical_order_]
        self.fit_indices_ = train.index.copy()
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "model_"):
            raise RuntimeError("The Gaussian HMM experiment must be fitted before predict")

    def _filtered_probabilities(self, data: pd.DataFrame) -> np.ndarray:
        """Normalized alpha_t, computed from observations through t only."""
        self._check_fitted()
        cached = getattr(self, "_filter_cache_", {}).get(id(data))
        if cached is not None and cached[0].equals(data.index):
            return cached[1]
        log_emission = self.model_._compute_log_likelihood(
            self.scaler_.transform(self._matrix(data)))
        if len(log_emission) == 0:
            return np.empty((0, self.n_components), dtype=float)
        # Per-row log shifts preserve normalized filtering probabilities while
        # avoiding underflow and expensive Python-level log-sum-exp recursions.
        emission = np.exp(log_emission - log_emission.max(axis=1, keepdims=True))
        probabilities = np.empty_like(emission)
        alpha = self.model_.startprob_ * emission[0]
        alpha /= alpha.sum()
        probabilities[0] = alpha
        for position in range(1, len(log_emission)):
            alpha = (alpha @ self.model_.transmat_) * emission[position]
            alpha /= alpha.sum()
            probabilities[position] = alpha
        self._filter_cache_ = {id(data): (data.index.copy(), probabilities)}
        return probabilities

    def predict_raw(self, data: pd.DataFrame) -> pd.Series:
        probabilities = self._filtered_probabilities(data)
        labels = self.label_mapping_[probabilities.argmax(axis=1)]
        return pd.Series(labels, index=data.index, name="raw_regime")

    def predict(self, data: pd.DataFrame) -> pd.Series:
        labels = self._confirm_labels(self.predict_raw(data).to_numpy(dtype=int),
                                      self.confirmation_bars)
        return pd.Series(labels, index=data.index, name="regime")

    def predict_confidence(self, data: pd.DataFrame) -> np.ndarray:
        return self._filtered_probabilities(data).max(axis=1)

    @staticmethod
    def _confirm_labels(raw_labels: np.ndarray, confirmation_bars: int) -> np.ndarray:
        raw_labels = np.asarray(raw_labels, dtype=int)
        if raw_labels.ndim != 1:
            raise ValueError("raw_labels must be one-dimensional")
        if confirmation_bars < 1:
            raise ValueError("confirmation_bars must be at least 1")
        if len(raw_labels) == 0 or confirmation_bars == 1:
            return raw_labels.copy()
        confirmed = np.empty_like(raw_labels)
        active = int(raw_labels[0])
        pending, pending_count = active, 0
        confirmed[0] = active
        for position in range(1, len(raw_labels)):
            candidate = int(raw_labels[position])
            if candidate == active:
                pending, pending_count = active, 0
            elif candidate == pending:
                pending_count += 1
            else:
                pending, pending_count = candidate, 1
            if pending_count >= confirmation_bars:
                active, pending_count = pending, 0
            confirmed[position] = active
        return confirmed

    def get_state(self) -> dict[str, Any]:
        self._check_fitted()
        order, monitor = self.canonical_order_, self.model_.monitor_
        return {
            "feature_columns": self.feature_columns,
            "scaler_center": self.scaler_.center_.tolist(),
            "scaler_scale": self.scaler_.scale_.tolist(),
            "state_means": self.state_means_.tolist(),
            "transition_matrix": self.model_.transmat_[order][:, order].tolist(),
            "start_probabilities": self.model_.startprob_[order].tolist(),
            "covariance_type": self.model_.covariance_type,
            "canonical_order": "volatility_then_direction_ascending",
            "decoding": {"method": "online_forward_filter_argmax", "uses_viterbi": False,
                         "uses_posterior_smoothing": False, "uses_future_observations": False,
                         "state_scope": "reset_for_each_predict_call"},
            "temporal_confirmation": {"confirmation_bars": self.confirmation_bars,
                                        "initial_policy": "first_raw_label", "causal": True},
            "converged": bool(monitor.converged), "n_iter": int(monitor.iter),
            "log_likelihood_history": [float(value) for value in monitor.history],
        }


def build_experiment(config: dict[str, Any], seed: int) -> CausalGaussianHMMConfirmationExperiment:
    if config.get("preprocessing", {}).get("scaler") != "robust_train_only":
        raise ValueError("Causal Gaussian HMM requires scaler: robust_train_only")
    if float(config.get("fit", {}).get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("Causal Gaussian HMM requires sample_fraction: 1.0")
    params = config.get("model", {}).get("params", {})
    if str(params.get("covariance_type", "diag")) != "diag":
        raise ValueError("Causal Gaussian HMM requires covariance_type: diag")
    selection = config.get("features", {})
    feature_columns = [column for group_name in selection.get("groups", [])
                       for column in FEATURE_GROUPS[str(group_name)]]
    feature_columns.extend(str(column) for column in selection.get("include", []))
    excluded = {str(column) for column in selection.get("exclude", [])}
    feature_columns = [column for column in feature_columns if column not in excluded]
    return CausalGaussianHMMConfirmationExperiment(
        feature_columns=feature_columns, volatility_feature=str(params["volatility_feature"]),
        direction_feature=str(params["direction_feature"]), n_components=int(params.get("n_components", 4)),
        n_iter=int(params.get("n_iter", 200)), tol=float(params.get("tol", 1e-3)),
        confirmation_bars=int(params.get("confirmation_bars", 2)), seed=seed)
