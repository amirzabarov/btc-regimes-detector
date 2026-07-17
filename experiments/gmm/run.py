from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from core.config import FEATURE_GROUPS


class GaussianMixtureRegimeExperiment:
    """Assign regimes from train-fitted Gaussian components."""

    def __init__(
        self,
        *,
        feature_columns: list[str],
        volatility_feature: str,
        direction_feature: str,
        n_components: int,
        n_init: int,
        max_iter: int,
        tol: float,
        reg_covar: float,
        covariance_type: str,
        seed: int,
    ) -> None:
        if len(feature_columns) < 2 or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("Gaussian Mixture requires at least two unique features")
        if volatility_feature not in feature_columns or direction_feature not in feature_columns:
            raise ValueError("Canonicalization features must be selected features")
        if volatility_feature == direction_feature:
            raise ValueError("Direction and volatility features must differ")
        if n_components < 2 or n_init < 1 or max_iter < 1:
            raise ValueError("n_components, n_init, and max_iter must be positive")
        if tol <= 0 or reg_covar <= 0:
            raise ValueError("tol and reg_covar must be positive")
        if covariance_type not in {"full", "tied", "diag", "spherical"}:
            raise ValueError("covariance_type must be a supported GaussianMixture type")

        self.feature_columns = feature_columns
        self.volatility_feature = volatility_feature
        self.direction_feature = direction_feature
        self.n_components = n_components
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.covariance_type = covariance_type
        self.seed = seed

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(data.columns)
        if missing:
            raise ValueError(f"Gaussian Mixture features are missing: {sorted(missing)}")
        matrix = data.loc[:, self.feature_columns]
        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError("Gaussian Mixture features must be finite")
        return matrix

    def fit(self, train: pd.DataFrame) -> "GaussianMixtureRegimeExperiment":
        matrix = self._matrix(train)
        if len(matrix) < self.n_components:
            raise ValueError("Training data has fewer rows than components")

        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(matrix)
        self.model_ = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            tol=self.tol,
            reg_covar=self.reg_covar,
            max_iter=self.max_iter,
            n_init=self.n_init,
            init_params="kmeans",
            random_state=self.seed,
        ).fit(scaled)

        raw_means = self.scaler_.inverse_transform(self.model_.means_)
        direction_position = self.feature_columns.index(self.direction_feature)
        volatility_position = self.feature_columns.index(self.volatility_feature)
        canonical_order = np.lexsort(
            (raw_means[:, direction_position], raw_means[:, volatility_position])
        )
        self.label_mapping_ = np.empty(self.n_components, dtype=int)
        self.label_mapping_[canonical_order] = np.arange(self.n_components)
        self.component_means_ = raw_means[canonical_order]
        self.fit_indices_ = train.index.copy()
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "model_"):
            raise RuntimeError("The Gaussian Mixture experiment must be fitted before predict")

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
        return {
            "feature_columns": self.feature_columns,
            "scaler_mean": self.scaler_.mean_.tolist(),
            "scaler_scale": self.scaler_.scale_.tolist(),
            "component_means": self.component_means_.tolist(),
            "component_weights": self.model_.weights_[np.argsort(self.label_mapping_)].tolist(),
            "covariance_type": self.model_.covariance_type,
            "canonical_order": "volatility_then_direction_ascending",
            "converged": bool(self.model_.converged_),
            "n_iter": int(self.model_.n_iter_),
            "lower_bound": float(self.model_.lower_bound_),
        }


def build_experiment(config: dict[str, Any], seed: int) -> GaussianMixtureRegimeExperiment:
    if config.get("preprocessing", {}).get("scaler") != "standard_train_only":
        raise ValueError("Gaussian Mixture requires scaler: standard_train_only")
    if float(config.get("fit", {}).get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("Gaussian Mixture currently requires sample_fraction: 1.0")

    params = config.get("model", {}).get("params", {})
    selection = config.get("features", {})
    feature_columns = []
    for group_name in selection.get("groups", []):
        feature_columns.extend(FEATURE_GROUPS[str(group_name)])
    feature_columns.extend(str(column) for column in selection.get("include", []))
    excluded = {str(column) for column in selection.get("exclude", [])}
    feature_columns = [
        column
        for column in feature_columns
        if column not in excluded
    ]
    return GaussianMixtureRegimeExperiment(
        feature_columns=[str(column) for column in feature_columns],
        volatility_feature=str(params["volatility_feature"]),
        direction_feature=str(params["direction_feature"]),
        n_components=int(params.get("n_components", 4)),
        n_init=int(params.get("n_init", 10)),
        max_iter=int(params.get("max_iter", 300)),
        tol=float(params.get("tol", 1e-3)),
        reg_covar=float(params.get("reg_covar", 1e-6)),
        covariance_type=str(params.get("covariance_type", "full")),
        seed=seed,
    )
