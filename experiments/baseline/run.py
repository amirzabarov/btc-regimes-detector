from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.config import FEATURE_COLUMN_NAMES


class ManualRulesBaseline:
    """Interpretable baseline with thresholds learned on train only."""

    def __init__(
        self,
        *,
        volatility_feature: str,
        direction_feature: str,
        high_volatility_quantile: float,
        bearish_quantile: float,
        bullish_quantile: float,
    ) -> None:
        if not 0 < high_volatility_quantile < 1:
            raise ValueError("high_volatility_quantile must be between 0 and 1")
        if not 0 < bearish_quantile < bullish_quantile < 1:
            raise ValueError(
                "Expected 0 < bearish_quantile < bullish_quantile < 1"
            )
        self.volatility_feature = volatility_feature
        self.direction_feature = direction_feature
        self.high_volatility_quantile = high_volatility_quantile
        self.bearish_quantile = bearish_quantile
        self.bullish_quantile = bullish_quantile

    def _check_columns(self, data: pd.DataFrame) -> None:
        required = {self.volatility_feature, self.direction_feature}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(f"Baseline features are missing: {sorted(missing)}")

    def fit(self, train: pd.DataFrame) -> "ManualRulesBaseline":
        self._check_columns(train)
        self.volatility_threshold_ = float(
            train[self.volatility_feature].quantile(
                self.high_volatility_quantile
            )
        )
        self.bearish_threshold_ = float(
            train[self.direction_feature].quantile(self.bearish_quantile)
        )
        self.bullish_threshold_ = float(
            train[self.direction_feature].quantile(self.bullish_quantile)
        )
        self.fit_indices_ = train.index.copy()
        return self

    def predict(self, data: pd.DataFrame) -> pd.Series:
        self._check_columns(data)
        if not hasattr(self, "volatility_threshold_"):
            raise RuntimeError("The baseline must be fitted before predict")

        volatility = data[self.volatility_feature]
        direction = data[self.direction_feature]
        labels = np.zeros(len(data), dtype=int)
        labels[direction.to_numpy() <= self.bearish_threshold_] = 2
        labels[direction.to_numpy() >= self.bullish_threshold_] = 1
        labels[volatility.to_numpy() >= self.volatility_threshold_] = 3
        return pd.Series(labels, index=data.index, name="regime")

    def get_state(self) -> dict[str, Any]:
        return {
            "labels": {
                0: "neutral",
                1: "bullish",
                2: "bearish",
                3: "high_volatility",
            },
            "thresholds": {
                "high_volatility": self.volatility_threshold_,
                "bearish": self.bearish_threshold_,
                "bullish": self.bullish_threshold_,
            },
        }


def build_experiment(config: dict[str, Any], seed: int) -> ManualRulesBaseline:
    del seed  # The deterministic baseline accepts the common experiment contract.
    params = config.get("model", {}).get("params", {})
    preprocessing = config.get("preprocessing", {})
    if preprocessing.get("scaler", "none") != "none":
        raise ValueError("The manual-rules baseline only supports scaler: none")
    return ManualRulesBaseline(
        volatility_feature=str(
            params.get(
                "volatility_feature",
                FEATURE_COLUMN_NAMES["volatility_96"],
            )
        ),
        direction_feature=str(
            params.get(
                "direction_feature",
                FEATURE_COLUMN_NAMES["return_96"],
            )
        ),
        high_volatility_quantile=float(
            params.get("high_volatility_quantile", 0.75)
        ),
        bearish_quantile=float(params.get("bearish_quantile", 0.33)),
        bullish_quantile=float(params.get("bullish_quantile", 0.67)),
    )
