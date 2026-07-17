"""Causal features that describe changes in market activity and risk."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import FEATURE_COLUMN_NAMES, RAW_COLUMN_NAMES


REGIME_DYNAMICS_FEATURE_COLUMNS = [
    FEATURE_COLUMN_NAMES["volatility_ratio_16_96"],
    FEATURE_COLUMN_NAMES["volatility_acceleration_16_96"],
    FEATURE_COLUMN_NAMES["signed_flow_imbalance_change_16_96"],
    FEATURE_COLUMN_NAMES["volume_activity_ratio_16_96"],
    FEATURE_COLUMN_NAMES["trade_count_activity_ratio_16_96"],
    FEATURE_COLUMN_NAMES["downside_semivolatility_384"],
]


def build_regime_dynamics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build 16/96/384-window features without using future observations."""
    required_keys = {
        "open_time", "close", "volume", "number_of_trades",
        "taker_buy_base_asset_volume",
    }
    required = {RAW_COLUMN_NAMES[key] for key in required_keys}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    timestamps = pd.to_datetime(df[RAW_COLUMN_NAMES["open_time"]], errors="raise")
    sorted_df = df.iloc[np.argsort(timestamps.to_numpy(), kind="stable")]
    close = sorted_df[RAW_COLUMN_NAMES["close"]]
    volume = sorted_df[RAW_COLUMN_NAMES["volume"]]
    trades = sorted_df[RAW_COLUMN_NAMES["number_of_trades"]]
    taker_buy_volume = sorted_df[RAW_COLUMN_NAMES["taker_buy_base_asset_volume"]]

    returns = np.log(close / close.shift(1))
    volatility_16 = returns.rolling(16).std()
    volatility_96 = returns.rolling(96).std()
    signed_flow_imbalance = 2.0 * taker_buy_volume / volume.where(volume > 0) - 1.0

    features = pd.DataFrame(index=sorted_df.index)
    features[FEATURE_COLUMN_NAMES["volatility_ratio_16_96"]] = (
        volatility_16 / volatility_96.where(volatility_96 > 0)
    )
    features[FEATURE_COLUMN_NAMES["volatility_acceleration_16_96"]] = (
        volatility_16 - volatility_96
    )
    features[FEATURE_COLUMN_NAMES["signed_flow_imbalance_change_16_96"]] = (
        signed_flow_imbalance.rolling(16).mean()
        - signed_flow_imbalance.rolling(96).mean()
    )
    features[FEATURE_COLUMN_NAMES["volume_activity_ratio_16_96"]] = (
        volume.rolling(16).mean() / volume.rolling(96).mean().where(lambda x: x > 0)
    )
    features[FEATURE_COLUMN_NAMES["trade_count_activity_ratio_16_96"]] = (
        trades.rolling(16).mean() / trades.rolling(96).mean().where(lambda x: x > 0)
    )
    downside_returns = returns.clip(upper=0)
    features[FEATURE_COLUMN_NAMES["downside_semivolatility_384"]] = np.sqrt(
        downside_returns.pow(2).rolling(384).mean()
    )
    return features.loc[:, REGIME_DYNAMICS_FEATURE_COLUMNS].reindex(df.index)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build causal regime-dynamics features"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    input_path, output_path = Path(args.input), Path(args.output)
    data = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_regime_dynamics_features(data).to_parquet(output_path, index=True)


if __name__ == "__main__":
    main()
