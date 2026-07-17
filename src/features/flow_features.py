"""Causal trade-flow proxy features from candle-level Binance aggregates.

These are not order-book OFI: the source has only executed trade aggregates.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import FEATURE_COLUMN_NAMES, RAW_COLUMN_NAMES


FLOW_FEATURE_COLUMNS = [
    FEATURE_COLUMN_NAMES["taker_buy_ratio"],
    FEATURE_COLUMN_NAMES["signed_volume_imbalance"],
    FEATURE_COLUMN_NAMES["signed_notional_imbalance"],
    FEATURE_COLUMN_NAMES["trades_per_volume_zscore_192"],
    FEATURE_COLUMN_NAMES["average_trade_notional_zscore_192"],
]


def _rolling_zscore(values: pd.Series, window: int = 192) -> pd.Series:
    return (values - values.rolling(window).mean()) / values.rolling(window).std()


def build_flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build only causal executed-trade flow proxies while retaining input index."""
    keys = {
        "open_time", "volume", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume",
    }
    required = {RAW_COLUMN_NAMES[key] for key in keys}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    timestamps = pd.to_datetime(df[RAW_COLUMN_NAMES["open_time"]], errors="raise")
    sorted_df = df.iloc[np.argsort(timestamps.to_numpy(), kind="stable")]
    volume = sorted_df[RAW_COLUMN_NAMES["volume"]]
    quote_volume = sorted_df[RAW_COLUMN_NAMES["quote_asset_volume"]]
    trades = sorted_df[RAW_COLUMN_NAMES["number_of_trades"]]
    taker_buy_volume = sorted_df[RAW_COLUMN_NAMES["taker_buy_base_asset_volume"]]
    taker_buy_quote = sorted_df[RAW_COLUMN_NAMES["taker_buy_quote_asset_volume"]]

    safe_volume = volume.where(volume > 0)
    safe_quote = quote_volume.where(quote_volume > 0)
    buy_ratio = taker_buy_volume / safe_volume
    features = pd.DataFrame(index=sorted_df.index)
    features[FEATURE_COLUMN_NAMES["taker_buy_ratio"]] = buy_ratio
    features[FEATURE_COLUMN_NAMES["signed_volume_imbalance"]] = 2.0 * buy_ratio - 1.0
    features[FEATURE_COLUMN_NAMES["signed_notional_imbalance"]] = (
        2.0 * taker_buy_quote / safe_quote - 1.0
    )
    features[FEATURE_COLUMN_NAMES["trades_per_volume_zscore_192"]] = _rolling_zscore(
        np.log1p(trades) - np.log1p(volume)
    )
    features[FEATURE_COLUMN_NAMES["average_trade_notional_zscore_192"]] = _rolling_zscore(
        np.log1p(quote_volume / trades.where(trades > 0))
    )
    return features.loc[:, FLOW_FEATURE_COLUMNS].reindex(df.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal trade-flow proxy features")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    input_path, output_path = Path(args.input), Path(args.output)
    data = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_flow_features(data).to_parquet(output_path, index=True)


if __name__ == "__main__":
    main()
