import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import FEATURE_COLUMN_NAMES, RAW_COLUMN_NAMES


MARKET_STRUCTURE_FEATURE_COLUMNS = [
    FEATURE_COLUMN_NAMES["intrabar_return"],
    FEATURE_COLUMN_NAMES["relative_range"],
    FEATURE_COLUMN_NAMES["upper_wick"],
    FEATURE_COLUMN_NAMES["lower_wick"],
    FEATURE_COLUMN_NAMES["volume_zscore_192"],
    FEATURE_COLUMN_NAMES["trades_zscore_192"],
    FEATURE_COLUMN_NAMES["taker_buy_volume_zscore_192"],
    FEATURE_COLUMN_NAMES["quote_volume_zscore_192"],
]


def _rolling_zscore(values: pd.Series, window: int) -> pd.Series:
    return (values - values.rolling(window).mean()) / values.rolling(window).std()


def build_market_structure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build causal candle, activity and taker-flow features for clustering."""
    required_keys = {
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "number_of_trades",
        "taker_buy_base_asset_volume",
        "quote_asset_volume",
    }
    required = {RAW_COLUMN_NAMES[key] for key in required_keys}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    timestamps = pd.to_datetime(df[RAW_COLUMN_NAMES["open_time"]], errors="raise")
    order = np.argsort(timestamps.to_numpy(), kind="stable")
    sorted_df = df.iloc[order]
    open_price = sorted_df[RAW_COLUMN_NAMES["open"]]
    high = sorted_df[RAW_COLUMN_NAMES["high"]]
    low = sorted_df[RAW_COLUMN_NAMES["low"]]
    close = sorted_df[RAW_COLUMN_NAMES["close"]]
    volume = sorted_df[RAW_COLUMN_NAMES["volume"]]
    trades = sorted_df[RAW_COLUMN_NAMES["number_of_trades"]]
    taker_buy_volume = sorted_df[RAW_COLUMN_NAMES["taker_buy_base_asset_volume"]]
    quote_volume = sorted_df[RAW_COLUMN_NAMES["quote_asset_volume"]]

    prior_close = close.shift(1)
    features = pd.DataFrame(index=sorted_df.index)
    features[FEATURE_COLUMN_NAMES["intrabar_return"]] = np.log(close / open_price)
    features[FEATURE_COLUMN_NAMES["relative_range"]] = (high - low) / prior_close
    features[FEATURE_COLUMN_NAMES["upper_wick"]] = (
        high - pd.concat([open_price, close], axis=1).max(axis=1)
    ) / prior_close
    features[FEATURE_COLUMN_NAMES["lower_wick"]] = (
        pd.concat([open_price, close], axis=1).min(axis=1) - low
    ) / prior_close
    features[FEATURE_COLUMN_NAMES["volume_zscore_192"]] = _rolling_zscore(
        np.log1p(volume), 192
    )
    features[FEATURE_COLUMN_NAMES["trades_zscore_192"]] = _rolling_zscore(
        np.log1p(trades), 192
    )
    features[FEATURE_COLUMN_NAMES["taker_buy_volume_zscore_192"]] = _rolling_zscore(
        np.log1p(taker_buy_volume), 192
    )
    features[FEATURE_COLUMN_NAMES["quote_volume_zscore_192"]] = _rolling_zscore(
        np.log1p(quote_volume), 192
    )

    return features.loc[:, MARKET_STRUCTURE_FEATURE_COLUMNS].reindex(df.index)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build causal market-structure regime features"
    )
    parser.add_argument("--input", required=True, help="Path to input CSV or parquet")
    parser.add_argument("--output", required=True, help="Path to output parquet")
    args = parser.parse_args()

    input_path = Path(args.input)
    df = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)
    features = build_market_structure_features(df)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=True)


if __name__ == "__main__":
    main()
