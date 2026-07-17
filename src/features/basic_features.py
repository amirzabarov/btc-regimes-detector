import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import FEATURE_COLUMN_NAMES, RAW_COLUMN_NAMES


BASIC_FEATURE_COLUMNS = [
    FEATURE_COLUMN_NAMES["return_1"],
    FEATURE_COLUMN_NAMES["return_16"],
    FEATURE_COLUMN_NAMES["return_96"],
    FEATURE_COLUMN_NAMES["volatility_16"],
    FEATURE_COLUMN_NAMES["volatility_96"],
    FEATURE_COLUMN_NAMES["range"],
    FEATURE_COLUMN_NAMES["ma_distance_32"],
    FEATURE_COLUMN_NAMES["ma_distance_96"],
    FEATURE_COLUMN_NAMES["volume_zscore_96"],
    FEATURE_COLUMN_NAMES["drawdown_96"],
]


def build_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build causal price and volume features in chronological order."""
    required_columns = {
        RAW_COLUMN_NAMES["open_time"],
        RAW_COLUMN_NAMES["high"],
        RAW_COLUMN_NAMES["low"],
        RAW_COLUMN_NAMES["close"],
        RAW_COLUMN_NAMES["volume"],
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    timestamps = pd.to_datetime(
        df[RAW_COLUMN_NAMES["open_time"]],
        errors="raise",
    )
    order = np.argsort(timestamps.to_numpy(), kind="stable")
    sorted_df = df.iloc[order]

    close = sorted_df[RAW_COLUMN_NAMES["close"]]
    high = sorted_df[RAW_COLUMN_NAMES["high"]]
    low = sorted_df[RAW_COLUMN_NAMES["low"]]
    volume = sorted_df[RAW_COLUMN_NAMES["volume"]]

    features = pd.DataFrame(index=sorted_df.index)
    features[FEATURE_COLUMN_NAMES["return_1"]] = np.log(close / close.shift(1))
    features[FEATURE_COLUMN_NAMES["return_16"]] = np.log(close / close.shift(16))
    features[FEATURE_COLUMN_NAMES["return_96"]] = np.log(close / close.shift(96))

    features[FEATURE_COLUMN_NAMES["volatility_16"]] = features[
        FEATURE_COLUMN_NAMES["return_1"]
    ].rolling(16).std()
    features[FEATURE_COLUMN_NAMES["volatility_96"]] = features[
        FEATURE_COLUMN_NAMES["return_1"]
    ].rolling(96).std()

    features[FEATURE_COLUMN_NAMES["range"]] = (high - low) / close.shift(1)
    features[FEATURE_COLUMN_NAMES["ma_distance_32"]] = (
        close / close.rolling(32).mean() - 1
    )
    features[FEATURE_COLUMN_NAMES["ma_distance_96"]] = (
        close / close.rolling(96).mean() - 1
    )

    log_volume = np.log1p(volume)
    features[FEATURE_COLUMN_NAMES["volume_zscore_96"]] = (
        log_volume - log_volume.rolling(96).mean()
    ) / log_volume.rolling(96).std()

    features[FEATURE_COLUMN_NAMES["drawdown_96"]] = (
        close / close.rolling(96).max() - 1
    )

    return features[BASIC_FEATURE_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build basic market features")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input CSV or parquet file",
    )
    parser.add_argument("--output", required=True, help="Path to the output parquet file")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path)

    feature_df = build_basic_features(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_parquet(output_path, index=True)


if __name__ == "__main__":
    main()
