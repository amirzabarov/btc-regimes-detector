import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import FEATURE_COLUMN_NAMES, RAW_COLUMN_NAMES


TREND_FEATURE_COLUMNS = [
    FEATURE_COLUMN_NAMES["momentum_4"],
    FEATURE_COLUMN_NAMES["momentum_32"],
    FEATURE_COLUMN_NAMES["momentum_192"],
    FEATURE_COLUMN_NAMES["volatility_32"],
    FEATURE_COLUMN_NAMES["volatility_192"],
    FEATURE_COLUMN_NAMES["ma_distance_48"],
    FEATURE_COLUMN_NAMES["ma_distance_192"],
    FEATURE_COLUMN_NAMES["drawdown_192"],
]


def build_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build causal multi-horizon direction and volatility features."""
    required = {RAW_COLUMN_NAMES["open_time"], RAW_COLUMN_NAMES["close"]}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    timestamps = pd.to_datetime(df[RAW_COLUMN_NAMES["open_time"]], errors="raise")
    order = np.argsort(timestamps.to_numpy(), kind="stable")
    sorted_df = df.iloc[order]
    close = sorted_df[RAW_COLUMN_NAMES["close"]]
    return_1 = np.log(close / close.shift(1))

    features = pd.DataFrame(index=sorted_df.index)
    features[FEATURE_COLUMN_NAMES["momentum_4"]] = np.log(close / close.shift(4))
    features[FEATURE_COLUMN_NAMES["momentum_32"]] = np.log(close / close.shift(32))
    features[FEATURE_COLUMN_NAMES["momentum_192"]] = np.log(close / close.shift(192))
    features[FEATURE_COLUMN_NAMES["volatility_32"]] = return_1.rolling(32).std()
    features[FEATURE_COLUMN_NAMES["volatility_192"]] = return_1.rolling(192).std()
    features[FEATURE_COLUMN_NAMES["ma_distance_48"]] = close / close.rolling(48).mean() - 1
    features[FEATURE_COLUMN_NAMES["ma_distance_192"]] = close / close.rolling(192).mean() - 1
    features[FEATURE_COLUMN_NAMES["drawdown_192"]] = close / close.rolling(192).max() - 1

    return features.loc[:, TREND_FEATURE_COLUMNS].reindex(df.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal trend regime features")
    parser.add_argument("--input", required=True, help="Path to input CSV or parquet")
    parser.add_argument("--output", required=True, help="Path to output parquet")
    args = parser.parse_args()

    input_path = Path(args.input)
    df = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)
    features = build_trend_features(df)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=True)


if __name__ == "__main__":
    main()
