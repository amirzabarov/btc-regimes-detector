import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd


def read_index(path: Path) -> pd.Index:
    """Read only the index needed for validation."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=[0]).index
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path, columns=[]).index
    raise ValueError(f"Unsupported input format: {path}")


def validate_feature_indices(
    raw_path: Path,
    feature_paths: Sequence[Path],
) -> None:
    """Validate that every feature index exactly matches the raw index."""
    if not feature_paths:
        raise ValueError("At least one feature file is required")

    raw_index = read_index(raw_path)
    if not raw_index.is_unique:
        raise ValueError(f"Raw index is not unique: {raw_path}")

    for feature_path in feature_paths:
        feature_index = read_index(feature_path)
        if not feature_index.is_unique:
            raise ValueError(f"Feature index is not unique: {feature_path}")
        if not feature_index.equals(raw_index):
            raise ValueError(
                "Feature index does not exactly match raw index: "
                f"{feature_path}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate feature indices")
    parser.add_argument("--raw", required=True, help="Path to the raw data file")
    parser.add_argument(
        "--features",
        required=True,
        nargs="+",
        help="Paths to feature parquet files",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the success marker",
    )
    args = parser.parse_args()

    raw_path = Path(args.raw)
    feature_paths = [Path(path) for path in args.features]
    output_path = Path(args.output)

    output_path.unlink(missing_ok=True)
    validate_feature_indices(raw_path, feature_paths)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("valid\n", encoding="utf-8")


if __name__ == "__main__":
    main()
