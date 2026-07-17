import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd


def read_dataframe(path: Path) -> pd.DataFrame:
    """Read a CSV or parquet file into a DataFrame."""
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {path}")


def merge_files(input_paths: Sequence[Path]) -> pd.DataFrame:
    """Merge files column-wise using their existing indices."""
    if not input_paths:
        raise ValueError("At least one input file is required")

    result = read_dataframe(input_paths[0])
    if not result.index.is_unique:
        raise ValueError(f"Input index is not unique: {input_paths[0]}")

    for path in input_paths[1:]:
        frame = read_dataframe(path)
        if not frame.index.is_unique:
            raise ValueError(f"Input index is not unique: {path}")

        same_index = (
            len(frame) == len(result)
            and result.index.difference(frame.index).empty
            and frame.index.difference(result.index).empty
        )
        if not same_index:
            raise ValueError(f"Input index does not match the first file: {path}")

        duplicate_columns = result.columns.intersection(frame.columns)
        if not duplicate_columns.empty:
            duplicates = ", ".join(map(str, duplicate_columns))
            raise ValueError(f"Duplicate columns in {path}: {duplicates}")

        result = pd.concat([result, frame.reindex(result.index)], axis=1)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge data files into one dataset")
    parser.add_argument(
        "--inputs",
        required=True,
        nargs="+",
        help="Paths to input CSV or parquet files",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the output parquet file",
    )
    args = parser.parse_args()

    input_paths = [Path(path) for path in args.inputs]
    output_path = Path(args.output)
    dataset = merge_files(input_paths)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(output_path, index=True)


if __name__ == "__main__":
    main()
