from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from core.config import EXPERIMENTS_DIR


def _load_result(result_dir: Path, split: str) -> dict[str, Any]:
    manifest_path = result_dir / "manifest.yaml"
    validation_path = result_dir / "validation.json"
    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = yaml.safe_load(file) or {}
    if manifest.get("status") != "complete":
        raise ValueError(f"Experiment is not complete: {result_dir}")
    with validation_path.open("r", encoding="utf-8") as file:
        validation = json.load(file)

    metrics = validation[split]
    occupancy = metrics["occupancy"]
    shares = [float(item["share"]) for item in occupancy.values()]
    max_horizon = str(max(int(item) for item in validation["forward_horizons"]))
    forward_metrics = metrics["forward_validation"][max_horizon]
    train_validation_drift = validation.get("train_vs_validation", {})
    compatibility_payload = {
        "dataset_sha256": manifest["dataset"]["sha256"],
        "validation_version": manifest["validation_version"],
        "forward_horizons": manifest["forward_horizons"],
        "temporal_blocks": manifest["temporal_blocks"],
        "short_run_threshold": manifest["short_run_threshold"],
        "train_end": manifest["data"]["train_end"],
        "validation_end": manifest["data"]["validation_end"],
    }
    compatibility_id = hashlib.sha256(
        json.dumps(compatibility_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]

    return {
        "reference": (
            f"{manifest['experiment']}/{manifest['hypothesis_id']}"
        ),
        "experiment": manifest["experiment"],
        "hypothesis": manifest["hypothesis_id"],
        "title": manifest["title"],
        "split": split,
        "n_observations": metrics["general"]["n_observations"],
        "n_regimes": metrics["general"]["n_regimes"],
        "min_occupancy": min(shares),
        "max_occupancy": max(shares),
        "balance_entropy": metrics["balance"]["normalized_entropy"],
        "switch_rate": metrics["persistence"]["switch_rate"],
        "median_duration": metrics["persistence"]["overall_duration"][
            "median"
        ],
        "short_run_observation_share": metrics["persistence"][
            "overall_duration"
        ]["observation_share_in_short_runs"],
        "temporal_occupancy_max_tv": metrics["temporal_stability"][
            "max_occupancy_total_variation"
        ],
        "forward_return_effect": forward_metrics["return_test"][
            "epsilon_squared"
        ],
        "forward_volatility_effect": forward_metrics["volatility_test"][
            "epsilon_squared"
        ],
        "train_validation_occupancy_tv": train_validation_drift.get(
            "occupancy", {}
        ).get("total_variation_distance"),
        "train_validation_transition_mae": train_validation_drift.get(
            "transition_probability_mean_absolute_difference"
        ),
        "feature_count": len(manifest["features"]["resolved_columns"]),
        "configuration_fingerprint": manifest["configuration_fingerprint"],
        "compatibility_id": compatibility_id,
    }


def collect_results(
    output_root: Path = EXPERIMENTS_DIR,
    references: list[str] | None = None,
    split: str = "validation",
) -> list[dict[str, Any]]:
    selected = set(references or [])
    results = []
    for manifest_path in sorted(output_root.glob("*/*/manifest.yaml")):
        result_dir = manifest_path.parent
        reference = f"{result_dir.parent.name}/{result_dir.name}"
        if selected and reference not in selected:
            continue
        results.append(_load_result(result_dir, split))

    missing = selected.difference(item["reference"] for item in results)
    if missing:
        raise FileNotFoundError(f"Experiment results not found: {sorted(missing)}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare completed compatible experiment hypotheses"
    )
    parser.add_argument(
        "references",
        nargs="*",
        help="Optional references such as baseline/h001",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="validation",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Explicitly permit reading test metrics",
    )
    parser.add_argument("--format", choices=("table", "json"), default="table")
    args = parser.parse_args()

    if args.split == "test" and not args.include_test:
        parser.error("Reading test metrics requires --include-test")
    results = collect_results(
        references=args.references,
        split=args.split,
    )
    if args.format == "json":
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return
    if not results:
        print("No completed hypotheses found")
        return

    columns = [
        "reference",
        "split",
        "n_observations",
        "n_regimes",
        "min_occupancy",
        "balance_entropy",
        "switch_rate",
        "median_duration",
        "short_run_observation_share",
        "forward_return_effect",
        "forward_volatility_effect",
        "train_validation_occupancy_tv",
        "compatibility_id",
    ]
    table = pd.DataFrame(results).loc[:, columns]
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
