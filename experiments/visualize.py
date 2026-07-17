from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from core.config import EXPERIMENTS_DIR, PROJECT_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

matplotlib_cache = Path(tempfile.gettempdir()) / "btc-regimes-matplotlib"
matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))

from experiments.visualization.common import COMMON_PLOTS, render_common


def visualize_hypothesis(
    experiment_name: str,
    hypothesis_id: str,
    *,
    plots: set[str],
    splits: list[str],
    max_points: int,
    output_root: Path = EXPERIMENTS_DIR,
) -> Path:
    artifact_dir = output_root / experiment_name / hypothesis_id
    if not artifact_dir.exists():
        raise FileNotFoundError(f"Hypothesis artifacts not found: {artifact_dir}")

    with (artifact_dir / "manifest.yaml").open("r", encoding="utf-8") as file:
        manifest = yaml.safe_load(file) or {}
    if manifest.get("status") != "complete":
        raise ValueError("Only complete hypotheses can be visualized")
    with (artifact_dir / "validation.json").open("r", encoding="utf-8") as file:
        validation = json.load(file)

    regimes = {
        split: pd.read_parquet(artifact_dir / f"regimes_{split}.parquet")
        for split in splits
    }
    visualization_dir = artifact_dir / "visualizations"
    common_dir = visualization_dir / "common"
    requested_common = plots.intersection(COMMON_PLOTS)
    generated = render_common(
        regimes,
        validation,
        common_dir,
        requested_common,
        splits,
        max_points,
    )

    custom_requested = plots.difference(COMMON_PLOTS)
    custom_module_name = f"experiments.{experiment_name}.visualize"
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    try:
        custom_module = importlib.import_module(custom_module_name)
    except ModuleNotFoundError as error:
        if error.name != custom_module_name:
            raise
        if custom_requested:
            raise ValueError(
                f"Experiment {experiment_name} has no custom visualizations: "
                f"{sorted(custom_requested)}"
            ) from error
    else:
        render = getattr(custom_module, "render", None)
        if render is None:
            raise AttributeError(f"{custom_module_name} must define render")
        context: dict[str, Any] = {
            "artifact_dir": artifact_dir,
            "output_dir": visualization_dir / "model",
            "manifest": manifest,
            "regimes": regimes,
            "validation": validation,
            "plots": custom_requested,
            "splits": splits,
            "max_points": max_points,
        }
        generated.extend(Path(path) for path in render(context))

    visualization_dir.mkdir(parents=True, exist_ok=True)
    visualization_manifest = {
        "source": {
            "experiment": experiment_name,
            "hypothesis": hypothesis_id,
            "configuration_fingerprint": manifest["configuration_fingerprint"],
        },
        "request": {
            "plots": sorted(plots),
            "splits": splits,
            "max_points": max_points,
        },
        "generated": [
            str(path.relative_to(visualization_dir)) for path in generated
        ],
    }
    (visualization_dir / "manifest.yaml").write_text(
        yaml.safe_dump(
            visualization_manifest,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return visualization_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create optional post-hoc experiment visualizations"
    )
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument(
        "--plots",
        nargs="+",
        default=["all"],
        help="Common plot names or model-specific names",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation", "test"),
        default=["validation"],
    )
    parser.add_argument("--max-points", type=int, default=20_000)
    args = parser.parse_args()

    if args.max_points <= 0:
        parser.error("--max-points must be positive")
    plots = set(args.plots)
    if "all" in plots:
        plots.remove("all")
        plots.update(COMMON_PLOTS)
    output = visualize_hypothesis(
        args.experiment,
        args.hypothesis,
        plots=plots,
        splits=args.splits,
        max_points=args.max_points,
    )
    print(f"Visualizations created: {output}")


if __name__ == "__main__":
    main()
