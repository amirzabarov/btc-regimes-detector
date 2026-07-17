from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from core.config import (
    EXPERIMENTS_DIR,
    FEATURE_COLUMN_NAMES,
    FEATURE_COLUMNS,
    FEATURE_GROUPS,
    FORWARD_HORIZONS,
    PROJECT_ROOT,
    RAW_COLUMN_NAMES,
    RAW_COLUMNS,
    SHORT_RUN_THRESHOLD,
    TEMPORAL_BLOCKS,
    VALIDATION_VERSION,
    WALK_FORWARD_ENABLED,
    WALK_FORWARD_GAP_ROWS,
    WALK_FORWARD_MIN_TRAIN_ROWS,
    WALK_FORWARD_SPLITS,
    WALK_FORWARD_VALIDATION_ROWS,
)
from core.validation import compare_regime_validations, validate_regimes


IDENTIFIER_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
REQUIRED_HYPOTHESIS_KEYS = {
    "id",
    "experiment",
    "title",
    "idea",
    "dataset",
    "features",
    "split",
    "model",
    "seed",
}


def load_hypothesis(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Hypothesis file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        hypothesis = yaml.safe_load(file) or {}
    if not isinstance(hypothesis, dict):
        raise TypeError("Hypothesis YAML must contain a mapping")

    missing = REQUIRED_HYPOTHESIS_KEYS.difference(hypothesis)
    if missing:
        raise ValueError(f"Missing hypothesis keys: {sorted(missing)}")

    for key in ("id", "experiment"):
        value = str(hypothesis[key])
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(
                f"{key} must match {IDENTIFIER_PATTERN.pattern}: {value!r}"
            )
        hypothesis[key] = value

    if not isinstance(hypothesis["features"], dict):
        raise TypeError("features must be a mapping")
    if not isinstance(hypothesis["split"], dict):
        raise TypeError("split must be a mapping")
    if not isinstance(hypothesis["model"], dict):
        raise TypeError("model must be a mapping")

    return hypothesis


def _canonical_feature_name(name: str) -> str:
    if name in FEATURE_COLUMN_NAMES:
        return FEATURE_COLUMN_NAMES[name]
    if name in FEATURE_COLUMNS:
        return name
    raise ValueError(f"Unknown feature: {name}")


def resolve_features(selection: Mapping[str, Any]) -> list[str]:
    groups = selection.get("groups", [])
    include = selection.get("include", [])
    exclude = selection.get("exclude", [])

    if isinstance(groups, str) or isinstance(include, str) or isinstance(exclude, str):
        raise TypeError("features groups/include/exclude must be lists")

    resolved: list[str] = []
    for group_name in groups:
        if group_name not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group: {group_name}")
        resolved.extend(FEATURE_GROUPS[group_name])
    resolved.extend(_canonical_feature_name(str(name)) for name in include)

    excluded = {_canonical_feature_name(str(name)) for name in exclude}
    unique = []
    seen = set()
    for column in resolved:
        if column not in excluded and column not in seen:
            unique.append(column)
            seen.add(column)

    if not unique:
        raise ValueError("Feature selection resolved to an empty list")
    return unique


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def configuration_fingerprint(
    hypothesis: Mapping[str, Any],
    dataset_fingerprint: str,
    resolved_features: Sequence[str],
) -> str:
    scientific_config = {
        "experiment": hypothesis["experiment"],
        "dataset_fingerprint": dataset_fingerprint,
        "features": list(resolved_features),
        "data": hypothesis.get("data", {}),
        "split": hypothesis["split"],
        "preprocessing": hypothesis.get("preprocessing", {}),
        "fit": hypothesis.get("fit", {}),
        "model": hypothesis["model"],
        "seed": hypothesis["seed"],
        "validation": {
            "version": VALIDATION_VERSION,
            "forward_horizons": list(FORWARD_HORIZONS),
            "temporal_blocks": TEMPORAL_BLOCKS,
            "short_run_threshold": SHORT_RUN_THRESHOLD,
        },
    }
    payload = json.dumps(
        _json_safe(scientific_config),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _check_duplicate_configuration(
    output_root: Path,
    fingerprint: str,
    current_reference: str,
) -> None:
    if not output_root.exists():
        return
    for manifest_path in output_root.glob("*/*/manifest.yaml"):
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = yaml.safe_load(file) or {}
        if manifest.get("configuration_fingerprint") != fingerprint:
            continue
        claimed_covariance = (
            manifest.get("hypothesis", {})
            .get("model", {})
            .get("params", {})
            .get("covariance_type")
        )
        learned_covariance = manifest.get("learned_state", {}).get(
            "covariance_type"
        )
        if (
            claimed_covariance is not None
            and learned_covariance is not None
            and claimed_covariance != learned_covariance
        ):
            continue
        existing_reference = (
            f"{manifest.get('experiment')}/{manifest.get('hypothesis_id')}"
        )
        if existing_reference != current_reference:
            raise ValueError(
                "An equivalent hypothesis already exists: "
                f"{existing_reference}"
            )


def _parse_boundary(value: Any, name: str) -> pd.Timestamp:
    if value is None:
        raise ValueError(f"Missing split boundary: {name}")
    try:
        return pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid split boundary {name}: {value!r}") from error


def prepare_data(
    dataset: pd.DataFrame,
    hypothesis: Mapping[str, Any],
    feature_columns: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    required = set(RAW_COLUMNS).union(feature_columns)
    missing = required.difference(dataset.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if not dataset.index.is_unique:
        raise ValueError("Dataset index must be unique")

    timestamp_column = RAW_COLUMN_NAMES["open_time"]
    timestamps = pd.to_datetime(dataset[timestamp_column], errors="coerce")
    invalid_time = timestamps.isna()
    invalid_policy = hypothesis.get("data", {}).get(
        "invalid_timestamp", "error"
    )
    if invalid_time.any() and invalid_policy == "error":
        raise ValueError(
            f"{timestamp_column} contains {int(invalid_time.sum())} invalid values"
        )
    if invalid_policy not in {"error", "drop"}:
        raise ValueError(f"Unknown invalid_timestamp policy: {invalid_policy}")

    valid_dataset = dataset.loc[~invalid_time].copy()
    valid_timestamps = timestamps.loc[~invalid_time]
    order = np.argsort(valid_timestamps.to_numpy(), kind="stable")
    valid_dataset = valid_dataset.iloc[order]
    valid_timestamps = valid_timestamps.iloc[order]

    matrix = valid_dataset.loc[:, list(feature_columns)]
    try:
        finite_rows = pd.Series(
            np.isfinite(matrix.to_numpy(dtype=float)).all(axis=1),
            index=matrix.index,
        )
    except (TypeError, ValueError) as error:
        raise TypeError("All selected features must be numeric") from error

    nan_policy = hypothesis.get("data", {}).get("nan_policy", "drop_warmup")
    if nan_policy == "error" and not finite_rows.all():
        raise ValueError("Selected features contain NaN or infinite values")
    if nan_policy == "drop_warmup":
        if not finite_rows.any():
            raise ValueError("No row has all selected features available")
        first_valid_position = int(np.flatnonzero(finite_rows.to_numpy())[0])
        if not finite_rows.iloc[first_valid_position:].all():
            bad_indices = finite_rows.iloc[first_valid_position:]
            bad_indices = bad_indices.index[~bad_indices].tolist()[:5]
            raise ValueError(
                "Selected features contain internal missing/non-finite values "
                f"after warm-up, first indices: {bad_indices}"
            )
        valid_dataset = valid_dataset.loc[finite_rows]
        valid_timestamps = valid_timestamps.loc[finite_rows]
    elif nan_policy == "drop_nonfinite":
        if not finite_rows.any():
            raise ValueError("No row has all selected features available")
        valid_dataset = valid_dataset.loc[finite_rows]
        valid_timestamps = valid_timestamps.loc[finite_rows]
    elif nan_policy != "error":
        raise ValueError(f"Unknown nan_policy: {nan_policy}")

    split_config = hypothesis["split"]
    train_end = _parse_boundary(split_config.get("train_end"), "train_end")
    validation_end = _parse_boundary(
        split_config.get("validation_end"), "validation_end"
    )
    if train_end >= validation_end:
        raise ValueError("train_end must be earlier than validation_end")

    masks = {
        "train": valid_timestamps <= train_end,
        "validation": (
            (valid_timestamps > train_end)
            & (valid_timestamps <= validation_end)
        ),
        "test": valid_timestamps > validation_end,
    }
    splits = {
        name: valid_dataset.loc[mask].copy()
        for name, mask in masks.items()
    }
    empty = [name for name, frame in splits.items() if frame.empty]
    if empty:
        raise ValueError(f"Empty data splits: {empty}")

    metadata = {
        "rows_in_dataset": int(len(dataset)),
        "invalid_timestamp_rows_dropped": int(invalid_time.sum()),
        "warmup_rows_dropped": int((~finite_rows).sum()),
        "train_end": train_end.isoformat(),
        "validation_end": validation_end.isoformat(),
        "split_rows": {name: int(len(frame)) for name, frame in splits.items()},
    }
    return splits, metadata


def _normalize_labels(
    labels: Any,
    expected_index: pd.Index,
    split_name: str,
) -> pd.Series:
    if isinstance(labels, pd.Series):
        if not labels.index.equals(expected_index):
            raise ValueError(f"Prediction index mismatch for {split_name}")
        series = labels.copy()
    else:
        values = np.asarray(labels)
        if values.ndim != 1 or len(values) != len(expected_index):
            raise ValueError(
                f"Prediction length mismatch for {split_name}: "
                f"expected {len(expected_index)}, got {values.shape}"
            )
        series = pd.Series(values, index=expected_index)

    if series.isna().any():
        raise ValueError(f"Predictions contain NaN for {split_name}")
    numeric = pd.to_numeric(series, errors="raise")
    rounded = np.rint(numeric.to_numpy(dtype=float))
    if not np.allclose(numeric.to_numpy(dtype=float), rounded):
        raise ValueError("Regime labels must be integer-like")
    return pd.Series(rounded.astype(int), index=expected_index, name="regime")


def _build_regime_frame(
    split_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    experiment: Any,
    split_name: str,
) -> pd.DataFrame:
    features = split_frame.loc[:, list(feature_columns)]
    labels = _normalize_labels(
        experiment.predict(features),
        features.index,
        split_name,
    )
    raw_prediction_method = getattr(experiment, "predict_raw", None)
    raw_labels = (
        _normalize_labels(
            raw_prediction_method(features),
            features.index,
            split_name,
        )
        if raw_prediction_method is not None
        else labels
    )
    result = split_frame.loc[:, RAW_COLUMNS].copy()
    if not result.index.equals(labels.index):
        raise ValueError(f"Candle/prediction index mismatch for {split_name}")

    result["split"] = split_name
    result["raw_regime"] = raw_labels
    result["regime"] = labels

    confidence_method = getattr(experiment, "predict_confidence", None)
    if confidence_method is None:
        result["confidence"] = np.nan
    else:
        confidence = np.asarray(confidence_method(features), dtype=float)
        if confidence.ndim != 1 or len(confidence) != len(result):
            raise ValueError(f"Confidence length mismatch for {split_name}")
        result["confidence"] = confidence

    if split_name == "train":
        fit_indices = getattr(experiment, "fit_indices_", features.index)
        result["is_fit_sample"] = result.index.isin(pd.Index(fit_indices))
    else:
        result["is_fit_sample"] = False
    return result


def _walk_forward_validation(
    history: pd.DataFrame,
    feature_columns: Sequence[str],
    hypothesis: Mapping[str, Any],
    builder: Any,
) -> dict[str, Any]:
    """Expanding causal refits on pre-test history; never reads the test split."""
    config = {
        "enabled": WALK_FORWARD_ENABLED,
        "n_splits": WALK_FORWARD_SPLITS,
        "validation_rows": WALK_FORWARD_VALIDATION_ROWS,
        "gap_rows": WALK_FORWARD_GAP_ROWS,
        "min_train_rows": WALK_FORWARD_MIN_TRAIN_ROWS,
    }
    if not config["enabled"]:
        return {**config, "status": "disabled", "folds": []}
    required_rows = config["min_train_rows"] + config["gap_rows"] + config["validation_rows"]
    if len(history) < required_rows:
        return {**config, "status": "insufficient_history", "folds": []}

    latest_start = len(history) - config["validation_rows"]
    starts = [latest_start - offset * config["validation_rows"] for offset in range(config["n_splits"] - 1, -1, -1)]
    folds = []
    for number, start in enumerate(starts, start=1):
        train_end = start - config["gap_rows"]
        if train_end < config["min_train_rows"]:
            continue
        train_frame = history.iloc[:train_end]
        validation_frame = history.iloc[start : start + config["validation_rows"]]
        model = builder(hypothesis, int(hypothesis["seed"]))
        model.fit(train_frame.loc[:, list(feature_columns)])
        regime_frame = _build_regime_frame(validation_frame, feature_columns, model, "walk_forward")
        metrics = validate_regimes(
            regime_frame,
            forward_horizons=FORWARD_HORIZONS,
            timestamp_col=RAW_COLUMN_NAMES["open_time"],
            temporal_blocks=TEMPORAL_BLOCKS,
            short_run_threshold=SHORT_RUN_THRESHOLD,
        )
        max_horizon = max(FORWARD_HORIZONS)
        forward = metrics["forward_validation"][max_horizon]
        folds.append({
            "fold": number,
            "train_rows": int(len(train_frame)),
            "gap_rows": config["gap_rows"],
            "validation_rows": int(len(validation_frame)),
            "validation_start": str(validation_frame[RAW_COLUMN_NAMES["open_time"]].iloc[0]),
            "validation_end": str(validation_frame[RAW_COLUMN_NAMES["open_time"]].iloc[-1]),
            "n_regimes": metrics["general"]["n_regimes"],
            "min_occupancy": metrics["balance"]["min_share"],
            "switch_rate": metrics["persistence"]["switch_rate"],
            "short_run_observation_share": metrics["persistence"]["overall_duration"]["observation_share_in_short_runs"],
            "forward_return_effect": forward["return_test"]["epsilon_squared"],
            "forward_volatility_effect": forward["volatility_test"]["epsilon_squared"],
        })
    return {**config, "status": "complete", "folds": folds}


def _git_metadata(project_root: Path) -> dict[str, Any]:
    revision = None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
        revision = result.stdout.strip()
    except subprocess.CalledProcessError:
        pass
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return {"revision": revision, "dirty": bool(status.stdout.strip())}


def _write_report(
    path: Path,
    hypothesis: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> None:
    def format_metric(value: Any) -> str:
        return "n/a" if value is None else f"{float(value):.3f}"

    lines = [
        f"# {hypothesis['id']}: {hypothesis['title']}",
        "",
        "## Идея",
        "",
        str(hypothesis["idea"]).strip(),
        "",
        "## Ожидание",
        "",
        str(hypothesis.get("expectation", "Не задано.")).strip(),
        "",
        "## Результаты",
        "",
    ]
    for split_name in ("train", "validation"):
        metrics = validation[split_name]
        shares = [item["share"] for item in metrics["occupancy"].values()]
        lines.append(
            f"- `{split_name}`: {metrics['general']['n_observations']} свечей, "
            f"{metrics['general']['n_regimes']} режимов, "
            f"min occupancy={min(shares):.3f}, "
            f"switch rate={metrics['persistence']['switch_rate']:.3f}, "
            "median duration="
            f"{metrics['persistence']['overall_duration']['median']:.1f}."
        )
    lines.extend(
        [
            "",
            "## Ключевые validation-сигналы",
            "",
        ]
    )
    validation_metrics = validation["validation"]
    max_horizon = str(max(int(item) for item in validation["forward_horizons"]))
    forward_metrics = validation_metrics["forward_validation"][max_horizon]
    train_validation_drift = validation["train_vs_validation"]
    lines.extend(
        [
            "- Normalized occupancy entropy: "
            f"{validation_metrics['balance']['normalized_entropy']:.3f}.",
            "- Observations in short runs: "
            f"{validation_metrics['persistence']['overall_duration']['observation_share_in_short_runs']:.3f}.",
            f"- Forward return effect size at {max_horizon}: "
            f"{format_metric(forward_metrics['return_test']['epsilon_squared'])}.",
            f"- Forward volatility effect size at {max_horizon}: "
            f"{format_metric(forward_metrics['volatility_test']['epsilon_squared'])}.",
            "- Train/validation occupancy total variation: "
            f"{train_validation_drift['occupancy']['total_variation_distance']:.3f}.",
            "",
            "Test-метрики сохранены в `validation.json`, но намеренно не ",
            "показываются в стандартном отчёте и не используются для выбора ",
            "следующей гипотезы.",
        ]
    )
    lines.extend(
        [
            "",
            "## Критерии успеха",
            "",
        ]
    )
    criteria = hypothesis.get("success_criteria", [])
    if criteria:
        lines.extend(f"- {criterion}" for criterion in criteria)
    else:
        lines.append("- Не заданы.")
    lines.extend(
        [
            "",
            "## Вывод",
            "",
            "Ожидает исследовательской интерпретации Codex или пользователя.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_hypothesis(
    hypothesis_path: Path,
    *,
    output_root: Path = EXPERIMENTS_DIR,
    check_only: bool = False,
) -> Path | None:
    hypothesis_path = hypothesis_path.resolve()
    hypothesis = load_hypothesis(hypothesis_path)
    feature_columns = resolve_features(hypothesis["features"])

    dataset_path = Path(str(hypothesis["dataset"]))
    if not dataset_path.is_absolute():
        dataset_path = (PROJECT_ROOT / dataset_path).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Experiment dataset not found: {dataset_path}")

    dataset_fingerprint = file_sha256(dataset_path)
    config_fingerprint = configuration_fingerprint(
        hypothesis,
        dataset_fingerprint,
        feature_columns,
    )
    reference = f"{hypothesis['experiment']}/{hypothesis['id']}"
    _check_duplicate_configuration(output_root, config_fingerprint, reference)

    dataset = pd.read_parquet(dataset_path)
    splits, data_metadata = prepare_data(dataset, hypothesis, feature_columns)

    module_name = f"experiments.{hypothesis['experiment']}.run"
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    module = importlib.import_module(module_name)
    builder = getattr(module, "build_experiment", None)
    if builder is None:
        raise AttributeError(f"{module_name} must define build_experiment")

    if check_only:
        return None

    final_dir = output_root / hypothesis["experiment"] / hypothesis["id"]
    if final_dir.exists():
        raise FileExistsError(
            f"Hypothesis artifacts already exist and are immutable: {final_dir}"
        )
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = final_dir.parent / f".{final_dir.name}.tmp-{os.getpid()}"
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_dir.mkdir(parents=True)

    try:
        experiment = builder(hypothesis, int(hypothesis["seed"]))
        train_features = splits["train"].loc[:, feature_columns]
        experiment.fit(train_features)

        regime_frames = {
            split_name: _build_regime_frame(
                frame,
                feature_columns,
                experiment,
                split_name,
            )
            for split_name, frame in splits.items()
        }

        validation = {
            "version": VALIDATION_VERSION,
            "forward_horizons": list(FORWARD_HORIZONS),
            "temporal_blocks": TEMPORAL_BLOCKS,
            "short_run_threshold": SHORT_RUN_THRESHOLD,
        }
        for split_name, frame in regime_frames.items():
            validation[split_name] = validate_regimes(
                frame,
                forward_horizons=FORWARD_HORIZONS,
                timestamp_col=RAW_COLUMN_NAMES["open_time"],
                temporal_blocks=TEMPORAL_BLOCKS,
                short_run_threshold=SHORT_RUN_THRESHOLD,
            )
        validation["train_vs_validation"] = compare_regime_validations(
            validation["train"], validation["validation"]
        )
        validation["train_vs_test"] = compare_regime_validations(
            validation["train"], validation["test"]
        )
        validation["walk_forward"] = _walk_forward_validation(
            pd.concat([splits["train"], splits["validation"]]),
            feature_columns,
            hypothesis,
            builder,
        )
        validation = _json_safe(validation)

        artifacts = []
        for split_name, frame in regime_frames.items():
            file_name = f"regimes_{split_name}.parquet"
            frame.to_parquet(temporary_dir / file_name, index=True)
            artifacts.append(file_name)

        validation_path = temporary_dir / "validation.json"
        validation_path.write_text(
            json.dumps(validation, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        artifacts.append(validation_path.name)

        model_saved = True
        model_error = None
        try:
            joblib.dump(experiment, temporary_dir / "model.joblib")
            artifacts.append("model.joblib")
        except Exception as error:  # Model persistence is intentionally optional.
            model_saved = False
            model_error = f"{type(error).__name__}: {error}"

        report_path = temporary_dir / "report.md"
        _write_report(report_path, hypothesis, validation)
        artifacts.append(report_path.name)

        learned_state_method = getattr(experiment, "get_state", None)
        learned_state = (
            _json_safe(learned_state_method())
            if learned_state_method is not None
            else None
        )
        dvc_lock_path = PROJECT_ROOT / "dvc.lock"
        experiment_source = Path(module.__file__).resolve()
        code_files = {
            "runner": Path(__file__).resolve(),
            "experiment": experiment_source,
            "validation": PROJECT_ROOT / "src/core/validation.py",
            "project_config": PROJECT_ROOT / "config.yaml",
        }
        try:
            hypothesis_file = str(hypothesis_path.relative_to(PROJECT_ROOT))
        except ValueError:
            hypothesis_file = str(hypothesis_path)

        manifest = {
            "status": "complete",
            "experiment": hypothesis["experiment"],
            "hypothesis_id": hypothesis["id"],
            "title": hypothesis["title"],
            "hypothesis_file": hypothesis_file,
            "configuration_fingerprint": config_fingerprint,
            "dataset": {
                "path": str(dataset_path),
                "sha256": dataset_fingerprint,
            },
            "dvc_lock_sha256": (
                file_sha256(dvc_lock_path) if dvc_lock_path.exists() else None
            ),
            "code": {
                name: {
                    "path": str(path.relative_to(PROJECT_ROOT)),
                    "sha256": file_sha256(path),
                }
                for name, path in code_files.items()
            },
            "hypothesis_sha256": file_sha256(hypothesis_path),
            "features": {
                "selection": hypothesis["features"],
                "resolved_columns": feature_columns,
            },
            "data": data_metadata,
            "validation_version": VALIDATION_VERSION,
            "forward_horizons": list(FORWARD_HORIZONS),
            "temporal_blocks": TEMPORAL_BLOCKS,
            "short_run_threshold": SHORT_RUN_THRESHOLD,
            "walk_forward": validation["walk_forward"],
            "seed": int(hypothesis["seed"]),
            "git": _git_metadata(PROJECT_ROOT),
            "learned_state": learned_state,
            "model_saved": model_saved,
            "model_save_error": model_error,
            "artifacts": artifacts,
            "hypothesis": hypothesis,
        }
        manifest_path = temporary_dir / "manifest.yaml"
        manifest_path.write_text(
            yaml.safe_dump(
                _json_safe(manifest),
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        temporary_dir.rename(final_dir)
    except Exception:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    return final_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one immutable market-regime hypothesis"
    )
    parser.add_argument("hypothesis", help="Path to the hypothesis YAML")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and data without fitting the experiment",
    )
    args = parser.parse_args()
    output = run_hypothesis(Path(args.hypothesis), check_only=args.check)
    if output is None:
        print("Hypothesis check passed")
    else:
        print(f"Experiment completed: {output}")


if __name__ == "__main__":
    main()
