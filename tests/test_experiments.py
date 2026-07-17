from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from core.config import FEATURE_COLUMNS, FEATURE_GROUPS, RAW_COLUMNS
from core.validation import compare_regime_validations, validate_regimes
from experiments.baseline.run import ManualRulesBaseline
from experiments.causal_confirmation.run import CausalConfirmationExperiment
from experiments.compare import collect_results
from experiments.kmeans.run import KMeansRegimeExperiment
from experiments.gmm.run import GaussianMixtureRegimeExperiment
from experiments.hmm.run import GaussianHMMRegimeExperiment
from experiments.causal_hmm_confirmation.run import CausalGaussianHMMConfirmationExperiment
from experiments.causal_jump_model.run import CausalJumpModelExperiment
from experiments.state_scorecard.run import StateScorecardExperiment
from experiments.birch.run import BirchRegimeExperiment
from experiments.dbscan.run import DBSCANRegimeExperiment
from experiments.run import (
    _check_duplicate_configuration,
    prepare_data,
    resolve_features,
    run_hypothesis,
)
from experiments.visualize import visualize_hypothesis


def build_dataset(rows: int = 30) -> pd.DataFrame:
    timestamps = pd.date_range("2020-01-01", periods=rows, freq="h")
    close = 10_000 + np.arange(rows, dtype=float) * 10
    data = pd.DataFrame(index=pd.RangeIndex(rows))
    data["Open time"] = timestamps.astype(str)
    data["Open"] = close - 2
    data["High"] = close + 5
    data["Low"] = close - 5
    data["Close"] = close
    data["Volume"] = 100 + np.arange(rows, dtype=float)
    data["Close time"] = (timestamps + pd.Timedelta(minutes=59)).astype(str)
    data["Quote asset volume"] = data["Volume"] * data["Close"]
    data["Number of trades"] = 1000 + np.arange(rows)
    data["Taker buy base asset volume"] = data["Volume"] * 0.5
    data["Taker buy quote asset volume"] = (
        data["Taker buy base asset volume"] * data["Close"]
    )
    data["Ignore"] = 0

    direction = np.linspace(-0.05, 0.05, rows)
    volatility = np.linspace(0.001, 0.02, rows)
    for column in FEATURE_COLUMNS:
        data[column] = direction
    data["volatility_16"] = volatility * 0.8
    data["volatility_96"] = volatility
    data["range"] = volatility
    return data.loc[:, RAW_COLUMNS + FEATURE_COLUMNS]


def build_hypothesis(dataset_path: Path) -> dict:
    return {
        "id": "h001",
        "experiment": "baseline",
        "title": "Test baseline",
        "idea": "Exercise the complete experiment contract.",
        "expectation": "All artifacts are produced.",
        "success_criteria": ["The run completes."],
        "dataset": str(dataset_path),
        "features": {
            "groups": ["basic_features"],
            "include": [],
            "exclude": [],
        },
        "data": {
            "invalid_timestamp": "error",
            "nan_policy": "error",
        },
        "split": {
            "train_end": "2020-01-01 11:00:00",
            "validation_end": "2020-01-01 19:00:00",
        },
        "preprocessing": {"scaler": "none"},
        "fit": {"sample_fraction": 1.0},
        "model": {
            "params": {
                "volatility_feature": "volatility_96",
                "direction_feature": "return_96",
                "high_volatility_quantile": 0.75,
                "bearish_quantile": 0.33,
                "bullish_quantile": 0.67,
            }
        },
        "seed": 42,
    }


class ManualRulesBaselineTest(unittest.TestCase):
    def test_fit_and_predict_preserve_index(self) -> None:
        data = build_dataset()
        features = data.loc[:, FEATURE_COLUMNS]
        model = ManualRulesBaseline(
            volatility_feature="volatility_96",
            direction_feature="return_96",
            high_volatility_quantile=0.75,
            bearish_quantile=0.33,
            bullish_quantile=0.67,
        )
        labels = model.fit(features.iloc[:20]).predict(features.iloc[20:])
        self.assertTrue(labels.index.equals(features.iloc[20:].index))
        self.assertTrue(set(labels.unique()).issubset({0, 1, 2, 3}))
        self.assertTrue(model.fit_indices_.equals(features.iloc[:20].index))

    def test_feature_group_resolution(self) -> None:
        selected = resolve_features(
            {
                "groups": ["basic_features"],
                "include": ["return_1"],
                "exclude": ["drawdown_96"],
            }
        )
        self.assertEqual(
            selected,
            [column for column in FEATURE_GROUPS["basic_features"] if column != "drawdown_96"],
        )
        self.assertNotIn("drawdown_96", selected)


class KMeansRegimeExperimentTest(unittest.TestCase):
    def test_fit_predict_and_confidence_preserve_contract(self) -> None:
        index = pd.Index(range(100, 112))
        features = pd.DataFrame(
            {
                "return_96": [
                    -0.04, -0.035, -0.03,
                    -0.005, 0.0, 0.005,
                    0.03, 0.035, 0.04,
                    -0.01, 0.0, 0.01,
                ],
                "volatility_96": [
                    0.01, 0.011, 0.012,
                    0.01, 0.011, 0.012,
                    0.01, 0.011, 0.012,
                    0.04, 0.045, 0.05,
                ],
            },
            index=index,
        )
        model = KMeansRegimeExperiment(
            direction_feature="return_96",
            volatility_feature="volatility_96",
            n_clusters=4,
            n_init=5,
            max_iter=100,
            tol=1e-4,
            algorithm="lloyd",
            seed=42,
        ).fit(features)

        prediction_frame = features.iloc[::2]
        labels = model.predict(prediction_frame)
        confidence = model.predict_confidence(prediction_frame)

        self.assertTrue(labels.index.equals(prediction_frame.index))
        self.assertTrue(set(labels.unique()).issubset({0, 1, 2, 3}))
        self.assertEqual(confidence.shape, (len(prediction_frame),))
        self.assertTrue(np.isfinite(confidence).all())
        self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())
        self.assertTrue(model.fit_indices_.equals(features.index))
        self.assertTrue(np.allclose(model.scaler_.mean_, features.mean()))


class GaussianMixtureRegimeExperimentTest(unittest.TestCase):
    def test_fit_predict_and_confidence_preserve_contract(self) -> None:
        index = pd.Index(range(100, 116))
        features = pd.DataFrame(
            {
                "momentum_192": [-0.05, -0.04, -0.03, -0.02] * 4,
                "volatility_192": [0.01, 0.012, 0.014, 0.016] * 4,
                "momentum_32": [-0.04, -0.03, -0.02, -0.01] * 4,
            },
            index=index,
        )
        model = GaussianMixtureRegimeExperiment(
            feature_columns=list(features.columns),
            direction_feature="momentum_192",
            volatility_feature="volatility_192",
            n_components=4,
            n_init=2,
            max_iter=100,
            tol=1e-3,
            reg_covar=1e-6,
            covariance_type="diag",
            seed=42,
        ).fit(features)

        prediction_frame = features.iloc[::2]
        labels = model.predict(prediction_frame)
        confidence = model.predict_confidence(prediction_frame)

        self.assertTrue(labels.index.equals(prediction_frame.index))
        self.assertTrue(set(labels.unique()).issubset({0, 1, 2, 3}))
        self.assertEqual(confidence.shape, (len(prediction_frame),))
        self.assertTrue(np.isfinite(confidence).all())
        self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())
        self.assertTrue(model.fit_indices_.equals(features.index))
        self.assertTrue(np.allclose(model.scaler_.mean_, features.mean()))
        self.assertEqual(model.model_.covariance_type, "diag")

    def test_inconsistent_covariance_manifest_does_not_block_new_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            manifest_path = output_root / "gmm" / "h002" / "manifest.yaml"
            manifest_path.parent.mkdir(parents=True)
            manifest_path.write_text(
                yaml.safe_dump(
                    {
                        "experiment": "gmm",
                        "hypothesis_id": "h002",
                        "configuration_fingerprint": "same-config",
                        "hypothesis": {
                            "model": {"params": {"covariance_type": "diag"}}
                        },
                        "learned_state": {"covariance_type": "full"},
                    }
                ),
                encoding="utf-8",
            )

            _check_duplicate_configuration(output_root, "same-config", "gmm/h003")


class GaussianHMMRegimeExperimentTest(unittest.TestCase):
    def test_fit_predict_confidence_and_transition_state_preserve_contract(self) -> None:
        rng = np.random.default_rng(42)
        index = pd.Index(range(100, 180))
        state = np.repeat(np.arange(4), 20)
        features = pd.DataFrame(
            {
                "momentum_192": state * 0.02 + rng.normal(0, 0.002, len(state)),
                "volatility_192": 0.01 + state * 0.01 + rng.normal(0, 0.001, len(state)),
                "taker_buy_ratio": 0.45 + state * 0.03 + rng.normal(0, 0.003, len(state)),
            },
            index=index,
        )
        model = GaussianHMMRegimeExperiment(
            feature_columns=list(features.columns),
            direction_feature="momentum_192",
            volatility_feature="volatility_192",
            n_components=4,
            n_iter=20,
            tol=1e-3,
            seed=42,
        ).fit(features)

        prediction_frame = features.iloc[::2]
        labels = model.predict(prediction_frame)
        confidence = model.predict_confidence(prediction_frame)
        learned_state = model.get_state()

        self.assertTrue(labels.index.equals(prediction_frame.index))
        self.assertTrue(set(labels.unique()).issubset({0, 1, 2, 3}))
        self.assertEqual(confidence.shape, (len(prediction_frame),))
        self.assertTrue(np.isfinite(confidence).all())
        self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())
        self.assertTrue(model.fit_indices_.equals(features.index))
        self.assertTrue(np.allclose(model.scaler_.center_, features.median()))
        self.assertEqual(np.asarray(learned_state["transition_matrix"]).shape, (4, 4))
        self.assertTrue(learned_state["converged"])


class CausalGaussianHMMConfirmationExperimentTest(unittest.TestCase):
    def test_prefix_invariance_and_train_only_scaler(self) -> None:
        rng = np.random.default_rng(7)
        index = pd.Index(range(100, 220))
        latent = np.repeat(np.arange(4), 30)
        features = pd.DataFrame(
            {
                "momentum_192": latent * 0.025 + rng.normal(0, 0.003, len(latent)),
                "volatility_192": 0.01 + latent * 0.008 + rng.normal(0, 0.001, len(latent)),
                "taker_buy_ratio": 0.45 + latent * 0.025 + rng.normal(0, 0.004, len(latent)),
            },
            index=index,
        )
        train, future = features.iloc[:80], features.iloc[80:]
        model = CausalGaussianHMMConfirmationExperiment(
            feature_columns=list(features.columns), direction_feature="momentum_192",
            volatility_feature="volatility_192", n_components=4, n_iter=30,
            tol=1e-3, confirmation_bars=2, seed=42,
        ).fit(train)

        prefix = future.iloc[:20]
        full_raw = model.predict_raw(future)
        full_confirmed = model.predict(future)
        self.assertTrue(model.predict_raw(prefix).equals(full_raw.iloc[:len(prefix)]))
        self.assertTrue(model.predict(prefix).equals(full_confirmed.iloc[:len(prefix)]))
        self.assertTrue(np.allclose(model.scaler_.center_, train.median()))
        self.assertFalse(np.allclose(model.scaler_.center_, features.median()))
        state = model.get_state()
        self.assertFalse(state["decoding"]["uses_viterbi"])
        self.assertFalse(state["decoding"]["uses_posterior_smoothing"])
        self.assertEqual(state["temporal_confirmation"]["confirmation_bars"], 2)

    def test_drop_nonfinite_removes_internal_flow_feature_gaps_without_fitting(self) -> None:
        data = build_dataset()
        data.loc[10, "taker_buy_ratio"] = np.nan
        hypothesis = build_hypothesis(Path("unused.parquet"))
        hypothesis["features"] = {
            "groups": [],
            "include": ["taker_buy_ratio"],
            "exclude": [],
        }
        hypothesis["data"]["nan_policy"] = "drop_nonfinite"
        splits, _ = prepare_data(data, hypothesis, ["taker_buy_ratio"])

        self.assertNotIn(10, splits["train"].index)
        self.assertEqual(sum(len(frame) for frame in splits.values()), len(data) - 1)


class StateScorecardExperimentTest(unittest.TestCase):
    def test_three_candle_confirmation_is_prefix_invariant(self) -> None:
        raw = np.array([0, 1, 0, 1, 1, 1, 2, 2, 2, 3])
        expected = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2])

        full = StateScorecardExperiment._confirm_labels(raw, 3)
        self.assertTrue(np.array_equal(full, expected))
        for end in range(1, len(raw) + 1):
            prefix = StateScorecardExperiment._confirm_labels(raw[:end], 3)
            self.assertTrue(np.array_equal(prefix, full[:end]))

    def test_prefix_invariance_and_train_only_robust_fit(self) -> None:
        index = pd.Index(range(100, 140))
        features = pd.DataFrame(
            {
                "momentum_192": np.linspace(-0.04, 0.05, len(index)),
                "relative_range": np.tile([0.01, 0.02, 0.03, 0.04], 10),
            }, index=index,
        )
        train, future = features.iloc[:24], features.iloc[24:]
        model = StateScorecardExperiment(
            trend_feature="momentum_192", range_feature="relative_range",
            trend_entry_z=0.50, trend_exit_z=0.25,
            turbulent_entry_z=0.50, turbulent_exit_z=0.25,
        ).fit(train)

        prefix = future.iloc[:8]
        self.assertTrue(model.predict_raw(prefix).equals(model.predict_raw(future).iloc[:8]))
        self.assertTrue(model.predict(prefix).equals(model.predict(future).iloc[:8]))
        self.assertTrue(model.fit_indices_.equals(train.index))
        self.assertEqual(model.trend_center_, float(train["momentum_192"].median()))
        self.assertNotEqual(model.trend_center_, float(features["momentum_192"].median()))
        state = model.get_state()
        self.assertEqual(state["labels"][0], "bearish_calm")
        self.assertTrue(state["hysteresis"]["causal"])
        self.assertFalse(state["hysteresis"]["rolling_centering"])


class CausalJumpModelExperimentTest(unittest.TestCase):
    def test_prefix_invariance_train_only_scaler_and_output_contract(self) -> None:
        rng = np.random.default_rng(11)
        index = pd.Index(range(100, 220))
        latent = np.repeat(np.arange(4), 30)
        features = pd.DataFrame(
            {
                "momentum_192": latent * 0.025 + rng.normal(0, 0.003, len(latent)),
                "volatility_192": 0.01 + latent * 0.008 + rng.normal(0, 0.001, len(latent)),
                "taker_buy_ratio": 0.45 + latent * 0.025 + rng.normal(0, 0.004, len(latent)),
            }, index=index,
        )
        train, future = features.iloc[:80], features.iloc[80:]
        model = CausalJumpModelExperiment(
            feature_columns=list(features.columns), direction_feature="momentum_192",
            volatility_feature="volatility_192", n_components=4, n_init=5,
            max_iter=100, tol=1e-4, switching_penalty=1.0, seed=42,
        ).fit(train)

        prefix = future.iloc[:20]
        full = model.predict(future)
        labels = model.predict(prefix)
        confidence = model.predict_confidence(prefix)
        self.assertTrue(labels.equals(full.iloc[:len(prefix)]))
        self.assertTrue(labels.index.equals(prefix.index))
        self.assertTrue(set(labels.unique()).issubset({0, 1, 2, 3}))
        self.assertEqual(confidence.shape, (len(prefix),))
        self.assertTrue(np.isfinite(confidence).all())
        self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())
        self.assertTrue(np.allclose(model.scaler_.center_, train.median()))
        self.assertFalse(np.allclose(model.scaler_.center_, features.median()))
        state = model.get_state()
        self.assertEqual(state["switching_penalty"], 1.0)
        self.assertFalse(state["assignment"]["uses_dynamic_programming"])
        self.assertFalse(state["assignment"]["uses_future_observations"])


class BirchRegimeExperimentTest(unittest.TestCase):
    def test_fit_predict_and_confidence_preserve_contract(self) -> None:
        index = pd.Index(range(100, 124))
        features = pd.DataFrame(
            {
                "intrabar_return": [-0.04, -0.03, -0.02, -0.01, 0.0, 0.01] * 4,
                "relative_range": [0.01, 0.012, 0.014, 0.016, 0.018, 0.02] * 4,
                "volume_zscore_192": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5] * 4,
            },
            index=index,
        )
        model = BirchRegimeExperiment(
            feature_columns=list(features.columns),
            direction_feature="intrabar_return",
            volatility_feature="relative_range",
            n_clusters=4,
            threshold=0.5,
            branching_factor=20,
        ).fit(features)

        prediction_frame = features.iloc[::2]
        labels = model.predict(prediction_frame)
        confidence = model.predict_confidence(prediction_frame)

        self.assertTrue(labels.index.equals(prediction_frame.index))
        self.assertTrue(set(labels.unique()).issubset({0, 1, 2, 3}))
        self.assertEqual(confidence.shape, (len(prediction_frame),))
        self.assertTrue(np.isfinite(confidence).all())
        self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())
        self.assertTrue(model.fit_indices_.equals(features.index))
        self.assertTrue(np.allclose(model.scaler_.mean_, features.mean()))


class DBSCANRegimeExperimentTest(unittest.TestCase):
    def test_train_core_assignment_preserves_index_and_noise_label(self) -> None:
        index = pd.Index(range(100, 112))
        features = pd.DataFrame(
            {
                "momentum_192": [-1.0, -1.1, -0.9, -1.05, -0.95, -1.02, 1.0, 1.1, 0.9, 1.05, 0.95, 1.02],
                "volatility_192": [0.1, 0.11, 0.09, 0.1, 0.12, 0.08, 1.0, 1.1, 0.9, 1.05, 0.95, 1.02],
                "momentum_32": [-0.9, -1.0, -0.8, -0.95, -0.85, -0.92, 0.9, 1.0, 0.8, 0.95, 0.85, 0.92],
            },
            index=index,
        )
        model = DBSCANRegimeExperiment(
            feature_columns=list(features.columns),
            direction_feature="momentum_192",
            volatility_feature="volatility_192",
            epsilon=0.6,
            min_samples=3,
        ).fit(features)
        prediction_frame = pd.concat(
            [features.iloc[[0, 7]], pd.DataFrame([[9.0, 9.0, 9.0]], columns=features.columns, index=[999])]
        )
        labels = model.predict(prediction_frame)
        confidence = model.predict_confidence(prediction_frame)

        self.assertTrue(labels.index.equals(prediction_frame.index))
        self.assertTrue(set(labels.iloc[:2].unique()).issubset({0, 1}))
        self.assertEqual(labels.loc[999], -1)
        self.assertEqual(confidence.shape, (len(prediction_frame),))
        self.assertEqual(confidence[-1], 0.0)
        self.assertTrue(model.fit_indices_.equals(features.index))
        self.assertTrue(np.allclose(model.scaler_.mean_, features.mean()))

class CausalConfirmationExperimentTest(unittest.TestCase):
    def test_confirmation_is_prefix_invariant(self) -> None:
        raw = np.array([0, 1, 0, 1, 1, 1, 2, 2, 3, 0, 3])
        expected = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2])

        full = CausalConfirmationExperiment._confirm_labels(raw, 2)
        self.assertTrue(np.array_equal(full, expected))
        for end in range(1, len(raw) + 1):
            prefix = CausalConfirmationExperiment._confirm_labels(raw[:end], 2)
            self.assertTrue(np.array_equal(prefix, full[:end]))

    def test_fit_predict_preserves_index_and_raw_assignments(self) -> None:
        data = build_dataset()
        features = data.loc[:, FEATURE_COLUMNS]
        model = CausalConfirmationExperiment(
            volatility_feature="volatility_96",
            direction_feature="return_96",
            high_volatility_quantile=0.75,
            bearish_quantile=0.33,
            bullish_quantile=0.67,
            confirmation_bars=2,
        ).fit(features.iloc[:20])

        prediction_frame = features.iloc[20:]
        raw_labels = model.predict_raw(prediction_frame)
        labels = model.predict(prediction_frame)

        self.assertTrue(labels.index.equals(prediction_frame.index))
        self.assertTrue(raw_labels.index.equals(prediction_frame.index))
        self.assertTrue(set(labels.unique()).issubset({0, 1, 2, 3}))
        self.assertTrue(model.fit_indices_.equals(features.iloc[:20].index))


class RegimeValidationTest(unittest.TestCase):
    def test_extended_validation_is_finite_and_lightweight(self) -> None:
        data = build_dataset(40)
        data["regime"] = np.tile([0, 0, 1, 1, 2], 8)
        result = validate_regimes(
            data,
            forward_horizons=(1, 4),
            temporal_blocks=4,
        )

        self.assertTrue(result["time_quality"]["monotonic_increasing"])
        self.assertEqual(result["temporal_stability"]["n_blocks"], 4)
        self.assertIn("normalized_entropy", result["balance"])
        self.assertIn(
            "observation_share_in_short_runs",
            result["persistence"]["overall_duration"],
        )
        effect = result["current_tests"]["range"]["epsilon_squared"]
        self.assertTrue(effect is None or 0.0 <= effect <= 1.0)
        self.assertIn(
            "separation",
            result["forward_validation"][4],
        )

        identical = compare_regime_validations(result, result)
        self.assertEqual(
            identical["occupancy"]["total_variation_distance"],
            0.0,
        )
        self.assertEqual(
            identical["transition_probability_mean_absolute_difference"],
            0.0,
        )


class ExperimentIntegrationTest(unittest.TestCase):
    def test_run_compare_and_visualize(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.parquet"
            hypothesis_path = root / "h001.yaml"
            output_root = root / "artifacts"
            build_dataset().to_parquet(dataset_path, index=True)
            hypothesis_path.write_text(
                yaml.safe_dump(build_hypothesis(dataset_path), sort_keys=False),
                encoding="utf-8",
            )

            result_dir = run_hypothesis(
                hypothesis_path,
                output_root=output_root,
            )
            self.assertIsNotNone(result_dir)
            assert result_dir is not None

            frames = {
                split: pd.read_parquet(
                    result_dir / f"regimes_{split}.parquet"
                )
                for split in ("train", "validation", "test")
            }
            for frame in frames.values():
                self.assertFalse(frame.empty)
                self.assertFalse(frame["regime"].isna().any())
                self.assertTrue(frame.index.is_unique)
            self.assertTrue(
                frames["train"].index.intersection(
                    frames["validation"].index
                ).empty
            )
            self.assertTrue(
                frames["train"].index.intersection(frames["test"].index).empty
            )
            self.assertTrue(
                frames["validation"].index.intersection(
                    frames["test"].index
                ).empty
            )

            validation = json.loads(
                (result_dir / "validation.json").read_text(encoding="utf-8")
            )
            self.assertEqual(validation["version"], 4)
            self.assertIn("train_vs_validation", validation)
            self.assertIn("train_vs_test", validation)
            self.assertIn("balance", validation["validation"])
            self.assertIn("temporal_stability", validation["validation"])

            comparison = collect_results(
                output_root=output_root,
                split="validation",
            )
            self.assertEqual(comparison[0]["reference"], "baseline/h001")

            visualization_dir = visualize_hypothesis(
                "baseline",
                "h001",
                plots={"occupancy", "transitions"},
                splits=["validation"],
                max_points=100,
                output_root=output_root,
            )
            self.assertTrue(
                (visualization_dir / "common/occupancy_validation.png").exists()
            )
            self.assertTrue((visualization_dir / "manifest.yaml").exists())


if __name__ == "__main__":
    unittest.main()
