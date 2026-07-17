import tempfile
import unittest
from pathlib import Path

from research.worker_cli import (
    OrchestrationError,
    build_codex_command,
    next_iteration,
    render_prompt,
    role_settings,
    thread_id_from_events,
    validate_directive,
    worker_environment,
)


class ResearchOrchestrationTest(unittest.TestCase):
    def setUp(self):
        self.config = {
            "direction_policy": {
                "allowed_intents": ["explore"],
                "allowed_axes": ["features"],
            }
        }
        self.directive = {
            "session_goal": "goal",
            "intent": "explore",
            "axis": "features",
            "question": "question",
            "rationale": "rationale",
            "success_evidence": ["evidence"],
            "constraints": ["constraint"],
            "allow_repeat": False,
            "repeat_reason": None,
        }

    def test_validate_directive(self):
        self.assertEqual(
            validate_directive(self.directive, self.config), self.directive
        )

    def test_repeated_axis_requires_reason(self):
        self.directive["allow_repeat"] = True
        with self.assertRaises(OrchestrationError):
            validate_directive(self.directive, self.config)

    def test_next_iteration_ignores_unrelated_directories(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            (root / "iteration_01").mkdir()
            (root / "dry_run_02_20260716T000000Z").mkdir()
            (root / "iteration_notes").mkdir()
            self.assertEqual(next_iteration(root), 2)

    def test_render_prompt_replaces_runtime_fields(self):
        rendered = render_prompt(
            "{{SESSION_ID}}/{{ITERATION}}\n{{DIRECTIVE}}",
            "axis: features\n",
            "session-1",
            2,
        )
        self.assertEqual(rendered, "session-1/2\naxis: features")

    def test_worker_environment_expands_temp_placeholder(self):
        config = {
            "cli": {
                "runtime_environment": {
                    "DVC_SITE_CACHE_DIR": "{tmp}/dvc-site-cache",
                    "DVC_NO_ANALYTICS": "1",
                }
            }
        }
        environment = worker_environment(config)
        self.assertTrue(environment["DVC_SITE_CACHE_DIR"].endswith("/dvc-site-cache"))
        self.assertEqual(environment["DVC_NO_ANALYTICS"], "1")

    def test_model_policy_is_fixed_to_terra_medium_and_luna_low(self):
        config = {
            "models": {
                "worker": {"model": "gpt-5.6-terra", "reasoning_effort": "medium"},
                "analyst": {"model": "gpt-5.6-luna", "reasoning_effort": "low"},
            }
        }
        self.assertEqual(role_settings(config, "worker"), ("gpt-5.6-terra", "medium"))
        self.assertEqual(role_settings(config, "analyst"), ("gpt-5.6-luna", "low"))
        config["models"]["worker"]["model"] = "gpt-5.6-sol"
        with self.assertRaises(OrchestrationError):
            role_settings(config, "worker")

    def test_worker_command_cannot_select_an_expensive_model(self):
        config = {
            "cli": {
                "executable": "codex",
                "approval_policy": "never",
                "sandbox": "workspace-write",
                "ephemeral_workers": True,
                "output_schema": "research/schemas/worker_result.schema.json",
            },
            "models": {
                "worker": {"model": "gpt-5.6-terra", "reasoning_effort": "medium"},
                "analyst": {"model": "gpt-5.6-luna", "reasoning_effort": "low"},
            },
        }
        command = build_codex_command(config, Path("/tmp/result"), "worker")
        self.assertIn("gpt-5.6-terra", command)
        self.assertIn('model_reasoning_effort="medium"', command)
        self.assertNotIn("gpt-5.6-sol", command)

    def test_thread_id_is_read_from_json_events(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            events = Path(temporary_dir) / "events.jsonl"
            events.write_text(
                '{"type":"thread.started","thread_id":"thread-123"}\n',
                encoding="utf-8",
            )
            self.assertEqual(thread_id_from_events(events), "thread-123")


if __name__ == "__main__":
    unittest.main()
