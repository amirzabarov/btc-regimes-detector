"""Run one guarded research cycle through Codex CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = REPO_ROOT / "research"
CONFIG_PATH = RESEARCH_DIR / "orchestration.yaml"
STATE_PATH = RESEARCH_DIR / "state.yaml"
LOG_PATH = RESEARCH_DIR / "log.md"
TEMPLATE_PATH = RESEARCH_DIR / "prompts" / "WORKER.md"
ANALYST_TEMPLATE_PATH = RESEARCH_DIR / "prompts" / "ANALYST.md"
ANALYST_SCHEMA_PATH = RESEARCH_DIR / "schemas" / "analysis_result.schema.json"
RUNS_DIR = REPO_ROOT / "Data" / "orchestration"
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")

MODEL_POLICY = {
    "worker": ("gpt-5.6-terra", "medium"),
    "analyst": ("gpt-5.6-luna", "low"),
}


class OrchestrationError(RuntimeError):
    """Raised when orchestration inputs or guards are invalid."""


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise OrchestrationError(f"Expected YAML mapping in {path}")
    return data


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_directive(
    directive: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    required = {
        "session_goal",
        "intent",
        "axis",
        "question",
        "rationale",
        "success_evidence",
        "constraints",
        "allow_repeat",
        "repeat_reason",
    }
    missing = sorted(required - directive.keys())
    if missing:
        raise OrchestrationError(f"Directive misses fields: {', '.join(missing)}")

    policy = config["direction_policy"]
    if directive["intent"] not in policy["allowed_intents"]:
        raise OrchestrationError(f"Unsupported intent: {directive['intent']}")
    if directive["axis"] not in policy["allowed_axes"]:
        raise OrchestrationError(f"Unsupported axis: {directive['axis']}")
    if not isinstance(directive["success_evidence"], list):
        raise OrchestrationError("success_evidence must be a list")
    if not isinstance(directive["constraints"], list):
        raise OrchestrationError("constraints must be a list")
    if not isinstance(directive["allow_repeat"], bool):
        raise OrchestrationError("allow_repeat must be boolean")
    if directive["allow_repeat"] and not directive.get("repeat_reason"):
        raise OrchestrationError("Repeated axis requires repeat_reason")
    return directive


def snapshot() -> dict[str, Any]:
    state = load_yaml(STATE_PATH)
    hypotheses = {
        str(path.relative_to(REPO_ROOT))
        for path in REPO_ROOT.glob("experiments/*/hypotheses/*.yaml")
    }
    manifests = {
        str(path.parent.relative_to(REPO_ROOT))
        for path in (REPO_ROOT / "Data" / "experiments").glob("*/*/manifest.yaml")
    }
    artifact_stats: dict[str, list[int]] = {}
    artifacts_root = REPO_ROOT / "Data" / "experiments"
    if artifacts_root.exists():
        for path in artifacts_root.rglob("*"):
            if path.is_file():
                stat = path.stat()
                artifact_stats[str(path.relative_to(REPO_ROOT))] = [
                    stat.st_size,
                    stat.st_mtime_ns,
                ]
    return {
        "cycle": state.get("cycle"),
        "mode": state.get("mode"),
        "phase": state.get("phase"),
        "state_hash": sha256(STATE_PATH),
        "log_hash": sha256(LOG_PATH),
        "hypotheses": sorted(hypotheses),
        "manifests": sorted(manifests),
        "artifact_stats": artifact_stats,
    }


def next_iteration(session_dir: Path) -> int:
    used: list[int] = []
    if session_dir.exists():
        for path in session_dir.glob("iteration_*"):
            try:
                used.append(int(path.name.removeprefix("iteration_")))
            except ValueError:
                continue
    return max(used, default=0) + 1


def previous_axis(session_dir: Path, iteration: int) -> str | None:
    if iteration <= 1:
        return None
    path = session_dir / f"iteration_{iteration - 1:02d}" / "directive.yaml"
    if not path.exists():
        return None
    return load_yaml(path).get("axis")


def render_prompt(template: str, directive_text: str, session: str, iteration: int) -> str:
    return (
        template.replace("{{SESSION_ID}}", session)
        .replace("{{ITERATION}}", str(iteration))
        .replace("{{DIRECTIVE}}", directive_text.rstrip())
    )


def validate_worker_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise OrchestrationError("Worker final response is not a JSON object")
    required = {
        "status",
        "cycle_before",
        "cycle_after",
        "action_type",
        "reference",
        "summary",
        "evidence",
        "conclusion",
        "next_axis",
        "validation_basis",
        "test_metrics_read",
        "blockers",
    }
    missing = sorted(required - result.keys())
    if missing:
        raise OrchestrationError(f"Worker result misses fields: {', '.join(missing)}")
    if result["validation_basis"] != "train_validation_only":
        raise OrchestrationError("Worker did not confirm train/validation-only selection")
    if result["test_metrics_read"] is not False:
        raise OrchestrationError("Worker reports reading test metrics")
    return result


def validate_analysis_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise OrchestrationError("Analyst final response is not a JSON object")
    required = {
        "status",
        "recommendation",
        "rationale",
        "next_axis",
        "needs_worker",
        "test_metrics_read",
    }
    missing = sorted(required - result.keys())
    if missing:
        raise OrchestrationError(f"Analysis result misses fields: {', '.join(missing)}")
    if result["test_metrics_read"] is not False:
        raise OrchestrationError("Analyst reports reading test metrics")
    return result


def verify_run(
    before: dict[str, Any], after: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    before_hypotheses = set(before["hypotheses"])
    after_hypotheses = set(after["hypotheses"])
    before_manifests = set(before["manifests"])
    after_manifests = set(after["manifests"])
    new_hypotheses = sorted(after_hypotheses - before_hypotheses)
    new_manifests = sorted(after_manifests - before_manifests)

    if len(new_hypotheses) > 1:
        errors.append(f"More than one hypothesis created: {new_hypotheses}")
    if len(new_manifests) > 1:
        errors.append(f"More than one completed artifact created: {new_manifests}")

    changed_existing_artifacts = sorted(
        path
        for path, stats in before["artifact_stats"].items()
        if after["artifact_stats"].get(path) != stats
    )
    if changed_existing_artifacts:
        errors.append(
            "Completed artifacts changed: " + ", ".join(changed_existing_artifacts)
        )

    state_changed = before["state_hash"] != after["state_hash"]
    log_changed = before["log_hash"] != after["log_hash"]
    if not state_changed or not log_changed:
        errors.append("Worker must update both research/state.yaml and research/log.md")

    if result["cycle_before"] != before["cycle"]:
        errors.append("Worker cycle_before does not match state snapshot")
    if result["cycle_after"] != after["cycle"]:
        errors.append("Worker cycle_after does not match final state")
    if isinstance(before["cycle"], int) and isinstance(after["cycle"], int):
        if after["cycle"] <= before["cycle"]:
            errors.append("Research cycle did not advance")

    return {
        "ok": not errors,
        "errors": errors,
        "new_hypotheses": new_hypotheses,
        "new_manifests": new_manifests,
        "changed_existing_artifacts": changed_existing_artifacts,
        "state_changed": state_changed,
        "log_changed": log_changed,
    }


def role_settings(config: dict[str, Any], role: str) -> tuple[str, str]:
    if role not in MODEL_POLICY:
        raise OrchestrationError(f"Unsupported role: {role}")
    configured = config.get("models", {}).get(role, {})
    expected_model, expected_effort = MODEL_POLICY[role]
    if (
        configured.get("model") != expected_model
        or configured.get("reasoning_effort") != expected_effort
    ):
        raise OrchestrationError(
            f"{role} model policy must be {expected_model}/{expected_effort}"
        )
    return expected_model, expected_effort


def build_codex_command(
    config: dict[str, Any], output_dir: Path, role: str, *, read_only: bool = False,
    resume_thread_id: str | None = None,
) -> list[str]:
    cli = config["cli"]
    model, effort = role_settings(config, role)
    command = [
        cli["executable"],
        "--strict-config",
        "-c",
        f'model_reasoning_effort="{effort}"',
        "--ask-for-approval",
        cli["approval_policy"],
        "exec",
    ]
    if resume_thread_id is None:
        command.extend(["--sandbox", "read-only" if read_only else cli["sandbox"], "--cd", str(REPO_ROOT)])
    else:
        command.extend(["resume", resume_thread_id])
    if resume_thread_id is None and cli.get("ephemeral_workers", True):
        command.append("--ephemeral")
    command.extend(
        [
            "--model",
            model,
            "--json",
            "--output-schema",
            str(ANALYST_SCHEMA_PATH if role == "analyst" else REPO_ROOT / cli["output_schema"]),
            "--output-last-message",
            str(output_dir / "final.json"),
            "-",
        ]
    )
    return command


def thread_id_from_events(events_path: Path) -> str | None:
    if not events_path.exists():
        return None
    for line in events_path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started":
            thread_id = event.get("thread_id")
            return thread_id if isinstance(thread_id, str) else None
    return None


def write_process_status(output_dir: Path, completed: subprocess.CompletedProcess[str]) -> None:
    (output_dir / "process.json").write_text(
        json.dumps(
            {
                "returncode": completed.returncode,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "thread_id": thread_id_from_events(output_dir / "events.jsonl"),
                "final_message_exists": (output_dir / "final.json").exists(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def worker_environment(config: dict[str, Any]) -> dict[str, str]:
    environment = os.environ.copy()
    temp_dir = tempfile.gettempdir()
    for name, value in config["cli"].get("runtime_environment", {}).items():
        environment[str(name)] = str(value).replace("{tmp}", temp_dir)
    return environment


def run_worker(args: argparse.Namespace) -> int:
    config = load_yaml(CONFIG_PATH)
    directive_path = Path(args.directive_file).resolve()
    directive_text = directive_path.read_text(encoding="utf-8")
    directive = validate_directive(load_yaml(directive_path), config)

    if not SESSION_RE.fullmatch(args.session_id):
        raise OrchestrationError("Invalid session id")
    session_dir = RUNS_DIR / args.session_id
    iteration = next_iteration(session_dir)
    if iteration > int(config["session"]["max_iterations"]):
        raise OrchestrationError("Session exceeded max_iterations")

    last_axis = previous_axis(session_dir, iteration)
    if last_axis == directive["axis"] and not directive["allow_repeat"]:
        raise OrchestrationError(
            f"Axis {last_axis!r} repeats without allow_repeat and repeat_reason"
        )

    if args.dry_run:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = session_dir / f"dry_run_{iteration:02d}_{timestamp}"
    else:
        output_dir = session_dir / f"iteration_{iteration:02d}"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "directive.yaml").write_text(directive_text, encoding="utf-8")

    before = snapshot()
    (output_dir / "before.json").write_text(
        json.dumps(before, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    prompt = render_prompt(
        TEMPLATE_PATH.read_text(encoding="utf-8"),
        directive_text,
        args.session_id,
        iteration,
    )
    (output_dir / "prompt.md").write_text(prompt, encoding="utf-8")
    model, effort = role_settings(config, "worker")
    command = build_codex_command(config, output_dir, "worker")
    metadata = {
        "session_id": args.session_id,
        "iteration": iteration,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "command": command[:-1] + ["<prompt-from-stdin>"],
        "directive_intent": directive["intent"],
        "directive_axis": directive["axis"],
        "role": "worker",
        "model": model,
        "reasoning_effort": effort,
        "dry_run": args.dry_run,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run",
                    "output_dir": str(output_dir.relative_to(REPO_ROOT)),
                    "command": command[:-1] + ["<prompt-from-stdin>"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    timeout = int(config["cli"]["timeout_minutes"]) * 60
    try:
        with (output_dir / "events.jsonl").open("w", encoding="utf-8") as stdout_file:
            with (output_dir / "stderr.log").open("w", encoding="utf-8") as stderr_file:
                completed = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    input=prompt,
                    text=True,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    env=worker_environment(config),
                    timeout=timeout,
                    check=False,
                )
    except subprocess.TimeoutExpired as exc:
        (output_dir / "verification.json").write_text(
            json.dumps({"ok": False, "errors": [str(exc)]}, indent=2),
            encoding="utf-8",
        )
        raise OrchestrationError(f"Worker timed out after {timeout} seconds") from exc

    write_process_status(output_dir, completed)
    if completed.returncode != 0:
        raise OrchestrationError(
            f"Codex worker exited with {completed.returncode}; see {output_dir / 'stderr.log'}"
        )

    final_path = output_dir / "final.json"
    try:
        result = validate_worker_result(json.loads(final_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise OrchestrationError(f"Invalid worker final response: {exc}") from exc

    after = snapshot()
    (output_dir / "after.json").write_text(
        json.dumps(after, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    verification = verify_run(before, after, result)
    (output_dir / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not verification["ok"]:
        raise OrchestrationError("Guard violation: " + "; ".join(verification["errors"]))

    print(
        json.dumps(
            {
                "status": result["status"],
                "output_dir": str(output_dir.relative_to(REPO_ROOT)),
                "summary": result["summary"],
                "conclusion": result["conclusion"],
                "next_axis": result["next_axis"],
                "verification": verification,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def recover_worker(args: argparse.Namespace) -> int:
    """Resume a durable worker after its local experiment command completed."""
    if not SESSION_RE.fullmatch(args.session_id):
        raise OrchestrationError("Invalid session id")
    session_dir = RUNS_DIR / args.session_id
    iteration = int(args.iteration)
    output_dir = session_dir / f"iteration_{iteration:02d}"
    if not output_dir.exists():
        raise OrchestrationError(f"Worker iteration not found: {output_dir}")
    config = load_yaml(CONFIG_PATH)
    before_path = output_dir / "before.json"
    directive_path = output_dir / "directive.yaml"
    if not before_path.exists() or not directive_path.exists():
        raise OrchestrationError("Worker runtime directory is incomplete")
    before = json.loads(before_path.read_text(encoding="utf-8"))
    final_path = output_dir / "final.json"
    if final_path.exists():
        result = validate_worker_result(json.loads(final_path.read_text(encoding="utf-8")))
        after = snapshot()
        verification = verify_run(before, after, result)
        (output_dir / "verification.json").write_text(
            json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if not verification["ok"]:
            raise OrchestrationError(
                "Recovery guard violation: " + "; ".join(verification["errors"])
            )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "output_dir": str(output_dir.relative_to(REPO_ROOT)),
                    "verification": verification,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if config["cli"].get("ephemeral_workers", True):
        raise OrchestrationError("recover requires cli.ephemeral_workers: false")
    thread_id = thread_id_from_events(output_dir / "events.jsonl")
    if thread_id is None:
        raise OrchestrationError("Worker events contain no resumable thread id")

    directive_text = directive_path.read_text(encoding="utf-8")
    recovery_prompt = (
        "Resume the interrupted single research cycle. A previous local command may "
        "already have completed. Inspect only the hypothesis/artifact created by this "
        "directive; do not create another hypothesis or experiment. Finish validation-only "
        "interpretation, update research/state.yaml and research/log.md exactly once, then "
        "return the required final JSON. Do not read test metrics.\n\nDirective:\n"
        + directive_text
    )
    (output_dir / "recovery_prompt.md").write_text(recovery_prompt, encoding="utf-8")
    command = build_codex_command(
        config, output_dir, "worker", resume_thread_id=thread_id
    )
    timeout = int(config["cli"]["timeout_minutes"]) * 60
    try:
        with (output_dir / "recovery_events.jsonl").open("w", encoding="utf-8") as stdout_file:
            with (output_dir / "recovery_stderr.log").open("w", encoding="utf-8") as stderr_file:
                completed = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    input=recovery_prompt,
                    text=True,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    env=worker_environment(config),
                    timeout=timeout,
                    check=False,
                )
    except subprocess.TimeoutExpired as exc:
        raise OrchestrationError(f"Worker recovery timed out after {timeout} seconds") from exc

    write_process_status(output_dir, completed)
    if completed.returncode != 0:
        raise OrchestrationError(
            f"Codex recovery exited with {completed.returncode}; see {output_dir / 'recovery_stderr.log'}"
        )
    try:
        result = validate_worker_result(
            json.loads((output_dir / "final.json").read_text(encoding="utf-8"))
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise OrchestrationError(f"Invalid recovered worker response: {exc}") from exc

    after = snapshot()
    verification = verify_run(before, after, result)
    (output_dir / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not verification["ok"]:
        raise OrchestrationError("Recovery guard violation: " + "; ".join(verification["errors"]))
    print(json.dumps({"status": result["status"], "output_dir": str(output_dir.relative_to(REPO_ROOT)), "verification": verification}, ensure_ascii=False, indent=2))
    return 0


def next_analysis(session_dir: Path) -> int:
    used: list[int] = []
    if session_dir.exists():
        for path in session_dir.glob("analysis_*"):
            try:
                used.append(int(path.name.removeprefix("analysis_")))
            except ValueError:
                continue
    return max(used, default=0) + 1


def run_analysis(args: argparse.Namespace) -> int:
    """Run a small read-only analysis only when the orchestrator needs it."""
    if not SESSION_RE.fullmatch(args.session_id):
        raise OrchestrationError("Invalid session id")
    question = args.question.strip()
    if not question or len(question) > 1000:
        raise OrchestrationError("Analysis question must contain at most 1000 characters")

    config = load_yaml(CONFIG_PATH)
    model, effort = role_settings(config, "analyst")
    session_dir = RUNS_DIR / args.session_id
    output_dir = session_dir / f"analysis_{next_analysis(session_dir):02d}"
    output_dir.mkdir(parents=True, exist_ok=False)
    prompt = ANALYST_TEMPLATE_PATH.read_text(encoding="utf-8").replace(
        "{{QUESTION}}", question
    )
    (output_dir / "prompt.md").write_text(prompt, encoding="utf-8")
    command = build_codex_command(config, output_dir, "analyst", read_only=True)
    metadata = {
        "session_id": args.session_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "role": "analyst",
        "model": model,
        "reasoning_effort": effort,
        "command": command[:-1] + ["<prompt-from-stdin>"],
    }
    (output_dir / "meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    timeout = int(config["cli"].get("analysis_timeout_minutes", 10)) * 60
    try:
        with (output_dir / "events.jsonl").open("w", encoding="utf-8") as stdout_file:
            with (output_dir / "stderr.log").open("w", encoding="utf-8") as stderr_file:
                completed = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    input=prompt,
                    text=True,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    env=worker_environment(config),
                    timeout=timeout,
                    check=False,
                )
    except subprocess.TimeoutExpired as exc:
        raise OrchestrationError(f"Analyst timed out after {timeout} seconds") from exc

    if completed.returncode != 0:
        raise OrchestrationError(
            f"Codex analyst exited with {completed.returncode}; see {output_dir / 'stderr.log'}"
        )
    final_path = output_dir / "final.json"
    try:
        result = validate_analysis_result(json.loads(final_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise OrchestrationError(f"Invalid analyst final response: {exc}") from exc

    print(
        json.dumps(
            {
                "status": result["status"],
                "output_dir": str(output_dir.relative_to(REPO_ROOT)),
                "recommendation": result["recommendation"],
                "next_axis": result["next_axis"],
                "needs_worker": result["needs_worker"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def doctor() -> int:
    checks: dict[str, Any] = {}
    executable = shutil.which("codex")
    checks["codex_path"] = executable
    checks["required_files"] = {
        str(path.relative_to(REPO_ROOT)): path.exists()
        for path in [
            CONFIG_PATH,
            STATE_PATH,
            LOG_PATH,
            TEMPLATE_PATH,
            ANALYST_TEMPLATE_PATH,
            RESEARCH_DIR / "schemas" / "worker_result.schema.json",
            ANALYST_SCHEMA_PATH,
        ]
    }
    try:
        config = load_yaml(CONFIG_PATH)
        validate_directive(load_yaml(RESEARCH_DIR / "directive.yaml"), config)
        role_settings(config, "worker")
        role_settings(config, "analyst")
        checks["config"] = "ok"
    except Exception as exc:  # noqa: BLE001 - doctor must report all setup errors.
        checks["config"] = str(exc)

    if executable:
        for name, command in {
            "version": [executable, "--version"],
            "login": [executable, "login", "status"],
        }.items():
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            checks[name] = {
                "returncode": completed.returncode,
                "output": (completed.stdout + completed.stderr).strip(),
            }

    ok = bool(executable) and checks.get("config") == "ok" and all(
        checks["required_files"].values()
    )
    checks["ok"] = ok
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run one Codex research worker")
    run_parser.add_argument("--session-id", required=True)
    run_parser.add_argument(
        "--directive-file", default=str(RESEARCH_DIR / "directive.yaml")
    )
    run_parser.add_argument("--dry-run", action="store_true")

    recover_parser = subparsers.add_parser(
        "recover", help="Resume a durable worker that ended before its final response"
    )
    recover_parser.add_argument("--session-id", required=True)
    recover_parser.add_argument("--iteration", required=True, type=int)

    analysis_parser = subparsers.add_parser(
        "analyze", help="Run a short read-only Luna analysis when direction is ambiguous"
    )
    analysis_parser.add_argument("--session-id", required=True)
    analysis_parser.add_argument("--question", required=True)

    subparsers.add_parser("doctor", help="Check local Codex CLI orchestration setup")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "analyze":
            return run_analysis(args)
        if args.command == "recover":
            return recover_worker(args)
        return run_worker(args)
    except (OSError, OrchestrationError, yaml.YAMLError) as exc:
        print(f"orchestration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
