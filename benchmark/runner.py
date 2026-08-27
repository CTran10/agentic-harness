from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmark.config import ModelSettings
from benchmark.integrations import BcovExporter, build_bcov_observation
from benchmark.process import ProcessResult, expand_command, run_bounded_command
from benchmark.summary import aggregate_results
from benchmark.tasks import BenchmarkTask, CommandSpec
from benchmark.telemetry import PeakMemorySampler
from harness import (
    AgentRunner,
    AgentRunResult,
    AgentTelemetry,
    HarnessConfiguration,
    prompt_hash,
    tool_schema_hash,
)
from model import LocalModel

_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MAX_PATCH_BYTES = 20 * 1024 * 1024
ModelFactory = Callable[[ModelSettings], Any]


#////////////////////
# Experiment Runner
#////////////////////

class ExperimentRunner:
    def __init__(
        self,
        *,
        model_settings: ModelSettings,
        results_root: str | Path = "results",
        model_factory: ModelFactory | None = None,
        bcov_configuration_map: dict[str, str] | None = None,
        bcov_exporter: BcovExporter | None = None,
    ) -> None:
        self.model_settings = model_settings
        self.results_root = Path(results_root).expanduser().resolve()
        self.model_factory = model_factory or _local_model
        self.bcov_configuration_map = dict(bcov_configuration_map or {})
        self.bcov_exporter = bcov_exporter

    def run(
        self,
        tasks: Sequence[BenchmarkTask],
        configurations: Sequence[HarnessConfiguration],
        *,
        experiment_id: str | None = None,
    ) -> Path:
        if not tasks:
            raise ValueError("At least one benchmark task is required.")
        if not configurations:
            raise ValueError("At least one harness configuration is required.")
        task_ids = [task.id for task in tasks]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("Benchmark task IDs must be unique within one experiment.")
        configuration_names = [configuration.name for configuration in configurations]
        if len(set(configuration_names)) != len(configuration_names):
            raise ValueError("Harness configurations must be unique within one experiment.")

        identifier = experiment_id or _new_experiment_id()
        if not _EXPERIMENT_ID.fullmatch(identifier):
            raise ValueError("Experiment ID contains unsupported characters.")

        experiment_root = self.results_root / identifier
        experiment_root.mkdir(mode=0o700, parents=True, exist_ok=False)
        artifacts_root = experiment_root / "artifacts"
        artifacts_root.mkdir(mode=0o700)
        runs_path = experiment_root / "runs.jsonl"
        summary_path = experiment_root / "summary.json"
        manifest_path = experiment_root / "manifest.json"

        started_at = _utc_now()
        manifest = self._manifest(
            identifier,
            started_at,
            tasks,
            configurations,
        )
        _atomic_json(manifest_path, manifest)

        model = self.model_factory(self.model_settings)
        rows: list[dict[str, Any]] = []
        for task in tasks:
            for configuration in configurations:
                row = self._run_once(
                    task,
                    configuration,
                    model,
                    artifacts_root,
                )
                _append_json_line(runs_path, row)
                rows.append(row)
                _atomic_json(summary_path, aggregate_results(rows))

        manifest["completed_at"] = _utc_now()
        manifest["run_count"] = len(rows)
        _atomic_json(manifest_path, manifest)
        return experiment_root

    def _run_once(
        self,
        task: BenchmarkTask,
        configuration: HarnessConfiguration,
        model: Any,
        artifacts_root: Path,
    ) -> dict[str, Any]:
        run_id = f"run_{uuid.uuid4().hex}"
        occurred_at = _utc_now()
        run_artifacts = artifacts_root / run_id
        run_artifacts.mkdir(mode=0o700)

        prepared_revision: str | None = None
        setup_result: ProcessResult | None = None
        grader_result: ProcessResult | None = None
        evidence_results: list[dict[str, object]] = []
        agent_result = _failed_agent_result("Task workspace was not prepared.")
        peak_memory: int | None = None
        peak_memory_source = "unavailable"
        preparation_error: str | None = None
        execution_error: str | None = None
        artifact_errors: list[str] = []

        with tempfile.TemporaryDirectory(prefix=f"local-agent-{run_id}-") as temporary:
            workspace = Path(temporary) / "workspace"
            try:
                prepared_revision = _prepare_workspace(
                    task.repository,
                    task.revision,
                    workspace,
                )
                if task.setup is not None:
                    setup_result = _run_spec(
                        task.setup,
                        workspace=workspace,
                        artifacts=run_artifacts,
                        output_name="setup.txt",
                    )
                    if setup_result.status != "passed":
                        raise RuntimeError(
                            f"Setup command {task.setup.id!r} ended with "
                            f"status {setup_result.status!r}."
                        )
                    setup_changes = _git_output(
                        workspace,
                        "status",
                        "--porcelain",
                        "--untracked-files=all",
                    )
                    if setup_changes:
                        raise RuntimeError(
                            "Task setup changed version-controlled workspace state: "
                            f"{setup_changes[:300]}"
                        )
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                preparation_error = str(error)[:500]
            else:
                sampler = PeakMemorySampler()
                try:
                    sampler.start()
                    agent_result = AgentRunner(
                        model,
                        configuration,
                        task.limits,
                    ).run(
                        task.prompt,
                        project_root=workspace,
                        test_command=expand_command(
                            task.test_command,
                            workspace=workspace,
                            artifacts=run_artifacts,
                        ),
                    )
                except Exception as error:
                    agent_result = _failed_agent_result(str(error)[:500])
                finally:
                    sampler.stop()
                    peak_memory = sampler.peak_memory
                    peak_memory_source = sampler.source

                try:
                    _write_agent_artifacts(run_artifacts, agent_result)
                except OSError as error:
                    artifact_errors.append(f"agent artifacts: {str(error)[:300]}")
                try:
                    _capture_repository_state(workspace, run_artifacts)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    artifact_errors.append(f"repository capture: {str(error)[:300]}")

                evidence_workspace: Path | None = None
                if artifact_errors:
                    execution_error = "Required benchmark artifact capture failed."
                elif task.evidence_commands:
                    candidate = Path(temporary) / "evidence-workspace"
                    try:
                        _prepare_evidence_workspace(
                            task.repository,
                            task.revision,
                            run_artifacts / "patch.diff",
                            candidate,
                        )
                    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                        artifact_errors.append(f"evidence workspace: {str(error)[:300]}")
                    else:
                        evidence_workspace = candidate

                if execution_error is None:
                    grader_result = _run_spec(
                        task.verifier,
                        workspace=workspace,
                        artifacts=run_artifacts,
                        output_name="external-verifier.txt",
                    )

                for command in task.evidence_commands:
                    if evidence_workspace is None:
                        result = _unavailable_evidence_result(
                            run_artifacts / f"evidence-{command.id}.txt"
                        )
                    else:
                        result = _run_spec(
                            command,
                            workspace=evidence_workspace,
                            artifacts=run_artifacts,
                            output_name=f"evidence-{command.id}.txt",
                        )
                    evidence_results.append(
                        {
                            "id": command.id,
                            "required": command.required,
                            **result.as_dict(),
                        }
                    )

        grader_error = preparation_error is None and execution_error is None and (
            grader_result is None or grader_result.status in {"error", "timeout"}
        )
        verified_success = grader_result is not None and grader_result.status == "passed"
        false_success = (
            agent_result.claimed_success
            and not verified_success
            and not grader_error
            and preparation_error is None
            and execution_error is None
        )
        failure_category = _failure_category(
            agent_result,
            verified_success=verified_success,
            grader_error=grader_error,
            false_success=false_success,
            preparation_error=preparation_error,
            execution_error=execution_error,
        )

        try:
            observability = self._observe(
                run_id=run_id,
                occurred_at=occurred_at,
                configuration=configuration,
                agent_result=agent_result,
                run_artifacts=run_artifacts,
                verified_success=verified_success,
                false_success=false_success,
                failure_category=failure_category,
                peak_memory_bytes=peak_memory,
            )
        except (OSError, ValueError, KeyError) as error:
            observability = {
                "status": "error",
                "reason": f"Observation export failed: {str(error)[:300]}",
            }

        telemetry = agent_result.telemetry.as_dict()
        return {
            "task_id": task.id,
            "configuration": configuration.name,
            "model": self.model_settings.identifier,
            "run_id": run_id,
            "verified_success": verified_success,
            "agent_completed": agent_result.agent_completed,
            "claimed_success": agent_result.claimed_success,
            "false_success": false_success,
            **telemetry,
            "peak_memory": peak_memory,
            "peak_memory_source": peak_memory_source,
            "termination_reason": agent_result.termination_reason,
            "failure_category": failure_category,
            "agent_error": agent_result.error,
            "preparation_error": preparation_error,
            "execution_error": execution_error,
            "artifact_errors": artifact_errors,
            "latest_tests_passed": agent_result.latest_tests_passed,
            "final_diff_inspected": agent_result.final_diff_inspected,
            "setup": setup_result.as_dict() if setup_result is not None else None,
            "grader": grader_result.as_dict() if grader_result is not None else None,
            "grader_error": grader_error,
            "evidence_commands": evidence_results,
            "observability": observability,
            "benchmark_version": task.benchmark_version,
            "task_metadata": task.metadata,
            "prepared_revision": prepared_revision,
            "started_at": occurred_at,
            "artifacts": str(run_artifacts),
        }

    def _observe(
        self,
        *,
        run_id: str,
        occurred_at: str,
        configuration: HarnessConfiguration,
        agent_result: AgentRunResult,
        run_artifacts: Path,
        verified_success: bool,
        false_success: bool,
        failure_category: str | None,
        peak_memory_bytes: int | None,
    ) -> dict[str, object]:
        configuration_id = self.bcov_configuration_map.get(configuration.name)
        if configuration_id is None:
            return {
                "status": "skipped",
                "reason": "No registered bcov configuration ID was mapped.",
            }

        payload = build_bcov_observation(
            run_id=run_id,
            configuration_id=configuration_id,
            occurred_at=occurred_at,
            agent_result=agent_result,
            verified_success=verified_success,
            false_success=false_success,
            failure_category=failure_category,
            peak_memory_bytes=peak_memory_bytes,
        )
        payload_path = run_artifacts / "bcov-observation.json"
        _atomic_json(payload_path, payload)
        if self.bcov_exporter is None:
            return {
                "status": "artifact_only",
                "configuration_id": configuration_id,
                "payload_path": str(payload_path),
            }
        return {
            "configuration_id": configuration_id,
            "payload_path": str(payload_path),
            **self.bcov_exporter.send(payload),
        }

    def _manifest(
        self,
        experiment_id: str,
        started_at: str,
        tasks: Sequence[BenchmarkTask],
        configurations: Sequence[HarnessConfiguration],
    ) -> dict[str, object]:
        return {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "started_at": started_at,
            "completed_at": None,
            "run_count": 0,
            "execution": "sequential",
            "primary_metric": "verified_pass_at_1",
            "model": self.model_settings.as_dict(),
            "harness_git_commit": _git_commit(Path(__file__).resolve().parents[1]),
            "runtime": _runtime_versions(),
            "configurations": [
                {
                    **configuration.as_dict(),
                    "prompt_hash": prompt_hash(configuration),
                    "tool_schema_hash": tool_schema_hash(configuration),
                    "bcov_configuration_id": self.bcov_configuration_map.get(
                        configuration.name
                    ),
                }
                for configuration in configurations
            ],
            "tasks": [task.manifest_entry() for task in tasks],
        }


#////////////////////
# Workspace and Grading
#////////////////////

def _prepare_workspace(source: Path, revision: str, destination: Path) -> str:
    if not source.is_dir():
        raise RuntimeError(f"Task repository is not a directory: {source}")
    top_level = _git_output(source, "rev-parse", "--show-toplevel")
    if Path(top_level).resolve() != source.resolve():
        raise RuntimeError("Task repository must point to the Git worktree root.")
    commit = _git_output(source, "rev-parse", "--verify", f"{revision}^{{commit}}")

    result = subprocess.run(
        ["git", "clone", "--quiet", "--no-hardlinks", str(source), str(destination)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=_git_environment(),
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Git clone failed.")
    _git_output(destination, "checkout", "--quiet", "--detach", commit)
    if _git_output(destination, "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Prepared task workspace was not clean.")
    return commit


def _capture_repository_state(workspace: Path, artifacts: Path) -> None:
    status = _git_output(
        workspace,
        "status",
        "--short",
        "--branch",
        "--untracked-files=all",
    )
    (artifacts / "working-tree-status.txt").write_text(
        (status or "Working tree clean.") + "\n",
        encoding="utf-8",
    )

    index_source = workspace / ".git" / "index"
    temporary_index = artifacts / ".capture-index"
    shutil.copy2(index_source, temporary_index)
    environment = _git_environment()
    environment["GIT_INDEX_FILE"] = str(temporary_index)
    try:
        add_result = subprocess.run(
            ["git", "add", "--all", "--", "."],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=environment,
        )
        if add_result.returncode != 0:
            raise RuntimeError(add_result.stderr.strip() or "Patch capture staging failed.")
        diff_result = subprocess.run(
            [
                "git",
                "diff",
                "--cached",
                "--binary",
                "--no-ext-diff",
                "--no-color",
                "HEAD",
                "--",
                ".",
            ],
            cwd=workspace,
            capture_output=True,
            timeout=30,
            check=False,
            env=environment,
        )
        if diff_result.returncode != 0:
            raise RuntimeError(diff_result.stderr.decode(errors="replace")[:500])
        if len(diff_result.stdout) > _MAX_PATCH_BYTES:
            raise RuntimeError("Resulting patch exceeds the 20 MiB artifact limit.")
        (artifacts / "patch.diff").write_bytes(diff_result.stdout)
    finally:
        temporary_index.unlink(missing_ok=True)


def _prepare_evidence_workspace(
    source: Path,
    revision: str,
    patch_path: Path,
    destination: Path,
) -> None:
    _prepare_workspace(source, revision, destination)
    if not patch_path.is_file():
        raise RuntimeError("Captured agent patch is unavailable.")
    if patch_path.stat().st_size == 0:
        return
    result = subprocess.run(
        ["git", "apply", "--binary", "--whitespace=nowarn", str(patch_path)],
        cwd=destination,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=_git_environment(),
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Evidence patch could not be applied.")


def _run_spec(
    specification: CommandSpec,
    *,
    workspace: Path,
    artifacts: Path,
    output_name: str,
) -> ProcessResult:
    result = run_bounded_command(
        expand_command(
            specification.command,
            workspace=workspace,
            artifacts=artifacts,
        ),
        cwd=workspace,
        timeout_seconds=specification.timeout_seconds,
        output_path=artifacts / output_name,
    )
    if result.exit_code not in specification.infrastructure_exit_codes:
        return result
    return ProcessResult(
        status="error",
        exit_code=result.exit_code,
        duration_seconds=result.duration_seconds,
        output_path=result.output_path,
        error=(
            f"Command {specification.id!r} reported an infrastructure failure "
            f"with exit code {result.exit_code}."
        ),
    )


def _unavailable_evidence_result(output_path: Path) -> ProcessResult:
    message = "Evidence workspace could not be prepared."
    with suppress(OSError):
        output_path.write_text(message + "\n", encoding="utf-8")
    return ProcessResult(
        status="error",
        exit_code=None,
        duration_seconds=0.0,
        output_path=str(output_path),
        error=message,
    )


#////////////////////
# Result Helpers
#////////////////////

def _failure_category(
    result: AgentRunResult,
    *,
    verified_success: bool,
    grader_error: bool,
    false_success: bool,
    preparation_error: str | None,
    execution_error: str | None,
) -> str | None:
    if verified_success:
        return None
    if (
        preparation_error is not None
        or execution_error is not None
        or result.termination_reason == "runtime_error"
    ):
        return "runtime_failure"
    if grader_error:
        return "grader_failure"
    if false_success:
        return "false_success"
    if result.termination_reason in {
        "timeout",
        "token_budget",
        "turn_budget",
        "tool_budget",
    }:
        return "budget_exhausted"
    if result.latest_tests_passed is False:
        return "verification_failure"
    if any(
        event.get("type") == "tool_call" and event.get("status") == "error"
        for event in result.telemetry.events
    ):
        return "tool_failure"
    return "unknown"


def _failed_agent_result(error: str) -> AgentRunResult:
    return AgentRunResult(
        agent_completed=False,
        claimed_success=False,
        final_answer="",
        termination_reason="runtime_error",
        error=error,
        latest_tests_passed=None,
        final_diff_inspected=False,
        telemetry=AgentTelemetry(),
    )


def _write_agent_artifacts(path: Path, result: AgentRunResult) -> None:
    (path / "final-answer.txt").write_text(result.final_answer, encoding="utf-8")
    with (path / "events.jsonl").open("x", encoding="utf-8") as output:
        for event in result.telemetry.events:
            output.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")


def _local_model(settings: ModelSettings) -> LocalModel:
    return LocalModel(
        settings.identifier,
        base_url=settings.base_url,
        temperature=settings.temperature,
        sampling_settings=settings.sampling_settings,
    )


def _new_experiment_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"experiment-{timestamp}-{uuid.uuid4().hex[:8]}"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _append_json_line(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
        output.flush()
        os.fsync(output.fileno())


def _git_output(workspace: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=_git_environment(),
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Git command failed.")
    return result.stdout.strip()


def _git_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for variable in (
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_WORK_TREE",
    ):
        environment.pop(variable, None)
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    return environment


def _git_commit(path: Path) -> str | None:
    try:
        return _git_output(path, "rev-parse", "HEAD")
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None


def _runtime_versions() -> dict[str, str | None]:
    try:
        openai_version = importlib.metadata.version("openai")
    except importlib.metadata.PackageNotFoundError:
        openai_version = None
    return {
        "python": sys.version.split()[0],
        "openai": openai_version,
    }
