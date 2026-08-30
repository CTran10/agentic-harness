from __future__ import annotations

import hashlib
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
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

from benchmark.analysis import analyze_results
from benchmark.config import (
    DEFAULT_MODEL_API_VERSION,
    DEFAULT_MODEL_PROVIDER,
    ModelSettings,
)
from benchmark.context_efficiency import baseline_context_efficiency
from benchmark.integrations import BcovExporter, build_bcov_observation
from benchmark.process import ProcessResult, expand_command, run_bounded_command
from benchmark.schedule import (
    ExecutionOrder,
    RunAssignment,
    build_execution_schedule,
)
from benchmark.summary import aggregate_results
from benchmark.tasks import BenchmarkTask, CommandSpec
from benchmark.telemetry import (
    PeakMemorySampler,
    discover_listener_pid,
    process_tree_memory_sampler,
)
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
        model_runtime_pid: int | None = None,
    ) -> None:
        self.model_settings = model_settings
        self.results_root = Path(results_root).expanduser().resolve()
        self.model_factory = model_factory or _local_model
        self.bcov_configuration_map = dict(bcov_configuration_map or {})
        self.bcov_exporter = bcov_exporter
        if model_runtime_pid is not None and (
            isinstance(model_runtime_pid, bool)
            or not isinstance(model_runtime_pid, int)
            or model_runtime_pid <= 0
        ):
            raise ValueError("model_runtime_pid must be a positive integer or null.")
        self.model_runtime_pid = model_runtime_pid

    def run(
        self,
        tasks: Sequence[BenchmarkTask],
        configurations: Sequence[HarnessConfiguration],
        *,
        experiment_id: str | None = None,
        replicates: int = 1,
        execution_order: ExecutionOrder = "counterbalanced",
        execution_seed: int = 0,
        confidence_level: float = 0.95,
        bootstrap_samples: int = 5_000,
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
        schedule = build_execution_schedule(
            tasks,
            configurations,
            replicates=replicates,
            order=execution_order,
            seed=execution_seed,
        )
        # Validate analysis settings before creating a result directory or running a model.
        analyze_results(
            [],
            configuration_order=configuration_names,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=execution_seed,
        )

        identifier = experiment_id or _new_experiment_id()
        if not _EXPERIMENT_ID.fullmatch(identifier):
            raise ValueError("Experiment ID contains unsupported characters.")
        experiment_root = self.results_root / identifier
        if experiment_root.exists():
            raise FileExistsError(
                f"Experiment result directory already exists: {experiment_root}"
            )

        # A failed provider check must not reserve an experiment ID or create stale output.
        model = self.model_factory(self.model_settings)
        preflight = _preflight_model(model, self.model_settings.context_limit)
        runtime_process_id = self.model_runtime_pid or discover_listener_pid(
            self.model_settings.base_url
        )
        runtime_process_id_source = (
            "explicit"
            if self.model_runtime_pid is not None
            else "auto_detected"
            if runtime_process_id is not None
            else "unavailable"
        )

        experiment_root.mkdir(mode=0o700, parents=True, exist_ok=False)
        artifacts_root = experiment_root / "artifacts"
        artifacts_root.mkdir(mode=0o700)
        runs_path = experiment_root / "runs.jsonl"
        summary_path = experiment_root / "summary.json"
        analysis_path = experiment_root / "analysis.json"
        manifest_path = experiment_root / "manifest.json"
        schedule_path = experiment_root / "schedule.json"

        schedule_payload = {
            "schema_version": 1,
            "order": execution_order,
            "seed": execution_seed,
            "replicates": replicates,
            "scheduled_run_count": len(schedule),
            "assignments": [assignment.as_dict() for assignment in schedule],
        }
        _atomic_json(schedule_path, schedule_payload)
        schedule_sha256 = _file_sha256(schedule_path)

        started_at = _utc_now()
        manifest = self._manifest(
            identifier,
            started_at,
            tasks,
            configurations,
            schedule_payload=schedule_payload,
            schedule_sha256=schedule_sha256,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            preflight=preflight,
            runtime_process_id=runtime_process_id,
            runtime_process_id_source=runtime_process_id_source,
        )
        _atomic_json(manifest_path, manifest)

        rows: list[dict[str, Any]] = []
        for assignment in schedule:
            row = self._run_once(
                assignment,
                model,
                artifacts_root,
                runtime_process_id=runtime_process_id,
                runtime_process_id_source=runtime_process_id_source,
            )
            _append_json_line(runs_path, row)
            rows.append(row)
            _atomic_json(summary_path, aggregate_results(rows))

        analysis = analyze_results(
            rows,
            configuration_order=configuration_names,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=execution_seed,
        )
        _atomic_json(analysis_path, analysis)

        manifest["completed_at"] = _utc_now()
        manifest["run_count"] = len(rows)
        manifest["outputs"] = {
            "schedule": {"path": "schedule.json", "sha256": schedule_sha256},
            "runs": {"path": "runs.jsonl", "sha256": _file_sha256(runs_path)},
            "summary": {
                "path": "summary.json",
                "sha256": _file_sha256(summary_path),
            },
            "analysis": {
                "path": "analysis.json",
                "sha256": _file_sha256(analysis_path),
            },
        }
        _atomic_json(manifest_path, manifest)
        return experiment_root

    def _run_once(
        self,
        assignment: RunAssignment,
        model: Any,
        artifacts_root: Path,
        *,
        runtime_process_id: int | None,
        runtime_process_id_source: str,
    ) -> dict[str, Any]:
        task = assignment.task
        configuration = assignment.configuration
        run_started = monotonic()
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
        memory: dict[str, object] = {
            "status": "unavailable",
            "source": "unavailable",
            "scope": "unavailable",
            "unit": "bytes",
            "sampling_window": "agent",
            "start_bytes": None,
            "peak_bytes": None,
            "end_bytes": None,
            "average_bytes": None,
            "sample_count": 0,
            "failed_sample_count": 0,
            "last_error": None,
            "peak_above_start_bytes": None,
            "host_total_bytes": None,
        }
        runtime_memory: dict[str, object] = {
            "status": "unavailable",
            "source": "unavailable",
            "scope": "provider_process_tree",
            "unit": "bytes",
            "sampling_window": "agent",
            "process_id": runtime_process_id,
            "process_id_source": runtime_process_id_source,
            "start_bytes": None,
            "peak_bytes": None,
            "end_bytes": None,
            "average_bytes": None,
            "sample_count": 0,
            "failed_sample_count": 0,
            "last_error": None,
            "peak_above_start_bytes": None,
            "host_total_bytes": None,
        }
        phase_timings = {
            "workspace_preparation": 0.0,
            "setup": 0.0,
            "agent": 0.0,
            "artifact_capture": 0.0,
            "evidence_workspace_preparation": 0.0,
            "grader": 0.0,
            "evidence": 0.0,
            "observability": 0.0,
        }
        preparation_error: str | None = None
        execution_error: str | None = None
        artifact_errors: list[str] = []
        artifact_receipts: dict[str, dict[str, object]] = {}

        with tempfile.TemporaryDirectory(prefix=f"local-agent-{run_id}-") as temporary:
            workspace = Path(temporary) / "workspace"
            try:
                phase_started = monotonic()
                try:
                    prepared_revision = _prepare_workspace(
                        task.repository,
                        task.revision,
                        workspace,
                    )
                finally:
                    phase_timings["workspace_preparation"] = (
                        monotonic() - phase_started
                    )
                if task.setup is not None:
                    phase_started = monotonic()
                    try:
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
                    finally:
                        phase_timings["setup"] = monotonic() - phase_started
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                preparation_error = str(error)[:500]
            else:
                sampler = PeakMemorySampler()
                runtime_sampler = (
                    process_tree_memory_sampler(runtime_process_id)
                    if runtime_process_id is not None
                    else None
                )
                phase_started = monotonic()
                try:
                    sampler.start()
                    if runtime_sampler is not None:
                        runtime_sampler.start()
                    agent_result = AgentRunner(
                        model,
                        configuration,
                        task.limits,
                        context_limit=self.model_settings.context_limit,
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
                    if runtime_sampler is not None:
                        runtime_sampler.stop()
                    sampler.stop()
                    phase_timings["agent"] = monotonic() - phase_started
                    peak_memory = sampler.peak_memory
                    peak_memory_source = sampler.source
                    memory = {
                        **sampler.as_dict(),
                        "sampling_window": "agent",
                    }
                    if runtime_sampler is not None:
                        runtime_memory = {
                            **runtime_sampler.as_dict(),
                            "sampling_window": "agent",
                            "process_id": runtime_process_id,
                            "process_id_source": runtime_process_id_source,
                        }

                phase_started = monotonic()
                try:
                    artifact_receipts = _write_agent_artifacts(
                        run_artifacts,
                        agent_result,
                        run_id=run_id,
                        task_id=task.id,
                        configuration=configuration.name,
                        replicate=assignment.replicate,
                    )
                except OSError as error:
                    artifact_errors.append(f"agent artifacts: {str(error)[:300]}")
                try:
                    _capture_repository_state(workspace, run_artifacts)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    artifact_errors.append(f"repository capture: {str(error)[:300]}")
                finally:
                    phase_timings["artifact_capture"] = monotonic() - phase_started

                evidence_workspace: Path | None = None
                if artifact_errors:
                    execution_error = "Required benchmark artifact capture failed."
                elif task.evidence_commands:
                    candidate = Path(temporary) / "evidence-workspace"
                    phase_started = monotonic()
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
                    finally:
                        phase_timings["evidence_workspace_preparation"] = (
                            monotonic() - phase_started
                        )

                if execution_error is None:
                    phase_started = monotonic()
                    try:
                        grader_result = _run_spec(
                            task.verifier,
                            workspace=workspace,
                            artifacts=run_artifacts,
                            output_name="external-verifier.txt",
                        )
                    finally:
                        phase_timings["grader"] = monotonic() - phase_started

                phase_started = monotonic()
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
                            run_id=run_id,
                        )
                    evidence_results.append(
                        {
                            "id": command.id,
                            "required": command.required,
                            **result.as_dict(),
                        }
                    )
                phase_timings["evidence"] = monotonic() - phase_started
                required_evidence_failure = next(
                    (
                        result
                        for result in evidence_results
                        if result["required"] and result.get("status") != "passed"
                    ),
                    None,
                )
                if required_evidence_failure is not None and execution_error is None:
                    execution_error = (
                        "Required evidence command "
                        f"{required_evidence_failure['id']!r} did not pass."
                    )

        grader_error = preparation_error is None and execution_error is None and (
            grader_result is None or grader_result.status in {"error", "timeout"}
        )
        verified_success = (
            preparation_error is None
            and execution_error is None
            and agent_result.agent_completed
            and agent_result.termination_reason == "completed"
            and grader_result is not None
            and grader_result.status == "passed"
        )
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

        phase_started = monotonic()
        try:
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
        finally:
            phase_timings["observability"] = monotonic() - phase_started

        telemetry = agent_result.telemetry.as_dict()
        telemetry["context_efficiency"] = baseline_context_efficiency(
            agent_result.telemetry.events
        )
        provider_metrics = telemetry.get("provider_metrics")
        external_command_time = sum(
            result.duration_seconds
            for result in (setup_result, grader_result)
            if result is not None
        ) + sum(
            float(result.get("duration_seconds", 0.0)) for result in evidence_results
        )
        return {
            "schema_version": 3,
            "sequence": assignment.sequence,
            "replicate": assignment.replicate,
            "configuration_position": assignment.configuration_position,
            "task_id": task.id,
            "configuration": configuration.name,
            "model": self.model_settings.identifier,
            "provider": self.model_settings.provider,
            "provider_api_version": self.model_settings.api_version,
            "model_claim_verification": _model_claim_verification(
                self.model_settings
            ),
            "run_id": run_id,
            "verified_success": verified_success,
            "agent_completed": agent_result.agent_completed,
            "claimed_success": agent_result.claimed_success,
            "false_success": false_success,
            **telemetry,
            "peak_memory": peak_memory,
            "peak_memory_source": peak_memory_source,
            "peak_memory_above_start": memory["peak_above_start_bytes"],
            "average_memory": memory["average_bytes"],
            "memory": memory,
            "runtime_peak_memory": runtime_memory["peak_bytes"],
            "runtime_average_memory": runtime_memory["average_bytes"],
            "runtime_memory": runtime_memory,
            "provider_time_to_first_token_seconds": _provider_metric_mean(
                provider_metrics,
                "time_to_first_token_seconds",
            ),
            "provider_generation_time_seconds": _provider_metric_mean(
                provider_metrics,
                "generation_time_seconds",
            ),
            "provider_reasoning_time_seconds": _provider_metric_mean(
                provider_metrics,
                "reasoning_time_seconds",
            ),
            "provider_tokens_per_second": _provider_metric_mean(
                provider_metrics,
                "tokens_per_second",
            ),
            "model_resources": {
                "kv_cache": {
                    "size_bytes": None,
                    "source": "provider_not_exposed",
                },
                "runtime_buffers": {
                    "peak_bytes": None,
                    "average_bytes": None,
                    "source": "provider_not_exposed",
                },
                "provider_process_tree_memory": runtime_memory,
            },
            "total_run_wall_clock_time": monotonic() - run_started,
            "external_command_wall_clock_time": external_command_time,
            "phase_timings": phase_timings,
            "termination_reason": agent_result.termination_reason,
            "failure_category": failure_category,
            "provider_error_code": _provider_error_code(agent_result),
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
            "patch_sha256": _optional_file_sha256(run_artifacts / "patch.diff"),
            "artifact_receipts": artifact_receipts,
            "started_at": occurred_at,
            "completed_at": _utc_now(),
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
            provider=self.model_settings.provider,
            api_version=self.model_settings.api_version,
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
        *,
        schedule_payload: dict[str, object],
        schedule_sha256: str,
        confidence_level: float,
        bootstrap_samples: int,
        preflight: dict[str, object],
        runtime_process_id: int | None,
        runtime_process_id_source: str,
    ) -> dict[str, object]:
        return {
            "schema_version": 3,
            "experiment_id": experiment_id,
            "started_at": started_at,
            "completed_at": None,
            "run_count": 0,
            "execution": {
                "mode": "sequential",
                "order": schedule_payload["order"],
                "seed": schedule_payload["seed"],
                "replicates": schedule_payload["replicates"],
                "scheduled_run_count": schedule_payload["scheduled_run_count"],
                "schedule_path": "schedule.json",
                "schedule_sha256": schedule_sha256,
            },
            "primary_metric": "verified_pass_at_1",
            "analysis": {
                "path": "analysis.json",
                "unit_of_generalization": "task",
                "confidence_level": confidence_level,
                "bootstrap_samples": bootstrap_samples,
                "seed": schedule_payload["seed"],
            },
            "model": self.model_settings.as_dict(),
            "provider": self.model_settings.provider,
            "provider_api_version": self.model_settings.api_version,
            "model_claim_verification": _model_claim_verification(
                self.model_settings
            ),
            "model_preflight": preflight,
            "model_runtime_process_id": runtime_process_id,
            "model_runtime_process_id_source": runtime_process_id_source,
            "model_resource_boundaries": {
                "kv_cache_bytes": "provider_not_exposed",
                "runtime_buffer_bytes": "provider_not_exposed",
                "process_tree_rss": (
                    "configured" if runtime_process_id is not None else "unavailable"
                ),
            },
            "harness_git_commit": _git_commit(Path(__file__).resolve().parents[1]),
            "harness_git_clean": _git_clean(Path(__file__).resolve().parents[1]),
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
    run_id: str | None = None,
) -> ProcessResult:
    result = run_bounded_command(
        expand_command(
            specification.command,
            workspace=workspace,
            artifacts=artifacts,
            run_id=run_id,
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
        or result.termination_reason
        in {"runtime_error", "provider_error", "context_contract_error"}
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
        "context_budget",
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


def _write_agent_artifacts(
    path: Path,
    result: AgentRunResult,
    *,
    run_id: str,
    task_id: str,
    configuration: str,
    replicate: int,
) -> dict[str, dict[str, object]]:
    answer_path = path / "final-answer.txt"
    answer_path.write_text(result.final_answer, encoding="utf-8")
    answer_path.chmod(0o600)
    events_path = path / "events.jsonl"
    with events_path.open("x", encoding="utf-8") as output:
        for event in result.telemetry.events:
            output.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
    events_path.chmod(0o600)
    transcript_path = path / "model-transcript.jsonl"
    with transcript_path.open("x", encoding="utf-8") as output:
        for entry in result.transcript:
            output.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
    transcript_path.chmod(0o600)
    identity: dict[str, object] = {
        "run_id": run_id,
        "task_id": task_id,
        "configuration": configuration,
        "replicate": replicate,
    }
    return {
        "final_answer": {
            **identity,
            "path": answer_path.name,
            "sha256": _file_sha256(answer_path),
            "source": result.final_answer_receipt,
        },
        "events": {
            **identity,
            "path": events_path.name,
            "sha256": _file_sha256(events_path),
            "entry_count": len(result.telemetry.events),
        },
        "model_transcript": {
            **identity,
            "path": transcript_path.name,
            "sha256": _file_sha256(transcript_path),
            "entry_count": len(result.transcript),
        },
    }


def _preflight_model(model: object, context_limit: int | None) -> dict[str, object]:
    preflight = getattr(model, "preflight", None)
    if not callable(preflight):
        raise RuntimeError("Benchmark model does not implement required provider preflight.")
    receipt = preflight(context_limit=context_limit)
    if not isinstance(receipt, dict) or receipt.get("status") != "passed":
        raise RuntimeError("Model preflight did not return a passing receipt.")
    return receipt


def _local_model(settings: ModelSettings) -> LocalModel:
    return LocalModel(
        settings.identifier,
        base_url=settings.base_url,
        temperature=settings.temperature,
        sampling_settings=settings.sampling_settings,
    )


def _model_claim_verification(settings: ModelSettings) -> dict[str, str]:
    return {
        "identifier": "provider_verified_preflight_and_measured_turns",
        "context_limit": (
            "provider_capacity_verified"
            if settings.context_limit is not None
            else "not_declared"
        ),
        "provider": "operator_declared",
        "api_version": (
            "operator_declared_known_endpoint_validated"
            if (
                settings.provider == DEFAULT_MODEL_PROVIDER
                and settings.api_version == DEFAULT_MODEL_API_VERSION
                and urlsplit(settings.base_url).path.rstrip("/") == "/api/v0"
            )
            else "operator_declared"
        ),
        "revision": (
            "operator_declared_unverified"
            if settings.revision is not None
            else "not_declared"
        ),
        "quantization": (
            "operator_declared_unverified"
            if settings.quantization is not None
            else "not_declared"
        ),
    }


def _provider_metric_mean(metrics: object, name: str) -> float | None:
    if not isinstance(metrics, dict):
        return None
    summary = metrics.get(name)
    if not isinstance(summary, dict):
        return None
    if summary.get("complete") is not True:
        return None
    value = summary.get("mean")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _provider_error_code(result: AgentRunResult) -> str | None:
    if result.termination_reason != "provider_error":
        return None
    for event in reversed(result.telemetry.events):
        value = event.get("error_code")
        if event.get("type") == "model_turn" and isinstance(value, str):
            return value
    return "provider_failure"


def _new_experiment_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"experiment-{timestamp}-{uuid.uuid4().hex[:8]}"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_file_sha256(path: Path) -> str | None:
    try:
        return _file_sha256(path)
    except OSError:
        return None


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.chmod(0o600)
    os.replace(temporary, path)


def _append_json_line(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as output:
        path.chmod(0o600)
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


def _git_clean(path: Path) -> bool | None:
    try:
        return not bool(
            _git_output(path, "status", "--porcelain", "--untracked-files=all")
        )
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
