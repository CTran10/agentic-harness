import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch as mock_patch

from benchmark.config import ModelSettings
from benchmark.integrations import build_bcov_observation
from benchmark.runner import ExperimentRunner
from benchmark.summary import aggregate_results
from benchmark.tasks import BenchmarkTask, CommandSpec
from benchmark.telemetry import PeakMemorySampler
from harness import AgentRunResult, AgentTelemetry, HarnessConfiguration, ResourceLimits
from model import ModelTurn


class FakeModel:
    model = "fake-model"

    def __init__(self, turns: list[ModelTurn]) -> None:
        self.turns = list(turns)
        self.messages: list[Any] = []

    def complete(
        self,
        messages,
        *,
        tools=None,
        timeout=None,
        max_output_tokens=None,
    ) -> ModelTurn:
        self.messages.append(messages)
        return self.turns.pop(0)

    def preflight(self, *, context_limit=None):
        return {
            "status": "passed",
            "requested_model": self.model,
            "response_model": self.model,
            "context_limit": context_limit,
        }


class NoPreflightModel:
    model = "fake-model"


class ProviderErrorModel(FakeModel):
    def __init__(self, error: Exception) -> None:
        super().__init__([])
        self.error = error

    def complete(self, *_args, **_kwargs) -> ModelTurn:
        raise self.error


class FailingPreflightModel:
    model = "fake-model"

    def __init__(self) -> None:
        self.preflight_calls = 0

    def preflight(self, *, context_limit=None):
        self.preflight_calls += 1
        raise RuntimeError("provider unavailable")


class BenchmarkTests(unittest.TestCase):
    def test_runner_grades_clean_clone_and_writes_all_result_layers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "source"
            repository.mkdir()
            _git(repository, "init", "-q")
            (repository / "value.txt").write_text("old\n", encoding="utf-8")
            _git(repository, "add", "value.txt")
            _git(
                repository,
                "-c",
                "user.name=Benchmark",
                "-c",
                "user.email=benchmark@example.invalid",
                "commit",
                "-qm",
                "baseline",
            )
            # Source dirt must never leak into the prepared benchmark clone.
            (repository / "uncommitted.txt").write_text("exclude me", encoding="utf-8")

            patch = """--- a/value.txt
+++ b/value.txt
@@ -1 +1 @@
-old
+new
"""
            model = FakeModel(
                [
                    ModelTurn(
                        message={
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "patch",
                                    "type": "function",
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": json.dumps({"patch": patch}),
                                    },
                                }
                            ],
                        },
                        response_model="fake-model",
                        finish_reason="tool_calls",
                        input_tokens=10,
                        output_tokens=4,
                        total_tokens=14,
                        reasoning_content="provider-visible reasoning",
                        reasoning_output_tokens=2,
                        provider_metrics={"generation_time_seconds": 1.25},
                    ),
                    ModelTurn(
                        message={
                            "role": "assistant",
                            "content": "Changed the value.\nTASK_STATUS: success",
                        },
                        response_model="fake-model",
                        finish_reason="stop",
                        input_tokens=8,
                        output_tokens=3,
                        total_tokens=11,
                    ),
                ]
            )
            verifier_script = (
                "from pathlib import Path; import sys; "
                "root=Path(sys.argv[1]); "
                "valid=root.joinpath('value.txt').read_text() == 'new\\n' "
                "and not root.joinpath('uncommitted.txt').exists(); "
                "root.joinpath('grader-side-effect.txt').write_text('hidden grader ran\\n'); "
                "raise SystemExit(0 if valid else 1)"
            )
            task = BenchmarkTask(
                id="change-value",
                prompt="Change value.txt from old to new.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                verifier=CommandSpec(
                    "hidden-tests",
                    (sys.executable, "-c", verifier_script, "{workspace}"),
                ),
                limits=ResourceLimits(),
                evidence_commands=(
                    CommandSpec(
                        "blackbox-contract-smoke",
                        (
                            sys.executable,
                            "-c",
                            "from pathlib import Path; "
                            "found=Path('grader-side-effect.txt').exists(); "
                            "raise SystemExit(1 if found else 0)",
                        ),
                        required=False,
                    ),
                ),
            )

            runtime_sampler = PeakMemorySampler(
                interval_seconds=60.0,
                reader=lambda: None,
            )
            runtime_sampler.source = "process_tree_rss"
            runtime_sampler.scope = "provider_process_tree:123"
            runner = ExperimentRunner(
                model_settings=ModelSettings(
                    identifier="fake-model",
                    provider="custom-provider",
                    api_version="custom-chat-v2",
                ),
                results_root=root / "results",
                model_factory=lambda _settings: model,
                bcov_configuration_map={"baseline": "sys_registered_baseline"},
            )
            with mock_patch(
                "benchmark.runner.process_tree_memory_sampler",
                return_value=runtime_sampler,
            ):
                experiment = runner.run(
                    [task],
                    [HarnessConfiguration(name="baseline")],
                    experiment_id="test-experiment",
                )

            row = json.loads((experiment / "runs.jsonl").read_text(encoding="utf-8"))
            manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
            schedule = json.loads((experiment / "schedule.json").read_text(encoding="utf-8"))
            summary = json.loads((experiment / "summary.json").read_text(encoding="utf-8"))
            analysis = json.loads((experiment / "analysis.json").read_text(encoding="utf-8"))
            artifacts = Path(row["artifacts"])

            self.assertEqual(row["schema_version"], 3)
            self.assertEqual(row["provider"], "custom-provider")
            self.assertEqual(row["provider_api_version"], "custom-chat-v2")
            self.assertEqual(
                row["model_claim_verification"]["provider"],
                "operator_declared",
            )
            self.assertEqual(row["sequence"], 1)
            self.assertEqual(row["replicate"], 1)
            self.assertEqual(row["configuration_position"], 1)
            self.assertEqual(len(row["patch_sha256"]), 64)
            self.assertTrue(row["verified_success"])
            self.assertTrue(row["agent_completed"])
            self.assertTrue(row["claimed_success"])
            self.assertFalse(row["false_success"])
            self.assertEqual(row["total_tokens"], 25)
            self.assertEqual(
                row["context_efficiency"]["measurement_scope"],
                "baseline_tool_context_proxy",
            )
            self.assertEqual(
                row["context_efficiency"]["context_acquisition_calls"],
                0,
            )
            self.assertIsNone(row["context_efficiency"]["context_precision"])
            self.assertIsNone(row["reasoning_output_tokens"])
            self.assertEqual(row["observed_reasoning_output_tokens"], 2)
            self.assertIsNone(row["provider_generation_time_seconds"])
            self.assertFalse(
                row["provider_metrics"]["generation_time_seconds"]["complete"]
            )
            self.assertEqual(summary["overall"]["verified_successes"], 1)
            self.assertEqual(
                summary["overall"]["context_efficiency"]["complete_run_count"],
                1,
            )
            self.assertEqual(
                summary["overall"]["provider_metric_distributions"],
                {},
            )
            self.assertGreaterEqual(
                row["total_run_wall_clock_time"],
                row["wall_clock_time"],
            )
            self.assertIn("grader", row["phase_timings"])
            self.assertEqual(row["memory"]["peak_bytes"], row["peak_memory"])
            self.assertIsNotNone(row["memory"]["average_bytes"])
            self.assertEqual(
                row["memory"]["peak_above_start_bytes"],
                row["peak_memory_above_start"],
            )
            self.assertEqual(row["runtime_memory"]["status"], "unavailable")
            self.assertGreaterEqual(
                row["runtime_memory"]["failed_sample_count"],
                1,
            )
            self.assertEqual(
                manifest["model_resource_boundaries"]["process_tree_rss"],
                "configured",
            )
            self.assertEqual(schedule["scheduled_run_count"], 1)
            self.assertEqual(manifest["execution"]["order"], "counterbalanced")
            self.assertEqual(len(manifest["outputs"]["runs"]["sha256"]), 64)
            self.assertEqual(manifest["provider"], "custom-provider")
            self.assertEqual(manifest["provider_api_version"], "custom-chat-v2")
            self.assertEqual(
                manifest["outputs"]["runs"]["sha256"],
                hashlib.sha256((experiment / "runs.jsonl").read_bytes()).hexdigest(),
            )
            self.assertEqual(analysis["unit_of_generalization"], "task")
            self.assertEqual(analysis["configurations"][0]["valid_runs"], 1)
            self.assertIn("new", (artifacts / "patch.diff").read_text(encoding="utf-8"))
            self.assertTrue((artifacts / "external-verifier.txt").is_file())
            self.assertTrue((artifacts / "model-transcript.jsonl").is_file())
            events = [
                json.loads(line)
                for line in (artifacts / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            tool_event = next(event for event in events if event["type"] == "tool_call")
            self.assertEqual(
                tool_event["resource_exposure"]["path_sha256s"],
                [hashlib.sha256(b"value.txt").hexdigest()],
            )
            self.assertEqual(
                tool_event["resource_exposure"]["region_sha256"],
                tool_event["result_sha256"],
            )
            transcript_path = artifacts / "model-transcript.jsonl"
            transcript = [
                json.loads(line)
                for line in transcript_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([entry["type"] for entry in transcript], [
                "model_turn",
                "tool_call",
                "model_turn",
            ])
            self.assertEqual(
                transcript[0]["reasoning_content"]["text"],
                "provider-visible reasoning",
            )
            transcript_receipt = row["artifact_receipts"]["model_transcript"]
            self.assertEqual(transcript_receipt["entry_count"], len(transcript))
            self.assertEqual(
                transcript_receipt["sha256"],
                hashlib.sha256(transcript_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(transcript_receipt["run_id"], row["run_id"])
            self.assertEqual(transcript_receipt["task_id"], row["task_id"])
            self.assertEqual(
                transcript_receipt["configuration"],
                row["configuration"],
            )
            self.assertEqual(transcript_receipt["replicate"], row["replicate"])
            self.assertFalse(
                row["artifact_receipts"]["final_answer"]["source"]["truncated"]
            )
            if sys.platform != "win32":
                for private_name in (
                    "final-answer.txt",
                    "events.jsonl",
                    "model-transcript.jsonl",
                ):
                    self.assertEqual(
                        (artifacts / private_name).stat().st_mode & 0o777,
                        0o600,
                    )
            self.assertTrue((artifacts / "evidence-blackbox-contract-smoke.txt").is_file())
            self.assertEqual(row["evidence_commands"][0]["status"], "passed")
            observation = json.loads(
                (artifacts / "bcov-observation.json").read_text(encoding="utf-8")
            )
            self.assertEqual(observation["status"], "success")
            self.assertEqual(observation["model_calls"][0]["provider"], "custom-provider")
            self.assertEqual(
                observation["model_calls"][0]["api_version"],
                "custom-chat-v2",
            )
            self.assertEqual(observation["model_calls"][0]["input_tokens"], 10)
            self.assertTrue(observation["benchmark_result"]["verified_success"])
            self.assertFalse(observation["benchmark_result"]["false_success"])
            self.assertNotIn("prompt", observation)
            self.assertNotIn("outcome", observation)
            manifest_text = json.dumps(manifest)
            self.assertNotIn(verifier_script, manifest_text)

    def test_preflight_failure_does_not_create_an_experiment_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "source"
            repository.mkdir()
            model = FailingPreflightModel()
            task = BenchmarkTask(
                id="preflight",
                prompt="Do nothing.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=("true",),
                verifier=CommandSpec("grader", ("true",)),
                limits=ResourceLimits(),
            )
            runner = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: model,
            )

            with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                runner.run(
                    [task],
                    [HarnessConfiguration(name="baseline")],
                    experiment_id="preflight-failure",
                )

            self.assertEqual(model.preflight_calls, 1)
            self.assertFalse((root / "results" / "preflight-failure").exists())

    def test_missing_preflight_fails_closed_before_creating_results(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "source"
            repository.mkdir()
            runner = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: NoPreflightModel(),
            )
            task = BenchmarkTask(
                id="missing-preflight",
                prompt="Do nothing.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=("true",),
                verifier=CommandSpec("grader", ("true",)),
                limits=ResourceLimits(),
            )

            with self.assertRaisesRegex(RuntimeError, "required provider preflight"):
                runner.run(
                    [task],
                    [HarnessConfiguration(name="baseline")],
                    experiment_id="missing-preflight",
                )

            self.assertFalse((root / "results" / "missing-preflight").exists())

    def test_provider_error_code_reaches_run_and_sensitivity_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "source"
            repository.mkdir()
            _git(repository, "init", "-q")
            (repository / "value.txt").write_text("stable\n", encoding="utf-8")
            _git(repository, "add", "value.txt")
            _git(
                repository,
                "-c",
                "user.name=Benchmark",
                "-c",
                "user.email=benchmark@example.invalid",
                "commit",
                "-qm",
                "baseline",
            )
            task = BenchmarkTask(
                id="provider-failure",
                prompt="Inspect the repository.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                verifier=CommandSpec(
                    "grader",
                    (sys.executable, "-c", "raise SystemExit(0)"),
                ),
                limits=ResourceLimits(),
            )

            experiment = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: ProviderErrorModel(
                    ConnectionError("provider unavailable")
                ),
            ).run(
                [task],
                [HarnessConfiguration(name="baseline")],
                experiment_id="provider-failure",
                bootstrap_samples=20,
            )

            row = json.loads((experiment / "runs.jsonl").read_text(encoding="utf-8"))
            summary = json.loads((experiment / "summary.json").read_text(encoding="utf-8"))

            self.assertEqual(row["provider_error_code"], "connection")
            self.assertFalse(row["verified_success"])
            self.assertEqual(summary["overall"]["verified_success_rate"], 0.0)
            self.assertEqual(summary["overall"]["valid_runs"], 0)
            self.assertEqual(
                summary["overall"]["excluded_run_reasons"],
                {"provider:connection": 1},
            )

    def test_required_evidence_failure_prevents_verified_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "source"
            repository.mkdir()
            _git(repository, "init", "-q")
            (repository / "value.txt").write_text("stable\n", encoding="utf-8")
            _git(repository, "add", "value.txt")
            _git(
                repository,
                "-c",
                "user.name=Benchmark",
                "-c",
                "user.email=benchmark@example.invalid",
                "commit",
                "-qm",
                "baseline",
            )
            model = FakeModel(
                [
                    ModelTurn(
                        message={
                            "role": "assistant",
                            "content": "Done.\nTASK_STATUS: success",
                        },
                        response_model="fake-model",
                        finish_reason="stop",
                        input_tokens=2,
                        output_tokens=2,
                        total_tokens=4,
                    )
                ]
            )
            task = BenchmarkTask(
                id="required-evidence",
                prompt="Inspect the repository.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                verifier=CommandSpec(
                    "grader",
                    (sys.executable, "-c", "raise SystemExit(0)"),
                ),
                limits=ResourceLimits(),
                evidence_commands=(
                    CommandSpec(
                        "required-evidence",
                        (sys.executable, "-c", "raise SystemExit(1)"),
                        required=True,
                    ),
                ),
            )

            experiment = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: model,
            ).run(
                [task],
                [HarnessConfiguration(name="baseline")],
                experiment_id="required-evidence",
                bootstrap_samples=20,
            )

            row = json.loads((experiment / "runs.jsonl").read_text(encoding="utf-8"))
            summary = json.loads((experiment / "summary.json").read_text(encoding="utf-8"))

            self.assertFalse(row["verified_success"])
            self.assertIn("Required evidence command", row["execution_error"])
            self.assertNotEqual(row["evidence_commands"][0]["status"], "passed")
            self.assertEqual(
                summary["overall"]["excluded_run_reasons"],
                {"infrastructure:execution": 1},
            )

    def test_existing_experiment_id_fails_before_provider_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "source"
            repository.mkdir()
            existing = root / "results" / "already-used"
            existing.mkdir(parents=True)
            model = FailingPreflightModel()
            task = BenchmarkTask(
                id="existing",
                prompt="Do nothing.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=("true",),
                verifier=CommandSpec("grader", ("true",)),
                limits=ResourceLimits(),
            )

            with self.assertRaises(FileExistsError):
                ExperimentRunner(
                    model_settings=ModelSettings(identifier="fake-model"),
                    results_root=root / "results",
                    model_factory=lambda _settings: model,
                ).run(
                    [task],
                    [HarnessConfiguration(name="baseline")],
                    experiment_id="already-used",
                )

            self.assertEqual(model.preflight_calls, 0)

    def test_runner_executes_every_task_configuration_replicate_assignment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "source"
            repository.mkdir()
            _git(repository, "init", "-q")
            (repository / "value.txt").write_text("stable\n", encoding="utf-8")
            _git(repository, "add", "value.txt")
            _git(
                repository,
                "-c",
                "user.name=Benchmark",
                "-c",
                "user.email=benchmark@example.invalid",
                "commit",
                "-qm",
                "baseline",
            )
            turn = ModelTurn(
                message={
                    "role": "assistant",
                    "content": "No change required.\nTASK_STATUS: success",
                },
                response_model="fake-model",
                finish_reason="stop",
                input_tokens=2,
                output_tokens=2,
                total_tokens=4,
            )
            model = FakeModel([turn, turn, turn, turn])
            task = BenchmarkTask(
                id="stable-task",
                prompt="Leave the valid repository unchanged.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                verifier=CommandSpec(
                    "hidden-tests",
                    (sys.executable, "-c", "raise SystemExit(0)"),
                ),
                limits=ResourceLimits(),
            )

            experiment = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: model,
            ).run(
                [task],
                [
                    HarnessConfiguration(name="baseline"),
                    HarnessConfiguration(name="context_only", context_engineering=True),
                ],
                experiment_id="repeated-experiment",
                replicates=2,
                execution_seed=11,
                bootstrap_samples=20,
            )

            rows = [
                json.loads(line)
                for line in (experiment / "runs.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            schedule = json.loads((experiment / "schedule.json").read_text(encoding="utf-8"))
            analysis = json.loads((experiment / "analysis.json").read_text(encoding="utf-8"))

            self.assertEqual(len(rows), 4)
            self.assertEqual(
                {
                    (row["task_id"], row["configuration"], row["replicate"])
                    for row in rows
                },
                {
                    ("stable-task", "baseline", 1),
                    ("stable-task", "baseline", 2),
                    ("stable-task", "context_only", 1),
                    ("stable-task", "context_only", 2),
                },
            )
            self.assertEqual(
                [row["sequence"] for row in rows],
                [assignment["sequence"] for assignment in schedule["assignments"]],
            )
            self.assertEqual(analysis["comparisons"][0]["matched_replicate_pairs"], 2)

    def test_false_success_requires_a_real_grader_rejection(self) -> None:
        rows = [
            {
                "configuration": "baseline",
                "verified_success": False,
                "agent_completed": True,
                "false_success": True,
                "total_tokens": 10,
                "wall_clock_time": 2,
                "model_turns": 1,
                "tool_calls": 0,
                "peak_memory": 100,
                "failure_category": "false_success",
            }
        ]
        summary = aggregate_results(rows)
        overall = cast(dict[str, object], summary["overall"])

        self.assertEqual(overall["false_success_rate"], 1.0)
        self.assertIsNone(overall["tokens_per_success"])
        self.assertEqual(
            overall["failure_counts_by_category"],
            {"false_success": 1},
        )

    def test_bcov_observation_contains_shapes_not_values(self) -> None:
        telemetry = AgentTelemetry(
            input_tokens=5,
            output_tokens=2,
            total_tokens=7,
            model_turns=1,
            tool_calls=1,
            wall_clock_time=1.5,
            events=[
                {
                    "type": "model_turn",
                    "sequence": 1,
                    "status": "completed",
                    "duration_seconds": 1.0,
                    "input_tokens": 5,
                    "output_tokens": 2,
                    "requested_model": "local",
                    "response_model": "local-v1",
                    "finish_reason": "tool_calls",
                },
                {
                    "type": "tool_call",
                    "sequence": 1,
                    "name": "read_file",
                    "status": "success",
                    "duration_seconds": 0.1,
                    "argument_shape": {"path": "string"},
                    "parent_model_sequence": 1,
                    "error_class": None,
                },
            ],
        )
        result = AgentRunResult(
            agent_completed=True,
            claimed_success=True,
            final_answer="secret final content",
            termination_reason="completed",
            error=None,
            latest_tests_passed=True,
            final_diff_inspected=True,
            telemetry=telemetry,
        )

        observation = build_bcov_observation(
            run_id="run_123",
            configuration_id="sys_123",
            occurred_at="2026-08-27T00:00:00Z",
            agent_result=result,
            provider="lm-studio",
            api_version="lm-studio-openai-chat-completions-v0",
        )
        encoded = json.dumps(observation)

        self.assertIn('"path": "string"', encoded)
        self.assertNotIn("secret final content", encoded)
        self.assertNotIn("tool_result", encoded)

    def test_bcov_observation_translates_failed_tool_status(self) -> None:
        telemetry = AgentTelemetry(
            input_tokens=5,
            output_tokens=2,
            total_tokens=7,
            model_turns=1,
            tool_calls=1,
            wall_clock_time=1.5,
            events=[
                {
                    "type": "model_turn",
                    "sequence": 1,
                    "status": "completed",
                    "duration_seconds": 1.0,
                    "input_tokens": 5,
                    "output_tokens": 2,
                    "requested_model": "local",
                    "response_model": "local-v1",
                    "finish_reason": "tool_calls",
                },
                {
                    "type": "tool_call",
                    "sequence": 1,
                    "name": "apply_patch",
                    "status": "error",
                    "duration_seconds": 0.1,
                    "argument_shape": {"patch": "string"},
                    "parent_model_sequence": 1,
                    "error_class": "ToolExecutionError",
                },
            ],
        )
        result = AgentRunResult(
            agent_completed=True,
            claimed_success=False,
            final_answer="",
            termination_reason="completed",
            error=None,
            latest_tests_passed=False,
            final_diff_inspected=False,
            telemetry=telemetry,
        )

        observation = build_bcov_observation(
            run_id="run_failed_tool",
            configuration_id="sys_123",
            occurred_at="2026-08-29T00:00:00Z",
            agent_result=result,
            provider="lm-studio",
            api_version="lm-studio-openai-chat-completions-v0",
        )

        tool_calls = cast(list[dict[str, object]], observation["tool_calls"])
        self.assertEqual(tool_calls[0]["status"], "failure")


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
