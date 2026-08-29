import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from benchmark.config import ModelSettings
from benchmark.integrations import build_bcov_observation
from benchmark.runner import ExperimentRunner
from benchmark.summary import aggregate_results
from benchmark.tasks import BenchmarkTask, CommandSpec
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
                        response_model="fake-model-v1",
                        finish_reason="tool_calls",
                        input_tokens=10,
                        output_tokens=4,
                        total_tokens=14,
                    ),
                    ModelTurn(
                        message={
                            "role": "assistant",
                            "content": "Changed the value.\nTASK_STATUS: success",
                        },
                        response_model="fake-model-v1",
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
                            "raise SystemExit(1 if Path('grader-side-effect.txt').exists() else 0)",
                        ),
                        required=False,
                    ),
                ),
            )

            experiment = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: model,
                bcov_configuration_map={"baseline": "sys_registered_baseline"},
            ).run(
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

            self.assertEqual(row["schema_version"], 2)
            self.assertEqual(row["sequence"], 1)
            self.assertEqual(row["replicate"], 1)
            self.assertEqual(row["configuration_position"], 1)
            self.assertEqual(len(row["patch_sha256"]), 64)
            self.assertTrue(row["verified_success"])
            self.assertTrue(row["agent_completed"])
            self.assertTrue(row["claimed_success"])
            self.assertFalse(row["false_success"])
            self.assertEqual(row["total_tokens"], 25)
            self.assertEqual(summary["overall"]["verified_successes"], 1)
            self.assertGreaterEqual(
                row["total_run_wall_clock_time"],
                row["wall_clock_time"],
            )
            self.assertIn("grader", row["phase_timings"])
            self.assertEqual(row["memory"]["peak_bytes"], row["peak_memory"])
            self.assertEqual(
                row["memory"]["peak_above_start_bytes"],
                row["peak_memory_above_start"],
            )
            self.assertEqual(schedule["scheduled_run_count"], 1)
            self.assertEqual(manifest["execution"]["order"], "counterbalanced")
            self.assertEqual(len(manifest["outputs"]["runs"]["sha256"]), 64)
            self.assertEqual(analysis["unit_of_generalization"], "task")
            self.assertEqual(analysis["configurations"][0]["valid_runs"], 1)
            self.assertIn("new", (artifacts / "patch.diff").read_text(encoding="utf-8"))
            self.assertTrue((artifacts / "external-verifier.txt").is_file())
            self.assertTrue((artifacts / "evidence-blackbox-contract-smoke.txt").is_file())
            self.assertEqual(row["evidence_commands"][0]["status"], "passed")
            observation = json.loads(
                (artifacts / "bcov-observation.json").read_text(encoding="utf-8")
            )
            self.assertEqual(observation["status"], "success")
            self.assertEqual(observation["model_calls"][0]["input_tokens"], 10)
            self.assertTrue(observation["benchmark_result"]["verified_success"])
            self.assertFalse(observation["benchmark_result"]["false_success"])
            self.assertNotIn("prompt", observation)
            self.assertNotIn("outcome", observation)
            manifest_text = json.dumps(manifest)
            self.assertNotIn(verifier_script, manifest_text)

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
                response_model="fake-model-v1",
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
        )
        encoded = json.dumps(observation)

        self.assertIn('"path": "string"', encoded)
        self.assertNotIn("secret final content", encoded)
        self.assertNotIn("tool_result", encoded)


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
