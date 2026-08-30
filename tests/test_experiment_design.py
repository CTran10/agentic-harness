import unittest
from collections import Counter, defaultdict
from pathlib import Path

from benchmark.analysis import analyze_results
from benchmark.schedule import build_execution_schedule
from benchmark.tasks import BenchmarkTask, CommandSpec
from harness import HarnessConfiguration, ResourceLimits


class ExecutionScheduleTests(unittest.TestCase):
    def test_counterbalanced_schedule_is_reproducible_and_position_balanced(self) -> None:
        tasks = [_task("task-a"), _task("task-b")]
        configurations = [
            HarnessConfiguration(name="baseline"),
            HarnessConfiguration(name="context_only", context_engineering=True),
            HarnessConfiguration(name="verification_only", verification=True),
        ]

        first = build_execution_schedule(
            tasks,
            configurations,
            replicates=6,
            order="counterbalanced",
            seed=1729,
        )
        repeated = build_execution_schedule(
            tasks,
            configurations,
            replicates=6,
            order="counterbalanced",
            seed=1729,
        )
        changed_seed = build_execution_schedule(
            tasks,
            configurations,
            replicates=6,
            order="counterbalanced",
            seed=1730,
        )

        self.assertEqual(
            [assignment.as_dict() for assignment in first],
            [assignment.as_dict() for assignment in repeated],
        )
        self.assertNotEqual(
            [assignment.as_dict() for assignment in first],
            [assignment.as_dict() for assignment in changed_seed],
        )
        self.assertEqual(len(first), 36)
        self.assertEqual([assignment.sequence for assignment in first], list(range(1, 37)))

        positions: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
        counts: Counter[tuple[str, str, int]] = Counter()
        for assignment in first:
            positions[(assignment.task.id, assignment.configuration.name)][
                assignment.configuration_position
            ] += 1
            counts[
                (
                    assignment.task.id,
                    assignment.configuration.name,
                    assignment.replicate,
                )
            ] += 1

        self.assertTrue(all(count == 1 for count in counts.values()))
        self.assertEqual(len(counts), 36)
        self.assertTrue(
            all(counter == Counter({1: 2, 2: 2, 3: 2}) for counter in positions.values())
        )

    def test_schedule_rejects_unsafe_replicate_and_seed_values(self) -> None:
        task = _task("task-a")
        configuration = HarnessConfiguration(name="baseline")

        with self.assertRaisesRegex(ValueError, "replicates"):
            build_execution_schedule([task], [configuration], replicates=0)
        with self.assertRaisesRegex(ValueError, "seed"):
            build_execution_schedule([task], [configuration], seed=True)

    def test_randomized_schedule_records_relative_configuration_position(self) -> None:
        tasks = [_task("task-a"), _task("task-b")]
        configurations = [
            HarnessConfiguration(name="baseline"),
            HarnessConfiguration(name="context_only", context_engineering=True),
            HarnessConfiguration(name="planning_only", planning=True),
        ]

        schedule = build_execution_schedule(
            tasks,
            configurations,
            replicates=2,
            order="randomized",
            seed=44,
        )
        positions: dict[tuple[str, int], list[int]] = defaultdict(list)
        for assignment in schedule:
            positions[(assignment.task.id, assignment.replicate)].append(
                assignment.configuration_position
            )

        self.assertTrue(all(values == [1, 2, 3] for values in positions.values()))


class StatisticalAnalysisTests(unittest.TestCase):
    def test_analysis_clusters_replicates_by_task_and_reports_paired_deltas(self) -> None:
        rows = [
            _row("task-a", "baseline", 1, False, tokens=10, total_time=10),
            _row("task-a", "candidate", 1, True, tokens=8, total_time=8),
            _row("task-a", "baseline", 2, False, tokens=12, total_time=12),
            _row("task-a", "candidate", 2, True, tokens=10, total_time=10),
            _row("task-b", "baseline", 1, True, tokens=20, total_time=20),
            _row("task-b", "candidate", 1, True, tokens=30, total_time=30),
            _row("task-b", "baseline", 2, True, tokens=22, total_time=22),
            _row("task-b", "candidate", 2, False, tokens=20, total_time=20),
        ]

        analysis = analyze_results(
            rows,
            configuration_order=("baseline", "candidate"),
            confidence_level=0.95,
            bootstrap_samples=500,
            seed=99,
        )
        comparison = analysis["comparisons"][0]

        self.assertEqual(analysis["unit_of_generalization"], "task")
        self.assertEqual(comparison["task_count"], 2)
        self.assertEqual(comparison["matched_replicate_pairs"], 4)
        self.assertEqual(comparison["excluded_pair_count"], 0)
        self.assertAlmostEqual(comparison["verified_success_rate_delta"], 0.25)
        self.assertEqual(
            comparison["task_direction_counts"],
            {"candidate_better": 1, "baseline_better": 1, "tied": 0},
        )
        self.assertEqual(comparison["sign_test_p_value"], 1.0)
        self.assertEqual(comparison["holm_adjusted_p_value"], 1.0)
        self.assertAlmostEqual(
            comparison["metric_deltas"]["total_tokens"]["mean_task_delta"],
            1.0,
        )
        self.assertAlmostEqual(
            comparison["metric_deltas"]["total_run_wall_clock_time"][
                "mean_task_delta"
            ],
            1.0,
        )
        self.assertAlmostEqual(
            comparison["metric_deltas"]["context_exposure_estimated_tokens"][
                "mean_task_delta"
            ],
            1.0,
        )
        interval = comparison["verified_success_rate_delta_interval"]
        self.assertLessEqual(interval["lower"], 0.25)
        self.assertGreaterEqual(interval["upper"], 0.25)

    def test_infrastructure_failures_are_excluded_and_counted(self) -> None:
        rows = [
            _row("task-a", "baseline", 1, True),
            _row("task-a", "candidate", 1, False, grader_error=True),
            _row("task-b", "baseline", 1, False),
            _row("task-b", "candidate", 1, True),
        ]

        analysis = analyze_results(
            rows,
            configuration_order=("baseline", "candidate"),
            bootstrap_samples=200,
            seed=7,
        )
        comparison = analysis["comparisons"][0]

        self.assertEqual(comparison["matched_replicate_pairs"], 2)
        self.assertEqual(comparison["valid_only_matched_replicate_pairs"], 1)
        self.assertEqual(comparison["excluded_pair_count"], 1)
        self.assertEqual(
            comparison["excluded_pair_reasons"],
            {"infrastructure:grader": 1},
        )
        self.assertEqual(comparison["verified_success_rate_delta"], 0.0)
        self.assertEqual(
            comparison["valid_only_verified_success_rate_delta"],
            1.0,
        )

    def test_transient_and_context_failures_remain_in_primary_effect(self) -> None:
        cases = (
            ("provider_error", "connection", "provider:connection"),
            ("context_contract_error", None, "context_contract"),
        )
        for termination_reason, provider_error_code, exclusion_reason in cases:
            with self.subTest(termination_reason=termination_reason):
                rows = [
                    _row(
                        "task-a",
                        "baseline",
                        1,
                        False,
                        termination_reason=termination_reason,
                        provider_error_code=provider_error_code,
                    ),
                    _row("task-a", "candidate", 1, True),
                ]

                analysis = analyze_results(
                    rows,
                    configuration_order=("baseline", "candidate"),
                    bootstrap_samples=20,
                )
                baseline = analysis["configurations"][0]
                comparison = analysis["comparisons"][0]

                self.assertEqual(baseline["raw_verified_success_rate"], 0.0)
                self.assertIsNone(
                    baseline["valid_only_raw_verified_success_rate"]
                )
                self.assertEqual(comparison["matched_replicate_pairs"], 1)
                self.assertEqual(
                    comparison["verified_success_rate_delta"],
                    1.0,
                )
                self.assertEqual(
                    comparison["valid_only_matched_replicate_pairs"],
                    0,
                )
                self.assertIsNone(
                    comparison["valid_only_verified_success_rate_delta"]
                )
                self.assertEqual(
                    comparison["excluded_pair_reasons"],
                    {exclusion_reason: 1},
                )

    def test_deterministic_provider_failures_remain_in_sensitivity_effect(self) -> None:
        rows = [
            _row(
                "task-a",
                "baseline",
                1,
                False,
                termination_reason="provider_error",
                provider_error_code="authentication",
            ),
            _row("task-a", "candidate", 1, True),
        ]

        analysis = analyze_results(
            rows,
            configuration_order=("baseline", "candidate"),
            bootstrap_samples=20,
        )
        baseline = analysis["configurations"][0]
        comparison = analysis["comparisons"][0]

        self.assertEqual(baseline["valid_runs"], 1)
        self.assertEqual(baseline["excluded_runs"], 0)
        self.assertEqual(comparison["excluded_pair_count"], 0)
        self.assertEqual(comparison["verified_success_rate_delta"], 1.0)
        self.assertEqual(
            comparison["valid_only_verified_success_rate_delta"],
            1.0,
        )

    def test_pair_exclusion_reasons_preserve_the_outcome_taxonomy(self) -> None:
        rows = [
            _row("task-a", "baseline", 1, False, grader_error=True),
            _row("task-a", "candidate", 1, True),
            _row(
                "task-b",
                "baseline",
                1,
                False,
                termination_reason="provider_error",
                provider_error_code="rate_limit",
            ),
            _row("task-b", "candidate", 1, True),
            _row(
                "task-c",
                "baseline",
                1,
                False,
                termination_reason="context_contract_error",
            ),
            _row("task-c", "candidate", 1, True),
        ]

        analysis = analyze_results(
            rows,
            configuration_order=("baseline", "candidate"),
            bootstrap_samples=20,
        )
        self.assertEqual(analysis["schema_version"], 2)
        comparison = analysis["comparisons"][0]

        self.assertEqual(comparison["matched_replicate_pairs"], 3)
        self.assertEqual(comparison["excluded_pair_count"], 3)
        self.assertEqual(
            comparison["excluded_pair_reasons"],
            {
                "context_contract": 1,
                "infrastructure:grader": 1,
                "provider:rate_limit": 1,
            },
        )


def _task(task_id: str) -> BenchmarkTask:
    return BenchmarkTask(
        id=task_id,
        prompt="Make the requested change.",
        repository=Path("/tmp/not-used-by-schedule-tests"),
        revision="HEAD",
        benchmark_version="schedule-v1",
        test_command=("true",),
        verifier=CommandSpec("grader", ("true",)),
        limits=ResourceLimits(),
    )


def _row(
    task_id: str,
    configuration: str,
    replicate: int,
    verified_success: bool,
    *,
    tokens: int = 10,
    total_time: float = 1.0,
    grader_error: bool = False,
    termination_reason: str = "completed",
    provider_error_code: str | None = None,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "task_id": task_id,
        "configuration": configuration,
        "replicate": replicate,
        "verified_success": verified_success,
        "grader_error": grader_error,
        "termination_reason": termination_reason,
        "provider_error_code": provider_error_code,
        "preparation_error": None,
        "execution_error": None,
        "total_tokens": tokens,
        "wall_clock_time": total_time,
        "total_run_wall_clock_time": total_time,
        "model_time": total_time / 2,
        "tool_time": total_time / 4,
        "peak_memory": 1_000,
        "context_efficiency": {
            "status": "complete",
            "observed_context_exposure_estimated_tokens": tokens,
            "context_expansion_depth_proxy": 1,
            "duplicate_information_ratio_proxy": 0.0,
            "context_utilization_ratio_proxy": 0.0,
        },
    }


if __name__ == "__main__":
    unittest.main()
