import unittest
from typing import cast

from benchmark.summary import aggregate_results


class SummaryOutcomeTests(unittest.TestCase):
    def test_primary_success_rate_uses_every_attempt(self) -> None:
        rows = [
            _row(
                verified_success=False,
                termination_reason="provider_error",
                provider_error_code="connection",
            ),
            _row(verified_success=True, task_id="task-b"),
        ]

        summary = aggregate_results(rows)
        overall = cast(dict[str, object], summary["overall"])

        self.assertEqual(overall["attempted_runs"], 2)
        self.assertEqual(overall["valid_runs"], 1)
        self.assertEqual(overall["excluded_run_reasons"], {"provider:connection": 1})
        self.assertEqual(overall["verified_successes"], 1)
        self.assertEqual(overall["verified_success_rate"], 0.5)
        self.assertEqual(overall["verified_success_percent"], 50.0)
        self.assertEqual(overall["attempted_verified_success_rate"], 0.5)
        self.assertEqual(overall["valid_only_verified_successes"], 1)
        self.assertEqual(overall["valid_only_verified_success_rate"], 1.0)
        self.assertEqual(overall["valid_only_verified_success_percent"], 100.0)

    def test_zero_valid_runs_keeps_primary_failure_and_empty_sensitivity(self) -> None:
        summary = aggregate_results(
            [
                _row(
                    verified_success=False,
                    termination_reason="context_contract_error",
                )
            ]
        )
        overall = cast(dict[str, object], summary["overall"])

        self.assertEqual(overall["verified_success_rate"], 0.0)
        self.assertEqual(overall["valid_runs"], 0)
        self.assertIsNone(overall["valid_only_verified_success_rate"])
        self.assertIsNone(overall["tokens_per_success"])
        self.assertIsNone(overall["mean_tokens_per_task"])

    def test_deterministic_provider_failure_is_valid_for_sensitivity(self) -> None:
        summary = aggregate_results(
            [
                _row(
                    verified_success=False,
                    termination_reason="provider_error",
                    provider_error_code="authentication",
                )
            ]
        )
        overall = cast(dict[str, object], summary["overall"])

        self.assertEqual(overall["valid_runs"], 1)
        self.assertEqual(overall["excluded_runs"], 0)
        self.assertEqual(overall["valid_only_verified_success_rate"], 0.0)

    def test_model_identity_failure_is_contract_excluded_from_sensitivity(self) -> None:
        summary = aggregate_results(
            [
                _row(
                    verified_success=False,
                    termination_reason="provider_error",
                    provider_error_code="model_identity",
                )
            ]
        )
        overall = cast(dict[str, object], summary["overall"])

        self.assertEqual(overall["verified_success_rate"], 0.0)
        self.assertEqual(overall["valid_runs"], 0)
        self.assertEqual(
            overall["excluded_run_reasons"],
            {"model_identity_contract": 1},
        )

    def test_provider_distributions_ignore_incomplete_summaries(self) -> None:
        rows = [
            _row(
                verified_success=True,
                provider_metrics={
                    "generation_time_seconds": {
                        "mean": 100.0,
                        "complete": False,
                    }
                },
            ),
            _row(
                verified_success=True,
                task_id="task-b",
                provider_metrics={
                    "generation_time_seconds": {
                        "mean": 2.0,
                        "complete": True,
                    }
                },
            ),
            _row(
                verified_success=True,
                task_id="task-c",
                provider_metrics={
                    "generation_time_seconds": {
                        "mean": 50.0,
                    }
                },
            ),
        ]

        summary = aggregate_results(rows)
        overall = cast(dict[str, object], summary["overall"])
        distributions = cast(
            dict[str, dict[str, object]],
            overall["provider_metric_distributions"],
        )

        self.assertEqual(
            distributions["generation_time_seconds"],
            {
                "count": 1,
                "minimum": 2.0,
                "maximum": 2.0,
                "mean": 2.0,
                "median": 2.0,
            },
        )

    def test_context_efficiency_uses_complete_runs_and_cost_per_success(self) -> None:
        rows = [
            _row(
                verified_success=True,
                context_efficiency=_context_efficiency(10, depth=1, duplicate=0.0),
            ),
            _row(
                verified_success=False,
                task_id="task-b",
                context_efficiency=_context_efficiency(20, depth=2, duplicate=0.5),
            ),
            _row(
                verified_success=True,
                task_id="task-c",
                context_efficiency={
                    **_context_efficiency(999, depth=3, duplicate=1.0),
                    "status": "partial",
                },
            ),
        ]

        summary = aggregate_results(rows)
        overall = cast(dict[str, object], summary["overall"])
        context = cast(dict[str, object], overall["context_efficiency"])

        self.assertEqual(context["observed_run_count"], 3)
        self.assertEqual(context["complete_run_count"], 2)
        self.assertEqual(context["partial_run_count"], 1)
        self.assertEqual(
            context["context_exposure_estimated_tokens_per_verified_success"],
            30.0,
        )
        self.assertEqual(
            context["context_exposure_estimated_tokens_distribution"],
            {
                "count": 2,
                "minimum": 10.0,
                "maximum": 20.0,
                "mean": 15.0,
                "median": 15.0,
            },
        )


def _row(
    *,
    verified_success: bool,
    task_id: str = "task-a",
    termination_reason: str = "completed",
    provider_error_code: str | None = None,
    provider_metrics: dict[str, object] | None = None,
    context_efficiency: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "configuration": "baseline",
        "task_id": task_id,
        "verified_success": verified_success,
        "termination_reason": termination_reason,
        "provider_error_code": provider_error_code,
        "preparation_error": None,
        "execution_error": None,
        "grader_error": None,
        "agent_completed": verified_success,
        "false_success": False,
        "total_tokens": 10,
        "wall_clock_time": 1.0,
        "model_turns": 1,
        "tool_calls": 0,
        "provider_metrics": provider_metrics or {},
        "context_efficiency": context_efficiency,
    }


def _context_efficiency(
    exposure_tokens: int,
    *,
    depth: int,
    duplicate: float,
) -> dict[str, object]:
    return {
        "status": "complete",
        "observed_context_exposure_estimated_tokens": exposure_tokens,
        "context_expansion_depth_proxy": depth,
        "duplicate_information_ratio_proxy": duplicate,
        "context_utilization_ratio_proxy": 0.5,
    }


if __name__ == "__main__":
    unittest.main()
