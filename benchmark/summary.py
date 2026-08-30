from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from benchmark.outcomes import sensitivity_exclusion_reason

#////////////////////
# Result Aggregation
#////////////////////

def aggregate_results(rows: list[dict[str, Any]]) -> dict[str, object]:
    by_configuration: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_configuration.setdefault(str(row["configuration"]), []).append(row)

    return {
        "schema_version": 3,
        "overall": _aggregate_group(rows),
        "by_configuration": {
            name: _aggregate_group(configuration_rows)
            for name, configuration_rows in sorted(by_configuration.items())
        },
    }


def read_runs(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{source}:{line_number}: run row must be an object.")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read benchmark runs from {source}.") from error
    return rows


def _aggregate_group(rows: list[dict[str, Any]]) -> dict[str, object]:
    attempted = len(rows)
    excluded_reasons = Counter(
        reason
        for row in rows
        if (reason := sensitivity_exclusion_reason(row)) is not None
    )
    valid_rows = [row for row in rows if sensitivity_exclusion_reason(row) is None]
    valid = len(valid_rows)
    unique_tasks = {
        str(row["task_id"])
        for row in rows
        if isinstance(row.get("task_id"), str)
    }
    attempted_successes = sum(bool(row.get("verified_success")) for row in rows)
    valid_successes = sum(bool(row.get("verified_success")) for row in valid_rows)
    completions = sum(bool(row.get("agent_completed")) for row in valid_rows)
    false_successes = sum(bool(row.get("false_success")) for row in valid_rows)
    tokens = [_number(row, "total_tokens") for row in valid_rows]
    wall_times = [_number(row, "wall_clock_time") for row in valid_rows]
    total_run_times = _available_numbers(valid_rows, "total_run_wall_clock_time")
    external_command_times = _available_numbers(
        valid_rows,
        "external_command_wall_clock_time",
    )
    model_turns = [_number(row, "model_turns") for row in valid_rows]
    tool_calls = [_number(row, "tool_calls") for row in valid_rows]
    peak_memory = [
        float(row["peak_memory"])
        for row in valid_rows
        if isinstance(row.get("peak_memory"), (int, float))
        and not isinstance(row.get("peak_memory"), bool)
    ]
    peak_memory_above_start = _available_numbers(valid_rows, "peak_memory_above_start")
    average_memory = _nested_available_numbers(valid_rows, "memory", "average_bytes")
    runtime_peak_memory = _nested_available_numbers(
        valid_rows,
        "runtime_memory",
        "peak_bytes",
    )
    runtime_average_memory = _nested_available_numbers(
        valid_rows,
        "runtime_memory",
        "average_bytes",
    )
    failure_counts = Counter(
        str(row["failure_category"])
        for row in rows
        if row.get("failure_category") is not None
    )
    context_efficiency = _aggregate_context_efficiency(valid_rows)

    return {
        "attempted_runs": attempted,
        "valid_runs": valid,
        "excluded_runs": attempted - valid,
        "excluded_run_reasons": dict(sorted(excluded_reasons.items())),
        "unique_task_count": len(unique_tasks),
        "attempted_tasks": attempted,
        "verified_successes": attempted_successes,
        "verified_success_rate": _rate(attempted_successes, attempted),
        "verified_success_percent": _percent(attempted_successes, attempted),
        "attempted_verified_success_rate": _rate(attempted_successes, attempted),
        "valid_only_verified_successes": valid_successes,
        "valid_only_verified_success_rate": _rate(valid_successes, valid),
        "valid_only_verified_success_percent": _percent(valid_successes, valid),
        "agent_completion_rate": _rate(completions, valid),
        "agent_completion_percent": _percent(completions, valid),
        "false_success_rate": _rate(false_successes, valid),
        "false_success_percent": _percent(false_successes, valid),
        "mean_tokens_per_task": _mean(tokens),
        "median_tokens_per_task": _median(tokens),
        "tokens_per_success": sum(tokens) / valid_successes if valid_successes else None,
        "mean_wall_clock_time": _mean(wall_times),
        "median_wall_clock_time": _median(wall_times),
        "seconds_per_success": (
            sum(wall_times) / valid_successes if valid_successes else None
        ),
        "mean_total_run_wall_clock_time": _mean(total_run_times),
        "median_total_run_wall_clock_time": _median(total_run_times),
        "mean_external_command_wall_clock_time": _mean(external_command_times),
        "phase_timings": _aggregate_phase_timings(valid_rows),
        "mean_model_turns": _mean(model_turns),
        "mean_tool_calls": _mean(tool_calls),
        "peak_memory_distribution": {
            "count": len(peak_memory),
            "minimum": min(peak_memory) if peak_memory else None,
            "maximum": max(peak_memory) if peak_memory else None,
            "mean": _mean(peak_memory),
            "median": _median(peak_memory),
        },
        "peak_memory_above_start_distribution": {
            "count": len(peak_memory_above_start),
            "minimum": min(peak_memory_above_start)
            if peak_memory_above_start
            else None,
            "maximum": max(peak_memory_above_start)
            if peak_memory_above_start
            else None,
            "mean": _mean(peak_memory_above_start),
            "median": _median(peak_memory_above_start),
        },
        "average_memory_distribution": _distribution(average_memory),
        "runtime_peak_memory_distribution": _distribution(runtime_peak_memory),
        "runtime_average_memory_distribution": _distribution(runtime_average_memory),
        "reasoning_output_tokens_distribution": _distribution(
            _available_numbers(valid_rows, "reasoning_output_tokens")
        ),
        "provider_metric_distributions": _provider_metric_distributions(valid_rows),
        "context_efficiency": context_efficiency,
        "failure_counts_by_category": dict(sorted(failure_counts.items())),
    }


def _number(row: dict[str, Any], field: str) -> float:
    value = row.get(field, 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def _available_numbers(rows: list[dict[str, Any]], field: str) -> list[float]:
    return [
        float(value)
        for row in rows
        if isinstance((value := row.get(field)), (int, float))
        and not isinstance(value, bool)
    ]


def _nested_available_numbers(
    rows: list[dict[str, Any]],
    parent: str,
    field: str,
) -> list[float]:
    values: list[float] = []
    for row in rows:
        container = row.get(parent)
        if not isinstance(container, dict):
            continue
        value = container.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    return values


def _provider_metric_distributions(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, float | int | None]]:
    values: dict[str, list[float]] = {}
    for row in rows:
        metrics = row.get("provider_metrics")
        if not isinstance(metrics, dict):
            continue
        for name, summary in metrics.items():
            if not isinstance(name, str) or not isinstance(summary, dict):
                continue
            if summary.get("complete") is not True:
                continue
            value = summary.get("mean")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.setdefault(name, []).append(float(value))
    return {name: _distribution(items) for name, items in sorted(values.items())}


def _aggregate_context_efficiency(
    rows: list[dict[str, Any]],
) -> dict[str, object]:
    observed = [
        value
        for row in rows
        if isinstance((value := row.get("context_efficiency")), dict)
    ]
    complete = [value for value in observed if value.get("status") == "complete"]
    complete_successes = sum(
        row.get("verified_success") is True
        and isinstance((value := row.get("context_efficiency")), dict)
        and value.get("status") == "complete"
        for row in rows
    )
    exposure_tokens = _context_numbers(
        complete,
        "observed_context_exposure_estimated_tokens",
    )
    return {
        "measurement_scope": "baseline_tool_context_proxy",
        "observed_run_count": len(observed),
        "complete_run_count": len(complete),
        "partial_run_count": len(observed) - len(complete),
        "context_exposure_estimated_tokens_distribution": _distribution(
            exposure_tokens
        ),
        "context_expansion_depth_proxy_distribution": _distribution(
            _context_numbers(complete, "context_expansion_depth_proxy")
        ),
        "duplicate_information_ratio_proxy_distribution": _distribution(
            _context_numbers(complete, "duplicate_information_ratio_proxy")
        ),
        "context_utilization_ratio_proxy_distribution": _distribution(
            _context_numbers(complete, "context_utilization_ratio_proxy")
        ),
        "context_exposure_estimated_tokens_per_verified_success": (
            sum(exposure_tokens) / complete_successes
            if complete_successes
            else None
        ),
        "unavailable_metrics": [
            "context_precision",
            "context_recall",
            "retrieval_churn",
        ],
    }


def _context_numbers(
    values: list[dict[str, object]],
    field: str,
) -> list[float]:
    return [
        float(value)
        for item in values
        if isinstance((value := item.get(field)), (int, float))
        and not isinstance(value, bool)
    ]


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "minimum": min(values) if values else None,
        "maximum": max(values) if values else None,
        "mean": _mean(values),
        "median": _median(values),
    }


def _aggregate_phase_timings(rows: list[dict[str, Any]]) -> dict[str, object]:
    values: dict[str, list[float]] = {}
    for row in rows:
        timings = row.get("phase_timings")
        if not isinstance(timings, dict):
            continue
        for phase, value in timings.items():
            if (
                isinstance(phase, str)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                values.setdefault(phase, []).append(float(value))
    return {
        phase: {
            "count": len(durations),
            "mean": _mean(durations),
            "median": _median(durations),
        }
        for phase, durations in sorted(values.items())
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _percent(numerator: int, denominator: int) -> float | None:
    return (numerator / denominator * 100) if denominator else None


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None
