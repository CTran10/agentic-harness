from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

#////////////////////
# Result Aggregation
#////////////////////

def aggregate_results(rows: list[dict[str, Any]]) -> dict[str, object]:
    by_configuration: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_configuration.setdefault(str(row["configuration"]), []).append(row)

    return {
        "schema_version": 2,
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
    unique_tasks = {
        str(row["task_id"])
        for row in rows
        if isinstance(row.get("task_id"), str)
    }
    successes = sum(bool(row.get("verified_success")) for row in rows)
    completions = sum(bool(row.get("agent_completed")) for row in rows)
    false_successes = sum(bool(row.get("false_success")) for row in rows)
    tokens = [_number(row, "total_tokens") for row in rows]
    wall_times = [_number(row, "wall_clock_time") for row in rows]
    total_run_times = _available_numbers(rows, "total_run_wall_clock_time")
    external_command_times = _available_numbers(
        rows,
        "external_command_wall_clock_time",
    )
    model_turns = [_number(row, "model_turns") for row in rows]
    tool_calls = [_number(row, "tool_calls") for row in rows]
    peak_memory = [
        float(row["peak_memory"])
        for row in rows
        if isinstance(row.get("peak_memory"), (int, float))
        and not isinstance(row.get("peak_memory"), bool)
    ]
    peak_memory_above_start = _available_numbers(rows, "peak_memory_above_start")
    failure_counts = Counter(
        str(row["failure_category"])
        for row in rows
        if row.get("failure_category") is not None
    )

    return {
        "attempted_runs": attempted,
        "unique_task_count": len(unique_tasks),
        "attempted_tasks": attempted,
        "verified_successes": successes,
        "verified_success_rate": _rate(successes, attempted),
        "verified_success_percent": _percent(successes, attempted),
        "agent_completion_rate": _rate(completions, attempted),
        "agent_completion_percent": _percent(completions, attempted),
        "false_success_rate": _rate(false_successes, attempted),
        "false_success_percent": _percent(false_successes, attempted),
        "mean_tokens_per_task": _mean(tokens),
        "median_tokens_per_task": _median(tokens),
        "tokens_per_success": sum(tokens) / successes if successes else None,
        "mean_wall_clock_time": _mean(wall_times),
        "median_wall_clock_time": _median(wall_times),
        "seconds_per_success": sum(wall_times) / successes if successes else None,
        "mean_total_run_wall_clock_time": _mean(total_run_times),
        "median_total_run_wall_clock_time": _median(total_run_times),
        "mean_external_command_wall_clock_time": _mean(external_command_times),
        "phase_timings": _aggregate_phase_timings(rows),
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
