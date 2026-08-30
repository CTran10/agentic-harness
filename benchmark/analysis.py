from __future__ import annotations

import hashlib
import itertools
import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from benchmark.outcomes import (
    pair_sensitivity_exclusion_reason,
    sensitivity_exclusion_reason,
)

_METRICS = (
    "total_tokens",
    "wall_clock_time",
    "total_run_wall_clock_time",
    "model_time",
    "tool_time",
    "external_command_wall_clock_time",
    "peak_memory",
    "peak_memory_above_start",
    "average_memory",
    "runtime_peak_memory",
    "runtime_average_memory",
    "reasoning_output_tokens",
    "provider_time_to_first_token_seconds",
    "provider_generation_time_seconds",
    "provider_reasoning_time_seconds",
    "provider_tokens_per_second",
    "context_exposure_estimated_tokens",
    "context_expansion_depth_proxy",
    "duplicate_information_ratio_proxy",
    "context_utilization_ratio_proxy",
)
_CONTEXT_METRIC_FIELDS = {
    "context_exposure_estimated_tokens": (
        "observed_context_exposure_estimated_tokens"
    ),
    "context_expansion_depth_proxy": "context_expansion_depth_proxy",
    "duplicate_information_ratio_proxy": "duplicate_information_ratio_proxy",
    "context_utilization_ratio_proxy": "context_utilization_ratio_proxy",
}


#////////////////////
# Statistical Analysis
#////////////////////

def analyze_results(
    rows: list[dict[str, Any]],
    *,
    configuration_order: Sequence[str],
    confidence_level: float = 0.95,
    bootstrap_samples: int = 5_000,
    seed: int = 0,
) -> dict[str, object]:
    _validate_options(
        configuration_order,
        confidence_level=confidence_level,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    indexed = _index_rows(rows)
    configurations = [
        _configuration_analysis(
            rows,
            name,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=_derived_seed(seed, f"configuration:{name}"),
        )
        for name in configuration_order
    ]
    comparisons = [
        _comparison_analysis(
            indexed,
            baseline,
            candidate,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        for baseline, candidate in itertools.combinations(configuration_order, 2)
    ]
    _apply_holm_adjustment(comparisons)

    return {
        "schema_version": 2,
        "unit_of_generalization": "task",
        "replicate_treatment": "nested_within_task",
        "confidence_level": confidence_level,
        "bootstrap_samples": bootstrap_samples,
        "analysis_seed": seed,
        "pairing": "task_id_and_replicate",
        "task_interval_method": "percentile_cluster_bootstrap",
        "raw_attempt_interval_method": "wilson_score",
        "multiplicity_correction": "holm",
        "configuration_order": list(configuration_order),
        "configurations": configurations,
        "comparisons": comparisons,
        "notes": [
            "Raw attempts remain canonical in runs.jsonl.",
            "Intervals for task-weighted estimates resample tasks, not individual attempts.",
            "Primary success estimates use all attempts and matched pairs.",
            "Valid-only sensitivity estimates exclude infrastructure failures, "
            "context-contract failures, and explicitly transient provider failures.",
            "Secondary efficiency estimates use valid-only matched pairs.",
            "P-values are descriptive and are not a substitute for preregistered decisions.",
        ],
    }


def _configuration_analysis(
    rows: list[dict[str, Any]],
    configuration: str,
    *,
    confidence_level: float,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    selected = [row for row in rows if row.get("configuration") == configuration]
    valid = [row for row in selected if sensitivity_exclusion_reason(row) is None]
    reasons = Counter(
        reason
        for row in selected
        if (reason := sensitivity_exclusion_reason(row)) is not None
    )
    successes = sum(bool(row.get("verified_success")) for row in selected)
    valid_successes = sum(bool(row.get("verified_success")) for row in valid)
    task_means = _task_success_means(selected)
    valid_task_means = _task_success_means(valid)

    return {
        "configuration": configuration,
        "attempted_runs": len(selected),
        "valid_runs": len(valid),
        "excluded_runs": len(selected) - len(valid),
        "excluded_run_reasons": dict(sorted(reasons.items())),
        "task_count": len(task_means),
        "valid_only_task_count": len(valid_task_means),
        "raw_verified_success_rate": _rate(successes, len(selected)),
        "raw_verified_success_rate_interval": _wilson_interval(
            successes,
            len(selected),
            confidence_level=confidence_level,
        ),
        "task_weighted_verified_success_rate": _mean(task_means),
        "task_cluster_bootstrap_interval": _bootstrap_mean_interval(
            task_means,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        ),
        "valid_only_raw_verified_success_rate": _rate(valid_successes, len(valid)),
        "valid_only_raw_verified_success_rate_interval": _wilson_interval(
            valid_successes,
            len(valid),
            confidence_level=confidence_level,
        ),
        "valid_only_task_weighted_verified_success_rate": _mean(valid_task_means),
        "valid_only_task_cluster_bootstrap_interval": _bootstrap_mean_interval(
            valid_task_means,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=_derived_seed(seed, "valid-only"),
        ),
    }


def _comparison_analysis(
    indexed: dict[tuple[str, int, str], dict[str, Any]],
    baseline: str,
    candidate: str,
    *,
    confidence_level: float,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    baseline_keys = {
        (task_id, replicate)
        for task_id, replicate, configuration in indexed
        if configuration == baseline
    }
    candidate_keys = {
        (task_id, replicate)
        for task_id, replicate, configuration in indexed
        if configuration == candidate
    }
    common_keys = sorted(baseline_keys & candidate_keys)
    unmatched = len(baseline_keys ^ candidate_keys)
    excluded_reasons: Counter[str] = Counter()
    matched_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    valid_pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    for task_id, replicate in common_keys:
        baseline_row = indexed[(task_id, replicate, baseline)]
        candidate_row = indexed[(task_id, replicate, candidate)]
        pair = (task_id, baseline_row, candidate_row)
        matched_pairs.append(pair)
        if (
            reason := pair_sensitivity_exclusion_reason(baseline_row, candidate_row)
        ) is not None:
            excluded_reasons[reason] += 1
            continue
        valid_pairs.append(pair)

    task_success_deltas = _task_success_deltas(matched_pairs)
    valid_task_success_deltas = _task_success_deltas(valid_pairs)
    success_delta_values = list(task_success_deltas.values())
    valid_success_delta_values = list(valid_task_success_deltas.values())
    direction_counts = _direction_counts(success_delta_values)
    valid_direction_counts = _direction_counts(valid_success_delta_values)
    sign_p_value = _sign_test(
        direction_counts["candidate_better"],
        direction_counts["baseline_better"],
    )

    metric_deltas = {
        metric: _metric_delta_analysis(
            valid_pairs,
            metric,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=_derived_seed(seed, f"comparison:{baseline}:{candidate}:{metric}"),
        )
        for metric in _METRICS
    }

    return {
        "baseline": baseline,
        "candidate": candidate,
        "effect_direction": "candidate_minus_baseline",
        "task_count": len(task_success_deltas),
        "matched_replicate_pairs": len(matched_pairs),
        "valid_only_task_count": len(valid_task_success_deltas),
        "valid_only_matched_replicate_pairs": len(valid_pairs),
        "excluded_pair_count": sum(excluded_reasons.values()),
        "excluded_pair_reasons": dict(sorted(excluded_reasons.items())),
        "unmatched_run_count": unmatched,
        "verified_success_rate_delta": _mean(success_delta_values),
        "verified_success_rate_delta_interval": _bootstrap_mean_interval(
            success_delta_values,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=_derived_seed(seed, f"comparison:{baseline}:{candidate}:success"),
        ),
        "task_direction_counts": direction_counts,
        "sign_test_p_value": sign_p_value,
        "holm_adjusted_p_value": None,
        "valid_only_verified_success_rate_delta": _mean(valid_success_delta_values),
        "valid_only_verified_success_rate_delta_interval": _bootstrap_mean_interval(
            valid_success_delta_values,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=_derived_seed(
                seed,
                f"comparison:{baseline}:{candidate}:valid-only-success",
            ),
        ),
        "valid_only_task_direction_counts": valid_direction_counts,
        "valid_only_sign_test_p_value": _sign_test(
            valid_direction_counts["candidate_better"],
            valid_direction_counts["baseline_better"],
        ),
        "metric_deltas": metric_deltas,
    }


def _metric_delta_analysis(
    pairs: Iterable[tuple[str, dict[str, Any], dict[str, Any]]],
    metric: str,
    *,
    confidence_level: float,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    task_values: dict[str, list[float]] = defaultdict(list)
    matched_pairs = 0
    for task_id, baseline_row, candidate_row in pairs:
        baseline_value = _metric_value(baseline_row, metric)
        candidate_value = _metric_value(candidate_row, metric)
        if baseline_value is None or candidate_value is None:
            continue
        task_values[task_id].append(candidate_value - baseline_value)
        matched_pairs += 1

    task_means = [statistics.fmean(values) for values in task_values.values()]
    return {
        "unit": _metric_unit(metric),
        "effect_direction": "candidate_minus_baseline",
        "task_count": len(task_values),
        "matched_replicate_pairs": matched_pairs,
        "mean_task_delta": _mean(task_means),
        "task_cluster_bootstrap_interval": _bootstrap_mean_interval(
            task_means,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        ),
    }


def _task_success_means(rows: Iterable[dict[str, Any]]) -> list[float]:
    task_values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        task_values[_task_id(row)].append(float(bool(row.get("verified_success"))))
    return [statistics.fmean(values) for values in task_values.values()]


def _task_success_deltas(
    pairs: Iterable[tuple[str, dict[str, Any], dict[str, Any]]],
) -> dict[str, float]:
    task_values: dict[str, list[float]] = defaultdict(list)
    for task_id, baseline_row, candidate_row in pairs:
        task_values[task_id].append(
            float(bool(candidate_row.get("verified_success")))
            - float(bool(baseline_row.get("verified_success")))
        )
    return {
        task_id: statistics.fmean(values)
        for task_id, values in task_values.items()
    }


def _direction_counts(values: Iterable[float]) -> dict[str, int]:
    collected = list(values)
    return {
        "candidate_better": sum(value > 0 for value in collected),
        "baseline_better": sum(value < 0 for value in collected),
        "tied": sum(value == 0 for value in collected),
    }


#////////////////////
# Statistical Helpers
#////////////////////

def _bootstrap_mean_interval(
    task_values: list[float],
    *,
    confidence_level: float,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float] | None:
    if not task_values:
        return None
    if len(task_values) == 1:
        value = task_values[0]
        return {"lower": value, "upper": value}

    random_source = random.Random(seed)
    estimates = [
        statistics.fmean(random_source.choices(task_values, k=len(task_values)))
        for _ in range(bootstrap_samples)
    ]
    tail = (1.0 - confidence_level) / 2.0
    return {
        "lower": _percentile(estimates, tail),
        "upper": _percentile(estimates, 1.0 - tail),
    }


def _wilson_interval(
    successes: int,
    attempts: int,
    *,
    confidence_level: float,
) -> dict[str, float] | None:
    if attempts == 0:
        return None
    probability = 0.5 + confidence_level / 2.0
    z_score = statistics.NormalDist().inv_cdf(probability)
    proportion = successes / attempts
    denominator = 1.0 + z_score**2 / attempts
    center = (proportion + z_score**2 / (2.0 * attempts)) / denominator
    margin = (
        z_score
        * math.sqrt(
            proportion * (1.0 - proportion) / attempts
            + z_score**2 / (4.0 * attempts**2)
        )
        / denominator
    )
    return {
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
    }


def _sign_test(candidate_better: int, baseline_better: int) -> float | None:
    non_ties = candidate_better + baseline_better
    if non_ties == 0:
        return None
    smaller = min(candidate_better, baseline_better)
    lower_tail = sum(
        math.comb(non_ties, value) for value in range(smaller + 1)
    ) / (2**non_ties)
    return min(1.0, 2.0 * lower_tail)


def _apply_holm_adjustment(comparisons: list[dict[str, object]]) -> None:
    indexed = [
        (index, value)
        for index, comparison in enumerate(comparisons)
        if isinstance((value := comparison.get("sign_test_p_value")), float)
    ]
    indexed.sort(key=lambda item: item[1])
    family_size = len(indexed)
    previous = 0.0
    for rank, (index, p_value) in enumerate(indexed):
        adjusted = min(1.0, max(previous, (family_size - rank) * p_value))
        comparisons[index]["holm_adjusted_p_value"] = adjusted
        previous = adjusted


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


#////////////////////
# Analysis Validation
#////////////////////

def _validate_options(
    configuration_order: Sequence[str],
    *,
    confidence_level: float,
    bootstrap_samples: int,
    seed: int,
) -> None:
    if not configuration_order or any(
        not isinstance(name, str) or not name for name in configuration_order
    ):
        raise ValueError("configuration_order must contain configuration names.")
    if len(configuration_order) != len(set(configuration_order)):
        raise ValueError("configuration_order names must be unique.")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(confidence_level)
        or not 0.0 < confidence_level < 1.0
    ):
        raise ValueError("confidence_level must be between zero and one.")
    if (
        isinstance(bootstrap_samples, bool)
        or not isinstance(bootstrap_samples, int)
        or bootstrap_samples <= 0
    ):
        raise ValueError("bootstrap_samples must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")


def _index_rows(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, int, str], dict[str, Any]]:
    indexed: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        task_id = _task_id(row)
        configuration = row.get("configuration")
        replicate = row.get("replicate", 1)
        if not isinstance(configuration, str) or not configuration:
            raise ValueError("Each run row requires a configuration name.")
        if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate <= 0:
            raise ValueError("Each run row requires a positive integer replicate.")
        key = (task_id, replicate, configuration)
        if key in indexed:
            raise ValueError(
                "Run rows must be unique by task_id, replicate, and configuration."
            )
        indexed[key] = row
    return indexed


def _task_id(row: dict[str, Any]) -> str:
    value = row.get("task_id")
    if not isinstance(value, str) or not value:
        raise ValueError("Each run row requires a task_id.")
    return value


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


def _metric_value(row: dict[str, Any], metric: str) -> float | None:
    context_field = _CONTEXT_METRIC_FIELDS.get(metric)
    if context_field is None:
        return _finite_number(row.get(metric))
    context = row.get("context_efficiency")
    if not isinstance(context, dict) or context.get("status") != "complete":
        return None
    return _finite_number(context.get(context_field))


def _metric_unit(metric: str) -> str:
    if metric in {
        "total_tokens",
        "reasoning_output_tokens",
        "context_exposure_estimated_tokens",
    }:
        return "tokens"
    if metric == "context_expansion_depth_proxy":
        return "acquisition_rounds"
    if metric in {
        "duplicate_information_ratio_proxy",
        "context_utilization_ratio_proxy",
    }:
        return "ratio"
    if metric in {
        "peak_memory",
        "peak_memory_above_start",
        "average_memory",
        "runtime_peak_memory",
        "runtime_average_memory",
    }:
        return "bytes"
    if metric == "provider_tokens_per_second":
        return "tokens_per_second"
    return "seconds"


def _derived_seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
