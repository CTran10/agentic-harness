from __future__ import annotations

from collections.abc import Mapping, Sequence

CONTEXT_ACQUISITION_TOOLS = frozenset({
    "git_diff",
    "git_status",
    "list_directory",
    "read_file",
    "run_tests",
    "search_code",
})
CONTEXT_ACTION_TOOLS = frozenset({"apply_patch"})
TOKEN_ESTIMATION_METHOD = "ceil_characters_divided_by_3"


#////////////////////
# Baseline Context Proxies
#////////////////////

def baseline_context_efficiency(
    events: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    acquisition_calls = 0
    observed_acquisition_calls = 0
    measurement_error_calls = 0
    acquisition_rounds: set[int] = set()
    seen_regions: set[str] = set()
    duplicate_result_calls = 0
    exposure_tokens = 0
    duplicate_tokens = 0
    first_path_exposure: dict[str, int] = {}
    action_paths: list[tuple[int, str]] = []

    for fallback_sequence, event in enumerate(events, start=1):
        if event.get("type") != "tool_call":
            continue
        tool_name = event.get("name")
        if not isinstance(tool_name, str):
            continue
        sequence = _positive_integer(event.get("sequence")) or fallback_sequence
        exposure = event.get("resource_exposure")

        if tool_name in CONTEXT_ACQUISITION_TOOLS:
            acquisition_calls += 1
            parent_sequence = _positive_integer(event.get("parent_model_sequence"))
            acquisition_rounds.add(parent_sequence or sequence)
            parsed = _recorded_exposure(exposure)
            if parsed is None:
                measurement_error_calls += 1
                continue
            observed_acquisition_calls += 1
            estimated_tokens, region_hash, path_hashes = parsed
            exposure_tokens += estimated_tokens
            if region_hash in seen_regions:
                duplicate_result_calls += 1
                duplicate_tokens += estimated_tokens
            else:
                seen_regions.add(region_hash)
            for path_hash in path_hashes:
                first_path_exposure.setdefault(path_hash, sequence)
            continue

        if tool_name in CONTEXT_ACTION_TOOLS:
            parsed = _recorded_exposure(exposure)
            if parsed is None:
                measurement_error_calls += 1
                continue
            _, _, path_hashes = parsed
            action_paths.extend((sequence, path_hash) for path_hash in path_hashes)

    complete = measurement_error_calls == 0
    acted_on_paths = {
        path_hash
        for action_sequence, path_hash in action_paths
        if (
            path_hash in first_path_exposure
            and action_sequence > first_path_exposure[path_hash]
        )
    }
    duplicate_ratio = (
        duplicate_tokens / exposure_tokens
        if complete and exposure_tokens
        else None
    )
    utilization_ratio = (
        len(acted_on_paths) / len(first_path_exposure)
        if complete and first_path_exposure
        else None
    )
    return {
        "schema_version": 1,
        "measurement_scope": "baseline_tool_context_proxy",
        "status": "complete" if complete else "partial",
        "token_estimation_method": TOKEN_ESTIMATION_METHOD,
        "context_acquisition_calls": acquisition_calls,
        "observed_context_acquisition_calls": observed_acquisition_calls,
        "measurement_error_calls": measurement_error_calls,
        "observed_context_exposure_estimated_tokens": exposure_tokens,
        "context_expansion_depth_proxy": len(acquisition_rounds),
        "exact_duplicate_result_calls": duplicate_result_calls,
        "exact_duplicate_exposure_estimated_tokens": duplicate_tokens,
        "duplicate_information_ratio_proxy": duplicate_ratio,
        "exposed_path_count": len(first_path_exposure),
        "subsequently_acted_on_path_count": len(acted_on_paths),
        "context_utilization_ratio_proxy": utilization_ratio,
        "context_precision": None,
        "context_recall": None,
        "retrieval_churn": None,
        "unavailable_metrics": [
            "context_precision",
            "context_recall",
            "retrieval_churn",
        ],
    }


def _recorded_exposure(
    value: object,
) -> tuple[int, str, tuple[str, ...]] | None:
    if not isinstance(value, Mapping) or value.get("status") != "recorded":
        return None
    estimated_tokens = value.get("estimated_tokens")
    region_hash = value.get("region_sha256")
    path_hashes = value.get("path_sha256s")
    if (
        value.get("schema_version") != 1
        or isinstance(estimated_tokens, bool)
        or not isinstance(estimated_tokens, int)
        or estimated_tokens < 0
        or not isinstance(region_hash, str)
        or not _sha256(region_hash)
        or not isinstance(path_hashes, list)
        or not all(isinstance(item, str) and _sha256(item) for item in path_hashes)
        or value.get("token_estimation_method") != TOKEN_ESTIMATION_METHOD
    ):
        return None
    return estimated_tokens, region_hash, tuple(path_hashes)


def _positive_integer(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
