from __future__ import annotations

from collections.abc import Mapping

_INFRASTRUCTURE_ERROR_FIELDS = (
    ("preparation_error", "infrastructure:preparation"),
    ("execution_error", "infrastructure:execution"),
    ("grader_error", "infrastructure:grader"),
)
_TRANSIENT_PROVIDER_ERROR_CODES = frozenset({"connection", "rate_limit"})


#////////////////////
# Outcome Classification
#////////////////////

def sensitivity_exclusion_reason(row: Mapping[str, object]) -> str | None:
    """Return why a run is excluded from valid-only sensitivity estimates."""
    for field, reason in _INFRASTRUCTURE_ERROR_FIELDS:
        if row.get(field):
            return reason

    termination_reason = row.get("termination_reason")
    if termination_reason == "context_contract_error":
        return "context_contract"
    if termination_reason != "provider_error":
        return None

    provider_error_code = row.get("provider_error_code")
    if provider_error_code == "model_identity":
        return "model_identity_contract"
    if (
        isinstance(provider_error_code, str)
        and provider_error_code in _TRANSIENT_PROVIDER_ERROR_CODES
    ):
        return f"provider:{provider_error_code}"
    return None


def pair_sensitivity_exclusion_reason(
    baseline_row: Mapping[str, object],
    candidate_row: Mapping[str, object],
) -> str | None:
    """Return a stable label retaining every sensitivity exclusion in a pair."""
    reasons = sorted(
        {
            reason
            for row in (baseline_row, candidate_row)
            if (reason := sensitivity_exclusion_reason(row)) is not None
        }
    )
    return "+".join(reasons) if reasons else None
