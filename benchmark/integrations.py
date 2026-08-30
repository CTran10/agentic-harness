from __future__ import annotations

import ipaddress
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from harness import AgentRunResult

#////////////////////
# bcov Observation
#////////////////////

def build_bcov_observation(
    *,
    run_id: str,
    configuration_id: str,
    occurred_at: str,
    agent_result: AgentRunResult,
    verified_success: bool | None = None,
    false_success: bool | None = None,
    failure_category: str | None = None,
    peak_memory_bytes: int | None = None,
    provider: str,
    api_version: str,
) -> dict[str, object]:
    if agent_result.termination_reason == "completed":
        status = "success"
    elif agent_result.termination_reason in {
        "timeout",
        "token_budget",
        "tool_budget",
        "turn_budget",
        "context_budget",
    }:
        status = "partial"
    else:
        status = "failure"

    model_calls: list[dict[str, object]] = []
    tool_calls: list[dict[str, object]] = []
    for event in agent_result.telemetry.events:
        if event.get("type") == "model_turn":
            model_calls.append(
                _bcov_model_call(
                    event,
                    provider=provider,
                    api_version=api_version,
                )
            )
        elif event.get("type") == "tool_call":
            tool_calls.append(_bcov_tool_call(event))

    payload: dict[str, object] = {
        "schema_version": 1,
        "trace_id": run_id,
        "configuration_id": configuration_id,
        "occurred_at": occurred_at,
        "status": status,
        "duration_ms": round(agent_result.telemetry.wall_clock_time * 1_000, 3),
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "retrievals": [],
        "citations": [],
    }
    if verified_success is not None or false_success is not None:
        if verified_success is None or false_success is None:
            raise ValueError(
                "bcov benchmark result requires verified_success and false_success together."
            )
        benchmark_result: dict[str, object] = {
            "schema_version": 1,
            "verified_success": verified_success,
            "false_success": false_success,
            "termination_reason": agent_result.termination_reason,
        }
        if failure_category is not None:
            benchmark_result["failure_category"] = failure_category
        if peak_memory_bytes is not None:
            benchmark_result["peak_memory_bytes"] = peak_memory_bytes
        payload["benchmark_result"] = benchmark_result
    return payload


def load_bcov_configuration_map(path: str | Path) -> dict[str, str]:
    source = Path(path).expanduser().resolve()
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load bcov configuration map from {source}.") from error
    if (
        not isinstance(value, dict)
        or not value
        or not all(
            isinstance(name, str)
            and name
            and isinstance(configuration_id, str)
            and configuration_id
            for name, configuration_id in value.items()
        )
    ):
        raise ValueError("bcov configuration map must map harness names to registered IDs.")
    return cast(dict[str, str], value)


def _bcov_model_call(
    event: dict[str, object],
    *,
    provider: str,
    api_version: str,
) -> dict[str, object]:
    value: dict[str, object] = {
        "sequence": event["sequence"],
        "provider": provider,
        "model": event.get("response_model") or event.get("requested_model") or "unknown",
        "requested_model": event.get("requested_model") or "unknown",
        "api_version": api_version,
        "status": "completed" if event.get("status") == "completed" else "failed",
        "duration_ms": round(_event_number(event, "duration_seconds") * 1_000, 3),
    }
    optional_fields = {
        "response_model": event.get("response_model"),
        "finish_reason": event.get("finish_reason"),
        "input_tokens": event.get("input_tokens"),
        "output_tokens": event.get("output_tokens"),
    }
    value.update({key: item for key, item in optional_fields.items() if item is not None})
    return value


def _bcov_tool_call(event: dict[str, object]) -> dict[str, object]:
    status = "failure" if event["status"] == "error" else event["status"]
    value: dict[str, object] = {
        "sequence": event["sequence"],
        "name": event["name"],
        "phase": "call",
        "status": status,
        "argument_shape": event.get("argument_shape", {}),
        "parent_model_sequence": event["parent_model_sequence"],
        "duration_ms": round(_event_number(event, "duration_seconds") * 1_000, 3),
    }
    if event.get("error_class") is not None:
        value["error_class"] = event["error_class"]
    return value


def _event_number(event: dict[str, object], field_name: str) -> float:
    value = event.get(field_name, 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


#////////////////////
# bcov Collector
#////////////////////

class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


@dataclass(frozen=True, slots=True)
class BcovExporter:
    collector_url: str
    token: str
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        _validate_collector_url(self.collector_url)
        if not 32 <= len(self.token) <= 512 or any(
            character.isspace() or not character.isprintable()
            for character in self.token
        ):
            raise ValueError("bcov token must be 32-512 printable characters without whitespace.")
        if self.timeout_seconds <= 0:
            raise ValueError("bcov exporter timeout must be positive.")

    def send(self, payload: dict[str, object]) -> dict[str, object]:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        request = Request(
            self.collector_url,
            data=encoded,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        opener = build_opener(ProxyHandler({}), _RejectRedirects())
        try:
            with opener.open(request, timeout=self.timeout_seconds) as response:
                raw = response.read(64 * 1024)
                receipt = json.loads(raw)
                return {
                    "status": "sent",
                    "http_status": response.status,
                    "receipt": receipt,
                }
        except HTTPError as error:
            return {
                "status": "error",
                "http_status": error.code,
                "error": "bcov collector rejected the observation.",
            }
        except (OSError, URLError, ValueError, json.JSONDecodeError):
            return {
                "status": "error",
                "http_status": None,
                "error": "bcov collector was unavailable or returned an invalid receipt.",
            }


def _validate_collector_url(value: str) -> None:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path != "/api/observations"
    ):
        raise ValueError(
            "bcov collector URL must be an http(s) /api/observations URL without credentials."
        )
    try:
        is_loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise ValueError("bcov collector URL must use a numeric loopback host.")
