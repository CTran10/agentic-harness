from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Protocol

from model import ModelTurn
from tools.planning import UPDATE_PLAN_TOOL, PlanState
from tools.registry import TOOL_SCHEMAS, create_tool_handlers
from tools.sandbox import resolve_project_path

MINIMAL_SYSTEM_PROMPT = "You are a helpful software engineering agent."

STRONG_PROMPT = """Inspect the repository before modifying it. Do not make unsupported assumptions.
Prefer the smallest targeted change that solves the task and stay within scope.
Use available evidence, run the relevant tests, investigate failures, and inspect the final diff.
Do not claim completion until the requested behavior has been verified."""

PLANNING_PROMPT = """Maintain concise explicit task state with update_plan.
Record only the goal, current hypothesis, known facts, next actions, and completed actions.
Do not place private chain-of-thought or hidden reasoning in the plan."""

VERIFICATION_PROMPT = (
    "Before claiming success, run the configured tests and inspect the final diff.\n"
    "If visible verification fails, investigate and retry within the execution budgets."
)

TASK_STATUS_INSTRUCTION = (
    "In the final response, include exactly one separate status line:\n"
    "TASK_STATUS: success\n"
    "or\n"
    "TASK_STATUS: incomplete\n"
    "Use success only when you believe the requested task is complete. "
    "External verification decides the benchmark result."
)

CONTEXT_ESTIMATE_CHARS_PER_TOKEN = 3
CONTEXT_SAFETY_TOKENS = 64
TRANSCRIPT_TEXT_LIMIT = 250_000
FINAL_ANSWER_BYTE_LIMIT = 250_000
FINAL_ANSWER_TRUNCATION_MARKER = (
    "\n[Final answer truncated; omitted middle content.]\n"
)
_SEARCH_RESULT_LOCATION = re.compile(r"^(.*?):([1-9][0-9]*):")


#////////////////////
# Harness Configuration
#////////////////////

@dataclass(frozen=True, slots=True)
class HarnessConfiguration:
    name: str
    context_engineering: bool = False
    planning: bool = False
    verification: bool = False
    strong_prompt: bool = False
    recent_tool_results: int = 8
    max_tool_result_chars: int = 8_000

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Harness configuration name cannot be empty.")
        feature_values = {
            "context_engineering": self.context_engineering,
            "planning": self.planning,
            "verification": self.verification,
            "strong_prompt": self.strong_prompt,
        }
        if not all(isinstance(value, bool) for value in feature_values.values()):
            raise ValueError("Harness feature flags must be booleans.")
        if (
            isinstance(self.recent_tool_results, bool)
            or not isinstance(self.recent_tool_results, int)
            or not 1 <= self.recent_tool_results <= 100
        ):
            raise ValueError("recent_tool_results must be between 1 and 100.")
        if (
            isinstance(self.max_tool_result_chars, bool)
            or not isinstance(self.max_tool_result_chars, int)
            or not 500 <= self.max_tool_result_chars <= 100_000
        ):
            raise ValueError("max_tool_result_chars must be between 500 and 100,000.")

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "context_engineering": self.context_engineering,
            "planning": self.planning,
            "verification": self.verification,
            "strong_prompt": self.strong_prompt,
            "recent_tool_results": self.recent_tool_results,
            "max_tool_result_chars": self.max_tool_result_chars,
        }


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    max_model_turns: int = 20
    max_tool_calls: int = 60
    max_total_tokens: int = 100_000
    max_wall_clock_seconds: float = 900.0

    def __post_init__(self) -> None:
        numeric_limits = {
            "max_model_turns": self.max_model_turns,
            "max_tool_calls": self.max_tool_calls,
            "max_total_tokens": self.max_total_tokens,
        }
        for name, value in numeric_limits.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if isinstance(self.max_wall_clock_seconds, bool) or not isinstance(
            self.max_wall_clock_seconds,
            (int, float),
        ):
            raise ValueError("max_wall_clock_seconds must be positive.")
        if (
            not math.isfinite(self.max_wall_clock_seconds)
            or self.max_wall_clock_seconds <= 0
        ):
            raise ValueError("max_wall_clock_seconds must be positive.")

    def as_dict(self) -> dict[str, int | float]:
        return {
            "max_model_turns": self.max_model_turns,
            "max_tool_calls": self.max_tool_calls,
            "max_total_tokens": self.max_total_tokens,
            "max_wall_clock_seconds": self.max_wall_clock_seconds,
        }


#////////////////////
# Agent Telemetry
#////////////////////

@dataclass(slots=True)
class AgentTelemetry:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    model_turns: int = 0
    tool_calls: int = 0
    tool_calls_by_type: dict[str, int] = field(default_factory=dict)
    wall_clock_time: float = 0.0
    model_time: float = 0.0
    tool_time: float = 0.0
    reasoning_output_tokens: int = 0
    reasoning_token_observations: int = 0
    reasoning_content_turns: int = 0
    provider_metric_totals: dict[str, float] = field(default_factory=dict)
    provider_metric_observations: dict[str, int] = field(default_factory=dict)
    maximum_input_tokens: int = 0
    maximum_estimated_input_tokens: int = 0
    events: list[dict[str, object]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        reasoning_complete = (
            self.model_turns > 0
            and self.reasoning_token_observations == self.model_turns
        )
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "model_turns": self.model_turns,
            "tool_calls": self.tool_calls,
            "tool_calls_by_type": dict(sorted(self.tool_calls_by_type.items())),
            "wall_clock_time": self.wall_clock_time,
            "model_time": self.model_time,
            "tool_time": self.tool_time,
            "reasoning_output_tokens": (
                self.reasoning_output_tokens
                if reasoning_complete
                else None
            ),
            "observed_reasoning_output_tokens": (
                self.reasoning_output_tokens
                if self.reasoning_token_observations
                else None
            ),
            "reasoning_token_observations": self.reasoning_token_observations,
            "reasoning_token_coverage": {
                "count": self.reasoning_token_observations,
                "expected_count": self.model_turns,
                "complete": reasoning_complete,
            },
            "reasoning_content_turns": self.reasoning_content_turns,
            "average_reasoning_time_seconds": _provider_metric_mean(
                self,
                "reasoning_time_seconds",
            ),
            "maximum_input_tokens": self.maximum_input_tokens,
            "maximum_estimated_input_tokens": self.maximum_estimated_input_tokens,
            "provider_metrics": {
                name: {
                    "count": self.provider_metric_observations[name],
                    "expected_count": self.model_turns,
                    "complete": (
                        self.model_turns > 0
                        and self.provider_metric_observations[name]
                        == self.model_turns
                    ),
                    "total": total,
                    "mean": total / self.provider_metric_observations[name],
                }
                for name, total in sorted(self.provider_metric_totals.items())
            },
        }


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    agent_completed: bool
    claimed_success: bool
    final_answer: str
    termination_reason: str
    error: str | None
    latest_tests_passed: bool | None
    final_diff_inspected: bool
    telemetry: AgentTelemetry
    transcript: tuple[dict[str, object], ...] = ()
    final_answer_receipt: dict[str, object] = field(default_factory=dict)


class InstrumentedModel(Protocol):
    model: str

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        timeout: float | None = None,
        max_output_tokens: int | None = None,
    ) -> ModelTurn: ...


@dataclass(slots=True)
class _VerificationState:
    latest_tests_passed: bool | None = None
    final_diff_inspected: bool = False

    def missing_evidence(self) -> list[str]:
        missing: list[str] = []
        if self.latest_tests_passed is not True:
            missing.append("a passing run_tests result")
        if not self.final_diff_inspected:
            missing.append("a successful git_diff inspection")
        return missing


#////////////////////
# Agent Runner
#////////////////////

class AgentRunner:
    def __init__(
        self,
        model: InstrumentedModel,
        configuration: HarnessConfiguration,
        limits: ResourceLimits,
        context_limit: int | None = None,
    ) -> None:
        self.model = model
        self.configuration = configuration
        self.limits = limits
        self.context_limit = context_limit

    def run(
        self,
        task: str,
        *,
        project_root: Path,
        test_command: tuple[str, ...],
    ) -> AgentRunResult:
        if not task.strip():
            raise ValueError("Task prompt cannot be empty.")
        project_root = project_root.resolve()
        if not project_root.is_dir():
            raise ValueError("Agent project root must be a directory.")

        started_at = monotonic()
        deadline = started_at + self.limits.max_wall_clock_seconds
        telemetry = AgentTelemetry()
        verification = _VerificationState()
        plan_state = PlanState(goal=task.strip()[:500])

        schemas = list(TOOL_SCHEMAS)
        handlers = create_tool_handlers(
            project_root,
            test_command,
            remaining_time=lambda: max(0.001, deadline - monotonic()),
        )
        if self.configuration.planning:
            schemas.append(UPDATE_PLAN_TOOL.schema())
            handlers[UPDATE_PLAN_TOOL.name] = partial(UPDATE_PLAN_TOOL.handler, plan_state)

        messages: list[dict[str, object]] = [
            {
                "role": "system",
                "content": build_system_prompt(self.configuration),
            },
            {
                "role": "user",
                "content": f"{task.strip()}\n\n{TASK_STATUS_INSTRUCTION}",
            },
        ]

        agent_completed = False
        claimed_success = False
        final_answer = ""
        final_answer_receipt = _final_answer_receipt(final_answer)
        termination_reason = "runtime_error"
        error_message: str | None = None
        transcript: list[dict[str, object]] = []

        while True:
            budget_reason = _budget_reason(telemetry, self.limits, deadline)
            if budget_reason is not None:
                termination_reason = budget_reason
                break

            remaining_time = max(0.001, deadline - monotonic())
            remaining_tokens = self.limits.max_total_tokens - telemetry.total_tokens
            prepared_messages = _messages_for_model(
                messages,
                self.configuration,
                plan_state,
            )
            output_budget, estimated_input_tokens = _model_output_budget(
                prepared_messages,
                schemas,
                remaining_tokens=remaining_tokens,
                context_limit=self.context_limit,
            )
            telemetry.maximum_estimated_input_tokens = max(
                telemetry.maximum_estimated_input_tokens,
                estimated_input_tokens,
            )
            if output_budget <= 0:
                termination_reason = "context_budget"
                error_message = (
                    "Conservative prompt estimate left no output capacity in the "
                    "declared context window."
                )
                break
            model_started = monotonic()
            telemetry.model_turns += 1
            model_sequence = telemetry.model_turns

            try:
                turn = self.model.complete(
                    prepared_messages,
                    tools=schemas,
                    timeout=remaining_time,
                    max_output_tokens=output_budget,
                )
            except Exception as error:  # The provider boundary owns the specific SDK errors.
                duration = monotonic() - model_started
                telemetry.model_time += duration
                error_code = _provider_error_code(error, deadline)
                termination_reason = "timeout" if error_code == "timeout" else "provider_error"
                error_message = _bounded_error(error)
                telemetry.events.append(
                    {
                        "type": "model_turn",
                        "sequence": model_sequence,
                        "status": "error",
                        "duration_seconds": duration,
                        "error_class": "provider",
                        "error_code": error_code,
                        "requested_model": self.model.model,
                    }
                )
                break

            model_duration = monotonic() - model_started
            telemetry.model_time += model_duration
            if (
                not isinstance(turn.response_model, str)
                or not turn.response_model.strip()
                or turn.response_model != self.model.model
            ):
                termination_reason = "provider_error"
                error_message = (
                    "Measured response model did not match the requested model: "
                    f"expected {self.model.model!r}, received {turn.response_model!r}."
                )
                telemetry.events.append(
                    {
                        "type": "model_turn",
                        "sequence": model_sequence,
                        "status": "error",
                        "duration_seconds": model_duration,
                        "input_tokens": turn.input_tokens,
                        "output_tokens": turn.output_tokens,
                        "total_tokens": turn.total_tokens,
                        "requested_model": self.model.model,
                        "response_model": turn.response_model,
                        "finish_reason": turn.finish_reason,
                        "reasoning_output_tokens": turn.reasoning_output_tokens,
                        "reasoning_available": turn.reasoning_content is not None,
                        "provider_metrics": turn.provider_metrics,
                        "estimated_input_tokens": estimated_input_tokens,
                        "error_class": "provider",
                        "error_code": "model_identity",
                    }
                )
                transcript.append(
                    {
                        "type": "model_turn",
                        "sequence": model_sequence,
                        "assistant_content": _transcript_text(
                            _message_content(turn.message)
                        ),
                        "reasoning_content": _transcript_text(turn.reasoning_content),
                        "reasoning_output_tokens": turn.reasoning_output_tokens,
                        "provider_metrics": turn.provider_metrics,
                        "input_tokens": turn.input_tokens,
                        "output_tokens": turn.output_tokens,
                        "total_tokens": turn.total_tokens,
                        "finish_reason": turn.finish_reason,
                        "identity_contract_error": True,
                    }
                )
                break
            telemetry.input_tokens += turn.input_tokens
            telemetry.output_tokens += turn.output_tokens
            telemetry.total_tokens += turn.total_tokens
            telemetry.maximum_input_tokens = max(
                telemetry.maximum_input_tokens,
                turn.input_tokens,
            )
            _record_provider_metrics(telemetry, turn)
            telemetry.events.append(
                {
                    "type": "model_turn",
                    "sequence": model_sequence,
                    "status": "completed",
                    "duration_seconds": model_duration,
                    "input_tokens": turn.input_tokens,
                    "output_tokens": turn.output_tokens,
                    "total_tokens": turn.total_tokens,
                    "requested_model": self.model.model,
                    "response_model": turn.response_model,
                    "finish_reason": turn.finish_reason,
                    "reasoning_output_tokens": turn.reasoning_output_tokens,
                    "reasoning_available": turn.reasoning_content is not None,
                    "provider_metrics": turn.provider_metrics,
                    "estimated_input_tokens": estimated_input_tokens,
                }
            )
            transcript.append(
                {
                    "type": "model_turn",
                    "sequence": model_sequence,
                    "assistant_content": _transcript_text(_message_content(turn.message)),
                    "reasoning_content": _transcript_text(turn.reasoning_content),
                    "reasoning_output_tokens": turn.reasoning_output_tokens,
                    "provider_metrics": turn.provider_metrics,
                    "input_tokens": turn.input_tokens,
                    "output_tokens": turn.output_tokens,
                    "total_tokens": turn.total_tokens,
                    "finish_reason": turn.finish_reason,
                }
            )

            if self.context_limit is not None and turn.total_tokens > self.context_limit:
                termination_reason = "context_contract_error"
                error_message = (
                    f"Provider reported {turn.total_tokens} tokens for a declared "
                    f"{self.context_limit}-token context window."
                )
                break

            if telemetry.total_tokens > self.limits.max_total_tokens:
                termination_reason = "token_budget"
                break
            if monotonic() >= deadline:
                termination_reason = "timeout"
                break

            assistant_message = _message_dict(turn.message)
            tool_calls = _tool_calls(turn.message)

            if not tool_calls:
                raw_final_answer = _message_content(turn.message)
                task_status = _task_status(raw_final_answer)
                final_answer, final_answer_receipt = _bounded_final_answer(
                    raw_final_answer
                )
                current_claim = task_status == "success"
                if (
                    self.configuration.verification
                    and task_status != "incomplete"
                    and verification.missing_evidence()
                ):
                    messages.append(assistant_message)
                    missing = ", ".join(verification.missing_evidence())
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Verification is required before TASK_STATUS: success. "
                                f"Still needed: {missing}. Continue within the remaining budgets."
                            ),
                        }
                    )
                    continue

                messages.append(assistant_message)
                agent_completed = True
                claimed_success = current_claim
                termination_reason = "completed"
                break

            messages.append(assistant_message)
            stop_for_budget = False

            for tool_call in tool_calls:
                budget_reason = _tool_budget_reason(telemetry, self.limits, deadline)
                if budget_reason is not None:
                    termination_reason = budget_reason
                    stop_for_budget = True
                    break

                telemetry.tool_calls += 1
                tool_sequence = telemetry.tool_calls
                tool_name, tool_call_id, raw_arguments = _tool_call_fields(tool_call)
                telemetry.tool_calls_by_type[tool_name] = (
                    telemetry.tool_calls_by_type.get(tool_name, 0) + 1
                )

                arguments, argument_error = _parse_arguments(raw_arguments)
                argument_shape = _argument_shape(arguments)
                handler = handlers.get(tool_name)
                tool_started = monotonic()
                error_class: str | None = None

                if argument_error is not None:
                    result = _tool_error(
                        argument_error,
                        "Send one valid JSON object for the tool arguments.",
                    )
                    error_class = "validation"
                elif handler is None:
                    result = _tool_error(
                        f"Unknown tool: {tool_name}",
                        "Choose one of the declared tools.",
                    )
                    error_class = "unknown_tool"
                else:
                    try:
                        result = handler(**arguments)
                    except Exception as error:
                        result = _tool_error(
                            _bounded_error(error),
                            "Inspect the failure and choose one bounded recovery step.",
                        )
                        error_class = "runtime"

                tool_duration = monotonic() - tool_started
                telemetry.tool_time += tool_duration
                status = _tool_status(result)
                if status != "success" and error_class is None:
                    error_class = "tool_failure"
                error_code = _tool_error_code(
                    tool_name,
                    result,
                    argument_error=argument_error,
                    handler_missing=handler is None,
                )
                result_digest = hashlib.sha256(result.encode("utf-8")).hexdigest()
                resource_exposure = _safe_resource_exposure(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=result,
                    result_digest=result_digest,
                    project_root=project_root,
                )

                telemetry.events.append(
                    {
                        "type": "tool_call",
                        "sequence": tool_sequence,
                        "name": tool_name,
                        "status": status,
                        "duration_seconds": tool_duration,
                        "argument_shape": argument_shape,
                        "parent_model_sequence": model_sequence,
                        "error_class": error_class,
                        "error_code": error_code,
                        "result_chars": len(result),
                        "result_sha256": result_digest,
                        "resource_exposure": resource_exposure,
                    }
                )
                transcript.append(
                    {
                        "type": "tool_call",
                        "sequence": tool_sequence,
                        "parent_model_sequence": model_sequence,
                        "name": tool_name,
                        "arguments": _transcript_text(raw_arguments),
                        "result": _transcript_text(result),
                        "status": status,
                        "error_class": error_class,
                        "error_code": error_code,
                        "duration_seconds": tool_duration,
                    }
                )
                _record_verification(verification, tool_name, result, status)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": result,
                    }
                )

            if stop_for_budget:
                break

        telemetry.wall_clock_time = monotonic() - started_at
        return AgentRunResult(
            agent_completed=agent_completed,
            claimed_success=claimed_success,
            final_answer=final_answer,
            termination_reason=termination_reason,
            error=error_message,
            latest_tests_passed=verification.latest_tests_passed,
            final_diff_inspected=verification.final_diff_inspected,
            telemetry=telemetry,
            transcript=tuple(transcript),
            final_answer_receipt=final_answer_receipt,
        )


#////////////////////
# Prompt and Context
#////////////////////

def build_system_prompt(configuration: HarnessConfiguration) -> str:
    sections = [MINIMAL_SYSTEM_PROMPT]
    if configuration.planning:
        sections.append(PLANNING_PROMPT)
    if configuration.verification:
        sections.append(VERIFICATION_PROMPT)
    if configuration.strong_prompt:
        sections.append(STRONG_PROMPT)
    return "\n\n".join(sections)


def prompt_hash(configuration: HarnessConfiguration) -> str:
    return hashlib.sha256(build_system_prompt(configuration).encode("utf-8")).hexdigest()


def tool_schema_hash(configuration: HarnessConfiguration) -> str:
    schemas = list(TOOL_SCHEMAS)
    if configuration.planning:
        schemas.append(UPDATE_PLAN_TOOL.schema())
    payload = json.dumps(schemas, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _messages_for_model(
    messages: list[dict[str, object]],
    configuration: HarnessConfiguration,
    plan_state: PlanState,
) -> list[dict[str, object]]:
    prepared = copy.deepcopy(messages)

    if configuration.planning:
        prepared.insert(
            1,
            {
                "role": "system",
                "content": (
                    "Explicit planning state (not private reasoning): "
                    + json.dumps(plan_state.as_dict(), separators=(",", ":"))
                ),
            },
        )

    if not configuration.context_engineering:
        return prepared

    tool_indices = [
        index
        for index, message in enumerate(prepared)
        if message.get("role") == "tool"
    ]
    recent_indices = set(tool_indices[-configuration.recent_tool_results :])

    for index in tool_indices:
        content = prepared[index].get("content")
        if not isinstance(content, str):
            continue
        if index not in recent_indices:
            prepared[index]["content"] = "[Earlier tool result omitted by context policy.]"
            continue
        if len(content) > configuration.max_tool_result_chars:
            prepared[index]["content"] = (
                content[: configuration.max_tool_result_chars]
                + "\n[Tool result truncated by context policy.]"
            )
    return prepared


#////////////////////
# Runtime Helpers
#////////////////////

def _budget_reason(
    telemetry: AgentTelemetry,
    limits: ResourceLimits,
    deadline: float,
) -> str | None:
    if monotonic() >= deadline:
        return "timeout"
    if telemetry.model_turns >= limits.max_model_turns:
        return "turn_budget"
    if telemetry.tool_calls >= limits.max_tool_calls:
        return "tool_budget"
    if telemetry.total_tokens >= limits.max_total_tokens:
        return "token_budget"
    return None


def _tool_budget_reason(
    telemetry: AgentTelemetry,
    limits: ResourceLimits,
    deadline: float,
) -> str | None:
    if monotonic() >= deadline:
        return "timeout"
    if telemetry.tool_calls >= limits.max_tool_calls:
        return "tool_budget"
    if telemetry.total_tokens >= limits.max_total_tokens:
        return "token_budget"
    return None


def _message_dict(message: object) -> dict[str, object]:
    if isinstance(message, Mapping):
        return copy.deepcopy(dict(message))
    model_dump = getattr(message, "model_dump", None)
    if callable(model_dump):
        value = model_dump(mode="json", exclude_none=True)
        if isinstance(value, dict):
            return value
    raise RuntimeError("Model message could not be converted to a dictionary.")


def _message_content(message: object) -> str:
    if isinstance(message, Mapping):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)
    return content if isinstance(content, str) else ""


def _tool_calls(message: object) -> list[object]:
    if isinstance(message, Mapping):
        value = message.get("tool_calls")
    else:
        value = getattr(message, "tool_calls", None)
    return list(value) if isinstance(value, (list, tuple)) else []


def _tool_call_fields(tool_call: object) -> tuple[str, str, str]:
    if isinstance(tool_call, Mapping):
        tool_call_id = tool_call.get("id")
        function = tool_call.get("function")
        if not isinstance(function, Mapping):
            function = {}
        name = function.get("name")
        arguments = function.get("arguments")
    else:
        tool_call_id = getattr(tool_call, "id", None)
        function = getattr(tool_call, "function", None)
        name = getattr(function, "name", None)
        arguments = getattr(function, "arguments", None)

    return (
        name if isinstance(name, str) and name else "unknown_tool",
        tool_call_id if isinstance(tool_call_id, str) and tool_call_id else "missing_call_id",
        arguments if isinstance(arguments, str) else "{}",
    )


def _parse_arguments(value: str) -> tuple[dict[str, object], str | None]:
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        return {}, "Tool arguments were not valid JSON."
    if not isinstance(parsed, dict) or not all(isinstance(key, str) for key in parsed):
        return {}, "Tool arguments must be one JSON object with string keys."
    return parsed, None


def _argument_shape(arguments: Mapping[str, object]) -> dict[str, str]:
    return {
        key: _json_type(value)
        for key, value in sorted(arguments.items())
    }


def _json_type(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _tool_error(summary: str, next_action: str) -> str:
    return json.dumps(
        {
            "status": "error",
            "summary": summary,
            "next_actions": [next_action],
            "artifacts": [],
        },
        separators=(",", ":"),
    )


def _tool_status(result: str) -> str:
    try:
        value = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        value = None
    if isinstance(value, dict) and value.get("status") in {"success", "warning", "error"}:
        return str(value["status"])
    normalized = result.casefold()
    if normalized.startswith("error") or "tests failed." in normalized:
        return "error"
    if "timed out" in normalized:
        return "error"
    return "success"


def _tool_error_code(
    tool_name: str,
    result: str,
    *,
    argument_error: str | None,
    handler_missing: bool,
) -> str | None:
    if argument_error is not None:
        return "invalid_arguments"
    if handler_missing:
        return "unknown_tool"
    normalized = result.casefold()
    if _tool_status(result) == "success":
        return None
    patterns = {
        "empty_query": ("query cannot be empty",),
        "path_rejected": ("outside", "symlink", "ignored path", "excluded"),
        "path_missing": ("does not exist", "not found"),
        "patch_too_large": ("patch is too large",),
        "patch_empty": ("patch cannot be empty", "empty patch"),
        "patch_context_mismatch": ("patch failed", "does not apply", "context"),
        "command_timeout": ("timed out",),
        "test_failure": ("tests failed",),
    }
    for code, fragments in patterns.items():
        if any(fragment in normalized for fragment in fragments):
            return code
    return f"{tool_name}_failure"


def _record_verification(
    state: _VerificationState,
    tool_name: str,
    result: str,
    status: str,
) -> None:
    if tool_name == "apply_patch" and status == "success":
        # Evidence gathered before a repository mutation no longer describes the final state.
        state.latest_tests_passed = None
        state.final_diff_inspected = False
    elif tool_name == "run_tests":
        state.latest_tests_passed = result.startswith("Tests passed.")
    elif tool_name == "git_diff" and status == "success":
        state.final_diff_inspected = True


def _task_status(final_answer: str) -> str | None:
    statuses = {
        line.strip().casefold().removeprefix("task_status:").strip()
        for line in final_answer.splitlines()
        if line.strip().casefold().startswith("task_status:")
    }
    if statuses == {"success"}:
        return "success"
    if statuses == {"incomplete"}:
        return "incomplete"
    return None


def _provider_error_code(error: Exception, deadline: float) -> str:
    name = type(error).__name__.casefold()
    status_code = getattr(error, "status_code", None)
    if monotonic() >= deadline or isinstance(error, TimeoutError) or name in {
        "apitimeouterror",
        "timeouterror",
    }:
        return "timeout"
    if isinstance(error, ConnectionError) or name in {
        "apiconnectionerror",
        "connectionerror",
        "connectionrefusederror",
    }:
        return "connection"
    if status_code in {401, 403} or name in {
        "authenticationerror",
        "permissiondeniederror",
    }:
        return "authentication"
    if status_code == 429 or name == "ratelimiterror":
        return "rate_limit"
    if isinstance(status_code, int) or name in {
        "apistatuserror",
        "badrequesterror",
        "conflicterror",
        "internalservererror",
        "notfounderror",
        "unprocessableentityerror",
    }:
        return "api_response"
    return "provider_failure"


def _bounded_error(error: Exception) -> str:
    text = str(error).strip() or type(error).__name__
    return text[:500]


def _model_output_budget(
    messages: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]],
    *,
    remaining_tokens: int,
    context_limit: int | None,
) -> tuple[int, int]:
    serialized = json.dumps(
        {"messages": messages, "tools": tools},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    estimated_input_tokens = max(
        1,
        math.ceil(len(serialized) / CONTEXT_ESTIMATE_CHARS_PER_TOKEN),
    )
    output_budget = remaining_tokens
    if context_limit is not None:
        output_budget = min(
            output_budget,
            context_limit - estimated_input_tokens - CONTEXT_SAFETY_TOKENS,
        )
    return output_budget, estimated_input_tokens


def _record_provider_metrics(telemetry: AgentTelemetry, turn: ModelTurn) -> None:
    if turn.reasoning_content is not None:
        telemetry.reasoning_content_turns += 1
    if turn.reasoning_output_tokens is not None:
        telemetry.reasoning_output_tokens += turn.reasoning_output_tokens
        telemetry.reasoning_token_observations += 1
    for name in (
        "time_to_first_token_seconds",
        "generation_time_seconds",
        "reasoning_time_seconds",
        "tokens_per_second",
        "model_load_time_seconds",
    ):
        value = turn.provider_metrics.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total = telemetry.provider_metric_totals.get(name, 0.0) + float(value)
            if not math.isfinite(total):
                continue
            telemetry.provider_metric_totals[name] = total
            telemetry.provider_metric_observations[name] = (
                telemetry.provider_metric_observations.get(name, 0) + 1
            )


def _provider_metric_mean(telemetry: AgentTelemetry, name: str) -> float | None:
    count = telemetry.provider_metric_observations.get(name, 0)
    if not count or count != telemetry.model_turns:
        return None
    return telemetry.provider_metric_totals[name] / count


def _safe_resource_exposure(
    *,
    tool_name: str,
    arguments: Mapping[str, object],
    result: str,
    result_digest: str,
    project_root: Path,
) -> dict[str, object]:
    try:
        return _resource_exposure(
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            result_digest=result_digest,
            project_root=project_root,
        )
    except Exception:  # noqa: BLE001 - telemetry must never alter the observed trajectory.
        return {"schema_version": 1, "status": "error"}


def _resource_exposure(
    *,
    tool_name: str,
    arguments: Mapping[str, object],
    result: str,
    result_digest: str,
    project_root: Path,
) -> dict[str, object]:
    raw_paths = _resource_paths(tool_name, arguments, result)
    root = project_root.resolve()
    path_hashes = {
        hashlib.sha256(
            resolve_project_path(root, raw_path)
            .relative_to(root)
            .as_posix()
            .encode("utf-8")
        ).hexdigest()
        for raw_path in raw_paths
        if raw_path != "/dev/null"
    }
    return {
        "schema_version": 1,
        "status": "recorded",
        "path_sha256s": sorted(path_hashes),
        "region_sha256": result_digest,
        "estimated_tokens": (
            math.ceil(len(result) / CONTEXT_ESTIMATE_CHARS_PER_TOKEN)
            if result
            else 0
        ),
        "token_estimation_method": "ceil_characters_divided_by_3",
    }


def _resource_paths(
    tool_name: str,
    arguments: Mapping[str, object],
    result: str,
) -> list[str]:
    requested_path = arguments.get("path")
    path = requested_path if isinstance(requested_path, str) else "."
    if tool_name == "read_file":
        return [path]
    if tool_name == "search_code":
        matches = _search_result_paths(result)
        return matches or [path]
    if tool_name == "list_directory":
        entries = [
            (Path(path) / line).as_posix()
            for line in result.splitlines()
            if line and not line.startswith(("Error ", "["))
        ]
        return entries or [path]
    if tool_name == "apply_patch":
        patch = arguments.get("patch")
        return _patch_paths(patch if isinstance(patch, str) else "")
    if tool_name == "git_diff":
        return _patch_paths(result)
    if tool_name == "git_status":
        return [
            line[3:].rsplit(" -> ", 1)[-1]
            for line in result.splitlines()
            if len(line) > 3 and not line.startswith("## ")
        ]
    return []


def _search_result_paths(result: str) -> list[str]:
    paths: list[str] = []
    for line in result.splitlines():
        match = _SEARCH_RESULT_LOCATION.match(line)
        if match is not None:
            paths.append(match.group(1))
    return paths


def _patch_paths(value: str) -> list[str]:
    paths: list[str] = []
    for line in value.splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            paths.append(line[6:].split("\t", 1)[0])
            continue
        for marker in ("*** Add File: ", "*** Delete File: ", "*** Update File: "):
            if line.startswith(marker):
                paths.append(line.removeprefix(marker))
                break
    return paths


def _transcript_text(value: str | None) -> dict[str, object] | None:
    if value is None:
        return None
    encoded = value.encode("utf-8")
    return {
        "text": value[:TRANSCRIPT_TEXT_LIMIT],
        "characters": len(value),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "truncated": len(value) > TRANSCRIPT_TEXT_LIMIT,
    }


def _bounded_final_answer(value: str) -> tuple[str, dict[str, object]]:
    receipt = _final_answer_receipt(value)
    encoded = value.encode("utf-8")
    if len(encoded) <= FINAL_ANSWER_BYTE_LIMIT:
        return value, receipt

    marker = FINAL_ANSWER_TRUNCATION_MARKER.encode("utf-8")
    retained_bytes = FINAL_ANSWER_BYTE_LIMIT - len(marker)
    head_size = retained_bytes // 2
    tail_size = retained_bytes - head_size
    head = encoded[:head_size].decode("utf-8", errors="ignore")
    tail = encoded[-tail_size:].decode("utf-8", errors="ignore")
    bounded = f"{head}{FINAL_ANSWER_TRUNCATION_MARKER}{tail}"
    while len(bounded.encode("utf-8")) > FINAL_ANSWER_BYTE_LIMIT:
        tail = tail[1:]
        bounded = f"{head}{FINAL_ANSWER_TRUNCATION_MARKER}{tail}"
    return bounded, receipt


def _final_answer_receipt(value: str) -> dict[str, object]:
    encoded = value.encode("utf-8")
    return {
        "original_characters": len(value),
        "original_bytes": len(encoded),
        "original_sha256": hashlib.sha256(encoded).hexdigest(),
        "truncated": len(encoded) > FINAL_ANSWER_BYTE_LIMIT,
        "retained_byte_limit": FINAL_ANSWER_BYTE_LIMIT,
    }
