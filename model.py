from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

_MAX_PROVIDER_METADATA_DEPTH = 4
_MAX_PROVIDER_METADATA_ITEMS = 48
_MAX_PROVIDER_METADATA_STRING_CHARS = 128
_MAX_PROVIDER_METADATA_BYTES = 16_384
_MAX_TOKEN_COUNT = 2_147_483_647
_MISSING = object()

#/////////////////
# Model Turn
#/////////////////

@dataclass(frozen=True, slots=True)
class ModelTurn:
    message: Any
    response_model: str | None
    finish_reason: str | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    reasoning_content: str | None = None
    reasoning_output_tokens: int | None = None
    provider_metrics: dict[str, object] = field(default_factory=dict)


#/////////////////
# Model
#/////////////////

class LocalModel:

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:1234/api/v0",
        temperature: float | None = None,
        sampling_settings: dict[str, Any] | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self.sampling_settings = dict(sampling_settings or {})

        protected_settings = {
            "max_completion_tokens",
            "max_tokens",
            "messages",
            "model",
            "n",
            "stream",
            "stream_options",
            "temperature",
            "timeout",
            "tools",
        }
        overlap = protected_settings.intersection(self.sampling_settings)
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(f"Sampling settings cannot replace: {names}")

        self.client = OpenAI(
            base_url=base_url,
            api_key="lm-studio",
        )

    def chat(self, messages, tools=None):
        """Keep the original interactive-agent interface unchanged."""

        response = self._create_completion(messages, tools=tools)
        if not response.choices:
            raise RuntimeError("Model response did not include a completion choice.")
        return response.choices[0].message

    def complete(
        self,
        messages,
        *,
        tools=None,
        timeout: float | None = None,
        max_output_tokens: int | None = None,
    ) -> ModelTurn:
        response = self._create_completion(
            messages,
            tools=tools,
            timeout=timeout,
            max_output_tokens=max_output_tokens,
        )

        if not response.choices:
            raise RuntimeError("Model response did not include a completion choice.")
        if response.usage is None:
            # Silent zeroes would make every efficiency comparison look cleaner than reality.
            raise RuntimeError("Model response did not include token usage.")

        choice = response.choices[0]
        input_tokens = _token_count(response.usage, "prompt_tokens")
        output_tokens = _token_count(response.usage, "completion_tokens")
        total_tokens = _token_count(response.usage, "total_tokens")
        if total_tokens != input_tokens + output_tokens:
            raise RuntimeError(
                "Model token usage was internally inconsistent: "
                f"prompt {input_tokens} + completion {output_tokens} != total {total_tokens}."
            )
        reasoning_content = _provider_reasoning(choice.message)
        reasoning_output_tokens = _reasoning_tokens(response.usage)
        if (
            reasoning_output_tokens is not None
            and reasoning_output_tokens > output_tokens
        ):
            raise RuntimeError(
                "Provider reasoning token usage exceeded completion token usage."
            )
        return ModelTurn(
            message=choice.message,
            response_model=response.model,
            finish_reason=choice.finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            reasoning_content=reasoning_content,
            reasoning_output_tokens=reasoning_output_tokens,
            provider_metrics=_provider_metrics(response),
        )

    def preflight(
        self,
        *,
        context_limit: int | None = None,
        timeout: float = 60.0,
    ) -> dict[str, object]:
        """Confirm the requested model and warm it before measured runs."""

        client = self.client.with_options(timeout=timeout, max_retries=0)
        inventory_before = client.models.list()
        entries_before = _inventory_entries(inventory_before)
        requested_before = _inventory_model(entries_before, self.model)
        if requested_before is None:
            raise RuntimeError(
                f"Requested model {self.model!r} is not present in the provider inventory."
            )

        turn = self.complete(
            [{"role": "user", "content": "Reply with OK."}],
            timeout=timeout,
            max_output_tokens=2,
        )
        if not isinstance(turn.response_model, str) or not turn.response_model.strip():
            raise RuntimeError("Warm-up response model was missing.")
        if turn.response_model != self.model:
            raise RuntimeError(
                "Warm-up response model did not match the requested model: "
                f"expected {self.model!r}, received {turn.response_model!r}."
            )

        inventory_after = client.models.list()
        entries_after = _inventory_entries(inventory_after)
        requested_after = _inventory_model(entries_after, self.model)
        if requested_after is None:
            raise RuntimeError(
                f"Requested model {self.model!r} disappeared from the provider inventory."
            )
        load_state = _field(requested_after, "state")
        if load_state is not None and load_state != "loaded":
            raise RuntimeError(
                f"Requested model {self.model!r} is not loaded after warm-up "
                f"(provider state: {load_state!r})."
            )

        model_info = turn.provider_metrics.get("model_info")
        provider_context_length = _positive_int(_field(model_info, "context_length"))
        provider_context_source: str | None = None
        if provider_context_length is not None:
            provider_context_source = "warmup.model_info.context_length"
        else:
            provider_context_length = _positive_int(
                _field(requested_after, "max_context_length")
            )
            if provider_context_length is not None:
                provider_context_source = "inventory.max_context_length"
        if context_limit is not None:
            if provider_context_length is None:
                raise RuntimeError(
                    "Configured context limit could not be verified from provider metadata."
                )
            if context_limit > provider_context_length:
                raise RuntimeError(
                    "Configured context limit exceeds the provider context length: "
                    f"configured {context_limit}, observed {provider_context_length}."
                )

        before_evidence = _inventory_evidence(requested_before)
        after_evidence = _inventory_evidence(requested_after)
        return {
            "status": "passed",
            "requested_model": self.model,
            "response_model": turn.response_model,
            "loaded_model_count": len(entries_after),
            "context_limit": context_limit,
            "provider_load_state": load_state,
            "provider_context_length": provider_context_length,
            "provider_context_source": provider_context_source,
            "provider_evidence": {
                "inventory_before": before_evidence,
                "inventory_after": after_evidence,
                "load_state_exposed": load_state is not None,
                "context": {
                    "configured_length": context_limit,
                    "provider_length": provider_context_length,
                    "source": provider_context_source,
                },
            },
            "warmup": {
                "input_tokens": turn.input_tokens,
                "output_tokens": turn.output_tokens,
                "total_tokens": turn.total_tokens,
                "finish_reason": turn.finish_reason,
                "provider_metrics": turn.provider_metrics,
            },
        }

    def _create_completion(
        self,
        messages,
        *,
        tools=None,
        timeout: float | None = None,
        max_output_tokens: int | None = None,
    ):
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            **self.sampling_settings,
        }
        if tools:
            request["tools"] = tools
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if max_output_tokens is not None:
            request["max_tokens"] = max_output_tokens

        client = (
            self.client.with_options(timeout=timeout, max_retries=0)
            if timeout is not None
            else self.client
        )
        return client.chat.completions.create(**request)


#/////////////////
# Provider Metadata
#/////////////////

@dataclass(slots=True)
class _MetadataBudget:
    remaining_items: int = _MAX_PROVIDER_METADATA_ITEMS
    truncated: bool = False


def _inventory_entries(inventory: object) -> list[object]:
    data = _field(inventory, "data")
    return list(data) if isinstance(data, (list, tuple)) else []


def _inventory_model(entries: list[object], identifier: str) -> object | None:
    return next((item for item in entries if _field(item, "id") == identifier), None)


def _inventory_evidence(item: object) -> dict[str, object]:
    evidence: dict[str, object] = {"id": _field(item, "id")}
    state = _field(item, "state")
    if state is not None:
        evidence["state"] = state
    max_context_length = _positive_int(_field(item, "max_context_length"))
    if max_context_length is not None:
        evidence["max_context_length"] = max_context_length
    return evidence

def _provider_reasoning(message: object) -> str | None:
    for name in ("reasoning_content", "reasoning"):
        value = _field(message, name)
        if isinstance(value, str) and value:
            return value
    return None


def _reasoning_tokens(usage: object) -> int | None:
    details = _field(usage, "completion_tokens_details")
    value = _field(details, "reasoning_tokens")
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else None
    )


def _provider_metrics(response: object) -> dict[str, object]:
    stats = _field(response, "stats")
    metrics: dict[str, object] = {}
    canonical_fields = {
        "time_to_first_token_seconds": (
            "time_to_first_token_seconds",
            "time_to_first_token",
        ),
        "generation_time_seconds": (
            "generation_time_seconds",
            "generation_time",
        ),
        "reasoning_time_seconds": (
            "reasoning_time_seconds",
            "reasoning_time",
        ),
        "tokens_per_second": ("tokens_per_second",),
        "model_load_time_seconds": (
            "model_load_time_seconds",
            "model_load_time",
        ),
    }
    for canonical_name, provider_names in canonical_fields.items():
        for provider_name in provider_names:
            value = _field(stats, provider_name)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                metrics[canonical_name] = float(value)
                break

    metadata, receipt = _bounded_provider_metadata(response)
    metrics.update(metadata)
    metrics["provider_metadata_receipt"] = receipt
    return metrics


def _field(value: object, name: str) -> object:
    if isinstance(value, Mapping):
        return value.get(name)
    direct = getattr(value, name, None)
    if direct is not None:
        return direct
    extra = getattr(value, "model_extra", None)
    return extra.get(name) if isinstance(extra, Mapping) else None


def _bounded_provider_metadata(
    response: object,
) -> tuple[dict[str, object], dict[str, object]]:
    model_info_source = _field(response, "model_info")
    context_length = _positive_int(_field(model_info_source, "context_length"))
    sources = (
        ("model_info", model_info_source),
        ("stats", _field(response, "stats")),
        ("runtime", _field(response, "runtime")),
        ("model_instance_id", _field(response, "model_instance_id")),
        ("response_id", _field(response, "id")),
    )
    budget = _MetadataBudget()
    copied: dict[str, object] = {}
    for name, source in sources:
        bounded = _bounded_json_value(source, budget, depth=0)
        if bounded is not _MISSING and bounded is not None:
            copied[name] = bounded

    # Context length is a benchmark contract field, so keep a valid scalar even when unrelated
    # provider metadata exhausts the shared item budget.
    if context_length is not None:
        model_info = copied.get("model_info")
        if not isinstance(model_info, dict):
            model_info = {}
            copied["model_info"] = model_info
        model_info["context_length"] = context_length

    encoded = _encoded_metadata(copied)
    if len(encoded) > _MAX_PROVIDER_METADATA_BYTES:
        budget.truncated = True
        copied = (
            {"model_info": {"context_length": context_length}}
            if context_length is not None
            else {}
        )
        encoded = _encoded_metadata(copied)

    receipt = {
        "truncated": budget.truncated,
        "retained_items": _MAX_PROVIDER_METADATA_ITEMS - budget.remaining_items,
        "serialized_bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "limits": {
            "max_depth": _MAX_PROVIDER_METADATA_DEPTH,
            "max_items": _MAX_PROVIDER_METADATA_ITEMS,
            "max_string_chars": _MAX_PROVIDER_METADATA_STRING_CHARS,
            "max_serialized_bytes": _MAX_PROVIDER_METADATA_BYTES,
        },
    }
    return copied, receipt


def _bounded_json_value(
    value: object,
    budget: _MetadataBudget,
    *,
    depth: int,
) -> object:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _bounded_string(value, budget)
    if isinstance(value, int):
        if value.bit_length() <= 512:
            return value
        budget.truncated = True
        return _MISSING
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        budget.truncated = True
        return _MISSING
    if isinstance(value, Mapping):
        if depth >= _MAX_PROVIDER_METADATA_DEPTH:
            budget.truncated = True
            return _MISSING
        bounded_mapping: dict[str, object] = {}
        examined = 0
        for name, item in value.items():
            if budget.remaining_items <= 0:
                budget.truncated = True
                break
            examined += 1
            budget.remaining_items -= 1
            if not isinstance(name, str):
                budget.truncated = True
                continue
            bounded_name = _bounded_string(name, budget)
            bounded_item = _bounded_json_value(item, budget, depth=depth + 1)
            if bounded_item is _MISSING or bounded_name in bounded_mapping:
                budget.truncated = True
                continue
            bounded_mapping[bounded_name] = bounded_item
        if len(value) > examined:
            budget.truncated = True
        return bounded_mapping
    if isinstance(value, (list, tuple)):
        if depth >= _MAX_PROVIDER_METADATA_DEPTH:
            budget.truncated = True
            return _MISSING
        bounded_list: list[object] = []
        for index, item in enumerate(value):
            if budget.remaining_items <= 0:
                budget.truncated = True
                break
            budget.remaining_items -= 1
            bounded_item = _bounded_json_value(item, budget, depth=depth + 1)
            if bounded_item is not _MISSING:
                bounded_list.append(bounded_item)
            else:
                budget.truncated = True
            if index + 1 < len(value) and budget.remaining_items <= 0:
                budget.truncated = True
        return bounded_list
    budget.truncated = True
    return _MISSING


def _bounded_string(value: str, budget: _MetadataBudget) -> str:
    if len(value) <= _MAX_PROVIDER_METADATA_STRING_CHARS:
        return value
    budget.truncated = True
    return value[:_MAX_PROVIDER_METADATA_STRING_CHARS]


def _encoded_metadata(value: dict[str, object]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _positive_int(value: object) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value > 0
        else None
    )


def _token_count(usage: object, field_name: str) -> int:
    value = _field(usage, field_name)
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > _MAX_TOKEN_COUNT
    ):
        raise RuntimeError(
            f"Model usage field {field_name!r} must be a nonnegative bounded integer."
        )
    return value
