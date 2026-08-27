from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openai import OpenAI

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


#/////////////////
# Model
#/////////////////

class LocalModel:

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:1234/v1",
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
        return ModelTurn(
            message=choice.message,
            response_model=response.model,
            finish_reason=choice.finish_reason,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        )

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
