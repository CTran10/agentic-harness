from __future__ import annotations

import ipaddress
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from harness import HarnessConfiguration

DEFAULT_CONFIGURATION_FILE = Path(__file__).with_name("configurations.json")
DEFAULT_MODEL_PROVIDER = "lm-studio"
DEFAULT_MODEL_API_VERSION = "lm-studio-openai-chat-completions-v0"


#////////////////////
# Model Configuration
#////////////////////

@dataclass(frozen=True, slots=True)
class ModelSettings:
    identifier: str
    revision: str | None = None
    provider: str = DEFAULT_MODEL_PROVIDER
    api_version: str = DEFAULT_MODEL_API_VERSION
    base_url: str = "http://127.0.0.1:1234/api/v0"
    quantization: str | None = None
    context_limit: int | None = None
    temperature: float | None = 0.0
    sampling_settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise ValueError("Model identifier cannot be empty.")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("Model revision cannot be empty when provided.")
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("Model provider cannot be empty.")
        if not isinstance(self.api_version, str) or not self.api_version.strip():
            raise ValueError("Model API version cannot be empty.")
        _validate_local_model_url(self.base_url)
        _validate_provider_api_endpoint(
            provider=self.provider,
            api_version=self.api_version,
            base_url=self.base_url,
        )
        if self.context_limit is not None and (
            isinstance(self.context_limit, bool)
            or not isinstance(self.context_limit, int)
            or self.context_limit <= 0
        ):
            raise ValueError("context_limit must be a positive integer or null.")
        if self.temperature is not None and (
            isinstance(self.temperature, bool) or not math.isfinite(self.temperature)
        ):
            raise ValueError("temperature must be a finite number or null.")
        try:
            json.dumps(self.sampling_settings)
        except (TypeError, ValueError) as error:
            raise ValueError("sampling_settings must contain JSON values.") from error

    def as_dict(self) -> dict[str, object]:
        return {
            "identifier": self.identifier,
            "revision": self.revision,
            "provider": self.provider,
            "api_version": self.api_version,
            "base_url": self.base_url,
            "quantization": self.quantization,
            "context_limit": self.context_limit,
            "temperature": self.temperature,
            "sampling_settings": self.sampling_settings,
        }


#////////////////////
# Harness Configurations
#////////////////////

def load_configurations(
    path: str | Path = DEFAULT_CONFIGURATION_FILE,
) -> dict[str, HarnessConfiguration]:
    source = Path(path).expanduser().resolve()
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load harness configurations from {source}.") from error
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Harness configuration file must be a non-empty JSON object.")

    configurations: dict[str, HarnessConfiguration] = {}
    allowed_fields = {
        "context_engineering",
        "planning",
        "verification",
        "strong_prompt",
        "recent_tool_results",
        "max_tool_result_chars",
    }
    feature_fields = {
        "context_engineering",
        "planning",
        "verification",
        "strong_prompt",
    }

    for name, value in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Harness configuration names must be non-empty strings.")
        if not isinstance(value, dict):
            raise ValueError(f"Harness configuration {name!r} must be an object.")
        unexpected = set(value) - allowed_fields
        if unexpected:
            fields = ", ".join(sorted(unexpected))
            raise ValueError(f"Harness configuration {name!r} has unknown fields: {fields}.")
        for field_name in feature_fields:
            if field_name in value and not isinstance(value[field_name], bool):
                raise ValueError(f"{name}.{field_name} must be a boolean.")
        configurations[name] = HarnessConfiguration(name=name, **value)
    return configurations


def _validate_local_model_url(value: str) -> None:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Model base URL must be a local http(s) URL without credentials.")
    try:
        is_loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise ValueError("Model base URL must use a numeric loopback host.")


def _validate_provider_api_endpoint(
    *,
    provider: str,
    api_version: str,
    base_url: str,
) -> None:
    if (
        provider == DEFAULT_MODEL_PROVIDER
        and api_version == DEFAULT_MODEL_API_VERSION
        and urlsplit(base_url).path.rstrip("/") != "/api/v0"
    ):
        raise ValueError(
            "The default LM Studio v0 API identity requires a /api/v0 base URL; "
            "set an explicit API version for any other endpoint."
        )
