from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from harness import ResourceLimits

_COMMAND_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
_MAX_TASK_FILE_BYTES = 10 * 1024 * 1024


#////////////////////
# Task Contracts
#////////////////////

@dataclass(frozen=True, slots=True)
class CommandSpec:
    id: str
    command: tuple[str, ...]
    timeout_seconds: float = 300.0
    required: bool = True
    infrastructure_exit_codes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not _COMMAND_ID.fullmatch(self.id):
            raise ValueError(f"Invalid command ID: {self.id!r}.")
        if not self.command or any(not item for item in self.command):
            raise ValueError(f"Command {self.id!r} must contain non-empty arguments.")
        if (
            isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError(f"Command {self.id!r} timeout must be positive.")
        if len(set(self.infrastructure_exit_codes)) != len(
            self.infrastructure_exit_codes
        ):
            raise ValueError(
                f"Command {self.id!r} infrastructure exit codes must be unique."
            )
        if any(
            isinstance(code, bool) or code <= 0 or code > 255
            for code in self.infrastructure_exit_codes
        ):
            raise ValueError(
                f"Command {self.id!r} infrastructure exit codes must be integers "
                "between 1 and 255."
            )

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.command, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def receipt(self) -> dict[str, object]:
        # The command stays outside the agent workspace; the receipt keeps results auditable
        # without turning a public manifest into a hidden-test answer key.
        return {
            "id": self.id,
            "command_hash": self.fingerprint,
            "timeout_seconds": self.timeout_seconds,
            "required": self.required,
            "infrastructure_exit_codes": list(self.infrastructure_exit_codes),
        }


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    id: str
    prompt: str
    repository: Path
    revision: str
    benchmark_version: str
    test_command: tuple[str, ...]
    verifier: CommandSpec
    limits: ResourceLimits
    setup: CommandSpec | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    evidence_commands: tuple[CommandSpec, ...] = ()

    def manifest_entry(self) -> dict[str, object]:
        return {
            "task_id": self.id,
            "benchmark_version": self.benchmark_version,
            "repository": str(self.repository),
            "revision": self.revision,
            "prompt_hash": hashlib.sha256(self.prompt.encode("utf-8")).hexdigest(),
            "test_command": list(self.test_command),
            "limits": self.limits.as_dict(),
            "metadata": self.metadata,
            "setup": self.setup.receipt() if self.setup is not None else None,
            "verifier": self.verifier.receipt(),
            "evidence_commands": [command.receipt() for command in self.evidence_commands],
        }


#////////////////////
# Task Loading
#////////////////////

def load_tasks(path: str | Path) -> list[BenchmarkTask]:
    source = Path(path).expanduser().resolve()
    try:
        if source.stat().st_size > _MAX_TASK_FILE_BYTES:
            raise ValueError("Benchmark task file exceeds the 10 MiB limit.")
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load benchmark tasks from {source}.") from error

    if isinstance(raw, dict) and "tasks" in raw:
        benchmark_version = _required_string(raw, "benchmark_version")
        values = raw["tasks"]
    elif isinstance(raw, dict):
        raw_version = raw.get("benchmark_version", "unversioned")
        if not isinstance(raw_version, str) or not raw_version.strip():
            raise ValueError("benchmark_version must be a non-empty string.")
        benchmark_version = raw_version.strip()
        values = [raw]
    elif isinstance(raw, list):
        benchmark_version = "unversioned"
        values = raw
    else:
        raise ValueError("Benchmark task file must contain a task object or task list.")

    if not isinstance(values, list) or not values:
        raise ValueError("Benchmark task file does not contain any tasks.")

    tasks = [
        _task(value, source.parent, benchmark_version=benchmark_version)
        for value in values
    ]
    identifiers = [task.id for task in tasks]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Benchmark task IDs must be unique within one task file.")
    return tasks


def _task(
    value: object,
    task_file_directory: Path,
    *,
    benchmark_version: str,
) -> BenchmarkTask:
    if not isinstance(value, dict):
        raise ValueError("Each benchmark task must be an object.")
    allowed_fields = {
        "benchmark_version",
        "evidence_commands",
        "id",
        "limits",
        "metadata",
        "prompt",
        "repository",
        "revision",
        "setup",
        "test_command",
        "verifier",
    }
    unexpected = set(value) - allowed_fields
    if unexpected:
        fields = ", ".join(sorted(unexpected))
        raise ValueError(f"Benchmark task has unknown fields: {fields}.")

    task_id = _required_string(value, "id")
    prompt = _required_string(value, "prompt")
    repository_value = _required_string(value, "repository")
    repository = Path(repository_value).expanduser()
    if not repository.is_absolute():
        repository = task_file_directory / repository
    repository = repository.resolve()

    test_command = _command(value.get("test_command"), field_name=f"{task_id}.test_command")
    verifier_value = value.get("verifier")
    if not isinstance(verifier_value, dict):
        raise ValueError(f"Task {task_id!r} requires a verifier object.")
    verifier = _command_spec(verifier_value, default_id="external_verifier", required=True)

    setup_value = value.get("setup")
    setup = None
    if setup_value is not None:
        setup = _command_spec(setup_value, default_id="setup", required=True)

    evidence_values = value.get("evidence_commands", [])
    if not isinstance(evidence_values, list):
        raise ValueError(f"Task {task_id!r} evidence_commands must be a list.")
    evidence_commands = tuple(
        _command_spec(item, default_id=f"evidence_{index}", required=False)
        for index, item in enumerate(evidence_values, start=1)
    )
    evidence_ids = [command.id for command in evidence_commands]
    if len(set(evidence_ids)) != len(evidence_ids):
        raise ValueError(f"Task {task_id!r} evidence command IDs must be unique.")

    limits_value = value.get("limits", {})
    if not isinstance(limits_value, dict):
        raise ValueError(f"Task {task_id!r} limits must be an object.")
    try:
        limits = ResourceLimits(**limits_value)
    except TypeError as error:
        raise ValueError(f"Task {task_id!r} has invalid resource limits.") from error

    metadata = value.get("metadata", {})
    if not isinstance(metadata, dict) or not all(isinstance(key, str) for key in metadata):
        raise ValueError(f"Task {task_id!r} metadata must be an object with string keys.")
    try:
        json.dumps(metadata)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Task {task_id!r} metadata must contain JSON values.") from error

    revision = value.get("revision", "HEAD")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError(f"Task {task_id!r} revision must be a non-empty string.")
    task_version = value.get("benchmark_version", benchmark_version)
    if not isinstance(task_version, str) or not task_version.strip():
        raise ValueError(f"Task {task_id!r} benchmark_version must be a non-empty string.")

    return BenchmarkTask(
        id=task_id,
        prompt=prompt,
        repository=repository,
        revision=revision.strip(),
        benchmark_version=task_version.strip(),
        test_command=test_command,
        verifier=verifier,
        limits=limits,
        setup=setup,
        metadata=metadata,
        evidence_commands=evidence_commands,
    )


def _command_spec(
    value: object,
    *,
    default_id: str,
    required: bool,
) -> CommandSpec:
    if not isinstance(value, dict):
        raise ValueError("Command specifications must be objects.")
    unexpected = set(value) - {
        "command",
        "id",
        "infrastructure_exit_codes",
        "required",
        "timeout_seconds",
    }
    if unexpected:
        fields = ", ".join(sorted(unexpected))
        raise ValueError(f"Command {default_id!r} has unknown fields: {fields}.")
    required_value = value.get("required", required)
    if not isinstance(required_value, bool):
        raise ValueError(f"Command {default_id!r} required must be a boolean.")
    timeout_value = value.get("timeout_seconds", 300.0)
    if isinstance(timeout_value, bool) or not isinstance(timeout_value, (int, float)):
        raise ValueError(f"Command {default_id!r} timeout must be a number.")
    identifier = value.get("id", default_id)
    if not isinstance(identifier, str):
        raise ValueError(f"Command {default_id!r} id must be a string.")
    infrastructure_exit_codes = value.get("infrastructure_exit_codes", [])
    if (
        not isinstance(infrastructure_exit_codes, list)
        or not all(isinstance(code, int) for code in infrastructure_exit_codes)
    ):
        raise ValueError(
            f"Command {default_id!r} infrastructure_exit_codes must be a list "
            "of integers."
        )
    return CommandSpec(
        id=identifier,
        command=_command(value.get("command"), field_name=f"{default_id}.command"),
        timeout_seconds=float(timeout_value),
        required=required_value,
        infrastructure_exit_codes=tuple(infrastructure_exit_codes),
    )


def _command(value: object, *, field_name: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise ValueError(f"{field_name} must be a non-empty list of command arguments.")
    return tuple(value)


def _required_string(value: dict[str, object], field_name: str) -> str:
    item = value.get(field_name)
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return item.strip()
