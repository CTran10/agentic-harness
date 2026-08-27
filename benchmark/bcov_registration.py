from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from benchmark.config import ModelSettings
from benchmark.tasks import BenchmarkTask
from harness import (
    TASK_STATUS_INSTRUCTION,
    HarnessConfiguration,
    ResourceLimits,
    build_system_prompt,
    prompt_hash,
    tool_schema_hash,
)

_MAX_COMMAND_OUTPUT_CHARS = 1_000_000
_MAX_RECEIPT_BYTES = 2 * 1024 * 1024
_BCOV_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_PROMPT_COMPONENT_PART = re.compile(r"[^A-Za-z0-9_.:-]+")


#////////////////////
# Registration Identity
#////////////////////

def shared_resource_limits(tasks: Sequence[BenchmarkTask]) -> ResourceLimits:
    if not tasks:
        raise ValueError("bcov registration requires at least one benchmark task.")
    limits = tasks[0].limits
    if any(task.limits != limits for task in tasks[1:]):
        raise ValueError(
            "bcov registration requires one shared resource-limit profile; "
            "split tasks with different limits into separate registrations."
        )
    return limits


def policy_hash(
    configuration: HarnessConfiguration,
    limits: ResourceLimits,
    model_settings: ModelSettings,
) -> str:
    harness_policy = configuration.as_dict()
    harness_policy.pop("name")
    payload = {
        "schema_version": 1,
        "harness_policy": harness_policy,
        "resource_limits": limits.as_dict(),
        "model_request": {
            "quantization": model_settings.quantization,
            "context_limit": model_settings.context_limit,
            "sampling_settings": model_settings.sampling_settings,
        },
        # This fixed suffix affects every model turn but is deliberately separate from the
        # task-specific user prompt and the registered system-prompt revision.
        "task_status_instruction_hash": hashlib.sha256(
            TASK_STATUS_INSTRUCTION.encode("utf-8")
        ).hexdigest(),
        "repository_scope": True,
        "shell_commands": False,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_clean_code_revision(repository: str | Path) -> str:
    root = Path(repository).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Local-agent repository does not exist: {root}")
    top_level = _git_output(root, "rev-parse", "--show-toplevel")
    if Path(top_level).resolve() != root:
        raise ValueError("bcov registration must run from the local-agent Git root.")
    if _git_output(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError(
            "Local-agent has uncommitted files; commit the exact harness before registering bcov."
        )
    return _git_output(root, "rev-parse", "--verify", "HEAD^{commit}")


#////////////////////
# bcov Registration
#////////////////////

def register_configurations(
    *,
    bcov_executable: str | Path,
    bcov_project: str | Path,
    output_directory: str | Path,
    configurations: Sequence[HarnessConfiguration],
    limits: ResourceLimits,
    model_settings: ModelSettings,
    code_revision: str,
    provider: str = "lm-studio",
    api_version: str = "openai-chat-completions-v1",
    prompt_version: int = 1,
    timeout_seconds: float = 30.0,
) -> dict[str, object]:
    executable = Path(bcov_executable).expanduser().resolve()
    project = Path(bcov_project).expanduser().resolve()
    output_source = Path(output_directory).expanduser()
    if output_source.is_symlink():
        raise ValueError(f"Refusing to use a symlinked registration directory: {output_source}")
    output = output_source.resolve()
    selected = list(configurations)

    _validate_registration_inputs(
        executable=executable,
        project=project,
        configurations=selected,
        model_revision=model_settings.revision,
        code_revision=code_revision,
        provider=provider,
        api_version=api_version,
        prompt_version=prompt_version,
        timeout_seconds=timeout_seconds,
    )
    _prepare_private_directory(output)
    # bcov includes the source path in immutable prompt provenance. Keep that path stable across
    # registration bundles so a model or budget change can reuse the same prompt revision.
    bcov_state_directory = project / ".bcov"
    registration_sources = bcov_state_directory / "registration-sources"
    prompts_directory = registration_sources / "local-agent"
    manifests_directory = output / "manifests"
    _prepare_private_directory(bcov_state_directory)
    _prepare_private_directory(registration_sources)
    _prepare_private_directory(prompts_directory)
    _prepare_private_directory(manifests_directory)

    configuration_map: dict[str, str] = {}
    registration_records: dict[str, object] = {}
    seed = _sampling_seed(model_settings.sampling_settings)

    for configuration in selected:
        component = _prompt_component(configuration.name)
        prompt_source = prompts_directory / f"{component}-v{prompt_version}.txt"
        _write_exact_private_text(prompt_source, build_system_prompt(configuration))

        prompt_receipt = _run_bcov_json(
            executable,
            project,
            (
                "prompts",
                "register",
                component,
                str(prompt_version),
                str(prompt_source),
                "--format",
                "json",
            ),
            timeout_seconds=timeout_seconds,
        )
        revision_id = _required_string(prompt_receipt, "id", noun="prompt receipt")
        registered_prompt_hash = _required_string(
            prompt_receipt,
            "prompt_hash",
            noun="prompt receipt",
        )
        expected_prompt_hash = prompt_hash(configuration)
        if registered_prompt_hash != expected_prompt_hash:
            raise RuntimeError(
                f"bcov returned a different prompt hash for {configuration.name!r}."
            )

        manifest: dict[str, object] = {
            "name": f"local-agent-{configuration.name}",
            "provider": provider,
            "api_version": api_version,
            "model": model_settings.identifier,
            "model_revision": model_settings.revision,
            "prompt_hash": expected_prompt_hash,
            "prompt_revision_ids": [revision_id],
            "tool_schema_hash": tool_schema_hash(configuration),
            "policy_hash": policy_hash(configuration, limits, model_settings),
            "code_revision": code_revision,
            "temperature": model_settings.temperature,
            "seed": seed,
        }
        manifest_path = manifests_directory / f"{component}.json"
        _write_exact_private_json(manifest_path, manifest)

        configuration_receipt = _run_bcov_json(
            executable,
            project,
            ("config", "import", str(manifest_path), "--format", "json"),
            timeout_seconds=timeout_seconds,
        )
        registered = configuration_receipt.get("configuration")
        if not isinstance(registered, dict):
            raise RuntimeError(  # noqa: TRY004 - this is a failed external contract.
                "bcov configuration receipt did not contain an object."
            )
        for key, expected in manifest.items():
            if registered.get(key) != expected:
                raise RuntimeError(
                    f"bcov configuration receipt changed {key!r} for {configuration.name!r}."
                )
        configuration_id = _required_string(
            registered,
            "id",
            noun="configuration receipt",
        )
        configuration_map[configuration.name] = configuration_id
        registration_records[configuration.name] = {
            "configuration_id": configuration_id,
            "manifest": str(manifest_path),
            "identity": manifest,
            "prompt_revision_id": revision_id,
            "prompt_source": str(prompt_source),
        }

    map_path = output / "bcov-config-map.json"
    receipt_path = output / "registration-receipt.json"
    receipt: dict[str, object] = {
        "schema_version": 1,
        "bcov_project": str(project),
        "code_revision": code_revision,
        "provider": provider,
        "api_version": api_version,
        "model": model_settings.as_dict(),
        "resource_limits": limits.as_dict(),
        "prompt_version": prompt_version,
        "configuration_map": configuration_map,
        "configurations": registration_records,
        "configuration_map_path": str(map_path),
    }
    _write_exact_private_json(map_path, configuration_map)
    _write_exact_private_json(receipt_path, receipt)
    return {**receipt, "receipt_path": str(receipt_path)}


def validate_registration_receipt(
    receipt_source: str | Path,
    *,
    configuration_map: dict[str, str],
    configurations: Sequence[HarnessConfiguration],
    limits: ResourceLimits,
    model_settings: ModelSettings,
    code_revision: str,
) -> None:
    source = Path(receipt_source).expanduser().resolve()
    try:
        if source.stat().st_size > _MAX_RECEIPT_BYTES:
            raise ValueError("bcov registration receipt exceeds the 2 MiB limit.")
        receipt = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load bcov registration receipt from {source}.") from error
    if not isinstance(receipt, dict):
        raise ValueError(  # noqa: TRY004 - malformed JSON is a user-facing value error.
            "bcov registration receipt must be a JSON object."
        )
    expected_top_level = {
        "schema_version": 1,
        "code_revision": code_revision,
        "model": model_settings.as_dict(),
        "resource_limits": limits.as_dict(),
        "configuration_map": configuration_map,
    }
    for key, expected in expected_top_level.items():
        if receipt.get(key) != expected:
            raise ValueError(
                f"bcov registration receipt does not match the current {key.replace('_', ' ')}."
            )

    provider = _required_string(receipt, "provider", noun="registration receipt")
    api_version = _required_string(receipt, "api_version", noun="registration receipt")
    records = receipt.get("configurations")
    if not isinstance(records, dict):
        raise ValueError(  # noqa: TRY004 - malformed JSON is a user-facing value error.
            "bcov registration receipt configurations must be an object."
        )
    seed = _sampling_seed(model_settings.sampling_settings)
    if model_settings.revision is None:
        raise ValueError("Observed benchmark runs require an exact model revision.")

    for configuration in configurations:
        record = records.get(configuration.name)
        if not isinstance(record, dict):
            raise ValueError(  # noqa: TRY004 - malformed JSON is a user-facing value error.
                f"bcov registration receipt is missing {configuration.name!r}."
            )
        revision_id = _required_string(
            record,
            "prompt_revision_id",
            noun=f"{configuration.name} registration",
        )
        expected_identity = {
            "name": f"local-agent-{configuration.name}",
            "provider": provider,
            "api_version": api_version,
            "model": model_settings.identifier,
            "model_revision": model_settings.revision,
            "prompt_hash": prompt_hash(configuration),
            "prompt_revision_ids": [revision_id],
            "tool_schema_hash": tool_schema_hash(configuration),
            "policy_hash": policy_hash(configuration, limits, model_settings),
            "code_revision": code_revision,
            "temperature": model_settings.temperature,
            "seed": seed,
        }
        if record.get("identity") != expected_identity:
            raise ValueError(
                f"bcov registration identity does not match {configuration.name!r}."
            )
        if record.get("configuration_id") != configuration_map.get(configuration.name):
            raise ValueError(
                f"bcov configuration map does not match the receipt for {configuration.name!r}."
            )


#////////////////////
# Registration Helpers
#////////////////////

def _validate_registration_inputs(
    *,
    executable: Path,
    project: Path,
    configurations: Sequence[HarnessConfiguration],
    model_revision: str | None,
    code_revision: str,
    provider: str,
    api_version: str,
    prompt_version: int,
    timeout_seconds: float,
) -> None:
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"bcov executable is not an executable file: {executable}")
    if not project.is_dir():
        raise ValueError(f"bcov project directory does not exist: {project}")
    if not configurations:
        raise ValueError("Select at least one harness configuration for bcov registration.")
    names = [configuration.name for configuration in configurations]
    if len(set(names)) != len(names):
        raise ValueError("bcov registration configuration names must be unique.")
    for field_name, value in {
        "code revision": code_revision,
        "provider": provider,
        "API version": api_version,
    }.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"bcov {field_name} must be a non-empty string.")
    for field_name, value in (("provider", provider), ("API version", api_version)):
        if not _BCOV_ID.fullmatch(value):
            raise ValueError(
                f"bcov {field_name} must use only record-ID characters."
            )
    if model_revision is None or not model_revision.strip():
        raise ValueError("bcov model revision must be provided for registration.")
    if isinstance(prompt_version, bool) or prompt_version <= 0:
        raise ValueError("bcov prompt version must be a positive integer.")
    if (
        isinstance(timeout_seconds, bool)
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("bcov command timeout must be positive.")


def _prepare_private_directory(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to use a symlinked registration directory: {path}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.is_dir():
        raise ValueError(f"Registration output is not a directory: {path}")
    path.chmod(0o700)


def _write_exact_private_json(path: Path, value: object) -> None:
    _write_exact_private_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_exact_private_text(path: Path, value: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to write a symlinked registration artifact: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
            destination.write(value)
        return
    except FileExistsError:
        pass
    try:
        existing = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Cannot read existing registration artifact {path}.") from error
    if existing != value:
        raise ValueError(
            f"Registration artifact already exists with different content: {path}. "
            "Use a new output directory or prompt version."
        )
    path.chmod(0o600)


def _prompt_component(configuration_name: str) -> str:
    readable = _PROMPT_COMPONENT_PART.sub("-", configuration_name).strip("-._:")
    if not readable:
        readable = "configuration"
    digest = hashlib.sha256(configuration_name.encode("utf-8")).hexdigest()[:8]
    return f"local-agent-{readable[:80]}-{digest}"


def _sampling_seed(sampling_settings: dict[str, Any]) -> str | None:
    value = sampling_settings.get("seed")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(  # noqa: TRY004 - command input uses the repository's ValueError API.
            "sampling_settings.seed must be an integer or string for bcov identity."
        )
    if isinstance(value, str) and not value.strip():
        raise ValueError("sampling_settings.seed cannot be empty for bcov identity.")
    return str(value)


def _run_bcov_json(
    executable: Path,
    project: Path,
    arguments: tuple[str, ...],
    *,
    timeout_seconds: float,
) -> dict[str, object]:
    try:
        completed = subprocess.run(
            [str(executable), "--project", str(project), *arguments],
            cwd=project,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Cannot run bcov registration command: {error}") from error
    if len(completed.stdout) + len(completed.stderr) > _MAX_COMMAND_OUTPUT_CHARS:
        raise RuntimeError("bcov registration command exceeded the output limit.")
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown error"
        raise RuntimeError(f"bcov registration command failed: {detail[:2_000]}")
    try:
        value = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("bcov registration command did not return JSON.") from error
    if not isinstance(value, dict):
        raise RuntimeError(  # noqa: TRY004 - this is a failed external contract.
            "bcov registration command did not return a JSON object."
        )
    return cast(dict[str, object], value)


def _required_string(value: dict[str, object], field: str, *, noun: str) -> str:
    item = value.get(field)
    if not isinstance(item, str) or not item:
        raise RuntimeError(f"bcov {noun} did not contain {field!r}.")
    return item


def _git_output(root: Path, *arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"Cannot inspect local-agent Git revision: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "Git command failed."
        raise ValueError(f"Cannot inspect local-agent Git revision: {detail[:500]}")
    return completed.stdout.strip()
