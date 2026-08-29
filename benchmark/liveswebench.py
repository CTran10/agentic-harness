from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmark.process import ProcessResult, run_bounded_command
from harness import ResourceLimits

_ADAPTER_SCHEMA_VERSION = 2
_BLACKBOX_EVIDENCE_SCHEMA_VERSION = 1
_BLACKBOX_RUNTIME_GRACE_SECONDS = 5.0
_MAX_EXPORT_BYTES = 10 * 1024 * 1024
_RUNTIME = Path(__file__).with_name("liveswebench_runtime.py").resolve()
_BLACKBOX_RUNTIME = Path(__file__).with_name("blackbox_runtime.py").resolve()
_SELECTOR = re.compile(r"^(?P<repo>[A-Za-z0-9_.-]+):(?P<task>[1-9][0-9]*)$")
_PUBLIC_TASK_FIELDS = {
    "agent_prompt",
    "base_commit",
    "grader_fingerprint",
    "has_install_command",
    "repo_name",
    "repository",
    "requires_gpu",
    "task_num",
}
_CATALOG_TASK_FIELDS = {
    "base_commit",
    "prompt_hash",
    "prompt_preview",
    "repo_name",
    "requires_gpu",
    "task_num",
}


#////////////////////
# Adapter API
#////////////////////

def import_liveswebench_tasks(
    *,
    root: str | Path,
    python: str | Path,
    selections: Sequence[str],
    output: str | Path,
    grader_cache: str | Path | None = None,
    task_source: str = "huggingface",
    limits: ResourceLimits | None = None,
    include_setup: bool = True,
    setup_timeout_seconds: float = 1800.0,
    grader_timeout_seconds: float = 1800.0,
    import_timeout_seconds: float = 1800.0,
    blackbox_executable: str | Path | None = None,
    blackbox_timeout_seconds: float = 120.0,
) -> dict[str, object]:
    liveswebench_root, liveswebench_python = _installation(root, python)
    normalized_selections = _selections(selections)
    if task_source not in {"local", "huggingface"}:
        raise ValueError("LiveSWEBench task source must be 'local' or 'huggingface'.")
    for name, value in (
        ("setup", setup_timeout_seconds),
        ("grader", grader_timeout_seconds),
        ("import", import_timeout_seconds),
        ("Blackbox", blackbox_timeout_seconds),
    ):
        _positive_timeout(name, value)

    destination = _output_path(output)
    private_cache = (
        _output_path(grader_cache)
        if grader_cache is not None
        else destination.parent
        / ".liveswebench-private"
        / f"{destination.stem}-grader.json"
    )
    if destination == private_cache:
        raise ValueError("Public task output and private grader cache must be different files.")
    for path, noun in ((destination, "task output"), (private_cache, "grader cache")):
        if path.exists() or path.is_symlink():
            raise ValueError(f"LiveSWEBench {noun} already exists: {path}")

    blackbox = _optional_executable(blackbox_executable, noun="Blackbox")
    resource_limits = limits or ResourceLimits()
    runtime_arguments = [
        str(liveswebench_python),
        str(_RUNTIME),
        "export",
        "--root",
        str(liveswebench_root),
        "--task-source",
        task_source,
    ]
    for selection in normalized_selections:
        runtime_arguments.extend(("--select", selection))

    private_cache_created = False
    destination_created = False
    try:
        with tempfile.TemporaryDirectory(prefix="local-agent-liveswebench-import-") as raw:
            temporary = Path(raw)
            public_export = temporary / "public-export.json"
            import_log = temporary / "import.log"
            command = tuple(
                runtime_arguments
                + [
                    "--output",
                    str(public_export),
                    "--grader-cache",
                    str(private_cache),
                ]
            )
            result = run_bounded_command(
                command,
                cwd=liveswebench_root,
                timeout_seconds=import_timeout_seconds,
                output_path=import_log,
            )
            private_cache_created = private_cache.is_file()
            if result.status != "passed":
                raise RuntimeError(_runtime_failure("task import", result, import_log))
            exported = _read_json_object(public_export, noun="LiveSWEBench export")

        descriptors, liveswebench_commit = _validate_export(
            exported,
            normalized_selections,
            task_source,
        )
        _keep_adapter_files_outside_task_repositories(
            (destination, private_cache),
            descriptors,
        )
        task_document = _task_document(
            descriptors=descriptors,
            liveswebench_root=liveswebench_root,
            liveswebench_python=liveswebench_python,
            liveswebench_commit=liveswebench_commit,
            grader_cache=private_cache,
            task_source=task_source,
            limits=resource_limits,
            include_setup=include_setup,
            setup_timeout_seconds=setup_timeout_seconds,
            grader_timeout_seconds=grader_timeout_seconds,
            blackbox_executable=blackbox,
            blackbox_timeout_seconds=blackbox_timeout_seconds,
        )
        _write_json_new(destination, task_document, mode=0o600)
        destination_created = True
    except Exception:
        if private_cache_created:
            private_cache.unlink(missing_ok=True)
        if destination_created:
            destination.unlink(missing_ok=True)
        raise

    gpu_tasks = [
        f"{item['repo_name']}:{item['task_num']}"
        for item in descriptors
        if item["requires_gpu"]
    ]
    return {
        "schema_version": _ADAPTER_SCHEMA_VERSION,
        "status": "ready",
        "task_count": len(descriptors),
        "tasks": list(normalized_selections),
        "task_file": str(destination),
        "grader_cache": str(private_cache),
        "liveswebench_commit": liveswebench_commit,
        "gpu_tasks": gpu_tasks,
        "blackbox_enabled": blackbox is not None,
        "blackbox_evidence_schema_version": (
            _BLACKBOX_EVIDENCE_SCHEMA_VERSION if blackbox is not None else None
        ),
    }


def doctor_liveswebench(
    *,
    root: str | Path,
    python: str | Path,
    repositories: Sequence[str] = (),
    timeout_seconds: float = 60.0,
) -> dict[str, object]:
    liveswebench_root, liveswebench_python = _installation(root, python)
    _positive_timeout("doctor", timeout_seconds)
    normalized_repositories = []
    for repository in repositories:
        if not isinstance(repository, str) or not repository.strip():
            raise ValueError("LiveSWEBench repository names must be non-empty strings.")
        normalized_repositories.append(repository.strip())
    if len(set(normalized_repositories)) != len(normalized_repositories):
        raise ValueError("LiveSWEBench repository names must be unique.")

    with tempfile.TemporaryDirectory(prefix="local-agent-liveswebench-doctor-") as raw:
        temporary = Path(raw)
        receipt_path = temporary / "doctor.json"
        log_path = temporary / "doctor.log"
        command = [
            str(liveswebench_python),
            str(_RUNTIME),
            "doctor",
            "--root",
            str(liveswebench_root),
            "--output",
            str(receipt_path),
        ]
        for repository in normalized_repositories:
            command.extend(("--repo", repository))
        result = run_bounded_command(
            tuple(command),
            cwd=liveswebench_root,
            timeout_seconds=timeout_seconds,
            output_path=log_path,
        )
        if (
            result.status == "passed" or result.exit_code == 2
        ) and receipt_path.is_file():
            return _read_json_object(receipt_path, noun="doctor receipt")
        if result.status != "passed":
            raise RuntimeError(_runtime_failure("doctor", result, log_path))
        raise RuntimeError("LiveSWEBench doctor did not produce a receipt.")


def list_liveswebench_tasks(
    *,
    root: str | Path,
    python: str | Path,
    task_source: str = "huggingface",
    repositories: Sequence[str] = (),
    timeout_seconds: float = 600.0,
) -> dict[str, object]:
    liveswebench_root, liveswebench_python = _installation(root, python)
    if task_source not in {"local", "huggingface"}:
        raise ValueError("LiveSWEBench task source must be 'local' or 'huggingface'.")
    _positive_timeout("catalog", timeout_seconds)
    normalized_repositories = []
    for repository in repositories:
        if not isinstance(repository, str) or not repository.strip():
            raise ValueError("LiveSWEBench repository names must be non-empty strings.")
        normalized_repositories.append(repository.strip())
    if len(set(normalized_repositories)) != len(normalized_repositories):
        raise ValueError("LiveSWEBench repository names must be unique.")

    with tempfile.TemporaryDirectory(prefix="local-agent-liveswebench-catalog-") as raw:
        temporary = Path(raw)
        catalog_path = temporary / "catalog.json"
        log_path = temporary / "catalog.log"
        command = [
            str(liveswebench_python),
            str(_RUNTIME),
            "catalog",
            "--root",
            str(liveswebench_root),
            "--task-source",
            task_source,
            "--output",
            str(catalog_path),
        ]
        for repository in normalized_repositories:
            command.extend(("--repo", repository))
        result = run_bounded_command(
            tuple(command),
            cwd=liveswebench_root,
            timeout_seconds=timeout_seconds,
            output_path=log_path,
        )
        if result.status != "passed":
            raise RuntimeError(_runtime_failure("catalog", result, log_path))
        payload = _read_json_object(catalog_path, noun="task catalog")
        _validate_catalog(payload, task_source)
        return payload


def parse_task_selector(value: str) -> tuple[str, int]:
    match = _SELECTOR.fullmatch(value)
    if match is None:
        raise ValueError(
            f"Invalid LiveSWEBench task selector {value!r}; expected repository:task_number."
        )
    return match.group("repo"), int(match.group("task"))


#////////////////////
# Generic Task Mapping
#////////////////////

def _task_document(
    *,
    descriptors: list[dict[str, Any]],
    liveswebench_root: Path,
    liveswebench_python: Path,
    liveswebench_commit: str,
    grader_cache: Path,
    task_source: str,
    limits: ResourceLimits,
    include_setup: bool,
    setup_timeout_seconds: float,
    grader_timeout_seconds: float,
    blackbox_executable: Path | None,
    blackbox_timeout_seconds: float,
) -> dict[str, object]:
    benchmark_version = (
        f"liveswebench-agent@{liveswebench_commit}:adapter-v{_ADAPTER_SCHEMA_VERSION}"
    )
    tasks: list[dict[str, object]] = []
    for descriptor in descriptors:
        repo_name = str(descriptor["repo_name"])
        task_num = int(descriptor["task_num"])
        shared = [
            "--root",
            str(liveswebench_root),
            "--repo",
            repo_name,
            "--task",
            str(task_num),
            "--workspace",
            "{workspace}",
        ]
        setup = None
        if include_setup and bool(descriptor["has_install_command"]):
            setup = {
                "id": "liveswebench-setup",
                "command": [
                    str(liveswebench_python),
                    str(_RUNTIME),
                    "setup",
                    *shared,
                    "--log",
                    "{artifacts}/liveswebench-setup.log",
                ],
                "timeout_seconds": setup_timeout_seconds,
                "infrastructure_exit_codes": [2],
            }

        evidence_commands: list[dict[str, object]] = []
        if blackbox_executable is not None:
            evidence_commands.append(
                {
                    "id": "blackbox-evidence",
                    "command": [
                        str(liveswebench_python),
                        str(_BLACKBOX_RUNTIME),
                        "--blackbox-executable",
                        str(blackbox_executable),
                        "--repository",
                        "{workspace}",
                        "--artifacts",
                        "{artifacts}",
                        "--run-id",
                        "{run_id}",
                        "--timeout-seconds",
                        str(blackbox_timeout_seconds),
                    ],
                    "timeout_seconds": (
                        blackbox_timeout_seconds + _BLACKBOX_RUNTIME_GRACE_SECONDS
                    ),
                    "required": False,
                    "infrastructure_exit_codes": [2],
                }
            )

        tasks.append(
            {
                "id": f"liveswebench-{repo_name}-{task_num}-agent",
                "prompt": descriptor["agent_prompt"],
                "repository": descriptor["repository"],
                "revision": descriptor["base_commit"],
                "test_command": [
                    str(liveswebench_python),
                    str(_RUNTIME),
                    "visible-tests",
                    *shared,
                    "--log",
                    "{artifacts}/liveswebench-visible-tests.log",
                ],
                "limits": limits.as_dict(),
                "setup": setup,
                "verifier": {
                    "id": "liveswebench-hidden-tests",
                    "command": [
                        str(liveswebench_python),
                        str(_RUNTIME),
                        "grade",
                        *shared,
                        "--grader-cache",
                        str(grader_cache),
                        "--grader-fingerprint",
                        str(descriptor["grader_fingerprint"]),
                        "--log",
                        "{artifacts}/liveswebench-hidden-tests.log",
                    ],
                    "timeout_seconds": grader_timeout_seconds,
                    "infrastructure_exit_codes": [2],
                },
                "metadata": {
                    "adapter_schema_version": _ADAPTER_SCHEMA_VERSION,
                    "grader_fingerprint": descriptor["grader_fingerprint"],
                    "liveswebench_commit": liveswebench_commit,
                    "repo_name": repo_name,
                    "requires_gpu": bool(descriptor["requires_gpu"]),
                    "suite": "LiveSWEBench",
                    "task_num": task_num,
                    "task_source": task_source,
                    "task_type": "agent",
                },
                "evidence_commands": evidence_commands,
            }
        )
    return {"benchmark_version": benchmark_version, "tasks": tasks}


#////////////////////
# Validation and IO
#////////////////////

def _installation(root: str | Path, python: str | Path) -> tuple[Path, Path]:
    liveswebench_root = Path(root).expanduser().resolve()
    if not (liveswebench_root / "liveswebench").is_dir():
        raise ValueError(
            f"LiveSWEBench checkout does not contain its package: {liveswebench_root}"
        )
    # Keep a virtual environment's interpreter path intact. Resolving its symlink
    # would invoke the base Python and silently discard the environment packages.
    liveswebench_python = _absolute_without_symlinks(python)
    if not liveswebench_python.is_file() or not os.access(liveswebench_python, os.X_OK):
        raise ValueError(
            f"LiveSWEBench Python is not an executable file: {liveswebench_python}"
        )
    if not _RUNTIME.is_file():
        raise RuntimeError(f"LiveSWEBench adapter runtime is missing: {_RUNTIME}")
    if not _BLACKBOX_RUNTIME.is_file():
        raise RuntimeError(f"Blackbox adapter runtime is missing: {_BLACKBOX_RUNTIME}")
    return liveswebench_root, liveswebench_python


def _optional_executable(value: str | Path | None, *, noun: str) -> Path | None:
    if value is None:
        return None
    executable = _absolute_without_symlinks(value)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"{noun} executable is not runnable: {executable}")
    return executable


def _selections(values: Sequence[str]) -> tuple[str, ...]:
    if not values:
        raise ValueError("At least one LiveSWEBench task selector is required.")
    normalized = []
    for value in values:
        repo_name, task_num = parse_task_selector(value)
        normalized.append(f"{repo_name}:{task_num}")
    if len(set(normalized)) != len(normalized):
        raise ValueError("LiveSWEBench task selectors must be unique.")
    return tuple(normalized)


def _validate_export(
    payload: dict[str, object],
    selections: Sequence[str],
    task_source: str,
) -> tuple[list[dict[str, Any]], str]:
    allowed = {"liveswebench_commit", "schema_version", "task_source", "tasks"}
    if set(payload) != allowed or payload.get("schema_version") != 1:
        raise RuntimeError("LiveSWEBench public export schema is unsupported.")
    if payload.get("task_source") != task_source:
        raise RuntimeError("LiveSWEBench public export task source changed unexpectedly.")
    commit = payload.get("liveswebench_commit")
    raw_tasks = payload.get("tasks")
    if not isinstance(commit, str) or not commit.strip() or not isinstance(raw_tasks, list):
        raise RuntimeError("LiveSWEBench public export is incomplete.")

    descriptors: list[dict[str, Any]] = []
    exported_selections: list[str] = []
    for raw in raw_tasks:
        if not isinstance(raw, dict) or set(raw) != _PUBLIC_TASK_FIELDS:
            raise RuntimeError(
                "LiveSWEBench public export contained unsupported or hidden fields."
            )
        if not all(
            isinstance(raw.get(field), str) and str(raw[field]).strip()
            for field in (
                "agent_prompt",
                "base_commit",
                "grader_fingerprint",
                "repo_name",
                "repository",
            )
        ):
            raise RuntimeError("LiveSWEBench public task fields are invalid.")
        fingerprint = str(raw["grader_fingerprint"])
        if len(fingerprint) != 64 or any(
            character not in "0123456789abcdef" for character in fingerprint
        ):
            raise RuntimeError("LiveSWEBench grader fingerprint is invalid.")
        if (
            isinstance(raw.get("task_num"), bool)
            or not isinstance(raw.get("task_num"), int)
            or int(raw["task_num"]) <= 0
        ):
            raise RuntimeError("LiveSWEBench public task number is invalid.")
        if not isinstance(raw.get("has_install_command"), bool) or not isinstance(
            raw.get("requires_gpu"), bool
        ):
            raise RuntimeError("LiveSWEBench public task flags are invalid.")
        repository = Path(str(raw["repository"])).expanduser().resolve()
        if not repository.is_dir():
            raise RuntimeError(f"LiveSWEBench repository cache is missing: {repository}")
        descriptor = dict(raw)
        descriptor["repository"] = str(repository)
        descriptors.append(descriptor)
        exported_selections.append(f"{raw['repo_name']}:{raw['task_num']}")

    if list(selections) != exported_selections:
        raise RuntimeError("LiveSWEBench exported a different task selection or order.")
    return descriptors, commit.strip()


def _validate_catalog(payload: dict[str, object], task_source: str) -> None:
    allowed = {
        "liveswebench_commit",
        "schema_version",
        "task_count",
        "task_source",
        "tasks",
    }
    if set(payload) != allowed or payload.get("schema_version") != 1:
        raise RuntimeError("LiveSWEBench task catalog schema is unsupported.")
    if payload.get("task_source") != task_source:
        raise RuntimeError("LiveSWEBench task catalog source changed unexpectedly.")
    commit = payload.get("liveswebench_commit")
    if not isinstance(commit, str) or not commit.strip():
        raise RuntimeError("LiveSWEBench task catalog commit is invalid.")
    tasks = payload.get("tasks")
    count = payload.get("task_count")
    if (
        not isinstance(tasks, list)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count != len(tasks)
    ):
        raise RuntimeError("LiveSWEBench task catalog is incomplete.")
    selections: list[str] = []
    for task in tasks:
        if not isinstance(task, dict) or set(task) != _CATALOG_TASK_FIELDS:
            raise RuntimeError("LiveSWEBench task catalog contains unsupported fields.")
        if not isinstance(task.get("requires_gpu"), bool):
            raise RuntimeError("LiveSWEBench task catalog flags are invalid.")
        repo_name = task.get("repo_name")
        task_num = task.get("task_num")
        base_commit = task.get("base_commit")
        prompt_hash = task.get("prompt_hash")
        prompt_preview = task.get("prompt_preview")
        if (
            not isinstance(repo_name, str)
            or _SELECTOR.fullmatch(f"{repo_name}:1") is None
            or isinstance(task_num, bool)
            or not isinstance(task_num, int)
            or task_num <= 0
            or not isinstance(base_commit, str)
            or not base_commit.strip()
            or not isinstance(prompt_hash, str)
            or len(prompt_hash) != 64
            or any(character not in "0123456789abcdef" for character in prompt_hash)
            or not isinstance(prompt_preview, str)
            or len(prompt_preview) > 240
        ):
            raise RuntimeError("LiveSWEBench task catalog fields are invalid.")
        selections.append(f"{repo_name}:{task_num}")
    if len(set(selections)) != len(selections):
        raise RuntimeError("LiveSWEBench task catalog contains duplicate tasks.")


def _keep_adapter_files_outside_task_repositories(
    paths: Sequence[Path],
    descriptors: Sequence[dict[str, Any]],
) -> None:
    repositories = [Path(str(item["repository"])).resolve() for item in descriptors]
    for path in paths:
        if any(path.is_relative_to(repository) for repository in repositories):
            raise ValueError(
                f"Adapter task and grader files must stay outside task repositories: {path}"
            )


def _positive_timeout(noun: str, value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"LiveSWEBench {noun} timeout must be positive.")


def _absolute_without_symlinks(value: str | Path) -> Path:
    return Path(os.path.abspath(Path(value).expanduser()))


def _output_path(value: str | Path) -> Path:
    absolute = _absolute_without_symlinks(value)
    return absolute.parent.resolve() / absolute.name


def _runtime_failure(noun: str, result: ProcessResult, log_path: Path) -> str:
    try:
        output = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    except OSError:
        output = "[Runtime output unavailable.]"
    return (
        f"LiveSWEBench {noun} failed with status {result.status!r} "
        f"and exit code {result.exit_code!r}.\n{output}"
    )


def _read_json_object(path: Path, *, noun: str) -> dict[str, object]:
    try:
        if path.stat().st_size > _MAX_EXPORT_BYTES:
            raise ValueError(f"{noun} exceeds the 10 MiB limit.")
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read {noun} from {path}.") from error
    if not isinstance(value, dict):
        raise ValueError(f"{noun} must be a JSON object.")
    return value


def _write_json_new(path: Path, value: object, *, mode: int) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if len(encoded) > _MAX_EXPORT_BYTES:
        raise ValueError("LiveSWEBench task output exceeds the 10 MiB limit.")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, mode)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(encoded)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    if os.name == "posix":
        os.chmod(path, mode)
