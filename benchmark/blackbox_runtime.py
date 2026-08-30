from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from time import monotonic
from typing import Any

BLACKBOX_LANGUAGES = ("python", "javascript", "typescript")

MAX_EVIDENCE_BYTES = 1_000_000
MAX_LOG_BYTES = 2 * 1024 * 1024
MAX_RUN_ID_CHARS = 128
_SHA256_DIGEST_LENGTH = 64


#////////////////////
# Blackbox Evidence Runtime
#////////////////////

class BlackboxRuntimeError(RuntimeError):
    pass


def capture_blackbox_evidence(
    *,
    blackbox_executable: str | Path,
    repository: str | Path,
    artifacts: str | Path,
    run_id: str,
    timeout_seconds: float,
) -> tuple[int, bytes]:
    executable = _executable(blackbox_executable)
    source = _directory(repository, noun="evidence repository")
    artifact_directory = _directory(artifacts, noun="artifact directory")
    validated_run_id = _run_id(run_id)
    timeout = _timeout(timeout_seconds)
    deadline = monotonic() + timeout

    patch_path = artifact_directory / "patch.diff"
    if not patch_path.is_file() or patch_path.is_symlink():
        raise BlackboxRuntimeError("Captured patch.diff is not a regular file.")

    database = artifact_directory / "blackbox-evidence.sqlite3"
    baseline_log = artifact_directory / "blackbox-ingest-baseline.txt"
    candidate_log = artifact_directory / "blackbox-ingest-candidate.txt"
    evidence_stderr = artifact_directory / "blackbox-evidence.stderr.txt"
    for path in (database, baseline_log, candidate_log, evidence_stderr):
        if path.exists() or path.is_symlink():
            raise BlackboxRuntimeError(f"Blackbox output already exists: {path.name}")

    with tempfile.TemporaryDirectory(prefix="local-agent-blackbox-") as raw:
        temporary = Path(raw)
        analysis_repository = temporary / "repository"
        clone_log = temporary / "clone.log"
        _require_success(
            (
                "git",
                "clone",
                "--quiet",
                "--no-hardlinks",
                "--",
                str(source),
                str(analysis_repository),
            ),
            cwd=temporary,
            deadline=deadline,
            output_path=clone_log,
            noun="analysis repository clone",
            environment=_git_environment(),
        )

        _ingest(
            executable,
            repository=analysis_repository,
            database=database,
            version="baseline",
            deadline=deadline,
            output_path=baseline_log,
        )

        if patch_path.stat().st_size:
            apply_log = temporary / "apply.log"
            _require_success(
                (
                    "git",
                    "apply",
                    "--binary",
                    "--whitespace=nowarn",
                    str(patch_path),
                ),
                cwd=analysis_repository,
                deadline=deadline,
                output_path=apply_log,
                noun="captured candidate patch",
                environment=_git_environment(),
            )

        _ingest(
            executable,
            repository=analysis_repository,
            database=database,
            version="candidate",
            deadline=deadline,
            output_path=candidate_log,
        )

        evidence_stdout = temporary / "evidence.json"
        exit_code = _run_split_command(
            (
                str(executable),
                "evidence",
                "HEAD..WORKTREE",
                "--repository",
                str(analysis_repository),
                "--database",
                str(database),
                "--run-id",
                validated_run_id,
                "--baseline-version",
                "baseline",
                "--changed-version",
                "candidate",
            ),
            cwd=analysis_repository,
            deadline=deadline,
            stdout_path=evidence_stdout,
            stderr_path=evidence_stderr,
            noun="Blackbox evidence",
        )
        if exit_code not in {0, 1}:
            detail = _log_tail(evidence_stderr)
            raise BlackboxRuntimeError(
                f"Blackbox evidence exited with code {exit_code}."
                + (f" {detail}" if detail else "")
            )

        payload = _read_evidence(evidence_stdout)
        _validate_bundle(
            payload,
            run_id=validated_run_id,
            exit_code=exit_code,
            forbidden_paths=(analysis_repository, artifact_directory, source),
        )
        return exit_code, payload + b"\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Capture a run-bound Blackbox evidence bundle."
    )
    parser.add_argument("--blackbox-executable", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    arguments = parser.parse_args(argv)

    try:
        exit_code, payload = capture_blackbox_evidence(
            blackbox_executable=arguments.blackbox_executable,
            repository=arguments.repository,
            artifacts=arguments.artifacts,
            run_id=arguments.run_id,
            timeout_seconds=arguments.timeout_seconds,
        )
    except (BlackboxRuntimeError, OSError, ValueError) as error:
        print(f"blackbox runtime: {str(error)[:1_000]}", file=sys.stderr)
        return 2

    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()
    return exit_code


#////////////////////
# Snapshot Orchestration
#////////////////////

def _ingest(
    executable: Path,
    *,
    repository: Path,
    database: Path,
    version: str,
    deadline: float,
    output_path: Path,
) -> None:
    command = [
        str(executable),
        "ingest",
        str(repository),
        "--version",
        version,
    ]
    for language in BLACKBOX_LANGUAGES:
        command.extend(("--language", language))
    command.extend(("--database", str(database)))
    _require_success(
        tuple(command),
        cwd=repository,
        deadline=deadline,
        output_path=output_path,
        noun=f"Blackbox {version} ingestion",
    )


def _require_success(
    command: tuple[str, ...],
    *,
    cwd: Path,
    deadline: float,
    output_path: Path,
    noun: str,
    environment: dict[str, str] | None = None,
) -> None:
    exit_code = _run_logged_command(
        command,
        cwd=cwd,
        deadline=deadline,
        output_path=output_path,
        noun=noun,
        environment=environment,
    )
    if exit_code == 0:
        return
    detail = _log_tail(output_path)
    raise BlackboxRuntimeError(
        f"{noun.capitalize()} exited with code {exit_code}."
        + (f" {detail}" if detail else "")
    )


def _run_logged_command(
    command: tuple[str, ...],
    *,
    cwd: Path,
    deadline: float,
    output_path: Path,
    noun: str,
    environment: dict[str, str] | None = None,
) -> int:
    remaining = _remaining_seconds(deadline, noun)
    try:
        with output_path.open("xb") as output:
            result = subprocess.run(
                command,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=remaining,
                check=False,
                shell=False,
                env=environment,
            )
    except subprocess.TimeoutExpired as error:
        _trim_log(output_path)
        raise BlackboxRuntimeError(f"{noun.capitalize()} timed out.") from error
    _trim_log(output_path)
    return result.returncode


def _run_split_command(
    command: tuple[str, ...],
    *,
    cwd: Path,
    deadline: float,
    stdout_path: Path,
    stderr_path: Path,
    noun: str,
) -> int:
    remaining = _remaining_seconds(deadline, noun)
    try:
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            result = subprocess.run(
                command,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                timeout=remaining,
                check=False,
                shell=False,
            )
    except subprocess.TimeoutExpired as error:
        _trim_log(stderr_path)
        raise BlackboxRuntimeError(f"{noun.capitalize()} timed out.") from error
    _trim_log(stderr_path)
    return result.returncode


#////////////////////
# Evidence Contract
#////////////////////

def _read_evidence(path: Path) -> bytes:
    size = path.stat().st_size
    if size > MAX_EVIDENCE_BYTES + 1:
        raise BlackboxRuntimeError("Blackbox evidence exceeded the 1 MB output limit.")
    raw = path.read_bytes()
    payload = raw[:-1] if raw.endswith(b"\n") else raw
    if not payload or len(payload) > MAX_EVIDENCE_BYTES:
        raise BlackboxRuntimeError("Blackbox evidence was empty or oversized.")
    return payload


def _validate_bundle(
    payload: bytes,
    *,
    run_id: str,
    exit_code: int,
    forbidden_paths: tuple[Path, ...],
) -> None:
    try:
        decoded = payload.decode("utf-8")
        document = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BlackboxRuntimeError("Blackbox evidence was not valid UTF-8 JSON.") from error
    if not isinstance(document, dict):
        raise BlackboxRuntimeError("Blackbox evidence must be a JSON object.")
    if _canonical_json(document) != payload:
        raise BlackboxRuntimeError("Blackbox evidence was not canonical JSON.")
    if document.get("schema_version") != 1:
        raise BlackboxRuntimeError("Blackbox evidence schema_version must be 1.")

    run = document.get("run")
    if not isinstance(run, dict) or run.get("run_id") != run_id:
        raise BlackboxRuntimeError("Blackbox evidence run_id did not match this run.")
    if not _sha256_digest(run.get("candidate_patch_digest")):
        raise BlackboxRuntimeError("Blackbox evidence omitted its candidate patch digest.")

    bundle_digest = document.get("bundle_digest")
    if not _sha256_digest(bundle_digest):
        raise BlackboxRuntimeError("Blackbox evidence omitted its bundle digest.")
    digest_payload = dict(document)
    digest_payload.pop("bundle_digest", None)
    expected = "sha256:" + hashlib.sha256(_canonical_json(digest_payload)).hexdigest()
    if bundle_digest != expected:
        raise BlackboxRuntimeError("Blackbox evidence bundle digest did not verify.")

    failures = document.get("infrastructure_failures")
    if not isinstance(failures, list):
        raise BlackboxRuntimeError(
            "Blackbox evidence infrastructure_failures must be a list."
        )
    if (exit_code == 1) != bool(failures):
        raise BlackboxRuntimeError(
            "Blackbox evidence exit code disagreed with infrastructure failures."
        )
    if any(str(path).encode("utf-8") in payload for path in forbidden_paths):
        raise BlackboxRuntimeError("Blackbox evidence exposed an absolute local path.")


def _canonical_json(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise BlackboxRuntimeError("Blackbox evidence was not canonicalizable.") from error


def _sha256_digest(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith("sha256:"):
        return False
    digest = value.removeprefix("sha256:")
    return len(digest) == _SHA256_DIGEST_LENGTH and all(
        character in "0123456789abcdef" for character in digest
    )


#////////////////////
# Validation and IO
#////////////////////

def _executable(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("Blackbox executable must be an absolute path.")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Blackbox executable is not runnable: {path}")
    return path


def _directory(value: str | Path, *, noun: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{noun.capitalize()} must be an absolute path.")
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"{noun.capitalize()} is not a directory: {resolved}")
    return resolved


def _run_id(value: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_RUN_ID_CHARS:
        raise ValueError("Run id must contain between 1 and 128 characters.")
    if any(
        unicodedata.category(character) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        for character in value
    ):
        raise ValueError("Run id contains unsupported characters.")
    return value


def _timeout(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Blackbox timeout must be a positive finite number.")
    return value


def _remaining_seconds(deadline: float, noun: str) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise BlackboxRuntimeError(f"{noun.capitalize()} had no remaining time.")
    return remaining


def _trim_log(path: Path) -> None:
    try:
        if path.stat().st_size <= MAX_LOG_BYTES:
            return
        with path.open("rb") as source:
            head = source.read(MAX_LOG_BYTES // 2)
            source.seek(-(MAX_LOG_BYTES // 2), os.SEEK_END)
            tail = source.read(MAX_LOG_BYTES // 2)
        with path.open("wb") as destination:
            destination.write(head)
            destination.write(b"\n[Output truncated.]\n")
            destination.write(tail)
    except OSError:
        return


def _log_tail(path: Path) -> str:
    try:
        with path.open("rb") as source:
            source.seek(0, os.SEEK_END)
            size = source.tell()
            source.seek(max(0, size - 2_000))
            return source.read().decode("utf-8", errors="replace").strip()[:2_000]
    except OSError:
        return ""


def _git_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for variable in (
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_WORK_TREE",
    ):
        environment.pop(variable, None)
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    return environment


if __name__ == "__main__":
    raise SystemExit(main())
