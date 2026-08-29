from __future__ import annotations

import os
import signal
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

MAX_CAPTURE_BYTES: int = 2 * 1024 * 1024


#////////////////////
# Bounded Process
#////////////////////

@dataclass(frozen=True, slots=True)
class ProcessResult:
    status: str
    exit_code: int | None
    duration_seconds: float
    output_path: str
    error: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "exit_code": self.exit_code,
            "duration_seconds": self.duration_seconds,
            "output_path": self.output_path,
            "error": self.error,
        }


def run_bounded_command(
    command: tuple[str, ...],
    *,
    cwd: Path,
    timeout_seconds: float,
    output_path: Path,
) -> ProcessResult:
    output_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    started_at = monotonic()

    try:
        with output_path.open("xb") as output:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=os.name == "posix",
                shell=False,
            )
            try:
                exit_code = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                _terminate_process(process)
                _append_note(output, f"\n[Command timed out after {timeout_seconds:g} seconds.]\n")
                _trim_capture(output_path)
                return ProcessResult(
                    status="timeout",
                    exit_code=None,
                    duration_seconds=monotonic() - started_at,
                    output_path=str(output_path),
                    error="Command exceeded its timeout.",
                )
    except OSError as error:
        _write_error_capture(output_path, error)
        return ProcessResult(
            status="error",
            exit_code=None,
            duration_seconds=monotonic() - started_at,
            output_path=str(output_path),
            error=str(error)[:500],
        )

    _trim_capture(output_path)
    return ProcessResult(
        status="passed" if exit_code == 0 else "failed",
        exit_code=exit_code,
        duration_seconds=monotonic() - started_at,
        output_path=str(output_path),
    )


def expand_command(
    command: tuple[str, ...],
    *,
    workspace: Path,
    artifacts: Path,
    run_id: str | None = None,
) -> tuple[str, ...]:
    replacements = {
        "{workspace}": str(workspace),
        "{artifacts}": str(artifacts),
    }
    if run_id is not None:
        replacements["{run_id}"] = run_id
    expanded: list[str] = []
    for argument in command:
        value = argument
        for placeholder, replacement in replacements.items():
            value = value.replace(placeholder, replacement)
        expanded.append(value)
    return tuple(expanded)


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=1.0)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return
    process.kill()
    process.wait()


def _trim_capture(path: Path) -> None:
    try:
        if path.stat().st_size <= MAX_CAPTURE_BYTES:
            return
        with path.open("rb") as source:
            head = source.read(MAX_CAPTURE_BYTES // 2)
            source.seek(-(MAX_CAPTURE_BYTES // 2), os.SEEK_END)
            tail = source.read(MAX_CAPTURE_BYTES // 2)
        with path.open("wb") as destination:
            destination.write(head)
            destination.write(b"\n[Output truncated.]\n")
            destination.write(tail)
    except OSError:
        return


def _append_note(output, note: str) -> None:
    try:
        output.write(note.encode("utf-8"))
        output.flush()
    except OSError:
        return


def _write_error_capture(path: Path, error: OSError) -> None:
    try:
        path.write_text(f"Command could not start: {str(error)[:500]}\n", encoding="utf-8")
    except OSError:
        return
