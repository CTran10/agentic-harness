import os
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from time import monotonic

MAX_TEST_OUTPUT: int = 30_000
TEST_TIMEOUT_SECONDS: int = 120


#//////////////
# Run Tests
#//////////////

def run_tests(
    project_root: Path,
    test_command: tuple[str, ...],
    /,
    *,
    timeout_seconds: float | None = None,
) -> str:
    if not test_command:
        return "Error running tests: Test command is not configured."

    #inherit the user environment while keeping output predictable
    environment = os.environ.copy()
    environment["NO_COLOR"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"

    started_at = monotonic()

    configured_timeout = TEST_TIMEOUT_SECONDS
    if timeout_seconds is not None:
        # AgentRunner already passes the task's remaining wall-clock budget. Long
        # repository benchmarks need that shared ceiling instead of an unrelated
        # 120-second cap that can turn valid verification into a false timeout.
        configured_timeout = max(timeout_seconds, 0.001)

    try:
        process = subprocess.Popen(
            list(test_command),
            cwd=project_root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=environment,
            start_new_session=os.name == "posix",
        )
    except OSError as error:
        return f"Error running tests: {error}"

    try:
        stdout, stderr = process.communicate(timeout=configured_timeout)
    except subprocess.TimeoutExpired:
        _terminate_process_group(process)
        stdout, stderr = process.communicate()
        duration = monotonic() - started_at
        output = _combine_output(stdout, stderr)
        return (
            f"Tests timed out after {duration:.2f} seconds.\n"
            f"Output:\n{_trim_output(output)}"
        )

    duration = monotonic() - started_at
    output = _combine_output(stdout, stderr)
    status = "passed" if process.returncode == 0 else "failed"

    return (
        f"Tests {status}.\n"
        f"Exit code: {process.returncode}\n"
        f"Duration: {duration:.2f} seconds\n"
        f"Output:\n{_trim_output(output)}"
    )


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return
    process.kill()
    process.wait()


def _combine_output(
    stdout: str | bytes | None,
    stderr: str | bytes | None,
) -> str:
    parts = [_as_text(stdout).strip(), _as_text(stderr).strip()]
    output = "\n".join(part for part in parts if part)
    return output or "[No output.]"


def _as_text(output: str | bytes | None) -> str:
    if output is None:
        return ""
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output


def _trim_output(output: str) -> str:
    if len(output) <= MAX_TEST_OUTPUT:
        return output
    return output[:MAX_TEST_OUTPUT] + "\n[Output truncated.]"
