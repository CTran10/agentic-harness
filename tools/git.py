import os
import subprocess
from pathlib import Path


MAX_GIT_OUTPUT: int = 20_000
GIT_TIMEOUT_SECONDS: int = 15


#//////////////
# Git Status
#//////////////

def git_status(project_root: Path, /) -> str:
    result = _run_git(
        project_root,
        [
            "git",
            "-c",
            "core.fsmonitor=false",
            "status",
            "--short",
            "--branch",
            "--untracked-files=all",
        ],
    )

    if isinstance(result, str):
        return result

    output = result.stdout.strip()
    return _trim_output(output) if output else "Working tree clean."


#//////////////
# Git Diff
#//////////////

def git_diff(project_root: Path, /) -> str:
    result = _run_git(
        project_root,
        [
            "git",
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--",
            ".",
        ],
    )

    if isinstance(result, str):
        return result

    output = result.stdout.strip()
    return _trim_output(output) if output else "No unstaged changes."


def _run_git(
    project_root: Path,
    command: list[str],
) -> subprocess.CompletedProcess[str] | str:
    try:
        result = subprocess.run(
            command,
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
            env=_git_environment(),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"Error running Git: {error}"

    if result.returncode != 0:
        error = result.stderr.strip() or result.stdout.strip()
        return f"Error running Git: {_trim_output(error)}"

    return result


def _trim_output(output: str) -> str:
    if len(output) <= MAX_GIT_OUTPUT:
        return output
    return output[:MAX_GIT_OUTPUT] + "\n[Output truncated.]"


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
