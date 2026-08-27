import os
import subprocess
from pathlib import Path

MAX_PATCH_BYTES: int = 200_000
MAX_PATCH_OUTPUT: int = 12_000
PATCH_TIMEOUT_SECONDS: int = 30


#//////////////
# Apply Patch
#//////////////

def apply_patch(project_root: Path, /, patch: str) -> str:
    if not patch.strip():
        return "Error applying patch: Patch cannot be empty."

    #limit patch size before passing model output to git
    if len(patch.encode("utf-8")) > MAX_PATCH_BYTES:
        return f"Error applying patch: Patch exceeds {MAX_PATCH_BYTES} bytes."

    #symlinks could point outside the project after the patch is applied
    if _contains_symlink_mode(patch):
        return "Error applying patch: Symlink patches are not allowed."

    environment = _git_environment()

    try:
        #check the complete patch before writing anything
        check_result = subprocess.run(
            ["git", "apply", "--check", "--whitespace=nowarn", "-"],
            cwd=project_root,
            input=patch,
            capture_output=True,
            text=True,
            timeout=PATCH_TIMEOUT_SECONDS,
            check=False,
            env=environment,
        )

        if check_result.returncode != 0:
            error = check_result.stderr.strip() or check_result.stdout.strip()
            return f"Error applying patch: {_trim_output(error)}"

        ignored_path = _ignored_untracked_patch_path(
            project_root,
            patch,
            environment,
        )
        if ignored_path is not None:
            return (
                "Error applying patch: Patch targets ignored untracked file "
                f"{ignored_path!r}, which cannot be captured as benchmark evidence."
            )

        apply_result = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=project_root,
            input=patch,
            capture_output=True,
            text=True,
            timeout=PATCH_TIMEOUT_SECONDS,
            check=False,
            env=environment,
        )

        if apply_result.returncode != 0:
            error = apply_result.stderr.strip() or apply_result.stdout.strip()
            return f"Error applying patch: {_trim_output(error)}"

        return "Patch applied successfully."

    except (OSError, subprocess.TimeoutExpired) as error:
        return f"Error applying patch: {error}"


def _trim_output(output: str) -> str:
    if len(output) <= MAX_PATCH_OUTPUT:
        return output
    return output[:MAX_PATCH_OUTPUT] + "\n[Output truncated.]"


def _contains_symlink_mode(patch: str) -> bool:
    header_prefixes = ("index ", "new file mode ", "new mode ", "old mode ")
    return any(
        line.startswith(header_prefixes) and line.endswith("120000")
        for line in patch.splitlines()
    )


def _ignored_untracked_patch_path(
    project_root: Path,
    patch: str,
    environment: dict[str, str],
) -> str | None:
    result = subprocess.run(
        ["git", "apply", "--numstat", "-z", "--whitespace=nowarn", "-"],
        cwd=project_root,
        input=patch.encode("utf-8"),
        capture_output=True,
        timeout=PATCH_TIMEOUT_SECONDS,
        check=False,
        env=environment,
    )
    if result.returncode != 0:
        return None

    for path in _numstat_paths(result.stdout):
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", path],
            cwd=project_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=PATCH_TIMEOUT_SECONDS,
            check=False,
            env=environment,
        )
        if tracked.returncode == 0:
            continue
        ignored = subprocess.run(
            ["git", "check-ignore", "--quiet", "--no-index", "--", path],
            cwd=project_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=PATCH_TIMEOUT_SECONDS,
            check=False,
            env=environment,
        )
        if ignored.returncode == 0:
            return path
    return None


def _numstat_paths(output: bytes) -> tuple[str, ...]:
    fields = output.split(b"\0")
    paths: list[str] = []
    index = 0
    while index < len(fields) and fields[index]:
        record = fields[index]
        index += 1
        pieces = record.split(b"\t", 2)
        if len(pieces) != 3:
            return ()
        if pieces[2]:
            paths.append(os.fsdecode(pieces[2]))
            continue
        if index + 1 >= len(fields):
            return ()
        paths.extend((os.fsdecode(fields[index]), os.fsdecode(fields[index + 1])))
        index += 2
    return tuple(paths)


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
