from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

_MAX_LOG_BYTES = 8 * 1024 * 1024
_MAX_PUBLIC_DOCUMENT_BYTES = 10 * 1024 * 1024
_MAX_PRIVATE_CACHE_BYTES = 64 * 1024 * 1024
_PRINTED_LOG_CHARACTERS = 24_000
_SELECTOR = re.compile(r"^(?P<repo>[A-Za-z0-9_.-]+):(?P<task>[1-9][0-9]*)$")
_REPOSITORY_REQUIRED_TOOLS = {
    "json": ("cmake",),
    "torchtune": ("python3",),
    "freeCodeCamp": ("node", "npm", "nvm", "pnpm"),
    "wagtail": ("node", "npm", "nvm", "python3"),
    "junit5": ("java21",),
}


#////////////////////
# Runtime Contracts
#////////////////////

class RuntimeFailure(RuntimeError):
    """The benchmark environment could not produce a trustworthy result."""


class CandidateRejected(RuntimeError):
    """The candidate repository state did not pass a deterministic check."""


class CommandFailure(RuntimeError):
    def __init__(self, return_code: int, command: str) -> None:
        super().__init__(f"Command exited with code {return_code}: {command[:200]}")
        self.return_code = return_code
        self.command = command


@dataclass
class _BackgroundServer:
    process: subprocess.Popen[bytes]
    drain_thread: threading.Thread


class _BoundedLog:
    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self._half_limit = _MAX_LOG_BYTES // 2
        self._head = bytearray()
        self._tail = bytearray()
        self._total_bytes = 0
        self._lock = threading.Lock()

    def append(self, value: str | bytes) -> None:
        data = value.encode("utf-8", errors="replace") if isinstance(value, str) else value
        if not data:
            return
        with self._lock:
            remaining_head = max(0, self._half_limit - len(self._head))
            head_data = data[:remaining_head]
            tail_data = data[remaining_head:]
            self._head.extend(head_data)
            if tail_data:
                self._tail.extend(tail_data)
                if len(self._tail) > self._half_limit:
                    del self._tail[: len(self._tail) - self._half_limit]
            self._total_bytes += len(data)

    def save(self) -> None:
        payload = self._payload()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, self.path)

    def tail_text(self, limit: int = _PRINTED_LOG_CHARACTERS) -> str:
        return self._payload().decode("utf-8", errors="replace")[-limit:]

    def _payload(self) -> bytes:
        with self._lock:
            if self._total_bytes <= _MAX_LOG_BYTES:
                return bytes(self._head + self._tail)
            return bytes(
                self._head
                + b"\n[LiveSWEBench command output truncated.]\n"
                + self._tail
            )


#////////////////////
# Strict Command Execution
#////////////////////

class _StrictExecutor:
    def __init__(self, log: _BoundedLog) -> None:
        self.log = log
        self.command_count = 0

    def execute_commands(
        self,
        commands: str | list[str] | list[list[str]],
        cwd: str | None = None,
        output_to_terminal: bool = True,
        exit_on_fail: bool = False,
        out_file: str | None = None,
        no_bash: bool = False,
    ) -> list[subprocess.CompletedProcess[bytes]]:
        # LiveSWEBench accepts these compatibility arguments. Strict benchmark mode
        # intentionally treats every non-zero command as a failed test or setup.
        del output_to_terminal, exit_on_fail, out_file, no_bash
        working_directory = Path(cwd or os.getcwd()).expanduser().resolve()
        results: list[subprocess.CompletedProcess[bytes]] = []
        for command in _normalize_commands(commands):
            self.command_count += 1
            self.log.append(f"\n$ {command}\n")
            result = self._run_shell(command, working_directory)
            results.append(result)
            if result.returncode != 0:
                raise CommandFailure(result.returncode, command)
        return results

    def execute_test_command(
        self,
        command_config: Any,
        repo_name: str,
        task_num: int,
        repo_path: str,
        out_file: str,
    ) -> None:
        del out_file
        if isinstance(command_config, dict):
            server_config = command_config.get("server")
            test_commands = command_config.get("test")
            if not isinstance(server_config, dict) or not isinstance(test_commands, list):
                raise RuntimeFailure("LiveSWEBench server test configuration is invalid.")
            server_command = server_config.get("command")
            ready_string = server_config.get("ready_string")
            if not isinstance(server_command, str) or not isinstance(ready_string, str):
                raise RuntimeFailure("LiveSWEBench server readiness configuration is invalid.")
            server_command = _adjust_pnpm_text(server_command, repo_name, task_num)
            adjusted_tests = _adjust_pnpm_commands(test_commands, repo_name, task_num)
            server = self._start_server(
                server_command,
                ready_string,
                Path(repo_path),
            )
            try:
                self.execute_commands(adjusted_tests, cwd=repo_path)
            finally:
                self._stop_server(server)
            return

        adjusted = _adjust_pnpm_commands(command_config, repo_name, task_num)
        self.execute_commands(adjusted, cwd=repo_path)

    def _run_shell(
        self,
        command: str,
        working_directory: Path,
    ) -> subprocess.CompletedProcess[bytes]:
        process = subprocess.Popen(
            ["/bin/bash", "-l", "-o", "pipefail", "-c", command],
            cwd=working_directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            shell=False,
        )
        if process.stdout is None:
            process.kill()
            raise RuntimeFailure("LiveSWEBench command output could not be captured.")
        while True:
            chunk = process.stdout.read(64 * 1024)
            if not chunk:
                break
            self.log.append(chunk)
        return_code = process.wait()
        self.log.save()
        return subprocess.CompletedProcess(
            args=command.encode("utf-8", errors="replace"),
            returncode=return_code,
        )

    def _start_server(
        self,
        command: str,
        ready_string: str,
        working_directory: Path,
    ) -> _BackgroundServer:
        self.command_count += 1
        self.log.append(f"\n$ {command}\n")
        process = subprocess.Popen(
            ["/bin/bash", "-l", "-o", "pipefail", "-c", command],
            cwd=working_directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            shell=False,
        )
        if process.stdout is None:
            process.kill()
            raise RuntimeFailure("LiveSWEBench server output could not be captured.")
        server_output = process.stdout

        ready = threading.Event()
        marker = ready_string.encode("utf-8")

        def drain() -> None:
            overlap = b""
            while True:
                chunk = server_output.read(64 * 1024)
                if not chunk:
                    break
                self.log.append(chunk)
                combined = overlap + chunk
                if marker in combined:
                    ready.set()
                overlap = combined[-max(0, len(marker) - 1) :]

        drain_thread = threading.Thread(
            target=drain,
            name="liveswebench-server-log",
            daemon=True,
        )
        drain_thread.start()
        server = _BackgroundServer(process=process, drain_thread=drain_thread)

        deadline = time.monotonic() + 300.0
        while time.monotonic() < deadline:
            if ready.wait(timeout=0.1):
                return server
            return_code = process.poll()
            if return_code is not None:
                self._stop_server(server)
                raise CommandFailure(return_code or 1, command)

        self._stop_server(server)
        raise RuntimeFailure("LiveSWEBench server did not become ready within 300 seconds.")

    def _stop_server(self, server: _BackgroundServer) -> None:
        process = server.process
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdout is not None:
            process.stdout.close()
        server.drain_thread.join(timeout=1)
        self.log.save()


def _normalize_commands(
    commands: str | list[str] | list[list[str]],
) -> list[str]:
    if isinstance(commands, str):
        values: list[str] | list[list[str]] = [commands]
    else:
        values = commands
    if not isinstance(values, list) or not values:
        raise RuntimeFailure("LiveSWEBench command configuration is empty.")
    if all(isinstance(command, str) for command in values):
        normalized = [" && ".join(cast(list[str], values))]
    else:
        normalized = []
        for group in values:
            if (
                not isinstance(group, list)
                or not group
                or not all(isinstance(command, str) for command in group)
            ):
                raise RuntimeFailure("LiveSWEBench command configuration is invalid.")
            normalized.append(" && ".join(group))
    if any(not command.strip() for command in normalized):
        raise RuntimeFailure("LiveSWEBench command configuration contains an empty command.")
    return normalized


def _adjust_pnpm_commands(
    commands: Any,
    repo_name: str,
    task_num: int,
) -> list[str] | list[list[str]]:
    if not isinstance(commands, list):
        raise RuntimeFailure("LiveSWEBench test commands must be a list.")
    adjusted: list[str] | list[list[str]]
    if all(isinstance(command, str) for command in commands):
        adjusted = [str(command) for command in commands]
    else:
        grouped: list[list[str]] = []
        for group in commands:
            if (
                not isinstance(group, list)
                or not group
                or not all(isinstance(command, str) for command in group)
            ):
                raise RuntimeFailure("LiveSWEBench test commands are invalid.")
            grouped.append(list(group))
        adjusted = grouped
    if repo_name != "freeCodeCamp":
        return adjusted
    version = "9" if task_num == 54128 else "8" if task_num <= 54812 else None
    if version is None:
        return adjusted
    replacement = f"npx pnpm@{version}"
    if all(isinstance(command, str) for command in adjusted):
        flat_commands = cast(list[str], adjusted)
        return [command.replace("pnpm", replacement) for command in flat_commands]
    grouped_commands = cast(list[list[str]], adjusted)
    return [
        [command.replace("pnpm", replacement) for command in group]
        for group in grouped_commands
    ]


def _adjust_pnpm_text(command: str, repo_name: str, task_num: int) -> str:
    adjusted = _adjust_pnpm_commands([command], repo_name, task_num)
    first = adjusted[0]
    if not isinstance(first, str):
        raise RuntimeFailure("LiveSWEBench server command is invalid.")
    return first


#////////////////////
# LiveSWEBench Boundaries
#////////////////////

def _load_modules(root: Path, *, include_tasks: bool) -> tuple[Any, Any, Any | None]:
    package = root / "liveswebench"
    if not package.is_dir():
        raise RuntimeFailure(f"LiveSWEBench package directory is missing from {root}.")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    repo_module = importlib.import_module("liveswebench.util.repo")
    harness_module = importlib.import_module("liveswebench.harness.util")
    tasks_module = (
        importlib.import_module("liveswebench.util.tasks") if include_tasks else None
    )
    for module in (repo_module, harness_module, tasks_module):
        if module is None:
            continue
        raw_module_file = getattr(module, "__file__", None)
        if not isinstance(raw_module_file, str):
            raise RuntimeFailure("Imported LiveSWEBench module has no source file.")
        module_file = Path(raw_module_file).resolve()
        if not module_file.is_relative_to(root):
            raise RuntimeFailure(
                "Imported LiveSWEBench package does not match the requested checkout."
            )
    return repo_module, harness_module, tasks_module


def _root_commit(root: Path) -> str:
    commit = _git_output(root, "rev-parse", "HEAD")
    changes = _git_output(
        root,
        "status",
        "--porcelain",
        "--untracked-files=all",
    )
    if changes:
        raise RuntimeFailure(
            "LiveSWEBench checkout must be clean before import or grading."
        )
    return commit


def _grader_fingerprint(
    repo_name: str,
    task_num: int,
    base_commit: str,
    test_patch: str,
) -> str:
    payload = json.dumps(
        {
            "base_commit": base_commit,
            "repo_name": repo_name,
            "task_num": task_num,
            "test_patch": test_patch,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_output(workspace: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeFailure(
            result.stderr.strip() or result.stdout.strip() or "Git command failed."
        )
    return result.stdout.strip()


def _bind_repo(repo: Any, workspace: Path) -> None:
    repo.repo_path = workspace


def _selected_task(tasks: Any, repo_name: str, task_num: int) -> Any:
    try:
        return tasks[repo_name][task_num]
    except (KeyError, TypeError) as error:
        raise RuntimeFailure(
            f"LiveSWEBench task {repo_name}:{task_num} was not found."
        ) from error


def _has_selected_tests(repo: Any, patch_text: str) -> bool:
    test_commands = repo.test_cmd
    if "default" in test_commands:
        return True
    if any(
        identifier != "default" and identifier in patch_text
        for identifier in test_commands
    ):
        return True
    regex_commands = repo.test_regex_cmd or {}
    try:
        return any(re.findall(pattern, patch_text) for pattern in regex_commands)
    except re.error as error:
        raise RuntimeFailure("LiveSWEBench contains an invalid test selector.") from error


def _install_commands(repo: Any, task_num: int) -> list[str] | None:
    if repo.install_cmd is None:
        return None
    commands = [str(command) for command in repo.install_cmd]
    if repo.name == "torchtune" and task_num < 1591:
        commands = [command.replace("torchao", "torchao==0.5.0") for command in commands]
        commands = [command.replace(" torch ", ' "torch==2.4" ') for command in commands]
    elif repo.name == "torchtune" and task_num < 1909:
        commands = [command.replace("torchao", "torchao==0.5.0") for command in commands]
    adjusted = _adjust_pnpm_commands(commands, repo.name, task_num)
    if not all(isinstance(command, str) for command in adjusted):
        raise RuntimeFailure("LiveSWEBench install command configuration is invalid.")
    return cast(list[str], adjusted)


def _run_configured_tests(
    root: Path,
    repo_name: str,
    task_num: int,
    workspace: Path,
    selector_patch: str,
    log: _BoundedLog,
) -> None:
    repo_module, harness_module, _ = _load_modules(root, include_tasks=False)
    repo = repo_module.get_repo(repo_name)
    _bind_repo(repo, workspace)
    if not _has_selected_tests(repo, selector_patch):
        raise RuntimeFailure(
            "No LiveSWEBench test command matched this repository state."
        )
    executor = _StrictExecutor(log)
    harness_module.execute_commands = executor.execute_commands
    harness_module.execute_test_command = executor.execute_test_command
    task = SimpleNamespace(
        repo_name=repo_name,
        task_num=task_num,
        test_patch=selector_patch,
    )
    harness_module.run_tests(task, str(log.path))
    if executor.command_count == 0:
        raise RuntimeFailure("LiveSWEBench did not execute a test command.")


def _candidate_selector_patch(workspace: Path) -> str:
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD", "--"],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if diff.returncode != 0:
        raise RuntimeFailure(diff.stderr.strip() or "Candidate diff could not be read.")
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=workspace,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if untracked.returncode != 0:
        raise RuntimeFailure("Candidate untracked files could not be read.")
    headers = []
    for raw_path in untracked.stdout.split(b"\0"):
        if not raw_path:
            continue
        path = raw_path.decode("utf-8", errors="replace")
        headers.append(f"diff --git a/{path} b/{path}")
    return diff.stdout + ("\n".join(headers) + "\n" if headers else "")


def _apply_hidden_test_patch(workspace: Path, patch: str, log: _BoundedLog) -> None:
    if not patch.strip():
        raise RuntimeFailure("LiveSWEBench hidden test patch is empty.")
    encoded = patch.encode("utf-8")
    for arguments in (
        ("git", "apply", "--check", "--whitespace=nowarn", "-"),
        ("git", "apply", "--whitespace=nowarn", "-"),
    ):
        result = subprocess.run(
            arguments,
            cwd=workspace,
            input=encoded,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            log.append(result.stderr[:4000])
            log.save()
            raise CandidateRejected(
                "The hidden acceptance patch could not be applied to the candidate."
            )


#////////////////////
# Runtime Commands
#////////////////////

def _export_tasks(arguments: argparse.Namespace) -> int:
    root = arguments.root.expanduser().resolve()
    liveswebench_commit = _root_commit(root)
    repo_module, _, tasks_module = _load_modules(root, include_tasks=True)
    if tasks_module is None:
        raise RuntimeFailure("LiveSWEBench task loader is unavailable.")
    loaded = tasks_module.load_tasks(task_source=arguments.task_source)
    public_tasks: list[dict[str, object]] = []
    private_tasks: list[dict[str, object]] = []

    for selector in arguments.select:
        repo_name, task_num = _parse_selector(selector)
        task = _selected_task(loaded, repo_name, task_num)
        repo = repo_module.get_repo(repo_name)
        repo.clone()
        repository = Path(repo.repo_path).expanduser().resolve()
        if Path(_git_output(repository, "rev-parse", "--show-toplevel")).resolve() != repository:
            raise RuntimeFailure(f"LiveSWEBench repository root is invalid: {repository}")
        base_commit = _git_output(
            repository,
            "rev-parse",
            "--verify",
            f"{task.base_commit}^{{commit}}",
        )
        prompt = task.get_prompt(tasks_module.TaskType.AGENT)
        if not isinstance(prompt, str) or not prompt.strip():
            raise RuntimeFailure(f"LiveSWEBench task {selector} has an empty prompt.")
        test_patch = task.test_patch
        if not isinstance(test_patch, str) or not test_patch.strip():
            raise RuntimeFailure(f"LiveSWEBench task {selector} has no hidden test patch.")
        grader_fingerprint = _grader_fingerprint(
            repo_name,
            task_num,
            base_commit,
            test_patch,
        )

        public_tasks.append(
            {
                "repo_name": repo_name,
                "task_num": task_num,
                "base_commit": base_commit,
                "agent_prompt": prompt,
                "repository": str(repository),
                "grader_fingerprint": grader_fingerprint,
                "has_install_command": repo.install_cmd is not None,
                "requires_gpu": "@gpu_test" in test_patch,
            }
        )
        private_tasks.append(
            {
                "repo_name": repo_name,
                "task_num": task_num,
                "base_commit": base_commit,
                "grader_fingerprint": grader_fingerprint,
                "test_patch": test_patch,
            }
        )

    public_payload = {
        "schema_version": 1,
        "liveswebench_commit": liveswebench_commit,
        "task_source": arguments.task_source,
        "tasks": public_tasks,
    }
    private_payload = {
        "schema_version": 1,
        "liveswebench_commit": liveswebench_commit,
        "task_source": arguments.task_source,
        "tasks": private_tasks,
    }
    _write_json_new(
        arguments.grader_cache,
        private_payload,
        mode=0o600,
        max_bytes=_MAX_PRIVATE_CACHE_BYTES,
    )
    _write_json_new(
        arguments.output,
        public_payload,
        mode=0o600,
        max_bytes=_MAX_PUBLIC_DOCUMENT_BYTES,
    )
    return 0


def _setup(arguments: argparse.Namespace) -> int:
    root = arguments.root.expanduser().resolve()
    _root_commit(root)
    workspace = _workspace(arguments.workspace)
    repo_module, _, _ = _load_modules(root, include_tasks=False)
    repo = repo_module.get_repo(arguments.repo)
    _bind_repo(repo, workspace)
    commands = _install_commands(repo, arguments.task)
    log = _BoundedLog(arguments.log)
    try:
        if commands is None:
            log.append("LiveSWEBench has no install command for this repository.\n")
        else:
            _StrictExecutor(log).execute_commands(commands, cwd=str(workspace))
    except CommandFailure as error:
        raise RuntimeFailure(
            f"LiveSWEBench dependency setup failed with exit code {error.return_code}."
        ) from error
    finally:
        log.save()
    print("LiveSWEBench dependency setup passed.")
    return 0


def _visible_tests(arguments: argparse.Namespace) -> int:
    root = arguments.root.expanduser().resolve()
    _root_commit(root)
    workspace = _workspace(arguments.workspace)
    selector_patch = _candidate_selector_patch(workspace)
    log = _BoundedLog(arguments.log)
    try:
        _run_configured_tests(
            root,
            arguments.repo,
            arguments.task,
            workspace,
            selector_patch,
            log,
        )
    except CommandFailure as error:
        print(log.tail_text())
        raise CandidateRejected(
            f"Visible project tests failed with exit code {error.return_code}."
        ) from error
    except RuntimeFailure as error:
        print(log.tail_text())
        raise CandidateRejected(str(error)) from error
    finally:
        log.save()
    print("Visible project tests passed.")
    print(log.tail_text())
    return 0


def _grade(arguments: argparse.Namespace) -> int:
    root = arguments.root.expanduser().resolve()
    root_commit = _root_commit(root)
    workspace = _workspace(arguments.workspace)
    task, cache_commit = _private_task(
        arguments.grader_cache,
        arguments.repo,
        arguments.task,
        arguments.grader_fingerprint,
    )
    if cache_commit != root_commit:
        raise RuntimeFailure(
            "LiveSWEBench checkout does not match the imported hidden-task cache."
        )
    actual_commit = _git_output(workspace, "rev-parse", "HEAD")
    expected_commit = _git_output(
        workspace,
        "rev-parse",
        "--verify",
        f"{task.base_commit}^{{commit}}",
    )
    if actual_commit != expected_commit:
        raise RuntimeFailure("Candidate workspace is not at the task base commit.")

    log = _BoundedLog(arguments.log)
    try:
        _apply_hidden_test_patch(workspace, task.test_patch, log)
        _run_configured_tests(
            root,
            task.repo_name,
            task.task_num,
            workspace,
            task.test_patch,
            log,
        )
    except CommandFailure as error:
        if error.return_code in {126, 127}:
            raise RuntimeFailure(
                f"A required test command was unavailable ({error.return_code})."
            ) from error
        raise CandidateRejected("LiveSWEBench hidden tests rejected the candidate.") from error
    finally:
        log.save()
    print("LiveSWEBench hidden tests passed.")
    return 0


def _doctor(arguments: argparse.Namespace) -> int:
    root = arguments.root.expanduser().resolve()
    liveswebench_commit = _root_commit(root)
    repo_module, _, _ = _load_modules(root, include_tasks=False)
    known_repositories = {repo.name: repo for repo in repo_module.get_all_repos()}
    requested = arguments.repo or sorted(known_repositories)
    unknown = sorted(set(requested) - set(known_repositories))
    if unknown:
        raise RuntimeFailure(f"Unknown LiveSWEBench repositories: {', '.join(unknown)}")

    tool_names = ("git", "bash", "docker", "cmake", "java", "node", "npm", "python3")
    tools = {name: shutil.which(name) for name in tool_names}
    for shell_tool in ("nvm", "pnpm"):
        check = subprocess.run(
            ["/bin/bash", "-l", "-c", f"command -v {shell_tool}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        tools[shell_tool] = check.stdout.strip() or None
    tools["java21"] = _java_21_runtime(tools["java"])

    docker_ready = False
    if tools["docker"] is not None:
        try:
            docker = subprocess.run(
                ["docker", "info"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            docker_ready = docker.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            docker_ready = False

    missing_core = [name for name in ("git", "bash") if tools[name] is None]
    repository_receipts = []
    for name in requested:
        required_tools = _REPOSITORY_REQUIRED_TOOLS.get(name, ())
        missing_tools = [tool for tool in required_tools if tools.get(tool) is None]
        repository_receipts.append(
            {
                "name": name,
                "has_install_command": known_repositories[name].install_cmd is not None,
                "has_default_tests": "default" in known_repositories[name].test_cmd,
                "required_tools": list(required_tools),
                "missing_tools": missing_tools,
            }
        )
    missing_repository_tools = sorted(
        {
            tool
            for receipt in repository_receipts
            for tool in receipt["missing_tools"]
        }
    )
    has_errors = bool(missing_core or missing_repository_tools)
    warnings = []
    if missing_core:
        warnings.append(f"Missing core tools: {', '.join(missing_core)}.")
    if missing_repository_tools:
        warnings.append(
            "Missing selected-repository tools: "
            f"{', '.join(missing_repository_tools)}."
        )
    if not docker_ready:
        warnings.append(
            "Docker is unavailable; tasks whose tests use Docker cannot be graded."
        )
    payload = {
        "schema_version": 1,
        "status": "error" if has_errors else "warning" if warnings else "ready",
        "root": str(root),
        "python": sys.executable,
        "liveswebench_commit": liveswebench_commit,
        "repositories": repository_receipts,
        "tools": tools,
        "docker_daemon_ready": docker_ready,
        "warnings": warnings,
    }
    _write_json_new(arguments.output, payload, mode=0o600)
    return 2 if has_errors else 0


def _catalog(arguments: argparse.Namespace) -> int:
    root = arguments.root.expanduser().resolve()
    liveswebench_commit = _root_commit(root)
    _, _, tasks_module = _load_modules(root, include_tasks=True)
    if tasks_module is None:
        raise RuntimeFailure("LiveSWEBench task loader is unavailable.")
    loaded = tasks_module.load_tasks(task_source=arguments.task_source)
    requested = set(arguments.repo or loaded.keys())
    unknown = sorted(requested - set(loaded))
    if unknown:
        raise RuntimeFailure(f"Unknown LiveSWEBench repositories: {', '.join(unknown)}")

    records: list[dict[str, object]] = []
    for repo_name in sorted(requested):
        for task_num, task in sorted(loaded[repo_name].items()):
            prompt = task.get_prompt(tasks_module.TaskType.AGENT)
            normalized_preview = " ".join(prompt.split())[:240]
            records.append(
                {
                    "repo_name": repo_name,
                    "task_num": task_num,
                    "base_commit": task.base_commit,
                    "requires_gpu": "@gpu_test" in task.test_patch,
                    "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "prompt_preview": normalized_preview,
                }
            )
    payload = {
        "schema_version": 1,
        "liveswebench_commit": liveswebench_commit,
        "task_source": arguments.task_source,
        "task_count": len(records),
        "tasks": records,
    }
    _write_json_new(arguments.output, payload, mode=0o600)
    return 0


#////////////////////
# Private Cache and CLI
#////////////////////

def _private_task(
    path: Path,
    repo_name: str,
    task_num: int,
    expected_fingerprint: str,
) -> tuple[Any, str]:
    source = _absolute_path(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(source, flags)
    except OSError as error:
        raise RuntimeFailure("Hidden-task cache is unavailable.") from error
    try:
        with os.fdopen(descriptor, "rb") as input_file:
            details = os.fstat(input_file.fileno())
            if (
                not stat.S_ISREG(details.st_mode)
                or details.st_size > _MAX_PRIVATE_CACHE_BYTES
            ):
                raise RuntimeFailure("Hidden-task cache is not a bounded regular file.")
            if os.name == "posix" and details.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
                raise RuntimeFailure("Hidden-task cache permissions must be owner-only.")
            encoded = input_file.read(_MAX_PRIVATE_CACHE_BYTES + 1)
    except OSError as error:
        raise RuntimeFailure("Hidden-task cache could not be read safely.") from error
    try:
        payload = json.loads(encoded.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeFailure("Hidden-task cache is invalid.") from error
    allowed_payload = {
        "liveswebench_commit",
        "schema_version",
        "task_source",
        "tasks",
    }
    if (
        not isinstance(payload, dict)
        or set(payload) != allowed_payload
        or payload.get("schema_version") != 1
    ):
        raise RuntimeFailure("Hidden-task cache schema is unsupported.")
    commit = payload.get("liveswebench_commit")
    task_source = payload.get("task_source")
    records = payload.get("tasks")
    if (
        not isinstance(commit, str)
        or not commit.strip()
        or task_source not in {"local", "huggingface"}
        or not isinstance(records, list)
    ):
        raise RuntimeFailure("Hidden-task cache is incomplete.")
    for record in records:
        if not isinstance(record, dict):
            continue
        if record.get("repo_name") == repo_name and record.get("task_num") == task_num:
            allowed = {
                "repo_name",
                "task_num",
                "base_commit",
                "grader_fingerprint",
                "test_patch",
            }
            if set(record) != allowed:
                raise RuntimeFailure("Hidden-task cache record has unsupported fields.")
            if not all(
                isinstance(record.get(field), str)
                for field in (
                    "repo_name",
                    "base_commit",
                    "grader_fingerprint",
                    "test_patch",
                )
            ):
                raise RuntimeFailure("Hidden-task cache record is invalid.")
            record_task_num = record.get("task_num")
            if (
                isinstance(record_task_num, bool)
                or not isinstance(record_task_num, int)
                or record_task_num <= 0
            ):
                raise RuntimeFailure("Hidden-task cache task number is invalid.")
            actual_fingerprint = _grader_fingerprint(
                cast(str, record["repo_name"]),
                record_task_num,
                cast(str, record["base_commit"]),
                cast(str, record["test_patch"]),
            )
            if (
                record["grader_fingerprint"] != actual_fingerprint
                or expected_fingerprint != actual_fingerprint
            ):
                raise RuntimeFailure("Hidden-task cache fingerprint does not match the task.")
            return SimpleNamespace(**record), commit
    raise RuntimeFailure(f"Hidden-task cache does not contain {repo_name}:{task_num}.")


def _write_json_new(
    path: Path,
    value: object,
    *,
    mode: int,
    max_bytes: int = _MAX_PUBLIC_DOCUMENT_BYTES,
) -> None:
    destination = _absolute_path(path)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if len(encoded) > max_bytes:
        raise RuntimeFailure(
            f"LiveSWEBench output exceeds the {max_bytes}-byte safety limit."
        )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(destination, flags, mode)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(encoded)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if os.name == "posix":
        os.chmod(destination, mode)


def _absolute_path(path: str | Path) -> Path:
    return Path(os.path.abspath(Path(path).expanduser()))


def _java_21_runtime(java_path: str | None) -> str | None:
    java_home = Path("/usr/libexec/java_home")
    if java_home.is_file():
        check = subprocess.run(
            [str(java_home), "-v", "21"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if check.returncode == 0 and check.stdout.strip():
            return check.stdout.strip()
    if java_path is None:
        return None
    check = subprocess.run(
        [java_path, "-version"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    version = re.search(r'\b(?:openjdk|java) version "(?P<major>[0-9]+)', check.stderr)
    if version is None:
        version = re.search(r'\bversion "(?P<major>[0-9]+)', check.stdout)
    if check.returncode == 0 and version is not None and version.group("major") == "21":
        return java_path
    return None


def _workspace(path: Path) -> Path:
    workspace = path.expanduser().resolve()
    if not workspace.is_dir():
        raise RuntimeFailure(f"Candidate workspace is not a directory: {workspace}")
    top_level = Path(_git_output(workspace, "rev-parse", "--show-toplevel")).resolve()
    if top_level != workspace:
        raise RuntimeFailure("Candidate workspace must be the Git worktree root.")
    return workspace


def _parse_selector(value: str) -> tuple[str, int]:
    match = _SELECTOR.fullmatch(value)
    if match is None:
        raise RuntimeFailure(
            f"Invalid task selector {value!r}; expected repository:task_number."
        )
    return match.group("repo"), int(match.group("task"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strict local-agent LiveSWEBench bridge")
    commands = parser.add_subparsers(dest="command", required=True)

    export = commands.add_parser("export")
    export.add_argument("--root", type=Path, required=True)
    export.add_argument("--task-source", choices=("local", "huggingface"), required=True)
    export.add_argument("--select", action="append", required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--grader-cache", type=Path, required=True)
    export.set_defaults(handler=_export_tasks)

    setup = commands.add_parser("setup")
    setup.add_argument("--root", type=Path, required=True)
    setup.add_argument("--repo", required=True)
    setup.add_argument("--task", type=int, required=True)
    setup.add_argument("--workspace", type=Path, required=True)
    setup.add_argument("--log", type=Path, required=True)
    setup.set_defaults(handler=_setup)

    visible = commands.add_parser("visible-tests")
    visible.add_argument("--root", type=Path, required=True)
    visible.add_argument("--repo", required=True)
    visible.add_argument("--task", type=int, required=True)
    visible.add_argument("--workspace", type=Path, required=True)
    visible.add_argument("--log", type=Path, required=True)
    visible.set_defaults(handler=_visible_tests)

    grade = commands.add_parser("grade")
    grade.add_argument("--root", type=Path, required=True)
    grade.add_argument("--repo", required=True)
    grade.add_argument("--task", type=int, required=True)
    grade.add_argument("--workspace", type=Path, required=True)
    grade.add_argument("--grader-cache", type=Path, required=True)
    grade.add_argument("--grader-fingerprint", required=True)
    grade.add_argument("--log", type=Path, required=True)
    grade.set_defaults(handler=_grade)

    doctor = commands.add_parser("doctor")
    doctor.add_argument("--root", type=Path, required=True)
    doctor.add_argument("--repo", action="append")
    doctor.add_argument("--output", type=Path, required=True)
    doctor.set_defaults(handler=_doctor)

    catalog = commands.add_parser("catalog")
    catalog.add_argument("--root", type=Path, required=True)
    catalog.add_argument("--task-source", choices=("local", "huggingface"), required=True)
    catalog.add_argument("--repo", action="append")
    catalog.add_argument("--output", type=Path, required=True)
    catalog.set_defaults(handler=_catalog)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        return int(arguments.handler(arguments))
    except CandidateRejected as error:
        print(f"LIVESWEBENCH_CANDIDATE_REJECTED: {str(error)[:500]}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - this process boundary must map crashes to exit 2.
        message = str(error).strip() or type(error).__name__
        print(
            f"LIVESWEBENCH_INFRASTRUCTURE_ERROR: {message[:500]}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
