import io
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch as mock_patch

from benchmark.blackbox_runtime import (
    BlackboxRuntimeError,
    capture_blackbox_evidence,
)
from benchmark.cli import main as benchmark_main
from benchmark.config import ModelSettings
from benchmark.liveswebench import (
    import_liveswebench_tasks,
    list_liveswebench_tasks,
)
from benchmark.runner import ExperimentRunner
from benchmark.tasks import BenchmarkTask, CommandSpec, load_tasks
from harness import HarnessConfiguration, ResourceLimits
from model import ModelTurn


class _FakeModel:
    model = "fake-model"

    def __init__(self, turns: list[ModelTurn]) -> None:
        self.turns = list(turns)
        self.messages: list[Any] = []

    def complete(
        self,
        messages,
        *,
        tools=None,
        timeout=None,
        max_output_tokens=None,
    ) -> ModelTurn:
        self.messages.append(messages)
        return self.turns.pop(0)

    def preflight(self, *, context_limit=None):
        return {
            "status": "passed",
            "requested_model": self.model,
            "response_model": self.model,
            "context_limit": context_limit,
        }


class LiveSWEBenchAdapterTests(unittest.TestCase):
    def test_blackbox_runtime_rejects_wrong_run_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = _repository(root / "repository")
            artifacts = root / "artifacts"
            artifacts.mkdir()
            (artifacts / "patch.diff").write_bytes(b"")
            blackbox_executable = _fake_blackbox(
                root / "fake-blackbox",
                expected_value=None,
                emitted_run_id="different-run",
            )

            with self.assertRaisesRegex(BlackboxRuntimeError, "run_id"):
                capture_blackbox_evidence(
                    blackbox_executable=blackbox_executable,
                    repository=repository,
                    artifacts=artifacts,
                    run_id="expected-run",
                    timeout_seconds=30,
                )

    def test_doctor_cli_returns_receipt_status(self) -> None:
        receipt = {"schema_version": 1, "status": "error"}
        with (
            mock_patch("benchmark.cli.doctor_liveswebench", return_value=receipt),
            redirect_stdout(io.StringIO()) as output,
        ):
            exit_code = benchmark_main(
                [
                    "liveswebench",
                    "doctor",
                    "--root",
                    "/unused/root",
                    "--python",
                    "/unused/python",
                ]
            )

        self.assertEqual(exit_code, 2)
        self.assertEqual(json.loads(output.getvalue()), receipt)

    def test_adapter_imports_and_grades_without_public_hidden_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            blackbox_executable = _fake_blackbox(root / "fake-blackbox")
            repository = root / "task-repository"
            repository.mkdir()
            _git(repository, "init", "-q")
            (repository / ".gitignore").write_text(
                ".dependency-ready\n",
                encoding="utf-8",
            )
            (repository / "value.txt").write_text("old\n", encoding="utf-8")
            (repository / "test_suite.py").write_text(
                """from pathlib import Path

root = Path(__file__).parent
valid = root.joinpath("value.txt").read_text() == "new\\n"
raise SystemExit(0 if valid else 1)
""",
                encoding="utf-8",
            )
            base_commit = _commit(repository, "task base")

            hidden_test_patch = """diff --git a/test_suite.py b/test_suite.py
--- a/test_suite.py
+++ b/test_suite.py
@@ -2,4 +2,5 @@
 
 root = Path(__file__).parent
 valid = root.joinpath("value.txt").read_text() == "new\\n"
+valid = valid and root.joinpath(".dependency-ready").is_file()
 raise SystemExit(0 if valid else 1)
"""
            liveswebench_root = root / "liveswebench-source"
            _fake_liveswebench(
                liveswebench_root,
                repository=repository,
                base_commit=base_commit,
                hidden_test_patch=hidden_test_patch,
            )

            catalog = list_liveswebench_tasks(
                root=liveswebench_root,
                python=sys.executable,
                task_source="local",
            )
            catalog_text = json.dumps(catalog)
            self.assertEqual(catalog["task_count"], 1)
            self.assertNotIn("test_patch", catalog_text)
            self.assertNotIn("GOLD_SECRET_SENTINEL", catalog_text)

            task_file = root / "imported-tasks.json"
            receipt = import_liveswebench_tasks(
                root=liveswebench_root,
                python=sys.executable,
                selections=("demo:1",),
                output=task_file,
                blackbox_executable=blackbox_executable,
            )
            public_text = task_file.read_text(encoding="utf-8")
            grader_cache = Path(str(receipt["grader_cache"]))

            self.assertNotIn("test_patch", public_text)
            self.assertNotIn("GOLD_SECRET_SENTINEL", public_text)
            self.assertNotIn(".dependency-ready", public_text)
            self.assertIn(".dependency-ready", grader_cache.read_text(encoding="utf-8"))
            self.assertTrue(receipt["blackbox_enabled"])
            self.assertEqual(receipt["blackbox_evidence_schema_version"], 1)
            if os.name == "posix":
                self.assertEqual(
                    stat.S_IMODE(grader_cache.stat().st_mode),
                    0o600,
                )

            task = load_tasks(task_file)[0]
            self.assertIsNotNone(task.setup)
            self.assertEqual(task.verifier.infrastructure_exit_codes, (2,))
            self.assertEqual(task.metadata["task_type"], "agent")
            self.assertEqual(task.evidence_commands[0].id, "blackbox-evidence")
            self.assertIn("{run_id}", task.evidence_commands[0].command)
            grader_fingerprint = str(task.metadata["grader_fingerprint"])
            self.assertEqual(len(grader_fingerprint), 64)
            self.assertIn(
                grader_fingerprint,
                task.verifier.command,
            )

            patch = """--- a/value.txt
+++ b/value.txt
@@ -1 +1 @@
-old
+new
"""
            model = _FakeModel(
                [
                    _tool_turn("patch", "apply_patch", {"patch": patch}),
                    _tool_turn("tests", "run_tests", {}),
                    _final_turn("Implemented the change.\nTASK_STATUS: success"),
                ]
            )
            experiment = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: model,
                bcov_configuration_map={"baseline": "sys_liveswebench_baseline"},
            ).run(
                [task],
                [HarnessConfiguration(name="baseline")],
                experiment_id="liveswebench-contract",
            )
            row = json.loads((experiment / "runs.jsonl").read_text(encoding="utf-8"))
            artifacts = Path(row["artifacts"])

            self.assertTrue(row["verified_success"])
            self.assertEqual(row["setup"]["status"], "passed")
            self.assertEqual(row["grader"]["status"], "passed")
            observation = json.loads(
                (artifacts / "bcov-observation.json").read_text(encoding="utf-8")
            )
            self.assertTrue(observation["benchmark_result"]["verified_success"])
            self.assertTrue(row["latest_tests_passed"])
            self.assertTrue((artifacts / "liveswebench-visible-tests.log").is_file())
            self.assertTrue((artifacts / "liveswebench-hidden-tests.log").is_file())
            evidence = json.loads(
                (artifacts / "evidence-blackbox-evidence.txt").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(evidence["schema_version"], 1)
            self.assertEqual(evidence["run"]["run_id"], row["run_id"])
            self.assertEqual(row["evidence_commands"][0]["status"], "passed")
            self.assertTrue((artifacts / "blackbox-evidence.sqlite3").is_file())
            self.assertNotIn(
                ".dependency-ready",
                (artifacts / "patch.diff").read_text(encoding="utf-8"),
            )

            private_payload = json.loads(grader_cache.read_text(encoding="utf-8"))
            private_payload["tasks"][0]["test_patch"] += "\n# cache changed\n"
            grader_cache.write_text(
                json.dumps(private_payload),
                encoding="utf-8",
            )
            tampered_model = _FakeModel(
                [_final_turn("Implemented the change.\nTASK_STATUS: success")]
            )
            tampered_experiment = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: tampered_model,
            ).run(
                [task],
                [HarnessConfiguration(name="baseline")],
                experiment_id="liveswebench-tampered-cache",
            )
            tampered_row = json.loads(
                (tampered_experiment / "runs.jsonl").read_text(encoding="utf-8")
            )
            self.assertFalse(tampered_row["verified_success"])
            self.assertTrue(tampered_row["grader_error"])
            self.assertEqual(tampered_row["grader"]["status"], "error")

    def test_required_artifact_failure_prevents_grading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = _repository(root / "repository")
            task = BenchmarkTask(
                id="artifact-failure",
                prompt="Inspect the repository.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                verifier=CommandSpec(
                    "grader",
                    (sys.executable, "-c", "raise SystemExit(0)"),
                ),
                limits=ResourceLimits(),
            )
            model = _FakeModel([_final_turn("Done.\nTASK_STATUS: success")])

            with mock_patch(
                "benchmark.runner._capture_repository_state",
                side_effect=OSError("simulated artifact failure"),
            ):
                experiment = ExperimentRunner(
                    model_settings=ModelSettings(identifier="fake-model"),
                    results_root=root / "results",
                    model_factory=lambda _settings: model,
                ).run(
                    [task],
                    [HarnessConfiguration(name="baseline")],
                    experiment_id="artifact-failure-result",
                )
            row = json.loads((experiment / "runs.jsonl").read_text(encoding="utf-8"))

            self.assertFalse(row["verified_success"])
            self.assertFalse(row["false_success"])
            self.assertFalse(row["grader_error"])
            self.assertIsNone(row["grader"])
            self.assertEqual(row["failure_category"], "runtime_failure")
            self.assertEqual(
                row["execution_error"],
                "Required benchmark artifact capture failed.",
            )

    def test_grader_infrastructure_exit_is_not_false_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = _repository(root / "repository")
            task = BenchmarkTask(
                id="infrastructure-error",
                prompt="Inspect the repository.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                verifier=CommandSpec(
                    "strict-grader",
                    (sys.executable, "-c", "raise SystemExit(2)"),
                    infrastructure_exit_codes=(2,),
                ),
                limits=ResourceLimits(),
            )
            model = _FakeModel([_final_turn("Done.\nTASK_STATUS: success")])

            experiment = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: model,
            ).run(
                [task],
                [HarnessConfiguration(name="baseline")],
                experiment_id="infrastructure-result",
            )
            row = json.loads((experiment / "runs.jsonl").read_text(encoding="utf-8"))

            self.assertFalse(row["verified_success"])
            self.assertTrue(row["grader_error"])
            self.assertFalse(row["false_success"])
            self.assertEqual(row["failure_category"], "grader_failure")
            self.assertEqual(row["grader"]["status"], "error")

    def test_setup_that_changes_repository_state_stops_before_agent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = _repository(root / "repository")
            setup_script = (
                "from pathlib import Path; "
                "Path('unexpected-setup-file.txt').write_text('dirty')"
            )
            task = BenchmarkTask(
                id="dirty-setup",
                prompt="This agent should not run.",
                repository=repository,
                revision="HEAD",
                benchmark_version="test-v1",
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                setup=CommandSpec(
                    "setup",
                    (sys.executable, "-c", setup_script),
                ),
                verifier=CommandSpec(
                    "grader",
                    (sys.executable, "-c", "raise SystemExit(0)"),
                ),
                limits=ResourceLimits(),
            )
            model = _FakeModel([])

            experiment = ExperimentRunner(
                model_settings=ModelSettings(identifier="fake-model"),
                results_root=root / "results",
                model_factory=lambda _settings: model,
            ).run(
                [task],
                [HarnessConfiguration(name="baseline")],
                experiment_id="dirty-setup-result",
            )
            row = json.loads((experiment / "runs.jsonl").read_text(encoding="utf-8"))

            self.assertIn("setup changed", row["preparation_error"].lower())
            self.assertEqual(row["setup"]["status"], "passed")
            self.assertIsNone(row["grader"])
            self.assertFalse(row["grader_error"])
            self.assertEqual(row["failure_category"], "runtime_failure")
            self.assertEqual(model.messages, [])


def _fake_liveswebench(
    root: Path,
    *,
    repository: Path,
    base_commit: str,
    hidden_test_patch: str,
) -> None:
    (root / ".gitignore").parent.mkdir(parents=True, exist_ok=True)
    (root / ".gitignore").write_text(
        "__pycache__/\n*.pyc\n",
        encoding="utf-8",
    )
    package = root / "liveswebench"
    util = package / "util"
    harness = package / "harness"
    util.mkdir(parents=True)
    harness.mkdir()
    for path in (package / "__init__.py", util / "__init__.py", harness / "__init__.py"):
        path.write_text("", encoding="utf-8")

    setup_program = "from pathlib import Path; Path('.dependency-ready').write_text('ready')"
    install_command = f"{shlex.quote(sys.executable)} -c {shlex.quote(setup_program)}"
    test_command = f"{shlex.quote(sys.executable)} test_suite.py"
    (util / "repo.py").write_text(
        f"""from pathlib import Path

class FakeRepo:
    name = "demo"
    repo_path = Path({str(repository)!r})
    install_cmd = [{install_command!r}]
    pre_test_cmd = None
    test_cmd = {{"default": [{test_command!r}]}}
    test_regex_cmd = None

    def clone(self):
        return None

REPO = FakeRepo()

def get_repo(name):
    if name != "demo":
        raise ValueError(name)
    return REPO

def get_all_repos():
    return [REPO]
""",
        encoding="utf-8",
    )
    (util / "tasks.py").write_text(
        f"""from enum import Enum

class TaskType(Enum):
    AGENT = "agent"

class FakeTask:
    repo_name = "demo"
    task_num = 1
    base_commit = {base_commit!r}
    test_patch = {hidden_test_patch!r}
    gold_patch = "GOLD_SECRET_SENTINEL"

    def get_prompt(self, task_type):
        return "Change value.txt from old to new."

def load_tasks(task_source="huggingface"):
    return {{"demo": {{1: FakeTask()}}}}
""",
        encoding="utf-8",
    )
    (harness / "util.py").write_text(
        """from liveswebench.util.repo import get_repo

def execute_commands(*args, **kwargs):
    raise RuntimeError("strict executor was not installed")

def execute_test_command(*args, **kwargs):
    raise RuntimeError("strict executor was not installed")

def run_tests(task, out_file):
    repo = get_repo(task.repo_name)
    execute_commands(repo.test_cmd["default"], cwd=str(repo.repo_path), out_file=out_file)
""",
        encoding="utf-8",
    )
    _git(root, "init", "-q")
    _commit(root, "fake LiveSWEBench")


def _fake_blackbox(
    path: Path,
    *,
    expected_value: str | None = "new\n",
    emitted_run_id: str | None = None,
) -> Path:
    path.write_text(
        f"""#!{sys.executable}
import hashlib
import json
import sys
from pathlib import Path

arguments = sys.argv[1:]
database = Path(arguments[arguments.index("--database") + 1])
if arguments[0] == "ingest":
    version = arguments[arguments.index("--version") + 1]
    languages = [
        arguments[index + 1]
        for index, value in enumerate(arguments)
        if value == "--language"
    ]
    if languages != ["python", "javascript", "typescript"]:
        raise SystemExit(2)
    existing = database.read_text(encoding="utf-8") if database.exists() else ""
    database.write_text(existing + version + "\\n", encoding="utf-8")
    print(json.dumps({{"schema_version": 1, "version": version}}))
    raise SystemExit(0)

if arguments[0] != "evidence":
    raise SystemExit(2)
repository = Path(arguments[arguments.index("--repository") + 1])
run_id = arguments[arguments.index("--run-id") + 1]
expected_value = {expected_value!r}
if (
    expected_value is not None
    and repository.joinpath("value.txt").read_text(encoding="utf-8") != expected_value
):
    raise SystemExit(2)
if database.read_text(encoding="utf-8").splitlines() != ["baseline", "candidate"]:
    raise SystemExit(2)
emitted_run_id = {emitted_run_id!r}
document = {{
    "schema_version": 1,
    "run": {{
        "run_id": emitted_run_id if emitted_run_id is not None else run_id,
        "candidate_patch_digest": "sha256:" + "a" * 64,
    }},
    "infrastructure_failures": [],
}}
canonical = json.dumps(document, separators=(",", ":"), sort_keys=True).encode()
document["bundle_digest"] = "sha256:" + hashlib.sha256(canonical).hexdigest()
print(json.dumps(document, separators=(",", ":"), sort_keys=True))
""",
        encoding="utf-8",
    )
    path.chmod(0o700)
    return path


def _repository(root: Path) -> Path:
    root.mkdir()
    _git(root, "init", "-q")
    (root / "README.md").write_text("fixture\n", encoding="utf-8")
    _commit(root, "fixture")
    return root


def _commit(root: Path, message: str) -> str:
    _git(root, "add", "--all")
    _git(
        root,
        "-c",
        "user.name=Benchmark",
        "-c",
        "user.email=benchmark@example.invalid",
        "commit",
        "-qm",
        message,
    )
    return _git_output(root, "rev-parse", "HEAD")


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)


def _git_output(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _tool_turn(identifier: str, name: str, arguments: dict[str, object]) -> ModelTurn:
    return ModelTurn(
        message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": identifier,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments),
                    },
                }
            ],
        },
        response_model="fake-model",
        finish_reason="tool_calls",
        input_tokens=10,
        output_tokens=4,
        total_tokens=14,
    )


def _final_turn(content: str) -> ModelTurn:
    return ModelTurn(
        message={"role": "assistant", "content": content},
        response_model="fake-model",
        finish_reason="stop",
        input_tokens=8,
        output_tokens=3,
        total_tokens=11,
    )


if __name__ == "__main__":
    unittest.main()
