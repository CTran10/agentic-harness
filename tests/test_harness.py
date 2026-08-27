import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from benchmark.config import load_configurations
from harness import (
    MINIMAL_SYSTEM_PROMPT,
    AgentRunner,
    HarnessConfiguration,
    ResourceLimits,
)
from model import ModelTurn
from tools.editing import apply_patch
from tools.testing import run_tests


class FakeModel:
    model = "fake-model"

    def __init__(self, turns: list[ModelTurn]) -> None:
        self.turns = list(turns)
        self.requests: list[dict[str, Any]] = []

    def complete(
        self,
        messages,
        *,
        tools=None,
        timeout=None,
        max_output_tokens=None,
    ) -> ModelTurn:
        self.requests.append(
            {
                "messages": messages,
                "tools": tools,
                "timeout": timeout,
                "max_output_tokens": max_output_tokens,
            }
        )
        return self.turns.pop(0)


def final_turn(content: str, *, tokens: int = 3) -> ModelTurn:
    return ModelTurn(
        message={"role": "assistant", "content": content},
        response_model="fake-response-model",
        finish_reason="stop",
        input_tokens=tokens,
        output_tokens=1,
        total_tokens=tokens + 1,
    )


def tool_turn(call_id: str, name: str, arguments: dict[str, object]) -> ModelTurn:
    return ModelTurn(
        message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments),
                    },
                }
            ],
        },
        response_model="fake-response-model",
        finish_reason="tool_calls",
        input_tokens=4,
        output_tokens=2,
        total_tokens=6,
    )


class HarnessTests(unittest.TestCase):
    def test_apply_patch_rejects_ignored_untracked_files(self) -> None:
        patch = """diff --git a/ignored.txt b/ignored.txt
new file mode 100644
--- /dev/null
+++ b/ignored.txt
@@ -0,0 +1 @@
+benchmark bypass
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
            subprocess.run(["git", "add", ".gitignore"], cwd=root, check=True)

            result = apply_patch(root, patch)

            self.assertIn("ignored untracked file", result)
            self.assertFalse((root / "ignored.txt").exists())

    @unittest.skipUnless(os.name == "posix", "process groups require POSIX")
    def test_timed_out_tests_terminate_descendant_processes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            started = root / "child-started"
            completed = root / "child-completed"
            child = (
                "import time; from pathlib import Path; "
                f"Path({str(started)!r}).write_text('started'); "
                "time.sleep(2); "
                f"Path({str(completed)!r}).write_text('completed')"
            )
            parent = (
                "import subprocess, sys, time; "
                f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
                "time.sleep(10)"
            )

            result = run_tests(
                root,
                (sys.executable, "-c", parent),
                timeout_seconds=1,
            )
            time.sleep(1.25)

            self.assertIn("Tests timed out", result)
            self.assertTrue(started.is_file())
            self.assertFalse(completed.exists())

    def test_required_configurations_are_independent(self) -> None:
        configurations = load_configurations()

        self.assertEqual(
            set(configurations),
            {
                "baseline",
                "context_only",
                "planning_only",
                "verification_only",
                "strong_prompt_only",
                "context_plus_verification",
                "full",
            },
        )
        self.assertFalse(any(configurations["baseline"].as_dict()[name] for name in (
            "context_engineering",
            "planning",
            "verification",
            "strong_prompt",
        )))
        self.assertTrue(configurations["full"].context_engineering)
        self.assertTrue(configurations["full"].planning)
        self.assertTrue(configurations["full"].verification)
        self.assertTrue(configurations["full"].strong_prompt)

    def test_baseline_keeps_minimal_prompt_and_tool_set(self) -> None:
        model = FakeModel([final_turn("Done.\nTASK_STATUS: success")])

        with tempfile.TemporaryDirectory() as temporary:
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
            ).run(
                "Make the requested change.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        request = model.requests[0]
        messages = request["messages"]
        tools = request["tools"]
        self.assertEqual(messages[0]["content"], MINIMAL_SYSTEM_PROMPT)
        self.assertNotIn("update_plan", {tool["function"]["name"] for tool in tools})
        self.assertTrue(result.agent_completed)
        self.assertTrue(result.claimed_success)
        self.assertEqual(result.telemetry.total_tokens, 4)

    def test_planning_adds_only_explicit_plan_state_and_tool(self) -> None:
        model = FakeModel([final_turn("Blocked.\nTASK_STATUS: incomplete")])

        with tempfile.TemporaryDirectory() as temporary:
            AgentRunner(
                model,
                HarnessConfiguration(name="planning", planning=True),
                ResourceLimits(),
            ).run(
                "Inspect the parser.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        request = model.requests[0]
        messages = request["messages"]
        tool_names = {tool["function"]["name"] for tool in request["tools"]}
        self.assertIn("update_plan", tool_names)
        self.assertIn("Explicit planning state", messages[1]["content"])
        self.assertIn("Maintain concise explicit task state", messages[0]["content"])
        self.assertNotIn("Verification is required", messages[0]["content"])

    def test_context_policy_omits_only_stale_tool_results(self) -> None:
        model = FakeModel(
            [
                tool_turn("call-a", "read_file", {"path": "a.txt"}),
                tool_turn("call-b", "read_file", {"path": "b.txt"}),
                final_turn("Done.\nTASK_STATUS: success"),
            ]
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "a.txt").write_text("old-tool-result", encoding="utf-8")
            (root / "b.txt").write_text("recent-tool-result", encoding="utf-8")
            AgentRunner(
                model,
                HarnessConfiguration(
                    name="context",
                    context_engineering=True,
                    recent_tool_results=1,
                    max_tool_result_chars=500,
                ),
                ResourceLimits(),
            ).run(
                "Read both files.",
                project_root=root,
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        third_messages = model.requests[2]["messages"]
        tool_results = [
            message["content"]
            for message in third_messages
            if message.get("role") == "tool"
        ]
        self.assertEqual(tool_results[0], "[Earlier tool result omitted by context policy.]")
        self.assertIn("recent-tool-result", tool_results[1])

    def test_verification_gate_requires_tests_and_diff_before_success(self) -> None:
        verification_tools = ModelTurn(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tests",
                        "type": "function",
                        "function": {"name": "run_tests", "arguments": "{}"},
                    },
                    {
                        "id": "diff",
                        "type": "function",
                        "function": {"name": "git_diff", "arguments": "{}"},
                    },
                ],
            },
            response_model="fake-response-model",
            finish_reason="tool_calls",
            input_tokens=5,
            output_tokens=2,
            total_tokens=7,
        )
        model = FakeModel(
            [
                final_turn("Done.\nTASK_STATUS: success"),
                verification_tools,
                final_turn("Verified.\nTASK_STATUS: success"),
            ]
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            result = AgentRunner(
                model,
                HarnessConfiguration(name="verification", verification=True),
                ResourceLimits(),
            ).run(
                "Verify this repository.",
                project_root=root,
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        second_request_messages = model.requests[1]["messages"]
        self.assertTrue(
            any(
                "Verification is required" in str(message.get("content"))
                for message in second_request_messages
            )
        )
        self.assertTrue(result.agent_completed)
        self.assertTrue(result.latest_tests_passed)
        self.assertTrue(result.final_diff_inspected)
        self.assertEqual(result.telemetry.model_turns, 3)
        self.assertEqual(result.telemetry.tool_calls, 2)

    def test_repository_edits_invalidate_prior_verification(self) -> None:
        verification_tools = ModelTurn(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tests",
                        "type": "function",
                        "function": {"name": "run_tests", "arguments": "{}"},
                    },
                    {
                        "id": "diff",
                        "type": "function",
                        "function": {"name": "git_diff", "arguments": "{}"},
                    },
                ],
            },
            response_model="fake-response-model",
            finish_reason="tool_calls",
            input_tokens=5,
            output_tokens=2,
            total_tokens=7,
        )
        patch = """diff --git a/value.txt b/value.txt
--- a/value.txt
+++ b/value.txt
@@ -1 +1 @@
-old
+new
"""
        model = FakeModel(
            [
                verification_tools,
                tool_turn("edit", "apply_patch", {"patch": patch}),
                final_turn("Done.\nTASK_STATUS: success"),
                verification_tools,
                final_turn("Reverified.\nTASK_STATUS: success"),
            ]
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / "value.txt").write_text("old\n", encoding="utf-8")
            subprocess.run(["git", "add", "value.txt"], cwd=root, check=True)
            result = AgentRunner(
                model,
                HarnessConfiguration(name="verification", verification=True),
                ResourceLimits(),
            ).run(
                "Change the value.",
                project_root=root,
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        fourth_request_messages = model.requests[3]["messages"]
        self.assertTrue(
            any(
                "Verification is required" in str(message.get("content"))
                for message in fourth_request_messages
            )
        )
        self.assertTrue(result.claimed_success)
        self.assertTrue(result.latest_tests_passed)
        self.assertTrue(result.final_diff_inspected)
        self.assertEqual(result.telemetry.model_turns, 5)

    def test_tool_budget_stops_between_calls_in_one_model_turn(self) -> None:
        two_calls = ModelTurn(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "list_directory", "arguments": "{}"},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "list_directory", "arguments": "{}"},
                    },
                ],
            },
            response_model="fake-response-model",
            finish_reason="tool_calls",
            input_tokens=3,
            output_tokens=2,
            total_tokens=5,
        )
        model = FakeModel([two_calls])

        with tempfile.TemporaryDirectory() as temporary:
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(max_tool_calls=1),
            ).run(
                "List files.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        self.assertEqual(result.termination_reason, "tool_budget")
        self.assertEqual(result.telemetry.tool_calls, 1)


if __name__ == "__main__":
    unittest.main()
