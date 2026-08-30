import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch as mock_patch

import harness as harness_module
from benchmark.config import load_configurations
from harness import (
    FINAL_ANSWER_BYTE_LIMIT,
    FINAL_ANSWER_TRUNCATION_MARKER,
    MINIMAL_SYSTEM_PROMPT,
    TRANSCRIPT_TEXT_LIMIT,
    AgentRunner,
    AgentTelemetry,
    HarnessConfiguration,
    ResourceLimits,
)
from model import ModelTurn
from tools.editing import apply_patch
from tools.filesystem import read_file, search_code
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


class RaisingModel:
    model = "fake-model"

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.requests = 0

    def complete(self, *_args, **_kwargs) -> ModelTurn:
        self.requests += 1
        raise self.error


def final_turn(
    content: str,
    *,
    tokens: int = 3,
    response_model: str = "fake-model",
) -> ModelTurn:
    return ModelTurn(
        message={"role": "assistant", "content": content},
        response_model=response_model,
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
        response_model="fake-model",
        finish_reason="tool_calls",
        input_tokens=4,
        output_tokens=2,
        total_tokens=6,
    )


class HarnessTests(unittest.TestCase):
    def test_filesystem_tools_include_cpp_and_bound_large_reads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "solver.cpp").write_text(
                "int target_symbol = 1;\n",
                encoding="utf-8",
            )
            (root / "large.txt").write_text("x" * 100_001, encoding="utf-8")
            (root / "exact.txt").write_text("x" * 100_000, encoding="utf-8")

            self.assertIn("solver.cpp:1", search_code(root, "target_symbol"))
            truncated = read_file(root, "large.txt")
            marker = "\n[File truncated at 100,000 characters.]"
            self.assertEqual(len(truncated.removesuffix(marker)), 100_000)
            self.assertTrue(truncated.endswith(marker))
            self.assertEqual(len(read_file(root, "exact.txt")), 100_000)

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

    def test_tool_events_capture_minimal_resource_exposure(self) -> None:
        model = FakeModel(
            [
                tool_turn("read", "read_file", {"path": "src/value.py"}),
                final_turn("Inspected the file.\nTASK_STATUS: incomplete"),
            ]
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "src" / "value.py"
            source.parent.mkdir()
            source.write_text("answer = 42\n", encoding="utf-8")
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
            ).run(
                "Inspect the value.",
                project_root=root,
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        event = next(
            item for item in result.telemetry.events if item["type"] == "tool_call"
        )
        exposure = event["resource_exposure"]
        self.assertEqual(exposure["status"], "recorded")
        self.assertEqual(
            exposure["path_sha256s"],
            [hashlib.sha256(b"src/value.py").hexdigest()],
        )
        self.assertEqual(exposure["region_sha256"], event["result_sha256"])
        self.assertEqual(exposure["estimated_tokens"], 4)
        self.assertEqual(
            exposure["token_estimation_method"],
            "ceil_characters_divided_by_3",
        )
        self.assertNotIn("src/value.py", json.dumps(event))

    def test_search_exposure_hashes_the_files_actually_returned(self) -> None:
        model = FakeModel(
            [
                tool_turn("search", "search_code", {"query": "target_symbol"}),
                final_turn("Located the symbol.\nTASK_STATUS: incomplete"),
            ]
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "src" / "value.py"
            source.parent.mkdir()
            source.write_text("target_symbol = 42\n", encoding="utf-8")
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
            ).run(
                "Locate the target symbol.",
                project_root=root,
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        event = next(
            item for item in result.telemetry.events if item["type"] == "tool_call"
        )
        self.assertEqual(
            event["resource_exposure"]["path_sha256s"],
            [hashlib.sha256(b"src/value.py").hexdigest()],
        )
        self.assertNotIn("src/value.py", json.dumps(event))

    def test_resource_exposure_hashes_apply_patch_file_markers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            exposure = harness_module._resource_exposure(
                tool_name="apply_patch",
                arguments={
                    "patch": (
                        "*** Begin Patch\n"
                        "*** Update File: src/value.py\n"
                        "*** End Patch"
                    )
                },
                result="Done!",
                result_digest="a" * 64,
                project_root=Path(temporary),
            )

        self.assertEqual(
            exposure["path_sha256s"],
            [hashlib.sha256(b"src/value.py").hexdigest()],
        )

    def test_resource_exposure_failure_cannot_change_the_trajectory(self) -> None:
        model = FakeModel(
            [
                tool_turn("read", "read_file", {"path": "value.py"}),
                final_turn("Inspected the file.\nTASK_STATUS: incomplete"),
            ]
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "value.py").write_text("answer = 42\n", encoding="utf-8")
            with mock_patch(
                "harness._resource_exposure",
                side_effect=RuntimeError("telemetry failed"),
            ):
                result = AgentRunner(
                    model,
                    HarnessConfiguration(name="baseline"),
                    ResourceLimits(),
                ).run(
                    "Inspect the value.",
                    project_root=root,
                    test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                )

        event = next(
            item for item in result.telemetry.events if item["type"] == "tool_call"
        )
        self.assertEqual(
            event["resource_exposure"],
            {"schema_version": 1, "status": "error"},
        )
        self.assertTrue(result.agent_completed)
        self.assertIn("answer = 42", model.requests[1]["messages"][-1]["content"])
        self.assertFalse(result.claimed_success)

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
            response_model="fake-model",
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
            response_model="fake-model",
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
            response_model="fake-model",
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

    def test_provider_reported_context_overflow_is_a_contract_error(self) -> None:
        model = FakeModel([final_turn("done", tokens=9_000)])

        with tempfile.TemporaryDirectory() as temporary:
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
                context_limit=8_192,
            ).run(
                "Inspect the project.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        self.assertEqual(result.termination_reason, "context_contract_error")
        self.assertLess(model.requests[0]["max_output_tokens"], 8_192)

    def test_exhausted_context_budget_stops_before_provider_call(self) -> None:
        model = FakeModel([])

        with tempfile.TemporaryDirectory() as temporary:
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
                context_limit=1,
            ).run(
                "Inspect the project.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        self.assertEqual(result.termination_reason, "context_budget")
        self.assertEqual(model.requests, [])

    def test_provider_exception_keeps_structured_error_code(self) -> None:
        authentication_type = type("AuthenticationError", (RuntimeError,), {})
        rate_limit_type = type("APIStatusError", (RuntimeError,), {})
        rate_limit_error = rate_limit_type("too many requests")
        rate_limit_error.status_code = 429
        cases = (
            (authentication_type("unauthorized"), "authentication"),
            (rate_limit_error, "rate_limit"),
        )

        for provider_error, expected_code in cases:
            with self.subTest(expected_code=expected_code):
                model = RaisingModel(provider_error)
                with tempfile.TemporaryDirectory() as temporary:
                    result = AgentRunner(
                        model,
                        HarnessConfiguration(name="baseline"),
                        ResourceLimits(),
                    ).run(
                        "Inspect the project.",
                        project_root=Path(temporary),
                        test_command=(sys.executable, "-c", "raise SystemExit(0)"),
                    )

                self.assertEqual(result.termination_reason, "provider_error")
                self.assertEqual(
                    result.telemetry.events[0]["error_code"],
                    expected_code,
                )
                self.assertEqual(model.requests, 1)

    def test_provider_classification_does_not_use_error_message_substrings(self) -> None:
        model = RaisingModel(ValueError("bad request: reconnect is disabled"))

        with tempfile.TemporaryDirectory() as temporary:
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
            ).run(
                "Inspect the project.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        self.assertEqual(result.telemetry.events[0]["error_code"], "provider_failure")

    def test_measured_turn_rejects_a_model_switch_after_preflight(self) -> None:
        model = FakeModel(
            [
                final_turn(
                    "Wrong model output.\nTASK_STATUS: success",
                    response_model="different-model",
                )
            ]
        )

        with tempfile.TemporaryDirectory() as temporary:
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
            ).run(
                "Inspect the project.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        self.assertEqual(result.termination_reason, "provider_error")
        self.assertFalse(result.agent_completed)
        self.assertEqual(result.telemetry.total_tokens, 0)
        self.assertEqual(result.telemetry.events[0]["total_tokens"], 4)
        self.assertEqual(result.telemetry.events[0]["error_code"], "model_identity")
        self.assertEqual(result.transcript[0]["identity_contract_error"], True)

    def test_partial_provider_metrics_are_not_promoted_as_complete(self) -> None:
        telemetry = AgentTelemetry(
            model_turns=2,
            reasoning_output_tokens=3,
            reasoning_token_observations=1,
            provider_metric_totals={"generation_time_seconds": 1.5},
            provider_metric_observations={"generation_time_seconds": 1},
        )

        payload = telemetry.as_dict()

        self.assertIsNone(payload["reasoning_output_tokens"])
        self.assertEqual(payload["observed_reasoning_output_tokens"], 3)
        self.assertFalse(payload["reasoning_token_coverage"]["complete"])
        generation = payload["provider_metrics"]["generation_time_seconds"]
        self.assertFalse(generation["complete"])
        self.assertEqual(generation["expected_count"], 2)

    def test_provider_metric_overflow_is_not_serialized_as_infinity(self) -> None:
        first = replace(
            tool_turn("list", "list_directory", {}),
            provider_metrics={"generation_time_seconds": 1e308},
        )
        second = replace(
            final_turn("Done.\nTASK_STATUS: success"),
            provider_metrics={"generation_time_seconds": 1e308},
        )
        model = FakeModel([first, second])

        with tempfile.TemporaryDirectory() as temporary:
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
            ).run(
                "Inspect the project.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        generation = result.telemetry.as_dict()["provider_metrics"][
            "generation_time_seconds"
        ]
        self.assertTrue(math.isfinite(generation["total"]))
        self.assertEqual(generation["count"], 1)
        self.assertFalse(generation["complete"])

    def test_transcript_and_final_answer_capture_bound_oversized_text(self) -> None:
        raw_answer = (
            "x" * (TRANSCRIPT_TEXT_LIMIT + 100)
            + "\nTASK_STATUS: success"
        )
        model = FakeModel([final_turn(raw_answer)])

        with tempfile.TemporaryDirectory() as temporary:
            result = AgentRunner(
                model,
                HarnessConfiguration(name="baseline"),
                ResourceLimits(),
            ).run(
                "Inspect the project.",
                project_root=Path(temporary),
                test_command=(sys.executable, "-c", "raise SystemExit(0)"),
            )

        transcript_text = result.transcript[0]["assistant_content"]
        self.assertEqual(len(transcript_text["text"]), TRANSCRIPT_TEXT_LIMIT)
        self.assertEqual(transcript_text["characters"], len(raw_answer))
        self.assertEqual(
            transcript_text["sha256"],
            hashlib.sha256(raw_answer.encode("utf-8")).hexdigest(),
        )
        self.assertTrue(transcript_text["truncated"])
        self.assertLessEqual(
            len(result.final_answer.encode("utf-8")),
            FINAL_ANSWER_BYTE_LIMIT,
        )
        self.assertIn(FINAL_ANSWER_TRUNCATION_MARKER, result.final_answer)
        self.assertEqual(
            result.final_answer_receipt["original_sha256"],
            hashlib.sha256(raw_answer.encode("utf-8")).hexdigest(),
        )
        self.assertTrue(result.final_answer_receipt["truncated"])
        self.assertTrue(result.claimed_success)


if __name__ == "__main__":
    unittest.main()
