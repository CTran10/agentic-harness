from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from benchmark.integrations import build_bcov_observation
from harness import AgentRunResult, AgentTelemetry

BCOV_SOURCE_ROOT = os.environ.get("BCOV_SOURCE_ROOT")


@unittest.skipUnless(
    BCOV_SOURCE_ROOT,
    "set BCOV_SOURCE_ROOT to run the cross-repository bcov ingestion test",
)
class BcovIntegrationTests(unittest.TestCase):
    def test_failed_tool_call_is_accepted_by_current_bcov_ingestion(self) -> None:
        bcov_source = Path(BCOV_SOURCE_ROOT or "") / "src"
        sys.path.insert(0, str(bcov_source))
        self.addCleanup(sys.path.remove, str(bcov_source))

        from bcov.configurations import ConfigurationIdentity, PromptRevision
        from bcov.evidence_store import EvidenceStore
        from bcov.live_ingestion import ingest_observation
        from bcov.storage import BcovStore

        timestamp = datetime(2026, 8, 29, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as directory:
            store = BcovStore(Path(directory))
            evidence = EvidenceStore(store.evidence_path)
            evidence.initialize()
            prompt = PromptRevision.from_text(
                id="local-agent-integration:v1",
                text="integration prompt",
                created_at=timestamp,
                component="system",
                version=1,
            )
            evidence.record_prompt_revision(prompt)
            configuration = ConfigurationIdentity(
                name="local-agent integration",
                provider="lm-studio",
                api_version="lm-studio-openai-chat-completions-v0",
                model="local",
                model_revision="integration",
                prompt_hash=prompt.prompt_hash,
                prompt_revision_ids=(prompt.id,),
                tool_schema_hash="integration-tools-v1",
                policy_hash="integration-policy-v1",
                code_revision="integration-code-v1",
                fingerprint_version=2,
            )
            evidence.record_configuration(configuration, created_at=timestamp)

            telemetry = AgentTelemetry(
                input_tokens=5,
                output_tokens=2,
                total_tokens=7,
                model_turns=1,
                tool_calls=1,
                wall_clock_time=1.5,
                events=[
                    {
                        "type": "model_turn",
                        "sequence": 1,
                        "status": "completed",
                        "duration_seconds": 1.0,
                        "input_tokens": 5,
                        "output_tokens": 2,
                        "requested_model": "local",
                        "response_model": "local-v1",
                        "finish_reason": "tool_calls",
                    },
                    {
                        "type": "tool_call",
                        "sequence": 1,
                        "name": "apply_patch",
                        "status": "error",
                        "duration_seconds": 0.1,
                        "argument_shape": {"patch": "string"},
                        "parent_model_sequence": 1,
                        "error_class": "ToolExecutionError",
                    },
                ],
            )
            result = AgentRunResult(
                agent_completed=True,
                claimed_success=False,
                final_answer="private tool result",
                termination_reason="completed",
                error=None,
                latest_tests_passed=False,
                final_diff_inspected=False,
                telemetry=telemetry,
            )
            observation = build_bcov_observation(
                run_id="local-agent-failed-tool",
                configuration_id=configuration.id,
                occurred_at=timestamp.isoformat().replace("+00:00", "Z"),
                agent_result=result,
                verified_success=False,
                false_success=False,
                provider="lm-studio",
                api_version="lm-studio-openai-chat-completions-v0",
            )

            receipt = ingest_observation(store, observation)
            with evidence.read_connection() as connection:
                tool_status = connection.execute(
                    "SELECT status FROM tool_events"
                ).fetchone()[0]
            database_bytes = evidence.path.read_bytes()

        self.assertEqual(receipt.status, "created")
        self.assertEqual(tool_status, "failure")
        self.assertNotIn(b"private tool result", database_bytes)


if __name__ == "__main__":
    unittest.main()
