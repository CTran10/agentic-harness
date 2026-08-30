import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from benchmark.findings import (
    BcovRun,
    FindingsError,
    append_findings,
    build_finding_records,
    compute_findings,
    parse_bcov_query,
    read_findings,
)


class FakeFindingsSource:
    def __init__(self, batches: list[list[BcovRun]]) -> None:
        self.batches = list(batches)
        self.cursors: list[datetime | None] = []

    def query_runs(
        self,
        *,
        phase: str,
        arms: tuple[str, str],
        after: datetime | None,
    ) -> list[BcovRun]:
        self.cursors.append(after)
        return self.batches.pop(0)


class FindingsTests(unittest.TestCase):
    def test_builds_one_record_per_metric_with_directional_statuses(self) -> None:
        records = build_finding_records(
            _balanced_runs(
                count=20,
                baseline_successes=10,
                treatment_successes=12,
                baseline_tokens=100,
                treatment_tokens=90,
                baseline_seconds=2.0,
                treatment_seconds=3.0,
                baseline_tools=5,
                treatment_tools=5,
            ),
            phase="1A",
            arms=("baseline", "1A"),
            timestamp=_timestamp(),
            harness_git_sha="a" * 40,
            prior_entries=[],
        )

        by_metric = {record["metric"]: record for record in records}
        self.assertEqual(
            [record["id"] for record in records],
            [
                "f_2026-08-29_1a_001",
                "f_2026-08-29_1a_002",
                "f_2026-08-29_1a_003",
                "f_2026-08-29_1a_004",
            ],
        )
        self.assertEqual(by_metric["resolve_rate"]["baseline_value"], 0.5)
        self.assertEqual(by_metric["resolve_rate"]["treatment_value"], 0.6)
        self.assertAlmostEqual(by_metric["resolve_rate"]["delta"], 0.1)
        self.assertEqual(by_metric["resolve_rate"]["status"], "tentative")
        self.assertEqual(by_metric["tokens_per_task"]["delta"], -10.0)
        self.assertEqual(by_metric["tokens_per_task"]["status"], "tentative")
        self.assertEqual(by_metric["wall_clock_time"]["delta"], 1.0)
        self.assertEqual(by_metric["wall_clock_time"]["status"], "refuted")
        self.assertEqual(by_metric["tool_calls_per_task"]["delta"], 0.0)
        self.assertEqual(by_metric["tool_calls_per_task"]["status"], "inconclusive")
        self.assertEqual(by_metric["resolve_rate"]["n"], 20)
        self.assertEqual(len(by_metric["resolve_rate"]["run_ids"]), 40)

    def test_sample_floor_overrides_the_observed_direction(self) -> None:
        records = build_finding_records(
            _balanced_runs(
                count=19,
                baseline_successes=5,
                treatment_successes=19,
                baseline_tokens=100,
                treatment_tokens=50,
            ),
            phase="1A",
            arms=("baseline", "1A"),
            timestamp=_timestamp(),
            harness_git_sha="a" * 40,
            prior_entries=[],
        )

        self.assertEqual({record["status"] for record in records}, {"inconclusive"})

    def test_second_same_direction_batch_upgrades_to_confirmed(self) -> None:
        first = build_finding_records(
            _balanced_runs(
                count=20,
                baseline_successes=10,
                treatment_successes=12,
                baseline_tokens=100,
                treatment_tokens=90,
            ),
            phase="1A",
            arms=("baseline", "1A"),
            timestamp=_timestamp(),
            harness_git_sha="a" * 40,
            prior_entries=[],
        )
        second = build_finding_records(
            _balanced_runs(
                count=20,
                baseline_successes=11,
                treatment_successes=13,
                baseline_tokens=110,
                treatment_tokens=95,
                day_offset=1,
            ),
            phase="1A",
            arms=("baseline", "1A"),
            timestamp=_timestamp() + timedelta(days=1),
            harness_git_sha="b" * 40,
            prior_entries=first,
        )

        by_metric = {record["metric"]: record for record in second}
        self.assertEqual(by_metric["resolve_rate"]["status"], "confirmed")
        self.assertEqual(by_metric["tokens_per_task"]["status"], "confirmed")

    def test_confirmation_rejects_a_reused_batch(self) -> None:
        runs = _balanced_runs(count=20, baseline_successes=10, treatment_successes=12)
        first = build_finding_records(
            runs,
            phase="1A",
            arms=("baseline", "1A"),
            timestamp=_timestamp(),
            harness_git_sha="a" * 40,
            prior_entries=[],
        )

        with self.assertRaisesRegex(FindingsError, "repeats a run_id"):
            build_finding_records(
                runs,
                phase="1A",
                arms=("baseline", "1A"),
                timestamp=_timestamp() + timedelta(days=1),
                harness_git_sha="b" * 40,
                prior_entries=first,
            )

    def test_compute_uses_latest_pair_timestamp_as_the_next_cursor(self) -> None:
        first_runs = _balanced_runs(
            count=20,
            baseline_successes=10,
            treatment_successes=12,
        )
        second_runs = _balanced_runs(
            count=20,
            baseline_successes=11,
            treatment_successes=13,
            day_offset=1,
        )
        source = FakeFindingsSource([first_runs, second_runs])

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ledger = root / "findings.jsonl"
            with patch("benchmark.findings.harness_git_sha", return_value="a" * 40):
                first = compute_findings(
                    phase="1A",
                    arms=("baseline", "1A"),
                    source=source,
                    repository=root,
                    ledger_path=ledger,
                    now=_timestamp(),
                )
                second = compute_findings(
                    phase="1A",
                    arms=("baseline", "1A"),
                    source=source,
                    repository=root,
                    ledger_path=ledger,
                    now=_timestamp() + timedelta(days=1),
                )

            stored = read_findings(ledger)

        self.assertIsNone(source.cursors[0])
        self.assertEqual(source.cursors[1], _timestamp())
        self.assertEqual(len(first), 4)
        self.assertEqual(len(second), 4)
        self.assertEqual(len(stored), 8)

    def test_bcov_query_requires_complete_exactly_tagged_runs(self) -> None:
        payload = {
            "schema_version": 1,
            "query_complete": True,
            "runs": [
                {
                    "run_id": "run_123",
                    "occurred_at": "2026-08-29T23:00:00Z",
                    "phase": "1A",
                    "arm": "baseline",
                    "verified_success": True,
                    "total_tokens": 100,
                    "wall_clock_time_seconds": 2.5,
                    "tool_call_count": 4,
                }
            ],
        }

        runs = parse_bcov_query(payload, phase="1A", arms=("baseline", "1A"))

        self.assertEqual(runs[0].run_id, "run_123")
        self.assertEqual(runs[0].wall_clock_time_seconds, 2.5)
        with self.assertRaisesRegex(FindingsError, "explicitly complete"):
            parse_bcov_query(
                {**payload, "query_complete": False},
                phase="1A",
                arms=("baseline", "1A"),
            )

    def test_append_rejects_duplicate_ids(self) -> None:
        records = build_finding_records(
            _balanced_runs(count=1, baseline_successes=0, treatment_successes=1),
            phase="1A",
            arms=("baseline", "1A"),
            timestamp=_timestamp(),
            harness_git_sha="a" * 40,
            prior_entries=[],
        )

        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "findings.jsonl"
            append_findings(ledger, records)
            with self.assertRaisesRegex(FindingsError, "IDs must be unique"):
                append_findings(ledger, records)

    def test_invalid_existing_line_stops_before_append(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "findings.jsonl"
            ledger.write_text(json.dumps({"id": "incomplete"}) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(FindingsError, "fields do not match"):
                read_findings(ledger)


def _balanced_runs(
    *,
    count: int,
    baseline_successes: int,
    treatment_successes: int,
    baseline_tokens: int = 100,
    treatment_tokens: int = 90,
    baseline_seconds: float = 2.0,
    treatment_seconds: float = 1.5,
    baseline_tools: int = 5,
    treatment_tools: int = 4,
    day_offset: int = 0,
) -> list[BcovRun]:
    occurred_at = _timestamp() + timedelta(days=day_offset)
    runs: list[BcovRun] = []
    for arm, successes, tokens, seconds, tools in (
        (
            "baseline",
            baseline_successes,
            baseline_tokens,
            baseline_seconds,
            baseline_tools,
        ),
        (
            "1A",
            treatment_successes,
            treatment_tokens,
            treatment_seconds,
            treatment_tools,
        ),
    ):
        runs.extend(
            BcovRun(
                run_id=f"run_{arm}_{index}_{day_offset}",
                occurred_at=occurred_at + timedelta(seconds=index),
                phase="1A",
                arm=arm,
                verified_success=index < successes,
                total_tokens=tokens,
                wall_clock_time_seconds=seconds,
                tool_call_count=tools,
            )
            for index in range(count)
        )
    return runs


def _timestamp() -> datetime:
    return datetime(2026, 8, 29, 23, 40, tzinfo=timezone.utc)


if __name__ == "__main__":
    unittest.main()
