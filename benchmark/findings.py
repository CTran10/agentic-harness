from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import stat
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, TextIO

MIN_FINDING_SAMPLE_SIZE = 20
QUERY_TIMEOUT_SECONDS = 30.0
MAX_QUERY_OUTPUT_BYTES = 16 * 1024 * 1024
FINDING_METRICS = (
    "resolve_rate",
    "tokens_per_task",
    "wall_clock_time",
    "tool_calls_per_task",
)
EXPECTED_DIRECTIONS = {
    "resolve_rate": 1,
    "tokens_per_task": -1,
    "wall_clock_time": -1,
    "tool_calls_per_task": -1,
}
FINDING_FIELDS = frozenset({
    "id",
    "timestamp",
    "phase",
    "harness_git_sha",
    "run_ids",
    "arms_compared",
    "metric",
    "baseline_value",
    "treatment_value",
    "delta",
    "n",
    "status",
    "notes",
})
FINDING_STATUSES = frozenset({"confirmed", "inconclusive", "refuted", "tentative"})
_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_GIT_SHA = re.compile(r"^[0-9a-f]{40,64}$")


class FindingsError(RuntimeError):
    """Raised when a findings batch cannot be derived without guessing."""


@dataclass(frozen=True, slots=True)
class BcovRun:
    """One complete run projection returned by bcov's read-only query contract."""

    run_id: str
    occurred_at: datetime
    phase: str
    arm: str
    verified_success: bool
    total_tokens: int
    wall_clock_time_seconds: float
    tool_call_count: int

    def __post_init__(self) -> None:
        if not self.run_id or len(self.run_id) > 512:
            raise FindingsError("bcov run_id must be 1-512 characters.")
        if self.occurred_at.tzinfo is None:
            raise FindingsError("bcov occurred_at must include a timezone.")
        _validate_tag(self.phase, field_name="bcov phase")
        _validate_tag(self.arm, field_name="bcov arm")
        if not isinstance(self.verified_success, bool):
            raise FindingsError("bcov verified_success must be a boolean.")
        _non_negative_integer(self.total_tokens, field_name="bcov total_tokens")
        _non_negative_number(
            self.wall_clock_time_seconds,
            field_name="bcov wall_clock_time_seconds",
        )
        _non_negative_integer(self.tool_call_count, field_name="bcov tool_call_count")


class FindingsSource(Protocol):
    """Read-only source boundary used by the offline ledger computation."""

    def query_runs(
        self,
        *,
        phase: str,
        arms: tuple[str, str],
        after: datetime | None,
    ) -> list[BcovRun]: ...


#////////////////////
# bcov Query
#////////////////////

@dataclass(frozen=True, slots=True)
class BcovQueryClient:
    """Invoke bcov's bounded JSON query without importing or opening its database."""

    executable: str
    project: Path
    timeout_seconds: float = QUERY_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not self.executable.strip():
            raise FindingsError("bcov executable cannot be empty.")
        if not self.project.expanduser().resolve().is_dir():
            raise FindingsError(f"bcov project does not exist: {self.project}")
        if self.timeout_seconds <= 0 or not math.isfinite(self.timeout_seconds):
            raise FindingsError("bcov query timeout must be a positive finite number.")

    def query_runs(
        self,
        *,
        phase: str,
        arms: tuple[str, str],
        after: datetime | None,
    ) -> list[BcovRun]:
        command = [
            self.executable,
            "--project",
            str(self.project.expanduser().resolve()),
            "observations",
            "query",
            "--phase",
            phase,
        ]
        for arm in arms:
            command.extend(("--arm", arm))
        if after is not None:
            command.extend(("--after", _format_timestamp(after)))
        command.extend(("--format", "json"))

        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise FindingsError(f"bcov observation query failed: {error}") from error
        if completed.returncode != 0:
            detail = completed.stderr.strip()[:500] or "no error detail"
            raise FindingsError(f"bcov observation query failed: {detail}")
        if len(completed.stdout.encode("utf-8")) > MAX_QUERY_OUTPUT_BYTES:
            raise FindingsError("bcov observation query exceeded the 16 MiB output limit.")
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise FindingsError("bcov observation query did not return valid JSON.") from error
        return parse_bcov_query(payload, phase=phase, arms=arms)


def parse_bcov_query(
    payload: object,
    *,
    phase: str,
    arms: tuple[str, str],
) -> list[BcovRun]:
    """Validate bcov's complete, per-run findings projection."""
    if not isinstance(payload, Mapping):
        raise FindingsError("bcov observation query must return a JSON object.")
    if payload.get("schema_version") != 1 or payload.get("query_complete") is not True:
        raise FindingsError(
            "bcov observation query must be schema version 1 and explicitly complete."
        )
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, list):
        raise FindingsError("bcov observation query must contain a runs array.")

    selected_arms = set(arms)
    runs: list[BcovRun] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_runs):
        if not isinstance(raw, Mapping):
            raise FindingsError(f"bcov runs[{index}] must be an object.")
        run = _parse_bcov_run(raw, index=index)
        if run.phase != phase or run.arm not in selected_arms:
            raise FindingsError(
                f"bcov runs[{index}] does not match the requested phase and arms."
            )
        if run.run_id in seen_ids:
            raise FindingsError(f"bcov returned duplicate run_id {run.run_id!r}.")
        seen_ids.add(run.run_id)
        runs.append(run)
    return sorted(runs, key=lambda item: (item.occurred_at, item.run_id))


#////////////////////
# Findings Computation
#////////////////////

def compute_findings(
    *,
    phase: str,
    arms: tuple[str, str],
    source: FindingsSource,
    repository: Path,
    ledger_path: Path,
    now: datetime | None = None,
) -> list[dict[str, object]]:
    """Query one new batch, derive four records, and append them to the ledger."""
    _validate_phase_and_arms(phase, arms)
    entries = read_findings(ledger_path)
    cursor = _latest_pair_timestamp(entries, phase=phase, arms=arms)
    runs = source.query_runs(phase=phase, arms=arms, after=cursor)
    if not runs:
        raise FindingsError("bcov returned no new runs for the requested phase and arms.")

    if now is not None and now.tzinfo is None:
        raise FindingsError("finding timestamp must include a timezone.")
    timestamp = _utc_now() if now is None else now.astimezone(timezone.utc)
    revision = harness_git_sha(repository)
    records = build_finding_records(
        runs,
        phase=phase,
        arms=arms,
        timestamp=timestamp,
        harness_git_sha=revision,
        prior_entries=entries,
    )
    append_findings(ledger_path, records)
    return records


def build_finding_records(
    runs: Sequence[BcovRun],
    *,
    phase: str,
    arms: tuple[str, str],
    timestamp: datetime,
    harness_git_sha: str,
    prior_entries: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Aggregate a complete two-arm batch into one ledger row per metric."""
    _validate_phase_and_arms(phase, arms)
    if timestamp.tzinfo is None:
        raise FindingsError("finding timestamp must include a timezone.")
    if _GIT_SHA.fullmatch(harness_git_sha) is None:
        raise FindingsError("harness_git_sha must be a full lowercase Git commit SHA.")

    baseline_arm, treatment_arm = arms
    grouped = {baseline_arm: [], treatment_arm: []}
    seen_ids: set[str] = set()
    for run in runs:
        if run.phase != phase or run.arm not in grouped:
            raise FindingsError("bcov runs do not match the requested phase and arms.")
        if run.run_id in seen_ids:
            raise FindingsError(f"duplicate run_id in findings batch: {run.run_id}")
        seen_ids.add(run.run_id)
        grouped[run.arm].append(run)
    prior_run_ids = {
        run_id
        for entry in prior_entries
        if entry.get("phase") == phase and entry.get("arms_compared") == list(arms)
        for run_id in entry.get("run_ids", [])
        if isinstance(run_id, str)
    }
    if seen_ids.intersection(prior_run_ids):
        raise FindingsError("findings batch repeats a run_id already recorded for this pair.")
    if not grouped[baseline_arm] or not grouped[treatment_arm]:
        raise FindingsError("findings require at least one run from each requested arm.")

    values = {
        baseline_arm: _arm_metrics(grouped[baseline_arm]),
        treatment_arm: _arm_metrics(grouped[treatment_arm]),
    }
    arm_counts = {
        baseline_arm: len(grouped[baseline_arm]),
        treatment_arm: len(grouped[treatment_arm]),
    }
    sample_size = min(arm_counts.values())
    notes = ""
    if len(set(arm_counts.values())) != 1:
        notes = (
            f"unequal_arm_counts:{baseline_arm}={arm_counts[baseline_arm]},"
            f"{treatment_arm}={arm_counts[treatment_arm]}"
        )

    occurred_run_ids = [
        run.run_id for run in sorted(runs, key=lambda item: (item.occurred_at, item.run_id))
    ]
    timestamp_text = _format_timestamp(timestamp)
    sequence = _next_finding_sequence(prior_entries, phase=phase, timestamp=timestamp)
    records: list[dict[str, object]] = []
    for offset, metric in enumerate(FINDING_METRICS):
        baseline_value = values[baseline_arm][metric]
        treatment_value = values[treatment_arm][metric]
        delta = treatment_value - baseline_value
        if math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=1e-12):
            delta = 0.0
        previous = _latest_metric_entry(
            prior_entries,
            phase=phase,
            arms=arms,
            metric=metric,
        )
        records.append(
            {
                "id": _finding_id(timestamp, phase, sequence + offset),
                "timestamp": timestamp_text,
                "phase": phase,
                "harness_git_sha": harness_git_sha,
                "run_ids": occurred_run_ids,
                "arms_compared": list(arms),
                "metric": metric,
                "baseline_value": baseline_value,
                "treatment_value": treatment_value,
                "delta": delta,
                "n": sample_size,
                "status": _finding_status(
                    metric,
                    delta=delta,
                    sample_size=sample_size,
                    previous=previous,
                ),
                "notes": notes,
            }
        )
    return records


def harness_git_sha(repository: Path) -> str:
    """Return the exact committed harness revision used for ledger provenance."""
    root = repository.expanduser().resolve()
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise FindingsError(f"cannot resolve harness Git revision: {error}") from error
    revision = completed.stdout.strip()
    if completed.returncode != 0 or _GIT_SHA.fullmatch(revision) is None:
        raise FindingsError("cannot resolve a full harness Git commit SHA.")
    return revision


#////////////////////
# Append-only Ledger
#////////////////////

def read_findings(path: Path) -> list[dict[str, object]]:
    """Read and validate every existing append-only ledger record."""
    source = path.expanduser()
    if not source.exists():
        return []
    if source.is_symlink() or not source.is_file():
        raise FindingsError(f"findings ledger must be a regular file: {source}")

    entries: list[dict[str, object]] = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            entries = _read_findings_stream(handle)
    except OSError as error:
        raise FindingsError(f"cannot read findings ledger: {source}") from error
    return entries


def append_findings(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    """Append a complete findings batch under one exclusive file lock."""
    if not records:
        raise FindingsError("cannot append an empty findings batch.")
    target = path.expanduser()
    if not target.parent.is_dir():
        raise FindingsError(f"findings ledger parent does not exist: {target.parent}")
    if target.is_symlink():
        raise FindingsError(f"refusing to append through a symlink: {target}")

    validated = [
        _validate_finding(dict(record), line_number=None) for record in records
    ]
    new_ids = [str(record["id"]) for record in validated]
    if len(set(new_ids)) != len(new_ids):
        raise FindingsError("findings ledger IDs must be unique.")
    encoded = "".join(
        json.dumps(record, separators=(",", ":"), ensure_ascii=True) + "\n"
        for record in validated
    )

    flags = os.O_APPEND | os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(target, flags, 0o644)
        with os.fdopen(descriptor, "a+", encoding="utf-8", closefd=True) as handle:
            metadata = os.fstat(handle.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise FindingsError("findings ledger must be a regular file.")
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.seek(0)
            existing_ids = {
                entry["id"] for entry in _read_findings_stream(handle)
            }
            if existing_ids.intersection(new_ids):
                raise FindingsError("findings ledger IDs must be unique.")
            handle.seek(0, os.SEEK_END)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError as error:
        raise FindingsError(f"cannot append findings ledger: {target}") from error


def _read_findings_stream(handle: TextIO) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise FindingsError(
                f"invalid JSON in findings ledger line {line_number}."
            ) from error
        entries.append(_validate_finding(value, line_number=line_number))
    return entries


#////////////////////
# CLI
#////////////////////

def build_parser() -> argparse.ArgumentParser:
    """Build the offline findings command parser."""
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        prog="compute_findings.py",
        description="Append one offline findings batch from complete bcov observations.",
    )
    parser.add_argument("--phase", required=True)
    parser.add_argument(
        "--arms",
        required=True,
        help="exact baseline,treatment arm pair",
    )
    parser.add_argument(
        "--bcov-executable",
        default=os.environ.get("BCOV_EXECUTABLE", "bcov"),
    )
    parser.add_argument("--bcov-project", type=Path, default=repository)
    parser.add_argument("--repository", type=Path, default=repository)
    parser.add_argument("--ledger", type=Path, default=repository / "findings.jsonl")
    parser.add_argument("--timeout", type=float, default=QUERY_TIMEOUT_SECONDS)
    return parser


def main(argv: Sequence[str] | None = None, *, stderr: TextIO = sys.stderr) -> int:
    """Run the offline ledger computation and emit a machine-readable receipt."""
    arguments = build_parser().parse_args(argv)
    try:
        arms = _parse_arms(arguments.arms)
        source = BcovQueryClient(
            executable=arguments.bcov_executable,
            project=arguments.bcov_project,
            timeout_seconds=arguments.timeout,
        )
        records = compute_findings(
            phase=arguments.phase,
            arms=arms,
            source=source,
            repository=arguments.repository,
            ledger_path=arguments.ledger,
        )
    except FindingsError as error:
        print(f"error: {error}", file=stderr)
        return 2
    print(
        json.dumps(
            {
                "appended": len(records),
                "ledger": str(arguments.ledger.expanduser().resolve()),
                "finding_ids": [record["id"] for record in records],
            },
            separators=(",", ":"),
        )
    )
    return 0


def _parse_bcov_run(value: Mapping[object, object], *, index: int) -> BcovRun:
    required = {
        "run_id",
        "occurred_at",
        "phase",
        "arm",
        "verified_success",
        "total_tokens",
        "wall_clock_time_seconds",
        "tool_call_count",
    }
    if set(value) != required:
        raise FindingsError(f"bcov runs[{index}] fields do not match the query contract.")
    verified_success = value.get("verified_success")
    total_tokens = value.get("total_tokens")
    wall_clock_time_seconds = value.get("wall_clock_time_seconds")
    tool_call_count = value.get("tool_call_count")
    if not isinstance(verified_success, bool):
        raise FindingsError(f"bcov runs[{index}].verified_success must be a boolean.")
    if isinstance(total_tokens, bool) or not isinstance(total_tokens, int):
        raise FindingsError(f"bcov runs[{index}].total_tokens must be an integer.")
    if isinstance(wall_clock_time_seconds, bool) or not isinstance(
        wall_clock_time_seconds,
        (int, float),
    ):
        raise FindingsError(
            f"bcov runs[{index}].wall_clock_time_seconds must be a number."
        )
    if isinstance(tool_call_count, bool) or not isinstance(tool_call_count, int):
        raise FindingsError(f"bcov runs[{index}].tool_call_count must be an integer.")
    return BcovRun(
        run_id=_required_string(value, "run_id", index=index),
        occurred_at=_parse_timestamp(
            _required_string(value, "occurred_at", index=index),
            field_name=f"bcov runs[{index}].occurred_at",
        ),
        phase=_required_string(value, "phase", index=index),
        arm=_required_string(value, "arm", index=index),
        verified_success=verified_success,
        total_tokens=total_tokens,
        wall_clock_time_seconds=wall_clock_time_seconds,
        tool_call_count=tool_call_count,
    )


def _arm_metrics(runs: Sequence[BcovRun]) -> dict[str, float]:
    count = len(runs)
    return {
        "resolve_rate": sum(run.verified_success for run in runs) / count,
        "tokens_per_task": sum(run.total_tokens for run in runs) / count,
        "wall_clock_time": sum(run.wall_clock_time_seconds for run in runs) / count,
        "tool_calls_per_task": sum(run.tool_call_count for run in runs) / count,
    }


def _finding_status(
    metric: str,
    *,
    delta: float,
    sample_size: int,
    previous: Mapping[str, object] | None,
) -> str:
    if sample_size < MIN_FINDING_SAMPLE_SIZE or delta == 0.0:
        return "inconclusive"
    direction = EXPECTED_DIRECTIONS[metric]
    if delta * direction < 0:
        return "refuted"
    if previous is None:
        return "tentative"
    previous_delta = _required_number(previous, "delta", noun="prior finding")
    previous_n = _required_integer(previous, "n", noun="prior finding")
    if previous_n >= MIN_FINDING_SAMPLE_SIZE and previous_delta * direction > 0:
        return "confirmed"
    return "tentative"


def _validate_finding(
    value: object,
    *,
    line_number: int | None,
) -> dict[str, object]:
    noun = "finding" if line_number is None else f"finding line {line_number}"
    if not isinstance(value, dict) or set(value) != FINDING_FIELDS:
        raise FindingsError(f"{noun} fields do not match the ledger schema.")
    _required_string(value, "id", noun=noun)
    _parse_timestamp(_required_string(value, "timestamp", noun=noun), field_name="timestamp")
    _validate_tag(_required_string(value, "phase", noun=noun), field_name="phase")
    if _GIT_SHA.fullmatch(_required_string(value, "harness_git_sha", noun=noun)) is None:
        raise FindingsError(f"{noun} harness_git_sha must be a full lowercase Git SHA.")
    run_ids = value.get("run_ids")
    arms = value.get("arms_compared")
    if not isinstance(run_ids, list) or not run_ids or any(
        not isinstance(item, str) or not item or len(item) > 512 for item in run_ids
    ):
        raise FindingsError(f"{noun} run_ids must be a non-empty string array.")
    if len(set(run_ids)) != len(run_ids):
        raise FindingsError(f"{noun} run_ids must be unique.")
    if not isinstance(arms, list) or len(arms) != 2 or any(
        not isinstance(item, str) for item in arms
    ):
        raise FindingsError(f"{noun} arms_compared must contain two strings.")
    _validate_phase_and_arms(str(value["phase"]), (str(arms[0]), str(arms[1])))
    metric = _required_string(value, "metric", noun=noun)
    if metric not in FINDING_METRICS:
        raise FindingsError(f"{noun} contains an unsupported metric.")
    for field_name in ("baseline_value", "treatment_value", "delta"):
        _required_number(value, field_name, noun=noun)
    _non_negative_integer(_required_integer(value, "n", noun=noun), field_name=f"{noun} n")
    status_value = _required_string(value, "status", noun=noun)
    if status_value not in FINDING_STATUSES:
        raise FindingsError(f"{noun} contains an unsupported status.")
    notes = value.get("notes")
    if not isinstance(notes, str):
        raise FindingsError(f"{noun} notes must be a string.")
    return value


def _latest_pair_timestamp(
    entries: Sequence[Mapping[str, object]],
    *,
    phase: str,
    arms: tuple[str, str],
) -> datetime | None:
    timestamps = [
        _parse_timestamp(str(entry["timestamp"]), field_name="finding timestamp")
        for entry in entries
        if entry.get("phase") == phase and entry.get("arms_compared") == list(arms)
    ]
    return max(timestamps) if timestamps else None


def _latest_metric_entry(
    entries: Sequence[Mapping[str, object]],
    *,
    phase: str,
    arms: tuple[str, str],
    metric: str,
) -> Mapping[str, object] | None:
    selected = [
        entry
        for entry in entries
        if entry.get("phase") == phase
        and entry.get("arms_compared") == list(arms)
        and entry.get("metric") == metric
    ]
    if not selected:
        return None
    return max(
        selected,
        key=lambda entry: _parse_timestamp(
            str(entry["timestamp"]),
            field_name="finding timestamp",
        ),
    )


def _next_finding_sequence(
    entries: Sequence[Mapping[str, object]],
    *,
    phase: str,
    timestamp: datetime,
) -> int:
    prefix = f"f_{timestamp.astimezone(timezone.utc).date().isoformat()}_{_phase_id(phase)}_"
    sequences = [
        int(value.removeprefix(prefix))
        for entry in entries
        if isinstance((value := entry.get("id")), str)
        and value.startswith(prefix)
        and value.removeprefix(prefix).isdigit()
    ]
    return max(sequences, default=0) + 1


def _finding_id(timestamp: datetime, phase: str, sequence: int) -> str:
    date = timestamp.astimezone(timezone.utc).date().isoformat()
    return f"f_{date}_{_phase_id(phase)}_{sequence:03d}"


def _phase_id(phase: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", phase.lower()).strip("_")


def _parse_arms(value: str) -> tuple[str, str]:
    arms = tuple(item.strip() for item in value.split(","))
    if len(arms) != 2:
        raise FindingsError("--arms requires exactly baseline,treatment.")
    selected = (arms[0], arms[1])
    _validate_phase_and_arms("phase", selected)
    return selected


def _validate_phase_and_arms(phase: str, arms: tuple[str, str]) -> None:
    _validate_tag(phase, field_name="phase")
    if len(arms) != 2 or arms[0] == arms[1]:
        raise FindingsError("findings require two distinct ordered arms.")
    for arm in arms:
        _validate_tag(arm, field_name="arm")


def _validate_tag(value: str, *, field_name: str) -> None:
    if not isinstance(value, str) or _TAG.fullmatch(value) is None:
        raise FindingsError(f"{field_name} must be a short categorical identifier.")


def _parse_timestamp(value: str, *, field_name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise FindingsError(f"{field_name} must be an RFC 3339 timestamp.") from error
    if parsed.tzinfo is None:
        raise FindingsError(f"{field_name} must include a timezone.")
    return parsed.astimezone(timezone.utc)


def _format_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise FindingsError("timestamp must include a timezone.")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _required_string(
    value: Mapping[object, object],
    field_name: str,
    *,
    index: int | None = None,
    noun: str | None = None,
) -> str:
    item = value.get(field_name)
    if not isinstance(item, str) or not item:
        owner = noun or f"bcov runs[{index}]"
        raise FindingsError(f"{owner}.{field_name} must be a non-empty string.")
    return item


def _required_number(
    value: Mapping[str, object],
    field_name: str,
    *,
    noun: str,
) -> float:
    item = value.get(field_name)
    if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
        raise FindingsError(f"{noun} {field_name} must be a finite number.")
    return float(item)


def _required_integer(
    value: Mapping[str, object],
    field_name: str,
    *,
    noun: str,
) -> int:
    item = value.get(field_name)
    if isinstance(item, bool) or not isinstance(item, int):
        raise FindingsError(f"{noun} {field_name} must be an integer.")
    return item


def _non_negative_integer(value: object, *, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise FindingsError(f"{field_name} must be a non-negative integer.")


def _non_negative_number(value: object, *, field_name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value < 0
        or not math.isfinite(float(value))
    ):
        raise FindingsError(f"{field_name} must be a non-negative finite number.")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)
