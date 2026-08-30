# Findings ledger

`findings.jsonl` is the harness-owned, append-only record of phase comparisons. It is deliberately
offline: neither the benchmark runner nor the live bcov export path imports this module. The root
`compute_findings.py` script queries a complete per-run projection from bcov, computes one row per
metric, and appends all four rows under one file lock.

Run it after one balanced comparison batch has finished:

```bash
python compute_findings.py --phase 1A --arms baseline,1A \
  --bcov-executable /Users/calvin/Documents/ChatGPT/bcov/.venv/bin/bcov
```

The first arm is always the baseline and the second is the treatment. `delta` is therefore
`treatment_value - baseline_value`. The four MVP metrics are:

- `resolve_rate`: fraction of runs with bcov `verified_success=true`; higher is expected;
- `tokens_per_task`: mean total model tokens per run; lower is expected;
- `wall_clock_time`: mean agent wall-clock seconds per run; lower is expected;
- `tool_calls_per_task`: mean tool-call count per run; lower is expected.

`n` is the smaller per-arm run count, making the sample-size floor conservative if a malformed or
interrupted batch is unbalanced. Unequal counts are also written into `notes`. Formal batches should
remain balanced.

For each metric, fewer than 20 runs per arm or an exactly flat delta is `inconclusive`. A delta in
the expected direction is `tentative`; the next batch for the same phase, ordered arm pair, and
metric upgrades it to `confirmed` only when both batches have at least 20 runs per arm and the
expected direction repeats. A nonzero opposite-direction delta is `refuted`. The zero comparison
uses an absolute numerical tolerance of `1e-12`; this status is a conservative ledger rule, not a
confidence interval or significance test.

The query cursor is the newest ledger timestamp for the exact phase and ordered arm pair. Existing
rows are validated before any append, IDs are monotonic within UTC date and phase, and a repeated ID
is rejected. The ledger stores the full `git rev-parse HEAD` SHA. Commit the exact harness before
running a formal comparison so that SHA identifies the measured code rather than only its parent.

## Required bcov read contract

The harness invokes this read-only command without opening bcov's SQLite database:

```text
bcov --project <harness-root> observations query \
  --phase <phase> --arm <baseline> --arm <treatment> \
  [--after <RFC3339>] --format json
```

It must return an untruncated response shaped as follows:

```json
{
  "schema_version": 1,
  "query_complete": true,
  "runs": [
    {
      "run_id": "run_...",
      "occurred_at": "2026-08-29T23:00:00Z",
      "phase": "1A",
      "arm": "baseline",
      "verified_success": true,
      "total_tokens": 1200,
      "wall_clock_time_seconds": 42.5,
      "tool_call_count": 11
    }
  ]
}
```

Every run must carry the requested phase and one requested arm. The harness rejects partial query
results, duplicate run IDs, missing metrics, unknown row fields, and mismatched tags. It never falls
back to `results/`, guesses phase from configuration names, or reads `evidence.sqlite3` directly.

The current bcov checkout does not yet provide this command or persist explicit phase/arm tags, and
its live ingestion pseudonymizes the original run ID. Until bcov adds the contract above, the script
will fail closed before touching `findings.jsonl`. This is intentional: configuration-name inference
cannot reliably separate a reused baseline arm across phases.

Automatic batch-completion triggers, bootstrap intervals, rendered summaries, and UI are outside
this MVP.
