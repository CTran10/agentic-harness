# Local-agent benchmark MVP

This layer runs the same coding tasks through isolated harness configurations and grades the
resulting repository state outside the agent. The primary result is verified Pass@1; the agent's
own completion and success claim are separate fields.

## Task file

A task file can contain one task or a versioned `tasks` list:

```json
{
  "benchmark_version": "sample-v1",
  "tasks": [
    {
      "id": "fix-parser-edge-case",
      "prompt": "Fix the parser behavior described in the issue.",
      "repository": "/absolute/path/to/task-repository",
      "revision": "HEAD",
      "test_command": ["python", "-m", "unittest", "discover", "-s", "tests"],
      "setup": {
        "id": "dependencies",
        "command": ["python", "/private/path/setup.py", "{workspace}"],
        "timeout_seconds": 900,
        "infrastructure_exit_codes": [2]
      },
      "limits": {
        "max_model_turns": 20,
        "max_tool_calls": 60,
        "max_total_tokens": 100000,
        "max_wall_clock_seconds": 900
      },
      "verifier": {
        "id": "hidden-tests",
        "command": ["python", "/private/path/grade.py", "{workspace}"],
        "timeout_seconds": 300
      },
      "metadata": {
        "task_type": "bug_fix",
        "difficulty": "small"
      }
    }
  ]
}
```

Commands are argument arrays and never run through a shell. `{workspace}` expands to the clean
temporary Git clone; `{artifacts}` expands to the run's artifact directory. The hidden verifier
runs only after the agent stops and its command is represented by a hash in `manifest.json`.

An optional setup command runs before agent telemetry and must leave the version-controlled Git
state clean. Command specifications may reserve explicit non-zero `infrastructure_exit_codes` so a
missing tool or broken grader is recorded as an operational error instead of a rejected solution.

Each task starts from a detached clone of the requested commit. Uncommitted state in the source
checkout is deliberately excluded.
Required agent events and repository patch artifacts are captured before the external verifier. If
that capture fails, the verifier is skipped and the row records `execution_error` rather than a
success. Model patches that target ignored, untracked files are rejected because those files cannot
be represented in the captured benchmark patch.

## Run one task or a matrix

```bash
python -m benchmark run \
  --tasks /absolute/path/to/tasks.json \
  --config baseline
```

```bash
python -m benchmark run \
  --tasks /absolute/path/to/tasks.json \
  --config baseline \
  --config context_only \
  --config planning_only \
  --config verification_only \
  --config strong_prompt_only \
  --config context_plus_verification \
  --config full \
  --replicates 7 \
  --execution-order counterbalanced \
  --execution-seed 1729
```

The seven built-in profiles live in `benchmark/configurations.json`. A different declarative file
can be selected with `--configuration-file`; no source edit is needed between runs.

`--replicates` is intentionally `1` by default so a smoke test cannot accidentally become a large
model job. Formal runs should set it explicitly. `counterbalanced` is the default order: it
randomizes a base profile order per task, rotates that order between replicates, and randomizes task
order within each replicate. With seven profiles, 7 or 14 replicates forms one or two complete
position-balanced blocks. The exact assignment list and seed are written to `schedule.json`.

Prefer more independent tasks over many repeats of a small task set. Use one replicate for plumbing,
three for an exploratory matrix, and seven for an initial position-balanced study. Move to 14 only
when the seven-replicate task-clustered intervals remain too wide for the decision. Fifty replicates
is useful for a targeted noise study, not as the default seven-profile experiment. Total model runs
are `tasks x configurations x replicates`.

Benchmark mode requires the OpenAI-compatible server to return per-call token usage. A response
without usage ends that run as a runtime failure instead of recording misleading zero-token data.

## LiveSWEBench

The LiveSWEBench adapter maps autonomous `agent` tasks into this same generic contract, stores
hidden test patches in an owner-only external cache, installs task dependencies before the agent,
binds each public task to its private grader record by fingerprint, and turns LiveSWEBench's
repository-specific test selection into a deterministic external grader.
See [LIVESWEBENCH.md](LIVESWEBENCH.md) for installation, task selection, pilot, Blackbox, bcov, and
full matrix commands.

## Blackbox evidence

Blackbox reports what changed and, when traces are available, what behavior was observed. It does
not decide whether that behavior is correct, so it belongs in `evidence_commands` rather than
`verifier`. The LiveSWEBench importer generates a command with this shape:

```json
{
  "id": "blackbox-evidence",
  "command": [
    "<liveswebench-python>",
    "<local-agent>/benchmark/blackbox_runtime.py",
    "--blackbox-executable",
    "<blackbox-executable>",
    "--repository",
    "{workspace}",
    "--artifacts",
    "{artifacts}",
    "--run-id",
    "{run_id}",
    "--timeout-seconds",
    "120"
  ],
  "timeout_seconds": 125,
  "required": false
}
```

The wrapper creates a disposable clone, ingests the baseline and captured candidate as immutable
Python snapshots, and then calls `blackbox evidence HEAD..WORKTREE` with the benchmark `run_id`.
Python is explicit because Blackbox's deeper impact and Git-origin evidence are currently
Python-specific. The wrapper validates the schema, run identity, patch digest, bundle digest,
infrastructure-failure exit semantics, canonical JSON, one-megabyte limit, and path redaction before
forwarding the bundle.

Each run retains the raw bundle at
`artifacts/<run_id>/evidence-blackbox-evidence.txt`, the per-run snapshot database at
`blackbox-evidence.sqlite3`, baseline and candidate ingestion logs, and a separate evidence stderr
log. Evidence capture uses the candidate patch recorded before the hidden verifier, so verifier side
effects cannot alter the evidence Blackbox sees. Trace and replay sections remain explicitly empty
unless task-specific trace fixtures are added later.

A successful Blackbox process is not a passing task. Blackbox findings remain supporting evidence;
only the external task verifier decides correctness. This gives each benchmark row auditable
semantic context without letting static predictions become ground truth.

## bcov observability

Register exact bcov identities for the selected task budget and model artifact from a clean
local-agent commit:

```bash
python -m benchmark bcov register \
  --tasks /absolute/path/to/tasks.json \
  --bcov-executable /absolute/path/to/bcov \
  --bcov-project /absolute/path/to/local-agent \
  --output-dir /absolute/private/path/to/registration-v1 \
  --model qwen/qwen3-14b \
  --model-revision EXACT_MODEL_ARTIFACT_REVISION
```

The command writes `bcov-config-map.json` for `benchmark run` plus configuration manifests and a
registration receipt. Stable exact prompt sources live under the bcov project's private `.bcov`
state. Re-register into a new output directory when the model request or resource limits change.
Increment the prompt version only when prompt text changes. An observed run validates the sibling
receipt against the current clean commit, model request, task limits, prompts, policies, and tool
schemas before starting.

Before a task file exists, replace `--tasks` with all four explicit ceilings:
`--max-model-turns`, `--max-tool-calls`, `--max-total-tokens`, and
`--max-wall-clock-seconds`. The later task file must use the same values.

Generate privacy-safe bcov observation artifacts without starting a collector:

```bash
python -m benchmark run \
  --tasks /absolute/path/to/tasks.json \
  --config baseline \
  --model-revision EXACT_MODEL_ARTIFACT_REVISION \
  --bcov-config-map /absolute/private/path/to/registration-v1/bcov-config-map.json
```

To send the same observations to the authenticated local collector, keep the token in the
environment:

```bash
BCOV_INGEST_TOKEN='at-least-32-random-characters' \
python -m benchmark run \
  --tasks /absolute/path/to/tasks.json \
  --config baseline \
  --model-revision EXACT_MODEL_ARTIFACT_REVISION \
  --bcov-config-map /absolute/private/path/to/registration-v1/bcov-config-map.json \
  --bcov-collector-url http://127.0.0.1:7341/api/observations
```

The bcov payload contains model/tool identity, argument shapes, token counts, durations, and a small
benchmark-result record with verified/false success, termination category, and peak memory. It
never contains task prompts, tool argument values, tool results, final answers, patches, grader
commands, or grader output. `runs.jsonl` remains the authoritative full benchmark record.

## Results

```text
results/<experiment_id>/
├── manifest.json
├── schedule.json
├── runs.jsonl
├── summary.json
├── analysis.json
└── artifacts/<run_id>/
    ├── events.jsonl
    ├── final-answer.txt
    ├── patch.diff
    ├── setup.txt
    ├── working-tree-status.txt
    ├── external-verifier.txt
    ├── evidence-blackbox-evidence.txt
    ├── blackbox-evidence.sqlite3
    ├── blackbox-ingest-baseline.txt
    ├── blackbox-ingest-candidate.txt
    ├── blackbox-evidence.stderr.txt
    └── evidence-*.txt
```

`runs.jsonl` is the canonical raw data. `summary.json` contains descriptive rates, tokens, agent
timing, whole-run timing, external-command timing, phase timing, model/tool interaction counts,
memory distributions, and structured failures. `analysis.json` contains Wilson intervals, equal-
task-weighted rates, task-cluster bootstrap intervals, paired configuration effects, exact sign
tests, and Holm-adjusted comparison-family p-values. It can be regenerated without rerunning a
model:

```bash
python -m benchmark analyze results/<experiment_id>/runs.jsonl \
  --seed 1729 \
  --output results/<experiment_id>/analysis.json
```

The result manifest records SHA-256 digests for the raw and derived output files, and every run row
records the captured candidate patch digest. These receipts detect later result or patch changes;
they do not independently validate the task outcome.

`wall_clock_time` remains agent-only for compatibility. `total_run_wall_clock_time` spans workspace
preparation through observability; `external_command_wall_clock_time` sums controlled setup,
grader, and evidence commands; `phase_timings` exposes the remaining boundaries. On Apple Silicon,
the `memory` object records absolute host-used unified-memory bytes at agent start, peak, and end,
the separately analyzed peak increase over start, and total host memory. This includes the model
server and unrelated host activity, so it supports controlled same-machine comparison but is not
model-only allocation.
