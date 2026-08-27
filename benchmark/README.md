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
  --config full
```

The seven built-in profiles live in `benchmark/configurations.json`. A different declarative file
can be selected with `--configuration-file`; no source edit is needed between runs.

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

Blackbox reports what changed and, when configured with snapshots and traces, what behavior was
observed. It does not decide whether that behavior is correct, so it belongs in `evidence_commands`
rather than `verifier`:

```json
{
  "id": "blackbox-changes",
  "command": [
    "blackbox",
    "changes",
    "HEAD..WORKTREE",
    "--repository",
    "{workspace}",
    "--json"
  ],
  "timeout_seconds": 60,
  "required": false
}
```

The output is stored under `artifacts/<run_id>/evidence-blackbox-changes.txt`. A task-specific
wrapper may turn an explicit Blackbox assertion into a hidden verifier, but a successful Blackbox
analysis process is not itself a passing task. Evidence commands run on an isolated copy of the
post-agent workspace captured before the hidden verifier, so verifier side effects cannot alter
the evidence Blackbox sees.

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
├── runs.jsonl
├── summary.json
└── artifacts/<run_id>/
    ├── events.jsonl
    ├── final-answer.txt
    ├── patch.diff
    ├── setup.txt
    ├── working-tree-status.txt
    ├── external-verifier.txt
    └── evidence-*.txt
```

`summary.json` includes verified success, completion, false success, tokens, timing, model/tool
interaction counts, peak-memory distribution, and structured failure counts overall and by
configuration. On Apple Silicon, peak memory is sampled as host-used unified memory; it is useful
for controlled same-machine comparisons but still includes unrelated host activity.
