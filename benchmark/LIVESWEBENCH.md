# LiveSWEBench operator runbook

The adapter uses LiveSWEBench `agent` tasks as the workload and keeps the local-agent benchmark
runner as the experiment engine. LiveSWEBench supplies the issue prompt, base commit, repository
configuration, and hidden acceptance patch. The local runner supplies the seven harness variants,
fixed budgets, telemetry, patch capture, Blackbox evidence, bcov export, and aggregate metrics.

The adapter does not currently map LiveSWEBench `edit` or `autocomplete` tasks. Those task types
change the initial repository state and would be a separate experiment from the autonomous harness
ablation.

Before a measured run, put this harness under Git and commit the exact implementation and
configuration you intend to compare. `manifest.json` can only record `harness_git_commit` when
`/Users/calvin/Documents/local-agent` is a Git checkout. Review ignored files before the first
commit; `secret.txt`, editor backup files, generated results, and the private grader cache are
excluded by the supplied `.gitignore`.

## 1. Install LiveSWEBench separately

Use a dedicated checkout and virtual environment. Do not open the LiveSWEBench checkout itself to
the benchmark agent.

```bash
git clone https://github.com/LiveBench/liveswebench.git /Users/calvin/Documents/liveswebench
cd /Users/calvin/Documents/liveswebench
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Record the commit before an experiment. Re-import tasks after changing the LiveSWEBench checkout;
the private grader cache is pinned to that exact commit.

## 2. Run the host doctor

```bash
cd /Users/calvin/Documents/local-agent
python -m benchmark liveswebench doctor \
  --root /Users/calvin/Documents/liveswebench \
  --python /Users/calvin/Documents/liveswebench/.venv/bin/python
```

Review the tool paths and warnings. LiveSWEBench spans C++, Python, Node, and Java repositories, so
requirements vary by selected task. Some tests require a running Docker daemon; Python tasks may
need large environments or a GPU; FreeCodeCamp tasks require the expected Node/nvm/pnpm setup.
The command exits `2` when a selected repository is missing a known required tool, while still
printing a machine-readable receipt.

On the 2026-08-27 readiness check for upstream commit
`e9f4ac45a5a375b6143866cf4d33a56f71e13c8e`, this host had CMake 4.4.3 and Java 21 available.
`nvm` was still missing and the Docker CLI could not reach its daemon. The checkout itself also had
two untracked virtual-environment directories, `#/` and `recommended/`, so the strict doctor
stopped before issuing a complete receipt. Remove or relocate those accidental directories, then
rerun the doctor with `--repo json`. `nvm` is needed before including repositories that depend on
it; start Docker before selecting a task whose tests require it. Treat this as a snapshot and trust
a fresh doctor receipt over this paragraph.

## 3. List and select tasks

The catalog contains only task selectors, base commits, prompt receipts/previews, and operational
GPU flags. It never returns gold patches or hidden test patches.

```bash
python -m benchmark liveswebench list \
  --root /Users/calvin/Documents/liveswebench \
  --python /Users/calvin/Documents/liveswebench/.venv/bin/python \
  --task-source huggingface \
  --repo json
```

Start with one CPU task from a repository whose toolchain is already available. Use the returned
`repo_name:task_num` value as the import selector.

## 4. Import a pilot task

The import downloads the selected task metadata when needed and clones its repository into the
LiveSWEBench checkout. It writes two files:

- a public generic task file containing the prompt and external command receipts;
- an owner-only private grader cache containing only the selected hidden test patches.

The private cache must stay outside every task repository, outside model context, and out of version
control. The adapter enforces the first boundary and writes the cache with mode `0600`.
Each public verifier command contains a fingerprint of its corresponding private grader record, so
an accidentally replaced or edited cache is reported as infrastructure failure rather than scored.

```bash
mkdir -p /Users/calvin/Documents/local-agent/benchmark-data
python -m benchmark liveswebench import \
  --root /Users/calvin/Documents/liveswebench \
  --python /Users/calvin/Documents/liveswebench/.venv/bin/python \
  --task json:<task-number> \
  --output /Users/calvin/Documents/local-agent/benchmark-data/liveswebench-pilot.json \
  --max-model-turns 20 \
  --max-tool-calls 60 \
  --max-total-tokens 100000 \
  --max-wall-clock-seconds 900
```

Dependency setup is enabled by default. It runs before telemetry and must leave the versioned Git
state clean. A failed install or setup-induced source change is a preparation failure, not a failed
agent solution. Setup currently runs once per task/configuration run for isolation, so pilot on one
task before committing to a large matrix.

### Optional Blackbox evidence

The bounded Blackbox evidence bundle can be attached at import time:

```bash
python -m benchmark liveswebench import \
  --root /Users/calvin/Documents/liveswebench \
  --python /Users/calvin/Documents/liveswebench/.venv/bin/python \
  --task json:<task-number> \
  --output /Users/calvin/Documents/local-agent/benchmark-data/liveswebench-pilot.json \
  --blackbox-executable /Users/calvin/Documents/blackbox/.venv/bin/blackbox
```

For every run, the adapter creates a disposable analysis clone, ingests Python, JavaScript, and
TypeScript `baseline` and `candidate` snapshots into `blackbox-evidence.sqlite3`, and invokes
`blackbox evidence HEAD..WORKTREE` with the same `run_id` stored in `runs.jsonl`. The canonical
schema-v1 bundle is stored as
`evidence-blackbox-evidence.txt`; baseline/candidate ingestion logs and evidence stderr are retained
beside it. Dependency directories are not copied. Blackbox remains evidence, not the correctness
grader, and trace/replay evidence is absent until task-specific fixtures are supplied.

## 5. Run one baseline pilot

Load the exact model in LM Studio and enable usage reporting. The benchmark rejects model responses
without per-call token usage because zero-token rows would invalidate the efficiency comparison.

```bash
python -m benchmark run \
  --tasks /Users/calvin/Documents/local-agent/benchmark-data/liveswebench-pilot.json \
  --config baseline \
  --model qwen/qwen3-14b \
  --model-revision REPLACE_WITH_EXACT_MODEL_ARTIFACT_REVISION \
  --base-url http://127.0.0.1:1234/api/v0 \
  --experiment-id liveswebench-pilot-baseline
```

Inspect these fields before scaling up:

- `schedule.json`: the exact seed, replicate count, and execution assignment order;
- `runs.jsonl`: `preparation_error`, `execution_error`, `artifact_errors`,
  `termination_reason`, `grader_error`, `verified_success`, `false_success`, token counters,
  agent/whole-run/phase timing, provider timing/reasoning availability, absolute host memory,
  provider-process-tree memory sampling status, baseline `context_efficiency` proxies, and
  per-artifact digest/count/identity receipts;
- `artifacts/<run_id>/events.jsonl`: ordered model/tool events, including fail-open hashed resource
  exposure and clearly labeled per-tool result-token estimates;
- `artifacts/<run_id>/model-transcript.jsonl`: owner-only provider-exposed reasoning and bounded
  tool/model intermediate records;
- `artifacts/<run_id>/setup.txt` and `liveswebench-setup.log`;
- `artifacts/<run_id>/patch.diff`;
- `artifacts/<run_id>/external-verifier.txt` and `liveswebench-hidden-tests.log`;
- `summary.json`: attempted-denominator primary success plus valid-only system/context efficiency
  and sensitivity metrics.
- `analysis.json`: task-clustered primary matched-pair effects plus valid-only system/context
  efficiency and sensitivity effects.

The strict grader uses exit code `0` for acceptance, `1` for candidate rejection, and `2` for an
infrastructure failure. This is intentionally stricter than LiveSWEBench's stock log-oriented test
command, whose completion alone does not establish that tests passed.
Required agent and repository artifacts must be captured before grading; a capture failure is a
runtime failure and can never become a verified success.

## 6. Enable bcov for the pilot

Commit the exact local-agent checkout first. Registration fails closed when tracked or untracked
files are present, because a bcov configuration ID must not claim a commit that differs from the
code being executed.

Register all seven profiles against the imported task's resource limits. Use the exact model
artifact revision, quantization, context limit, temperature, and sampling settings that the run
will use:

```bash
python -m benchmark bcov register \
  --tasks /Users/calvin/Documents/local-agent/benchmark-data/liveswebench-pilot.json \
  --bcov-executable /Users/calvin/Documents/ChatGPT/bcov/.venv/bin/bcov \
  --bcov-project /Users/calvin/Documents/local-agent \
  --output-dir /Users/calvin/Documents/local-agent/.liveswebench-private/bcov-registration-v1 \
  --model qwen/qwen3-14b \
  --model-revision REPLACE_WITH_EXACT_MODEL_ARTIFACT_REVISION \
  --quantization REPLACE_WITH_EXACT_QUANTIZATION
```

The command registers the exact system prompt and imports a bcov v2 identity for every profile. It
hashes context policy, model request settings, fixed task-status instruction, and resource budgets;
it also includes the exact tool schema and clean local-agent Git commit. It writes the directly
consumable map to
`.liveswebench-private/bcov-registration-v1/bcov-config-map.json` and a private registration
receipt beside it. Reuse the same output directory only for an identical registration. Use a new
output directory when the model or budgets change, and increment `--prompt-version` only when the
registered prompt text changes. A run using this map validates the sibling receipt against the
current clean commit and all behavior-affecting settings before preparing a task.
Registration may also happen before import by replacing `--tasks` with all four explicit resource
limit options; the imported task must then use those exact limits.

Start the authenticated loopback collector with a stable secret held only in the environment:

```bash
BCOV_INGEST_TOKEN='replace-with-at-least-32-random-characters' \
/Users/calvin/Documents/ChatGPT/bcov/.venv/bin/bcov-server \
  --project /Users/calvin/Documents/local-agent \
  --no-open
```

Then repeat the one-task pilot with:

```bash
BCOV_INGEST_TOKEN='the-same-local-token' \
python -m benchmark run \
  --tasks /Users/calvin/Documents/local-agent/benchmark-data/liveswebench-pilot.json \
  --config baseline \
  --model qwen/qwen3-14b \
  --model-revision REPLACE_WITH_EXACT_MODEL_ARTIFACT_REVISION \
  --quantization REPLACE_WITH_EXACT_QUANTIZATION \
  --bcov-config-map /Users/calvin/Documents/local-agent/.liveswebench-private/bcov-registration-v1/bcov-config-map.json \
  --bcov-collector-url http://127.0.0.1:7341/api/observations \
  --experiment-id liveswebench-pilot-observed
```

Confirm the row's `observability.status` is `sent` and inspect the trace in bcov before running the
matrix. Prompts, tool argument values/results, final answers, hidden tests, and grader logs stay out
of the bcov observation envelope.

## 7. Run the ablation matrix

After one baseline task passes all operational checks, import a small balanced CPU task set and run
the same tasks across all seven configurations:

```bash
python -m benchmark run \
  --tasks /Users/calvin/Documents/local-agent/benchmark-data/liveswebench-study.json \
  --config baseline \
  --config context_only \
  --config planning_only \
  --config verification_only \
  --config strong_prompt_only \
  --config context_plus_verification \
  --config full \
  --replicates 7 \
  --execution-order counterbalanced \
  --execution-seed 1729 \
  --model qwen/qwen3-14b \
  --model-revision REPLACE_WITH_EXACT_MODEL_ARTIFACT_REVISION \
  --quantization REPLACE_WITH_EXACT_QUANTIZATION \
  --bcov-config-map /Users/calvin/Documents/local-agent/.liveswebench-private/bcov-registration-v1/bcov-config-map.json \
  --bcov-collector-url http://127.0.0.1:7341/api/observations \
  --experiment-id liveswebench-ablation-01
```

Use the same model artifact, quantization, context limit, sampling settings, task set, and resource
budgets for every profile. Keep GPU tasks in a separate stratum. Record host load and thermal state.
The runner executes sequentially and records a reproducible counterbalanced schedule, so profile
position is balanced over each complete seven-replicate block.

Use one replicate for the operational pilot, three for an exploratory matrix, and seven for the
initial measured seven-profile study. If the task-clustered intervals in `analysis.json` are still
too wide, preregister a second complete block and use 14. Do not treat 50 attempts on one task as 50
independent tasks: replicates are nested within task, and the built-in analysis resamples tasks as
the unit of generalization. Under a fixed run budget, add diverse tasks before increasing repeats.
The run count is `tasks x 7 x replicates`; calculate it before starting LM Studio.

`runs.jsonl` is the immutable raw source for analysis. `summary.json` is descriptive, while
`analysis.json` reports task-weighted rates, task-cluster bootstrap intervals, matched paired
deltas, exact task-direction sign tests, and Holm-adjusted p-values for the comparison family. The
statistics are convenient and auditable, but they do not replace a preregistered primary contrast,
task-selection rule, exclusion policy, or independent replication.

## Current integration boundaries

- LiveSWEBench is the task and hidden-test provider; it is not the experiment scheduler.
- The adapter supports autonomous `agent` tasks only.
- Blackbox's bounded schema-v1 bundle is correlated to each benchmark `run_id` and includes Python
  baseline/candidate static evidence. Mixed-language ingestion does not currently carry the clean
  Git-origin fields required by impact/evidence, and the adapter does not yet generate task-specific
  runtime traces or identical-fixture replay inputs. Those sections remain evidence gaps rather
  than inferred data.
- bcov receives privacy-bounded runtime observations and registered configuration identity. It does
  not execute the benchmark or decide correctness.
- Repeated execution and task-clustered analysis are built in. A formal study still needs
  operator-owned task selection, environment calibration, preregistration, and independent
  replication. Passing this runbook proves the plumbing, not the research conclusion.
