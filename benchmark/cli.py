from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from benchmark.analysis import analyze_results
from benchmark.bcov_registration import (
    register_configurations,
    resolve_clean_code_revision,
    shared_resource_limits,
    validate_registration_receipt,
)
from benchmark.config import (
    DEFAULT_CONFIGURATION_FILE,
    DEFAULT_MODEL_API_VERSION,
    DEFAULT_MODEL_PROVIDER,
    ModelSettings,
    load_configurations,
)
from benchmark.integrations import BcovExporter, load_bcov_configuration_map
from benchmark.liveswebench import (
    doctor_liveswebench,
    import_liveswebench_tasks,
    list_liveswebench_tasks,
)
from benchmark.runner import ExperimentRunner
from benchmark.summary import aggregate_results, read_runs
from benchmark.tasks import load_tasks
from harness import ResourceLimits

#////////////////////
# CLI
#////////////////////

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark",
        description="Run controlled local-agent benchmark experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run a controlled task/configuration matrix")
    run.add_argument("--tasks", type=Path, required=True)
    run.add_argument(
        "--configuration-file",
        type=Path,
        default=DEFAULT_CONFIGURATION_FILE,
    )
    run.add_argument(
        "--config",
        action="append",
        dest="configurations",
        help="configuration name; repeat for a matrix (default: baseline)",
    )
    run.add_argument("--provider", default=DEFAULT_MODEL_PROVIDER)
    run.add_argument("--api-version", default=DEFAULT_MODEL_API_VERSION)
    run.add_argument("--model", default="qwen/qwen3-14b")
    run.add_argument("--model-revision")
    run.add_argument("--base-url", default="http://127.0.0.1:1234/api/v0")
    run.add_argument("--quantization")
    run.add_argument("--context-limit", type=int)
    run.add_argument(
        "--model-runtime-pid",
        type=int,
        help=(
            "optional LM Studio listener/runtime PID for process-tree RSS sampling; "
            "the loopback listener is auto-detected when possible"
        ),
    )
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument(
        "--sampling-settings",
        default="{}",
        help="additional JSON object passed to chat completions",
    )
    run.add_argument("--results-dir", type=Path, default=Path("results"))
    run.add_argument("--experiment-id")
    run.add_argument(
        "--replicates",
        type=int,
        default=1,
        help="attempts per task/configuration pair (1-100; formal runs should set this)",
    )
    run.add_argument(
        "--execution-order",
        choices=("fixed", "randomized", "counterbalanced"),
        default="counterbalanced",
        help="run ordering policy (default: counterbalanced)",
    )
    run.add_argument(
        "--execution-seed",
        type=int,
        default=0,
        help="seed for scheduling and deterministic statistical resampling",
    )
    run.add_argument("--confidence-level", type=float, default=0.95)
    run.add_argument("--bootstrap-samples", type=int, default=5_000)
    run.add_argument(
        "--bcov-config-map",
        type=Path,
        help="JSON mapping from harness configuration names to registered bcov IDs",
    )
    run.add_argument(
        "--bcov-collector-url",
        help="optional loopback bcov /api/observations endpoint",
    )
    run.add_argument(
        "--bcov-token-env",
        default="BCOV_INGEST_TOKEN",
        help="environment variable containing the collector token",
    )

    summarize = commands.add_parser("summarize", help="rebuild summary metrics")
    summarize.add_argument("runs", type=Path)
    summarize.add_argument("--output", type=Path)

    analyze = commands.add_parser(
        "analyze",
        help="derive task-clustered intervals and paired comparisons from runs.jsonl",
    )
    analyze.add_argument("runs", type=Path)
    analyze.add_argument(
        "--config",
        action="append",
        dest="configurations",
        help="configuration order; repeat to define the comparison family",
    )
    analyze.add_argument("--confidence-level", type=float, default=0.95)
    analyze.add_argument("--bootstrap-samples", type=int, default=5_000)
    analyze.add_argument("--seed", type=int, default=0)
    analyze.add_argument("--output", type=Path)

    bcov = commands.add_parser(
        "bcov",
        help="register exact local-agent identities with bcov",
    )
    bcov_commands = bcov.add_subparsers(dest="bcov_command", required=True)
    register = bcov_commands.add_parser(
        "register",
        help="register selected harness profiles and write the run-time ID map",
    )
    register.add_argument(
        "--tasks",
        type=Path,
        help="task file supplying one shared limit profile",
    )
    register.add_argument("--bcov-executable", type=Path, required=True)
    register.add_argument("--bcov-project", type=Path, required=True)
    register.add_argument("--output-dir", type=Path, required=True)
    register.add_argument(
        "--configuration-file",
        type=Path,
        default=DEFAULT_CONFIGURATION_FILE,
    )
    register.add_argument(
        "--config",
        action="append",
        dest="configurations",
        help="configuration name; repeat to register a subset (default: all)",
    )
    register.add_argument("--provider", default=DEFAULT_MODEL_PROVIDER)
    register.add_argument(
        "--api-version",
        default=DEFAULT_MODEL_API_VERSION,
    )
    register.add_argument("--model", default="qwen/qwen3-14b")
    register.add_argument("--model-revision", required=True)
    register.add_argument("--base-url", default="http://127.0.0.1:1234/api/v0")
    register.add_argument("--quantization")
    register.add_argument("--context-limit", type=int)
    register.add_argument("--temperature", type=float, default=0.0)
    register.add_argument(
        "--sampling-settings",
        default="{}",
        help="same additional JSON object that will be passed to benchmark run",
    )
    register.add_argument("--prompt-version", type=int, default=1)
    register.add_argument("--timeout", type=float, default=30.0)
    register.add_argument("--max-model-turns", type=int)
    register.add_argument("--max-tool-calls", type=int)
    register.add_argument("--max-total-tokens", type=int)
    register.add_argument("--max-wall-clock-seconds", type=float)

    liveswebench = commands.add_parser(
        "liveswebench",
        help="prepare and inspect LiveSWEBench agent tasks",
    )
    liveswebench_commands = liveswebench.add_subparsers(
        dest="liveswebench_command",
        required=True,
    )

    doctor = liveswebench_commands.add_parser(
        "doctor",
        help="check the LiveSWEBench checkout and host tools",
    )
    doctor.add_argument("--root", type=Path, required=True)
    doctor.add_argument("--python", type=Path, required=True)
    doctor.add_argument("--repo", action="append", dest="repositories")
    doctor.add_argument("--timeout", type=float, default=60.0)

    catalog = liveswebench_commands.add_parser(
        "list",
        help="list sanitized agent-task selectors without exposing hidden tests",
    )
    catalog.add_argument("--root", type=Path, required=True)
    catalog.add_argument("--python", type=Path, required=True)
    catalog.add_argument(
        "--task-source",
        choices=("local", "huggingface"),
        default="huggingface",
    )
    catalog.add_argument("--repo", action="append", dest="repositories")
    catalog.add_argument("--timeout", type=float, default=600.0)

    import_tasks = liveswebench_commands.add_parser(
        "import",
        help="map selected agent tasks into the generic benchmark contract",
    )
    import_tasks.add_argument("--root", type=Path, required=True)
    import_tasks.add_argument("--python", type=Path, required=True)
    import_tasks.add_argument(
        "--task",
        action="append",
        dest="tasks",
        required=True,
        help="repository:task_number; repeat to build a task set",
    )
    import_tasks.add_argument(
        "--task-source",
        choices=("local", "huggingface"),
        default="huggingface",
    )
    import_tasks.add_argument("--output", type=Path, required=True)
    import_tasks.add_argument("--grader-cache", type=Path)
    import_tasks.add_argument(
        "--no-install",
        action="store_true",
        help="omit repository dependency setup (not recommended for formal runs)",
    )
    import_tasks.add_argument("--setup-timeout", type=float, default=1800.0)
    import_tasks.add_argument("--grader-timeout", type=float, default=1800.0)
    import_tasks.add_argument("--import-timeout", type=float, default=1800.0)
    import_tasks.add_argument(
        "--blackbox-executable",
        type=Path,
        help="attach a schema-v1 Blackbox evidence bundle to every imported task",
    )
    import_tasks.add_argument(
        "--blackbox-timeout",
        type=float,
        default=120.0,
        help="total seconds for Blackbox cloning, snapshot ingestion, and evidence capture",
    )
    import_tasks.add_argument("--max-model-turns", type=int, default=20)
    import_tasks.add_argument("--max-tool-calls", type=int, default=60)
    import_tasks.add_argument("--max-total-tokens", type=int, default=100_000)
    import_tasks.add_argument("--max-wall-clock-seconds", type=float, default=900.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "summarize":
        summary = aggregate_results(read_runs(arguments.runs))
        payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        if arguments.output is None:
            print(payload, end="")
        else:
            arguments.output.write_text(payload, encoding="utf-8")
        return 0

    if arguments.command == "analyze":
        try:
            rows = read_runs(arguments.runs)
            configuration_order = _analysis_configuration_order(
                arguments.runs,
                rows,
                explicit=arguments.configurations,
            )
            analysis = analyze_results(
                rows,
                configuration_order=configuration_order,
                confidence_level=arguments.confidence_level,
                bootstrap_samples=arguments.bootstrap_samples,
                seed=arguments.seed,
            )
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        payload = json.dumps(analysis, indent=2, sort_keys=True) + "\n"
        if arguments.output is None:
            print(payload, end="")
        else:
            arguments.output.write_text(payload, encoding="utf-8")
        return 0

    if arguments.command == "liveswebench":
        try:
            if arguments.liveswebench_command == "doctor":
                receipt = doctor_liveswebench(
                    root=arguments.root,
                    python=arguments.python,
                    repositories=arguments.repositories or (),
                    timeout_seconds=arguments.timeout,
                )
            elif arguments.liveswebench_command == "list":
                receipt = list_liveswebench_tasks(
                    root=arguments.root,
                    python=arguments.python,
                    task_source=arguments.task_source,
                    repositories=arguments.repositories or (),
                    timeout_seconds=arguments.timeout,
                )
            else:
                receipt = import_liveswebench_tasks(
                    root=arguments.root,
                    python=arguments.python,
                    selections=arguments.tasks,
                    output=arguments.output,
                    grader_cache=arguments.grader_cache,
                    task_source=arguments.task_source,
                    limits=ResourceLimits(
                        max_model_turns=arguments.max_model_turns,
                        max_tool_calls=arguments.max_tool_calls,
                        max_total_tokens=arguments.max_total_tokens,
                        max_wall_clock_seconds=arguments.max_wall_clock_seconds,
                    ),
                    include_setup=not arguments.no_install,
                    setup_timeout_seconds=arguments.setup_timeout,
                    grader_timeout_seconds=arguments.grader_timeout,
                    import_timeout_seconds=arguments.import_timeout,
                    blackbox_executable=arguments.blackbox_executable,
                    blackbox_timeout_seconds=arguments.blackbox_timeout,
                )
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(receipt, indent=2, sort_keys=True))
        if (
            arguments.liveswebench_command == "doctor"
            and receipt.get("status") == "error"
        ):
            return 2
        return 0

    if arguments.command == "bcov":
        try:
            sampling_settings = _sampling_settings(arguments.sampling_settings)
            all_configurations = load_configurations(arguments.configuration_file)
            requested_names = arguments.configurations or list(all_configurations)
            unknown = [name for name in requested_names if name not in all_configurations]
            if unknown:
                raise ValueError(f"Unknown harness configurations: {', '.join(unknown)}")
            configurations = [all_configurations[name] for name in requested_names]
            limits = _registration_limits(arguments)
            model_settings = ModelSettings(
                identifier=arguments.model,
                revision=arguments.model_revision,
                provider=arguments.provider,
                api_version=arguments.api_version,
                base_url=arguments.base_url,
                quantization=arguments.quantization,
                context_limit=arguments.context_limit,
                temperature=arguments.temperature,
                sampling_settings=sampling_settings,
            )
            repository_root = Path(__file__).resolve().parents[1]
            receipt = register_configurations(
                bcov_executable=arguments.bcov_executable,
                bcov_project=arguments.bcov_project,
                output_directory=arguments.output_dir,
                configurations=configurations,
                limits=limits,
                model_settings=model_settings,
                code_revision=resolve_clean_code_revision(repository_root),
                prompt_version=arguments.prompt_version,
                timeout_seconds=arguments.timeout,
            )
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0

    try:
        sampling_settings = _sampling_settings(arguments.sampling_settings)
        all_configurations = load_configurations(arguments.configuration_file)
        requested_names = arguments.configurations or ["baseline"]
        unknown = [name for name in requested_names if name not in all_configurations]
        if unknown:
            raise ValueError(f"Unknown harness configurations: {', '.join(unknown)}")
        configurations = [all_configurations[name] for name in requested_names]
        tasks = load_tasks(arguments.tasks)
        model_settings = ModelSettings(
            identifier=arguments.model,
            revision=arguments.model_revision,
            provider=arguments.provider,
            api_version=arguments.api_version,
            base_url=arguments.base_url,
            quantization=arguments.quantization,
            context_limit=arguments.context_limit,
            temperature=arguments.temperature,
            sampling_settings=sampling_settings,
        )

        bcov_configuration_map = (
            load_bcov_configuration_map(arguments.bcov_config_map)
            if arguments.bcov_config_map is not None
            else {}
        )
        if arguments.bcov_config_map is not None:
            repository_root = Path(__file__).resolve().parents[1]
            code_revision = resolve_clean_code_revision(repository_root)
            receipt_path = (
                arguments.bcov_config_map.expanduser()
                .resolve()
                .with_name("registration-receipt.json")
            )
            validate_registration_receipt(
                receipt_path,
                configuration_map=bcov_configuration_map,
                configurations=configurations,
                limits=shared_resource_limits(tasks),
                model_settings=model_settings,
                code_revision=code_revision,
            )
        bcov_exporter = None
        if arguments.bcov_collector_url is not None:
            if not bcov_configuration_map:
                raise ValueError("--bcov-collector-url requires --bcov-config-map")
            token = os.environ.get(arguments.bcov_token_env)
            if token is None:
                raise ValueError(
                    f"bcov collector token is missing from {arguments.bcov_token_env}"
                )
            bcov_exporter = BcovExporter(arguments.bcov_collector_url, token)

        experiment_root = ExperimentRunner(
            model_settings=model_settings,
            results_root=arguments.results_dir,
            bcov_configuration_map=bcov_configuration_map,
            bcov_exporter=bcov_exporter,
            model_runtime_pid=arguments.model_runtime_pid,
        ).run(
            tasks,
            configurations,
            experiment_id=arguments.experiment_id,
            replicates=arguments.replicates,
            execution_order=arguments.execution_order,
            execution_seed=arguments.execution_seed,
            confidence_level=arguments.confidence_level,
            bootstrap_samples=arguments.bootstrap_samples,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(f"Benchmark results: {experiment_root}")
    return 0


def _sampling_settings(value: str) -> dict[str, object]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError(  # noqa: TRY004 - argparse reports command input as a value error.
            "sampling settings must be a JSON object"
        )
    return parsed


def _analysis_configuration_order(
    runs_path: Path,
    rows: list[dict[str, object]],
    *,
    explicit: list[str] | None,
) -> list[str]:
    if explicit:
        return explicit

    manifest_path = runs_path.expanduser().resolve().with_name("manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        manifest = None
    if isinstance(manifest, dict) and isinstance(manifest.get("configurations"), list):
        names = [
            item.get("name")
            for item in manifest["configurations"]
            if isinstance(item, dict)
        ]
        if names and all(isinstance(name, str) and name for name in names):
            return names

    return list(
        dict.fromkeys(
            str(row["configuration"])
            for row in rows
            if isinstance(row.get("configuration"), str)
        )
    )


def _registration_limits(arguments: argparse.Namespace) -> ResourceLimits:
    explicit = {
        "max_model_turns": arguments.max_model_turns,
        "max_tool_calls": arguments.max_tool_calls,
        "max_total_tokens": arguments.max_total_tokens,
        "max_wall_clock_seconds": arguments.max_wall_clock_seconds,
    }
    provided = {name: value for name, value in explicit.items() if value is not None}
    if arguments.tasks is not None:
        if provided:
            raise ValueError("--tasks cannot be combined with explicit registration limits")
        return shared_resource_limits(load_tasks(arguments.tasks))
    if len(provided) != len(explicit):
        raise ValueError(
            "bcov registration requires --tasks or all four explicit resource limits"
        )
    return ResourceLimits(
        max_model_turns=arguments.max_model_turns,
        max_tool_calls=arguments.max_tool_calls,
        max_total_tokens=arguments.max_total_tokens,
        max_wall_clock_seconds=arguments.max_wall_clock_seconds,
    )
