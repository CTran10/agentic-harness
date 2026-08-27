from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from benchmark.config import (
    DEFAULT_CONFIGURATION_FILE,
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

    run = commands.add_parser("run", help="run one task or task set sequentially")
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
    run.add_argument("--model", default="qwen/qwen3-14b")
    run.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    run.add_argument("--quantization")
    run.add_argument("--context-limit", type=int)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument(
        "--sampling-settings",
        default="{}",
        help="additional JSON object passed to chat completions",
    )
    run.add_argument("--results-dir", type=Path, default=Path("results"))
    run.add_argument("--experiment-id")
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
    import_tasks.add_argument("--blackbox-executable", type=Path)
    import_tasks.add_argument("--blackbox-timeout", type=float, default=120.0)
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

    try:
        sampling_settings = json.loads(arguments.sampling_settings)
        if not isinstance(sampling_settings, dict):
            raise ValueError("sampling settings must be a JSON object")
        all_configurations = load_configurations(arguments.configuration_file)
        requested_names = arguments.configurations or ["baseline"]
        unknown = [name for name in requested_names if name not in all_configurations]
        if unknown:
            raise ValueError(f"Unknown harness configurations: {', '.join(unknown)}")
        configurations = [all_configurations[name] for name in requested_names]
        tasks = load_tasks(arguments.tasks)
        model_settings = ModelSettings(
            identifier=arguments.model,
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
        ).run(
            tasks,
            configurations,
            experiment_id=arguments.experiment_id,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(f"Benchmark results: {experiment_root}")
    return 0
