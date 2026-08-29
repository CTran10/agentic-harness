from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from benchmark.tasks import BenchmarkTask
from harness import HarnessConfiguration

ExecutionOrder = Literal["fixed", "randomized", "counterbalanced"]
_MAX_REPLICATES = 100


#////////////////////
# Execution Schedule
#////////////////////

@dataclass(frozen=True, slots=True)
class RunAssignment:
    task: BenchmarkTask
    configuration: HarnessConfiguration
    replicate: int
    sequence: int
    configuration_position: int

    def as_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "task_id": self.task.id,
            "configuration": self.configuration.name,
            "replicate": self.replicate,
            "configuration_position": self.configuration_position,
        }


def build_execution_schedule(
    tasks: Sequence[BenchmarkTask],
    configurations: Sequence[HarnessConfiguration],
    *,
    replicates: int = 1,
    order: ExecutionOrder = "counterbalanced",
    seed: int = 0,
) -> list[RunAssignment]:
    _validate_inputs(tasks, configurations, replicates=replicates, order=order, seed=seed)

    random_source = random.Random(seed)
    if order == "fixed":
        pending = _fixed_assignments(tasks, configurations, replicates=replicates)
    elif order == "randomized":
        pending = _fixed_assignments(tasks, configurations, replicates=replicates)
        random_source.shuffle(pending)
        pending = _assign_relative_positions(pending)
    else:
        pending = _counterbalanced_assignments(
            tasks,
            configurations,
            replicates=replicates,
            random_source=random_source,
        )

    return [
        RunAssignment(
            task=task,
            configuration=configuration,
            replicate=replicate,
            sequence=sequence,
            configuration_position=position,
        )
        for sequence, (task, configuration, replicate, position) in enumerate(
            pending,
            start=1,
        )
    ]


def _fixed_assignments(
    tasks: Sequence[BenchmarkTask],
    configurations: Sequence[HarnessConfiguration],
    *,
    replicates: int,
) -> list[tuple[BenchmarkTask, HarnessConfiguration, int, int]]:
    return [
        (task, configuration, replicate, position)
        for replicate in range(1, replicates + 1)
        for task in tasks
        for position, configuration in enumerate(configurations, start=1)
    ]


def _counterbalanced_assignments(
    tasks: Sequence[BenchmarkTask],
    configurations: Sequence[HarnessConfiguration],
    *,
    replicates: int,
    random_source: random.Random,
) -> list[tuple[BenchmarkTask, HarnessConfiguration, int, int]]:
    base_orders: dict[str, list[HarnessConfiguration]] = {}
    for task in tasks:
        base_order = list(configurations)
        random_source.shuffle(base_order)
        base_orders[task.id] = base_order

    assignments: list[tuple[BenchmarkTask, HarnessConfiguration, int, int]] = []
    for replicate in range(1, replicates + 1):
        task_order = list(tasks)
        random_source.shuffle(task_order)
        rotation = (replicate - 1) % len(configurations)

        for task in task_order:
            base_order = base_orders[task.id]
            configuration_order = base_order[rotation:] + base_order[:rotation]
            assignments.extend(
                (task, configuration, replicate, position)
                for position, configuration in enumerate(configuration_order, start=1)
            )
    return assignments


def _assign_relative_positions(
    assignments: list[tuple[BenchmarkTask, HarnessConfiguration, int, int]],
) -> list[tuple[BenchmarkTask, HarnessConfiguration, int, int]]:
    positions: dict[tuple[str, int], int] = {}
    positioned: list[tuple[BenchmarkTask, HarnessConfiguration, int, int]] = []
    for task, configuration, replicate, _position in assignments:
        key = (task.id, replicate)
        position = positions.get(key, 0) + 1
        positions[key] = position
        positioned.append((task, configuration, replicate, position))
    return positioned


#////////////////////
# Schedule Validation
#////////////////////

def _validate_inputs(
    tasks: Sequence[BenchmarkTask],
    configurations: Sequence[HarnessConfiguration],
    *,
    replicates: int,
    order: str,
    seed: int,
) -> None:
    if not tasks:
        raise ValueError("Execution schedule requires at least one task.")
    if not configurations:
        raise ValueError("Execution schedule requires at least one configuration.")
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, int)
        or not 1 <= replicates <= _MAX_REPLICATES
    ):
        raise ValueError(f"replicates must be between 1 and {_MAX_REPLICATES}.")
    if order not in {"fixed", "randomized", "counterbalanced"}:
        raise ValueError(f"Unknown execution order: {order!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    task_ids = [task.id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Execution schedule task IDs must be unique.")
    configuration_names = [configuration.name for configuration in configurations]
    if len(configuration_names) != len(set(configuration_names)):
        raise ValueError("Execution schedule configuration names must be unique.")
