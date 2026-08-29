from __future__ import annotations

import os
import platform
import re
import resource
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

MemoryReader = Callable[[], int | None]


#////////////////////
# Peak Memory
#////////////////////

@dataclass(slots=True)
class PeakMemorySampler:
    interval_seconds: float = 0.5
    reader: MemoryReader | None = None
    start_memory: int | None = None
    peak_memory: int | None = None
    end_memory: int | None = None
    total_memory: int | None = field(init=False, default=None)
    source: str = field(init=False, default="process_peak_rss")
    scope: str = field(init=False, default="benchmark_process")
    _stop: threading.Event = field(init=False, default_factory=threading.Event)
    _thread: threading.Thread | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.interval_seconds <= 0:
            raise ValueError("Memory sampling interval must be positive.")
        if self.reader is None:
            self.reader, self.source, self.total_memory = _host_memory_reader()
        else:
            self.source = "injected_memory_reader"
        self.scope = _memory_scope(self.source)

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(
            target=self._run,
            name="benchmark-memory-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 2))
        self._sample()

    def __enter__(self) -> PeakMemorySampler:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()

    def as_dict(self) -> dict[str, object]:
        increase = None
        if self.start_memory is not None and self.peak_memory is not None:
            increase = max(0, self.peak_memory - self.start_memory)
        return {
            "source": self.source,
            "scope": self.scope,
            "unit": "bytes",
            "start_bytes": self.start_memory,
            "peak_bytes": self.peak_memory,
            "end_bytes": self.end_memory,
            "peak_above_start_bytes": increase,
            "host_total_bytes": self.total_memory,
        }

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def _sample(self) -> None:
        assert self.reader is not None
        try:
            value = self.reader()
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        if value is not None and value >= 0:
            if self.start_memory is None:
                self.start_memory = value
            self.end_memory = value
            self.peak_memory = max(self.peak_memory or 0, value)


def _host_memory_reader() -> tuple[MemoryReader, str, int | None]:
    system = platform.system()
    if system == "Darwin":
        total = _darwin_total_memory()
        if total is not None:
            return (
                lambda: _darwin_used_memory(total),
                "host_used_unified_memory",
                total,
            )
    if system == "Linux" and os.path.isfile("/proc/meminfo"):
        return _linux_used_memory, "host_used_memory", _linux_total_memory()
    return _process_peak_memory, "process_peak_rss", None


def _memory_scope(source: str) -> str:
    if source.startswith("host_"):
        return "host"
    if source == "process_peak_rss":
        return "benchmark_process"
    return "injected"


def _darwin_total_memory() -> int | None:
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return int(result.stdout.strip()) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _darwin_used_memory(total: int) -> int | None:
    result = subprocess.run(
        ["vm_stat"],
        capture_output=True,
        text=True,
        timeout=2,
        check=False,
    )
    if result.returncode != 0:
        return None
    page_match = re.search(r"page size of (\d+) bytes", result.stdout)
    if page_match is None:
        return None
    page_size = int(page_match.group(1))
    counters: dict[str, int] = {}
    for line in result.stdout.splitlines():
        if ":" not in line:
            continue
        name, raw_value = line.split(":", maxsplit=1)
        normalized = raw_value.strip().rstrip(".")
        if normalized.isdigit():
            counters[name] = int(normalized)
    free_pages = counters.get("Pages free", 0) + counters.get("Pages speculative", 0)
    return max(0, total - free_pages * page_size)


def _linux_used_memory() -> int | None:
    values = _linux_memory_values()
    if "MemTotal" not in values or "MemAvailable" not in values:
        return None
    return values["MemTotal"] - values["MemAvailable"]


def _linux_total_memory() -> int | None:
    return _linux_memory_values().get("MemTotal")


def _linux_memory_values() -> dict[str, int]:
    values: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as source:
        for line in source:
            name, _, raw_value = line.partition(":")
            pieces = raw_value.strip().split()
            if pieces and pieces[0].isdigit():
                values[name] = int(pieces[0]) * 1024
    return values


def _process_peak_memory() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)
