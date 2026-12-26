#!/usr/bin/env python3
"""Sleduje využití RAM, CPU a GPU během lokálního benchmarku."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field


@dataclass
class ResourceSnapshot:
    elapsed_sec: float
    rss_mb: float
    cpu_percent: float
    vram_mb: float | None


@dataclass
class ResourceSummary:
    peak_rss_mb: float | None = None
    peak_cpu_percent: float | None = None
    peak_vram_mb: float | None = None
    samples: list[ResourceSnapshot] = field(default_factory=list)


class ResourceMonitor:
    def __init__(self, enabled: bool = True, interval_seconds: float = 0.5):
        self.enabled = enabled
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0
        self.summary = ResourceSummary()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()

    def start(self) -> None:
        if not self.enabled:
            return
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("Resource monitoring potřebuje balíček psutil.") from exc

        self.psutil = psutil
        self.process = psutil.Process(os.getpid())
        self._stop.clear()
        self._start_time = time.perf_counter()
        self.process.cpu_percent(interval=None)
        for child in self.process.children(recursive=True):
            child.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> ResourceSummary:
        if not self.enabled:
            return self.summary
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval_seconds * 2)
        self._sample()
        return self.summary

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def _sample(self) -> None:
        try:
            processes = [self.process, *self.process.children(recursive=True)]
        except Exception:
            processes = [self.process]

        rss = 0.0
        cpu = 0.0
        pids = []
        for proc in processes:
            try:
                pids.append(proc.pid)
                rss += proc.memory_info().rss / 1024 / 1024
                cpu += proc.cpu_percent(interval=None)
            except Exception:
                continue

        vram = query_vram_mb_for_pids(pids)
        snapshot = ResourceSnapshot(
            elapsed_sec=time.perf_counter() - self._start_time,
            rss_mb=rss,
            cpu_percent=cpu,
            vram_mb=vram,
        )
        self.summary.samples.append(snapshot)
        self.summary.peak_rss_mb = max(self.summary.peak_rss_mb or 0.0, rss)
        self.summary.peak_cpu_percent = max(self.summary.peak_cpu_percent or 0.0, cpu)
        if vram is not None:
            self.summary.peak_vram_mb = max(self.summary.peak_vram_mb or 0.0, vram)


def query_vram_mb_for_pids(pids: list[int]) -> float | None:
    if not pids:
        return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None

    pid_set = {str(pid) for pid in pids}
    total = 0.0
    found = False
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2 or parts[0] not in pid_set:
            continue
        try:
            total += float(parts[1])
            found = True
        except ValueError:
            continue
    return total if found else None
