"""Summarize GPU phase ranges and CUDA kernels from a zipped PyTorch trace.

Stream the trace twice so even large Chrome JSON files are never loaded into
RAM. A kernel is assigned to the narrowest GPU annotation on its own stream.
Kernel times are summed execution durations, not end-to-end latency: kernels
on separate SPLIT streams may overlap.
"""

from __future__ import annotations

import json
import re
import zipfile
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

EVENT_HEADER = re.compile(
    rb'"ph": "X", "cat": "([^"]*)", "name": "(.*)", '
    rb'"pid": ([^,]+), "tid": ([^,]+),$'
)
EVENT_TIME = re.compile(rb'"ts": ([0-9.]+), "dur": ([0-9.]+)')


def _iter_events(stream):
    pending = None
    for line in stream:
        if pending is None:
            match = EVENT_HEADER.search(line)
            if match is not None:
                pending = match.groups()
            continue
        match = EVENT_TIME.search(line)
        if match is None:
            continue
        category, name, pid, tid = pending
        pending = None
        yield {
            "cat": category.decode(),
            "name": json.loads(b'"' + name + b'"'),
            "pid": json.loads(pid),
            "tid": json.loads(tid),
            "ts": float(match.group(1)),
            "dur": float(match.group(2)),
        }


def _phase_segments(ranges):
    """Map a stream timeline to its most specific active GPU phase."""
    edges = []
    for index, (start, end, name, instance) in enumerate(ranges):
        if end > start:
            edges.append((start, 1, index))
            edges.append((end, -1, index))
    edges.sort(key=lambda edge: (edge[0], edge[1]))
    active = set()
    segments = []
    previous = None
    for timestamp, action, index in edges:
        if previous is not None and timestamp > previous and active:
            chosen = min(active, key=lambda item: ranges[item][1] - ranges[item][0])
            segments.append((previous, timestamp, ranges[chosen][2], ranges[chosen][3]))
        if action < 0:
            active.remove(index)
        else:
            active.add(index)
        previous = timestamp
    return [segment[0] for segment in segments], segments


def summarize_member(archive: zipfile.ZipFile, member: str) -> dict:
    host_ranges = defaultdict(list)
    gpu_ranges = defaultdict(list)
    with archive.open(member) as source:
        for event in _iter_events(source):
            name = event["name"]
            if not name.startswith("bass."):
                continue
            if event["cat"] == "user_annotation":
                host_ranges[name].append((event["ts"], event["dur"]))
            elif event["cat"] == "gpu_user_annotation":
                gpu_ranges[name].append(
                    (event["ts"], event["dur"], event["pid"], event["tid"])
                )
    if ("_pad_" in member or "_split_" in member) and not gpu_ranges:
        raise RuntimeError(f"No GPU phase annotations found in {member}")
    for ranges in host_ranges.values():
        ranges.sort()
    stream_ranges = defaultdict(list)
    for name, ranges in gpu_ranges.items():
        ranges.sort()
        if name.startswith(("bass.ar.", "bass.round.", "bass.batch.", "bass.split.")):
            for instance, (start, duration, pid, tid) in enumerate(ranges):
                stream_ranges[(pid, tid)].append(
                    (start, start + duration, name, instance)
                )

    stream_segments = {
        stream: _phase_segments(ranges)
        for stream, ranges in stream_ranges.items()
    }
    round_stream_ranges = defaultdict(list)
    for name, ranges in gpu_ranges.items():
        if name.startswith("bass.speculative_round."):
            for instance, (start, duration, pid, tid) in enumerate(ranges):
                round_stream_ranges[(pid, tid)].append(
                    (start, start + duration, name, instance)
                )
    round_segments = {
        stream: _phase_segments(ranges)
        for stream, ranges in round_stream_ranges.items()
    }
    kernel_us = defaultdict(float)
    first_kernel_us = defaultdict(float)
    kernel_count = defaultdict(int)
    total_kernel_us = 0.0
    total_kernel_count = 0
    with archive.open(member) as source:
        for event in _iter_events(source):
            if event["cat"] != "kernel":
                continue
            total_kernel_us += event["dur"]
            total_kernel_count += 1
            starts, segments = stream_segments.get((event["pid"], event["tid"]), ([], []))
            midpoint = event["ts"] + event["dur"] / 2
            index = bisect_right(starts, midpoint) - 1
            name, instance = (
                (segments[index][2], segments[index][3])
                if index >= 0 and midpoint < segments[index][1]
                else ("unattributed", None)
            )
            kernel_us[name] += event["dur"]
            if instance == 0:
                first_kernel_us[name] += event["dur"]
            kernel_count[name] += 1
            round_starts, round_ranges = round_segments.get((event["pid"], event["tid"]), ([], []))
            round_index = bisect_right(round_starts, midpoint) - 1
            if round_index >= 0 and midpoint < round_ranges[round_index][1]:
                round_name = round_ranges[round_index][2]
                kernel_us[round_name] += event["dur"]
                kernel_count[round_name] += 1
    if total_kernel_count == 0:
        raise RuntimeError(f"No CUDA kernel events found in {member}")

    names = sorted(set(host_ranges) | set(gpu_ranges) | set(kernel_us))
    return {
        "trace": member,
        "total_kernel_execution_ms": total_kernel_us / 1000,
        "total_kernel_count": total_kernel_count,
        "phases": {
            name: {
                "host_scope_ms": sum(duration for _, duration in host_ranges[name]) / 1000,
                "gpu_stream_interval_ms": sum(duration for _, duration, _, _ in gpu_ranges[name]) / 1000,
                "kernel_execution_ms": kernel_us[name] / 1000,
                "kernel_count": kernel_count[name],
                "instances": len(gpu_ranges[name]),
                "host_instances": len(host_ranges[name]),
                **(
                    {
                        "first_host_scope_ms": host_ranges[name][0][1] / 1000,
                    }
                    if name.startswith("bass.round.") and host_ranges[name]
                    else {}
                ),
                **(
                    {
                        "first_gpu_stream_interval_ms": gpu_ranges[name][0][1] / 1000,
                        "first_kernel_execution_ms": first_kernel_us[name] / 1000,
                        "later_kernel_execution_ms": (
                            kernel_us[name] - first_kernel_us[name]
                        ) / 1000,
                    }
                    if name.startswith("bass.round.") and gpu_ranges[name]
                    else {}
                ),
            }
            for name in names
        },
    }


def summarize_archive(archive_path: Path, output_path: Path) -> dict:
    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".json")]
        configurations = []
        for member in members:
            print(f"GPU PHASE PARSE START {member}", flush=True)
            configurations.append(summarize_member(archive, member))
            print(f"GPU PHASE PARSE COMPLETE {member}", flush=True)
    result = {
        "source_archive": str(archive_path),
        "units": "milliseconds",
        "interpretation": (
            "host_scope_ms includes CPU launch and synchronization wait; "
            "gpu_stream_interval_ms is the GPU annotation span, including stream idle gaps; "
            "kernel_execution_ms sums CUDA kernel durations assigned to the narrowest "
            "same-stream phase. Concurrent SPLIT stream durations can overlap. "
            "Whole speculative-round kernel totals are counted separately from inner "
            "phase attribution. First/later kernel fields split each inner round phase "
            "by its first GPU instance. SPLIT row-stream kernels are reported in their "
            "nested bass.split.* phases. "
            "Nested phase rows must not be added together."
        ),
        "configurations": configurations,
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    for configuration in configurations:
        print(f"GPU PHASE SUMMARY {configuration['trace']}", flush=True)
        if not configuration["phases"]:
            print(
                f"GPU KERNEL TOTAL {configuration['total_kernel_execution_ms']:.3f} ms "
                f"count={configuration['total_kernel_count']}",
                flush=True,
            )
        for name, values in configuration["phases"].items():
            if name.startswith("bass.speculative_round"):
                continue  # This enclosing range overlaps every round phase.
            print(
                f"GPU PHASE {name} host={values['host_scope_ms']:.3f} ms "
                f"stream={values['gpu_stream_interval_ms']:.3f} ms "
                f"kernels={values['kernel_execution_ms']:.3f} ms "
                f"count={values['kernel_count']}"
                + (
                    f" first_kernels={values['first_kernel_execution_ms']:.3f} ms"
                    f" later_kernels={values['later_kernel_execution_ms']:.3f} ms"
                    if "first_kernel_execution_ms" in values else ""
                ),
                flush=True,
            )
    print(f"GPU PHASE RESULTS {output_path}", flush=True)
    return result
