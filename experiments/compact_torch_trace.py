"""Stream PyTorch Chrome traces into summaries and RAM-friendly timelines.

The PyTorch profiler writes pretty-printed JSON with one complete-duration
event header followed by its timestamp/duration line. This utility parses that
format directly from the Kaggle ZIP without materializing the source trace.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


EVENT_HEADER = re.compile(
    rb'"ph": "X", "cat": "([^"]*)", "name": "(.*)", '
    rb'"pid": ([^,]+), "tid": ([^,]+),$'
)
EVENT_TIME = re.compile(rb'"ts": ([0-9.]+), "dur": ([0-9.]+),')
GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}


def _decode_json_string(value: bytes) -> str:
    return json.loads(b'"' + value + b'"')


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
            "ph": "X",
            "cat": category.decode(),
            "name": _decode_json_string(name),
            "pid": json.loads(pid),
            "tid": json.loads(tid),
            "ts": float(match.group(1)),
            "dur": float(match.group(2)),
        }


def _keep_event(event, cpu_min_us: float, runtime_min_us: float) -> bool:
    category = event["cat"]
    if category in GPU_CATEGORIES:
        return True
    if category == "cpu_op":
        return event["dur"] >= cpu_min_us
    if category == "cuda_runtime":
        return event["dur"] >= runtime_min_us
    return False


def _kernel_group(name: str) -> str:
    lowered = name.lower()
    if any(value in lowered for value in ("fmha", "flash", "scaled_dot_product", "attention")):
        return "attention/SDPA kernel"
    if any(value in lowered for value in ("gemm", "cublas", "cutlass")):
        return "GEMM/matmul kernel"
    if "elementwise" in lowered:
        return "elementwise kernel"
    if any(value in lowered for value in ("reduce", "scan", "select")):
        return "reduce/scan/select kernel"
    if any(value in lowered for value in ("index", "gather", "scatter")):
        return "index/gather/scatter kernel"
    if any(value in lowered for value in ("sort", "radix")):
        return "sort kernel"
    return "other CUDA kernel"


def _compact_member(
    archive,
    member,
    output_dir,
    cpu_min_us,
    runtime_min_us,
    top,
    keep_kernel_names,
):
    output_path = output_dir / member.replace(".json", ".compact.json")
    category_counts = Counter()
    category_durations = Counter()
    operation_counts = defaultdict(Counter)
    operation_durations = defaultdict(Counter)
    kept_counts = Counter()
    first = True

    with archive.open(member) as source, output_path.open("w") as output:
        output.write('{"displayTimeUnit":"ms","traceEvents":[')
        for event in _iter_events(source):
            category = event["cat"]
            name = event["name"]
            duration = event["dur"]
            category_counts[category] += 1
            category_durations[category] += duration
            operation_counts[category][name] += 1
            operation_durations[category][name] += duration
            if not _keep_event(event, cpu_min_us, runtime_min_us):
                continue
            if category == "kernel" and not keep_kernel_names:
                event["name"] = _kernel_group(name)
            if not first:
                output.write(",")
            json.dump(event, output, separators=(",", ":"))
            first = False
            kept_counts[category] += 1
        output.write("]}")

    summary = {
        "source_member": member,
        "compact_trace": str(output_path),
        "compact_bytes": output_path.stat().st_size,
        "filters": {
            "gpu_categories": sorted(GPU_CATEGORIES),
            "cpu_min_duration_us": cpu_min_us,
            "cuda_runtime_min_duration_us": runtime_min_us,
            "arguments_removed": True,
            "kernel_names_normalized": not keep_kernel_names,
        },
        "category_counts": dict(category_counts),
        "category_duration_ms": {
            category: duration / 1000
            for category, duration in category_durations.items()
        },
        "kept_counts": dict(kept_counts),
        "top_operations": {
            category: [
                {
                    "name": name,
                    "count": operation_counts[category][name],
                    "total_duration_ms": duration / 1000,
                }
                for name, duration in durations.most_common(top)
            ]
            for category, durations in operation_durations.items()
        },
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--member", action="append", help="ZIP member to process; default: every JSON trace")
    parser.add_argument("--cpu-min-us", type=float, default=100.0)
    parser.add_argument("--runtime-min-us", type=float, default=20.0)
    parser.add_argument("--top", type=int, default=50)
    parser.add_argument(
        "--keep-kernel-names",
        action="store_true",
        help="Keep long templated CUDA kernel names in compact timelines",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        members = args.member or [name for name in archive.namelist() if name.endswith(".json")]
        missing = set(members) - set(archive.namelist())
        if missing:
            raise ValueError(f"Missing ZIP members: {sorted(missing)}")
        summaries = []
        for member in members:
            print(f"Compacting {member} ...", flush=True)
            summaries.append(
                _compact_member(
                    archive,
                    member,
                    args.output_dir,
                    args.cpu_min_us,
                    args.runtime_min_us,
                    args.top,
                    args.keep_kernel_names,
                )
            )

    summary_path = args.output_dir / "trace_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2))
    print("Summary:", summary_path)
    for summary in summaries:
        print(
            "Compact trace:",
            summary["compact_trace"],
            f"({summary['compact_bytes'] / 2**20:.1f} MiB)",
        )


if __name__ == "__main__":
    main()
