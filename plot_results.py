#!/usr/bin/env python3
"""Render the main and adaptive assignment figures from result JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


METHOD_LABELS = {"ar": "Batched AR", "pad": "BASS-PAD", "split": "BASS-SPLIT"}
METHOD_COLORS = {"ar": "#4c78a8", "pad": "#f58518", "split": "#54a24b"}


def _matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        raise RuntimeError("Install the project dependencies before plotting") from error
    return plt


def _throughput(row: dict) -> float:
    """Read throughput from either notebook or standalone-CLI result schemas."""
    for key in ("median_output_tokens_per_second", "output_tokens_per_second"):
        if key in row:
            return float(row[key])
    runs = row.get("runs") or row.get("repetitions")
    if runs:
        values = sorted(float(run["output_tokens_per_second"]) for run in runs)
        return values[len(values) // 2]
    raise KeyError("result row has no output-token throughput field")


def plot_main(source: Path, destination: Path) -> None:
    plt = _matplotlib()
    payload = json.loads(source.read_text())
    records = payload.get("configurations", payload.get("records"))
    if not isinstance(records, list):
        raise ValueError(f"{source}: no configurations/records list")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, workload in zip(axes, ("similar", "mixed")):
        for method in ("ar", "pad", "split"):
            rows = sorted(
                (
                    row
                    for row in records
                    if row.get("method") == method and row.get("workload") == workload
                ),
                key=lambda row: int(row["batch_size"]),
            )
            if not rows:
                continue
            axis.plot(
                [int(row["batch_size"]) for row in rows],
                [_throughput(row) for row in rows],
                marker="o",
                label=METHOD_LABELS[method],
                color=METHOD_COLORS[method],
            )
        axis.set_title(f"{workload.title()} input lengths")
        axis.set_xlabel("Batch size")
        axis.set_xticks((1, 4, 8))
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Committed output tokens/s")
    axes[1].legend()
    figure.suptitle("Main end-to-end generation performance")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def _adaptive_workloads(payload: dict) -> list[dict]:
    if isinstance(payload.get("workloads"), list):
        return payload["workloads"]
    sweeps = payload.get("development_sweep", [])
    comparisons = payload.get("test_comparison", [])
    selected = payload.get("selected_fixed_gamma", {})
    return [
        {
            "workload": workload,
            "development_sweep": [row for row in sweeps if row.get("workload") == workload],
            "selected_fixed_gamma": selected.get(workload),
            "test_comparison": [row for row in comparisons if row.get("workload") == workload],
        }
        for workload in ("similar", "mixed")
    ]


def plot_adaptive(source: Path, destination: Path) -> None:
    plt = _matplotlib()
    payload = json.loads(source.read_text())
    workloads = _adaptive_workloads(payload)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for workload in workloads:
        rows = sorted(workload["development_sweep"], key=lambda row: int(row["gamma"]))
        axes[0].plot(
            [int(row["gamma"]) for row in rows],
            [_throughput(row) for row in rows],
            marker="o",
            label=workload["workload"].title(),
        )
    axes[0].set_title("Development fixed-γ sweep")
    axes[0].set_xlabel("Draft length γ")
    axes[0].set_ylabel("Output tokens/s")
    axes[0].set_xticks(range(1, 9))
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    labels, fixed, adaptive = [], [], []
    for workload in workloads:
        labels.append(workload["workload"].title())
        by_policy = {row["policy"]: row for row in workload["test_comparison"]}
        fixed_row = by_policy.get("selected_fixed")
        adaptive_row = by_policy.get("adaptive", by_policy.get("adaptive_algorithm_1"))
        fixed.append(_throughput(fixed_row))
        adaptive.append(_throughput(adaptive_row))
    positions = list(range(len(labels)))
    axes[1].bar([position - 0.18 for position in positions], fixed, 0.36, label="Selected fixed γ")
    axes[1].bar([position + 0.18 for position in positions], adaptive, 0.36, label="Algorithm 1")
    axes[1].set_title("Held-out test")
    axes[1].set_ylabel("Output tokens/s")
    axes[1].set_xticks(positions, labels)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, help="main timing JSON")
    parser.add_argument("--adaptive", type=Path, help="adaptive result JSON")
    parser.add_argument("--output-dir", type=Path, default=Path("results/generated/figures"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.main and not args.adaptive:
        raise SystemExit("provide --main, --adaptive, or both")
    if args.main:
        destination = args.output_dir / "main_throughput.png"
        plot_main(args.main, destination)
        print(destination)
    if args.adaptive:
        destination = args.output_dir / "adaptive_results.png"
        plot_adaptive(args.adaptive, destination)
        print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
