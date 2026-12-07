#!/usr/bin/env python3
"""Plot the exploratory Qwen2.5-3B frozen-batch timing run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


LABELS = {"ar": "Batched AR", "upstream": "Upstream (sequential)",
          "batch": "Shortest-prefix BATCH", "pad": "BASS-PAD", "split": "BASS-SPLIT"}
COLORS = {"ar": "#3668a0", "upstream": "#8c74ae", "batch": "#9e9e9e",
          "pad": "#dc802a", "split": "#308a67"}
WORKLOADS = ("similar", "mixed")
SIZES = (1, 4, 8)


def draw_lines(rows, methods, field, ylabel, title, destination):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, workload in zip(axes, WORKLOADS):
        for method in methods:
            points = [next(row for row in rows if row["method"] == method
                           and row["workload"] == workload and row["batch_size"] == size)
                      for size in SIZES]
            values = [point[field] for point in points]
            axis.plot(SIZES, values, marker="o", linewidth=2, color=COLORS[method],
                      linestyle="--" if method == "upstream" else "-", label=LABELS[method])
            if field == "throughput_tokens_per_second":
                for size, value, point in zip(SIZES, values, points):
                    if not point["exact_same_batch_ar"]:
                        axis.scatter(size, value, s=90, facecolors="white",
                                     edgecolors=COLORS[method], linewidths=2, zorder=5)
        axis.set(title=f"{workload.title()} input lengths", xlabel="Batch size", xticks=SIZES)
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3)
    figure.suptitle(title, y=1.06, fontsize=12)
    figure.text(0.5, -0.01,
                "Qwen2.5-3B pilot: first 1/4/8 frozen test prompts; 32-token cap; one run; no warmup."
                + (" Open markers differ from same-batch AR." if field == "throughput_tokens_per_second" else ""),
                ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.03, 1, 0.88))
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/qwen3b_focused"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    rows = data["rows"]
    assert len(rows) == 30 and data["target"] == "Qwen/Qwen2.5-3B-Instruct"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    draw_lines(rows, ("ar", "pad", "split"), "throughput_tokens_per_second",
               "Committed output tokens/s", "Main end-to-end throughput (3B pilot)",
               args.output_dir / "main_throughput.png")
    draw_lines(rows, tuple(LABELS), "throughput_tokens_per_second",
               "Committed output tokens/s", "All five decoding methods (3B pilot)",
               args.output_dir / "five_method_throughput.png")
    draw_lines(rows, ("ar", "pad", "split"), "standalone_prefill_seconds",
               "Separate target prefill (s)", "Target prefill timing (3B pilot)",
               args.output_dir / "target_prefill.png")

    # Peak memory is shared GPU memory: target and assistant both occupy GPU 0.
    memory_rows = [{**row, "peak_shared_gpu_gib": row["peak_shared_gpu_bytes"] / 2**30}
                   for row in rows]
    draw_lines(memory_rows, ("ar", "pad", "split"), "peak_shared_gpu_gib",
               "Peak allocated GPU memory (GiB)", "GPU memory (3B pilot)",
               args.output_dir / "peak_memory.png")

    table = ["# Qwen2.5-3B pilot results", "",
             "One batch and one timed run per configuration; no warmup; 32-token cap. "
             "These exploratory results do not replace the assignment's 64-input, "
             "three-repetition main experiment.", "",
             "Standalone target prefill was measured in an additional fresh-cache forward; "
             "it is not a decomposed portion of the end-to-end time. "
             "Upstream BS4/BS8 is sequential per-request execution.", "",
             "| Workload | BS | Method | Tokens/s | E2E s | Prefill s | Peak GiB | Exact AR |",
             "|---|---:|---|---:|---:|---:|---:|---|"]
    for workload in WORKLOADS:
        for size in SIZES:
            for method in LABELS:
                row = next(row for row in memory_rows if row["workload"] == workload
                           and row["batch_size"] == size and row["method"] == method)
                table.append(f"| {workload} | {size} | {LABELS[method]} | "
                             f"{row['throughput_tokens_per_second']:.3f} | "
                             f"{row['elapsed_seconds']:.3f} | "
                             f"{row['standalone_prefill_seconds']:.3f} | "
                             f"{row['peak_shared_gpu_gib']:.2f} | "
                             f"{'Yes' if row['exact_same_batch_ar'] else 'No'} |")
    table.extend(["", "The 3B attention microbenchmark, BS8 phase breakdown, and adaptive "
                  "sweep were not run in this pilot. Existing figures for those experiments "
                  "use the original 1.5B target and must not be relabeled as 3B results."])
    (args.output_dir / "summary.md").write_text("\n".join(table) + "\n")
    for name in ("main_throughput.png", "five_method_throughput.png",
                 "target_prefill.png", "peak_memory.png", "summary.md"):
        print(args.output_dir / name)


if __name__ == "__main__":
    main()
