import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PERFORMANCE_TABLES_JSON = Path("/kaggle/working/bass_performance_tables.json")
PERFORMANCE_TABLES_MARKDOWN = Path("/kaggle/working/bass_performance_tables.md")
MAIN_THROUGHPUT_FIGURE = Path("/kaggle/working/bass_main_throughput.png")
ATTENTION_FIGURE = Path("/kaggle/working/bass_attention_microbenchmark.png")

if "timing_results" not in globals():
    raise RuntimeError("Run timing_benchmark before performance_tables")
if "split_benchmark_results" not in globals():
    raise RuntimeError("Run split_attention_microbenchmark before performance_tables")
if len(timing_results["configurations"]) != 18:
    raise RuntimeError(
        f"Expected 18 main configurations, got {len(timing_results['configurations'])}"
    )
expected_repetitions = int(timing_results["protocol"]["repetitions"])
if any(len(record["repetitions"]) != expected_repetitions for record in timing_results["configurations"]):
    raise RuntimeError(
        f"Every configuration must contain exactly {expected_repetitions} repetitions"
    )
if len(split_benchmark_results) != 8:
    raise RuntimeError(
        f"Expected 8 attention configurations, got {len(split_benchmark_results)}"
    )


def _format_float(value, digits=3):
    return f"{float(value):.{digits}f}"


def _markdown_table(headers, rows):
    rendered = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    rendered.extend(
        "| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
        for row in rows
    )
    return "\n".join(rendered)


table1_records = []
table1_rows = []
for configuration in timing_results["configurations"]:
    repetitions = configuration["repetitions"]
    throughputs = [record["output_tokens_per_second"] for record in repetitions]
    completion_times = [record["mean_request_completion_seconds"] for record in repetitions]
    peak_memory_bytes = max(record["peak_memory_bytes"] for record in repetitions)
    record = {
        "workload": configuration["workload"],
        "method": configuration["method"].upper(),
        "batch_size": int(configuration["batch_size"]),
        "gamma": None if configuration["method"] == "ar" else timing_results["protocol"]["gamma"],
        "input_padding_fraction": float(configuration["input_padding_fraction"]),
        "repetition_output_tokens_per_second": throughputs,
        "median_output_tokens_per_second": float(configuration["median_output_tokens_per_second"]),
        "range_output_tokens_per_second": [float(value) for value in configuration["range_output_tokens_per_second"]],
        "speedup_over_same_batch_ar": float(configuration["speedup_over_same_batch_ar"]),
        "median_mean_request_completion_seconds": float(statistics.median(completion_times)),
        "peak_memory_bytes": int(peak_memory_bytes),
        "exact_same_batch_ar": bool(configuration["exact_same_batch_ar"]),
    }
    table1_records.append(record)
    table1_rows.append(
        [
            record["workload"],
            record["method"],
            record["batch_size"],
            "—" if record["gamma"] is None else record["gamma"],
            _format_float(100 * record["input_padding_fraction"], 2),
            *[_format_float(value) for value in throughputs],
            _format_float(record["median_output_tokens_per_second"]),
            (
                f"{_format_float(record['range_output_tokens_per_second'][0])}–"
                f"{_format_float(record['range_output_tokens_per_second'][1])}"
            ),
            _format_float(record["speedup_over_same_batch_ar"], 3) + "×",
            _format_float(record["median_mean_request_completion_seconds"], 4),
            _format_float(record["peak_memory_bytes"] / 2**30, 3),
            "reference" if record["method"] == "AR" else ("Yes" if record["exact_same_batch_ar"] else "No"),
        ]
    )

table1_headers = [
    "Workload",
    "Method",
    "Batch",
    "Gamma",
    "Padding %",
    *[f"Rep {index + 1} tok/s" for index in range(expected_repetitions)],
    "Median tok/s",
    "Range",
    "Speedup vs AR",
    "Mean completion s",
    "Peak GiB",
    "Exact AR",
]
table1_markdown = _markdown_table(table1_headers, table1_rows)


table2_records = []
table2_rows = []
for configuration in split_benchmark_results:
    backends = (
        (
            "PAD",
            configuration["pad_ms"],
            configuration["pad_relative_l2"],
            configuration["pad_attention_launches_per_call"],
        ),
        (
            "SPLIT",
            configuration["streamed_split_ms"],
            configuration["split_relative_l2"],
            configuration["split_attention_launches_per_call"],
        ),
        (
            "Per-row reference",
            configuration["sequential_split_ms"],
            0.0,
            configuration["batch_size"],
        ),
    )
    for backend, elapsed_ms, relative_l2, launches in backends:
        record = {
            "batch_size": int(configuration["batch_size"]),
            "pattern": configuration["pattern"],
            "kv_lengths": list(configuration["kv_lengths"]),
            "query_length": int(configuration["query_length"]),
            "padding_fraction": float(configuration["padding_fraction"]),
            "backend": backend,
            "elapsed_microseconds": float(elapsed_ms * 1000.0),
            "relative_l2_error": float(relative_l2),
            "attention_launches_per_call": int(launches),
            "ratio_over_pad": float(elapsed_ms / configuration["pad_ms"]),
        }
        table2_records.append(record)
        table2_rows.append(
            [
                record["batch_size"],
                record["pattern"],
                str(record["kv_lengths"]),
                record["query_length"],
                _format_float(100 * record["padding_fraction"], 2),
                record["backend"],
                _format_float(record["elapsed_microseconds"], 2),
                f"{record['relative_l2_error']:.6g}",
                record["attention_launches_per_call"],
                _format_float(record["ratio_over_pad"], 3) + "×",
            ]
        )

table2_headers = [
    "Batch",
    "KV pattern",
    "KV lengths",
    "Query",
    "Padding %",
    "Backend",
    "Time µs",
    "Relative L2",
    "Launches",
    "Time/PAD",
]
table2_markdown = _markdown_table(table2_headers, table2_rows)

method_order = ("ar", "pad", "split")
method_labels = {"ar": "Batched AR", "pad": "BASS-PAD", "split": "BASS-SPLIT"}
method_colors = {"ar": "#4c78a8", "pad": "#f58518", "split": "#54a24b"}
batch_sizes = sorted({int(record["batch_size"]) for record in timing_results["configurations"]})

figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
for axis, workload in zip(axes, ("similar", "mixed")):
    for method in method_order:
        records = sorted(
            (
                record
                for record in timing_results["configurations"]
                if record["workload"] == workload and record["method"] == method
            ),
            key=lambda record: record["batch_size"],
        )
        medians = np.asarray(
            [record["median_output_tokens_per_second"] for record in records], dtype=float
        )
        lows = np.asarray([record["range_output_tokens_per_second"][0] for record in records])
        highs = np.asarray([record["range_output_tokens_per_second"][1] for record in records])
        axis.errorbar(
            batch_sizes,
            medians,
            yerr=np.vstack((medians - lows, highs - medians)),
            marker="o",
            linewidth=2,
            capsize=4,
            label=method_labels[method],
            color=method_colors[method],
        )
    axis.set_title(f"{workload.capitalize()} input lengths")
    axis.set_xlabel("Batch size")
    axis.set_xticks(batch_sizes)
    axis.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Committed output tokens/s")
axes[1].legend(frameon=False)
figure.suptitle("Main end-to-end generation performance (median and range of 3 runs)")
figure.savefig(MAIN_THROUGHPUT_FIGURE, dpi=180)
plt.close(figure)

attention_groups = []
for batch_size in (4, 8):
    for pattern in ("uniform", "mixed"):
        sample = next(
            record
            for record in split_benchmark_results
            if record["batch_size"] == batch_size and record["pattern"] == pattern
        )
        attention_groups.append(
            {
                "batch_size": batch_size,
                "pattern": pattern,
                "label": (
                    f"BS{batch_size} {pattern[0].upper()}\n"
                    f"pad {100 * sample['padding_fraction']:.1f}%"
                ),
            }
        )

figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
backend_specs = (
    ("PAD", "pad_ms", "#f58518"),
    ("SPLIT", "streamed_split_ms", "#54a24b"),
    ("Per-row reference", "sequential_split_ms", "#9d755d"),
)
width = 0.24
x = np.arange(len(attention_groups), dtype=float)
for column, query_length in enumerate(SPLIT_BENCH_QUERY_LENGTHS):
    timing_axis = axes[0, column]
    error_axis = axes[1, column]
    query_records = {
        (record["batch_size"], record["pattern"]): record
        for record in split_benchmark_results
        if record["query_length"] == query_length
    }
    for offset, (label, key, color) in enumerate(backend_specs):
        values = [
            1000.0 * query_records[(group["batch_size"], group["pattern"])][key]
            for group in attention_groups
        ]
        timing_axis.bar(x + (offset - 1) * width, values, width, label=label, color=color)
    timing_axis.set_yscale("log")
    timing_axis.set_title(f"Q={query_length}: attention latency")
    timing_axis.set_ylabel("Time per call (µs)")
    timing_axis.set_xticks(x, [group["label"] for group in attention_groups])
    timing_axis.grid(axis="y", alpha=0.25)

    pad_errors = [
        query_records[(group["batch_size"], group["pattern"])]["pad_relative_l2"]
        for group in attention_groups
    ]
    split_errors = [
        query_records[(group["batch_size"], group["pattern"])]["split_relative_l2"]
        for group in attention_groups
    ]
    error_axis.bar(x - width / 2, pad_errors, width, label="PAD", color="#f58518")
    error_axis.bar(x + width / 2, split_errors, width, label="SPLIT", color="#54a24b")
    error_axis.set_title(f"Q={query_length}: relative numerical error")
    error_axis.set_ylabel("Relative L2 vs per-row reference")
    error_axis.set_xticks(x, [group["label"] for group in attention_groups])
    error_axis.grid(axis="y", alpha=0.25)
axes[0, 1].legend(frameon=False)
axes[1, 1].legend(frameon=False)
figure.suptitle("PAD/SPLIT attention: latency, numerical error, and padding fraction")
figure.savefig(ATTENTION_FIGURE, dpi=180)
plt.close(figure)

payload = {
    "table_1_main_experiment": table1_records,
    "table_2_attention_microbenchmark": table2_records,
    "environment": timing_results["environment"],
    "main_protocol": timing_results["protocol"],
    "microbenchmark_protocol": {
        "warmup_iterations": SPLIT_BENCH_WARMUP,
        "timed_iterations": SPLIT_BENCH_ITERATIONS,
        "query_lengths": list(SPLIT_BENCH_QUERY_LENGTHS),
        "dtype": str(bench_dtype),
        "heads": bench_heads,
        "kv_heads": bench_kv_heads,
        "head_dim": bench_head_dim,
    },
    "figures": {
        "main_throughput": str(MAIN_THROUGHPUT_FIGURE),
        "attention_microbenchmark": str(ATTENTION_FIGURE),
    },
}
PERFORMANCE_TABLES_JSON.write_text(json.dumps(payload, indent=2))
PERFORMANCE_TABLES_MARKDOWN.write_text(
    "# Table 1 — Main experiment\n\n"
    + table1_markdown
    + "\n\n# Table 2 — Attention microbenchmark\n\n"
    + table2_markdown
    + "\n"
)

print("\nTABLE 1 — MAIN EXPERIMENT (18 CONFIGURATIONS)")
print(table1_markdown)
print("\nTABLE 2 — PAD/SPLIT ATTENTION MICROBENCHMARK")
print(table2_markdown)
print("\nPerformance table JSON:", PERFORMANCE_TABLES_JSON)
print("Performance table Markdown:", PERFORMANCE_TABLES_MARKDOWN)
print("Main throughput figure:", MAIN_THROUGHPUT_FIGURE)
print("Attention microbenchmark figure:", ATTENTION_FIGURE)
