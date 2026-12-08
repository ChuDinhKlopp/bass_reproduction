"""Rebuild PAD optimization tables and figures from curated source snapshots.

From the repository root:
    uv run --no-project --python 3.13 --with matplotlib==3.11.2 \
      python results/pad_optimization/plot.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
METHODS = ("ar", "pad", "pad_cache_no_zero_ablation", "pad_target_cache_holes")
PAD_METHODS = METHODS[1:]
LABELS = {
    "ar": "AR",
    "pad": "Packed PAD",
    "pad_cache_no_zero_ablation": "Packed, no zero",
    "pad_target_cache_holes": "Cache holes",
}
COLORS = {
    "ar": "#64748b",
    "pad": "#315c91",
    "pad_cache_no_zero_ablation": "#5b9bb8",
    "pad_target_cache_holes": "#df783c",
}


def read_json(name: str) -> dict:
    return json.loads((SOURCE / name).read_text(encoding="utf-8"))


def write_csv(name: str, rows: list[dict]) -> None:
    with (HERE / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, stem: str) -> None:
    fig.savefig(HERE / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def paired_results() -> list[dict]:
    rows = []
    for mode in ("compiled", "eager"):
        status = read_json(f"paired_status_{mode}_14b.json")
        timing = read_json(f"paired_timing_{mode}_14b.json")
        agreement = read_json(f"token_agreement_{mode}_14b.json")
        if status["status"] != "complete" or status["gpu"] != "NVIDIA A100-SXM4-80GB":
            raise ValueError(f"Unexpected {mode} run status or GPU")
        if timing["environment"]["input_sha256"] != "51fc771c40aa5fc13f4e4afa43f8d16f4c2f55881a8b092c69cd4ac85b4d3a48":
            raise ValueError(f"Unexpected {mode} frozen HumanEval inputs")
        if timing["protocol"]["torch_compile_forwards"]["enabled"] != (mode == "compiled"):
            raise ValueError(f"Unexpected {mode} compilation setting")
        with (SOURCE / f"paired_table_{mode}_14b.csv").open(newline="", encoding="utf-8") as handle:
            indexed = {record["methods"]: record for record in csv.DictReader(handle)}
        if not set(METHODS).issubset(indexed):
            raise ValueError(f"Missing paired {mode} methods")
        baseline = float(indexed["pad"]["e2e throughput"])
        ar = float(indexed["ar"]["e2e throughput"])
        for method in METHODS:
            record = indexed[method]
            rate = float(record["e2e throughput"])
            rows.append({
                "mode": mode,
                "run_id": status["run_id"],
                "method": method,
                "batch_size": int(record["batch size"]),
                "gamma": record["draft length"],
                "e2e_output_tokens_per_second": f"{rate:.6f}",
                "speedup_vs_ar": f"{rate / ar:.6f}",
                "speedup_vs_packed_pad": f"{rate / baseline:.6f}",
                "first_round_output_tokens_per_second": record["first round throughput"],
                "later_rounds_output_tokens_per_second": record["after first round throughput"],
                "mean_accepted_draft_length": record["acceptance length"],
                "pass_at_1": record["pass@1"],
                "mean_ptl_first_ms_per_token": record["mean PTL first (ms/token)"],
                "mean_ptl_last_ms_per_token": record["mean PTL last (ms/token)"],
                "mean_ptl_all_ms_per_token": record["mean PTL all (ms/token)"],
                "token_identical_to_packed_pad": (
                    "" if method == "ar" else agreement["token_identical_count"][{
                        "pad": "packed",
                        "pad_cache_no_zero_ablation": "no_zero",
                        "pad_target_cache_holes": "holes",
                    }[method]]
                ),
            })
    write_csv("paired_throughput_14b.csv", rows)
    return rows


def cache_pack_profile() -> list[dict]:
    phases = read_json("trace_phases_compiled_14b.json")
    timing = read_json("trace_timing_compiled_14b.json")
    configs = {row["method"]: row for row in timing["configurations"]}
    grouped: dict[str, list[dict]] = {}
    for trace in phases["configurations"]:
        match = re.fullmatch(r"similar_(.+)_bs8_batch0[12]\.json", trace["trace"])
        if match is None:
            raise ValueError(f"Unexpected trace member {trace['trace']}")
        grouped.setdefault(match[1], []).append(trace)
    expected = set(PAD_METHODS)
    if set(grouped) != expected or any(len(grouped[method]) != 2 for method in expected):
        raise ValueError("Expected two traces for each PAD cache variant")
    rows = []
    for method in PAD_METHODS:
        traces = grouped[method]
        pack = [trace["phases"]["bass.round.target_cache_pack"] for trace in traces]
        config = configs[method]
        repetition = config["repetitions"][0]
        rows.append({
            "method": method,
            "run_id": "20261208T040835Z-compiled-1682091",
            "batch_size": 8,
            "input_batches": 2,
            "output_tokens": repetition["output_tokens"],
            "elapsed_seconds": f"{repetition['elapsed_seconds']:.6f}",
            "target_forward_calls": repetition["target_forward_calls"],
            "mean_accepted_draft_length": f"{config['acceptance_summary']['e2e']['mean_accepted_draft_length']:.6f}",
            "target_cache_pack_cpu_scope_ms": f"{sum(value['host_scope_ms'] for value in pack):.6f}",
            "target_cache_pack_cuda_kernel_ms": f"{sum(value['kernel_execution_ms'] for value in pack):.6f}",
            "target_cache_pack_kernel_count": sum(value["kernel_count"] for value in pack),
            "all_cuda_kernel_ms": f"{sum(trace['total_kernel_execution_ms'] for trace in traces):.6f}",
        })
    write_csv("cache_pack_profile_14b.csv", rows)
    return rows


def plot_paired(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), layout="constrained")
    for axis, mode in zip(axes, ("compiled", "eager"), strict=True):
        indexed = {record["method"]: record for record in rows if record["mode"] == mode}
        values = [float(indexed[method]["e2e_output_tokens_per_second"]) for method in METHODS]
        bars = axis.bar(range(len(METHODS)), values, color=[COLORS[method] for method in METHODS], width=0.65)
        for bar, method in zip(bars, METHODS, strict=True):
            rate = float(indexed[method]["e2e_output_tokens_per_second"])
            ratio = float(indexed[method]["speedup_vs_ar"])
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                      f"{rate:.1f}\n({ratio:.2f}× AR)", ha="center", va="bottom", fontsize=8)
        axis.set_xticks(range(len(METHODS)), [LABELS[method] for method in METHODS], fontsize=8)
        axis.set_ylabel("E2E generated tokens/s")
        axis.set_ylim(0, max(values) * 1.25)
        axis.set_title(f"{mode.capitalize()} forwards")
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.suptitle("PAD target-cache layouts · 14B/0.5B · BF16 · BS8 · 160 HumanEval tasks · γ4", fontsize=12)
    save(fig, "paired_throughput_14b")


def plot_profile(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")
    methods = PAD_METHODS
    for axis, field, title, unit in (
        (axes[0], "target_cache_pack_cpu_scope_ms", "CPU scope", "ms across two batches"),
        (axes[1], "target_cache_pack_cuda_kernel_ms", "CUDA kernel execution", "ms across two batches"),
    ):
        values = [float(next(row[field] for row in rows if row["method"] == method)) for method in methods]
        bars = axis.bar(range(len(methods)), values, color=[COLORS[method] for method in methods], width=0.62)
        for bar, value in zip(bars, values, strict=True):
            axis.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.025,
                      f"{value:.0f}", ha="center", fontsize=9)
        axis.set_xticks(range(len(methods)), [LABELS[method] for method in methods], fontsize=8)
        axis.set_ylabel(unit)
        axis.set_ylim(0, max(values) * 1.2)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.suptitle("Target K/V cache-pack cost · compiled 14B · BS8 · first 16 HumanEval tasks", fontsize=12)
    save(fig, "cache_pack_profile_14b")


def main() -> None:
    paired = paired_results()
    profile = cache_pack_profile()
    plot_paired(paired)
    plot_profile(profile)
    print(f"Wrote PAD optimization tables and figures to {HERE}")


if __name__ == "__main__":
    main()
