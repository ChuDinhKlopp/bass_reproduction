"""Rebuild SPLIT optimization tables and figures from curated run evidence.

From the repository root:
    uv run --no-project --python 3.13 --with matplotlib==3.11.2 \
      python results/split_optimization/plot.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
COLORS = {
    "baseline": "#64748b",
    "full_mask": "#4f83cc",
    "view_slice": "#41a6a6",
    "full_mask_single_stream": "#264f9e",
    "view_slice_single_stream": "#1e7777",
    "native_gqa": "#bb657e",
    "single_stream": "#8365bd",
    "fused": "#dc6b30",
}
VARIANTS = (
    "baseline", "full_mask", "view_slice", "single_stream", "native_gqa",
    "full_mask_single_stream", "view_slice_single_stream",
)


def read_json(name: str):
    return json.loads((SOURCE / name).read_text(encoding="utf-8"))


def write_csv(name: str, fields: list[str], records: list[dict]) -> None:
    with (HERE / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def save(fig, stem: str) -> None:
    fig.savefig(HERE / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def seven_billion() -> list[dict]:
    source = read_json("ablation_7b.json")
    generation = {
        (r["workload"], r["batch_size"], r["method"], r["variant"]): r
        for r in source["generation"]
    }
    micro = {
        (r["workload"], r["batch_size"], r["variant"]): r
        for r in source["microbenchmark"]
        if r["query_length"] == 1 and r["mask_kind"] == "bool"
    }
    rows = []
    for workload in ("similar", "mixed"):
        for batch in (4, 8):
            baseline = generation[workload, batch, "split", "baseline"]["tokens_per_second"]
            pad = generation[workload, batch, "pad", "baseline"]["tokens_per_second"]
            for variant in VARIANTS:
                rate = generation[workload, batch, "split", variant]["tokens_per_second"]
                rows.append({
                    "workload": workload,
                    "batch_size": batch,
                    "variant": variant,
                    "e2e_output_tokens_per_second": f"{rate:.6f}",
                    "speedup_vs_compact_baseline": f"{rate / baseline:.6f}",
                    "pad_output_tokens_per_second": f"{pad:.6f}",
                    "attention_cuda_ms_per_call_q1_bool":
                        f"{micro[workload, batch, variant]['cuda_event_ms_per_call']:.6f}",
                })
    write_csv("attention_ablations_7b.csv", list(rows[0]), rows)
    return rows


def baseline_profile() -> list[dict]:
    source = read_json("baseline_profile_7b.json")
    rows = []
    for record in source["configurations"]:
        phases = record["phases"]
        rows.append({
            "method": record["method"],
            "batch_size": record["batch_size"],
            "target_forward_calls": record["target_forward_calls"],
            "accepted_drafts": record["accepted_draft_tokens"],
            "proposed_drafts": record["proposed_draft_tokens"],
            "total_cuda_kernel_count": record["total_cuda_kernels"],
            "total_cuda_kernel_ms": f"{record['total_kernel_execution_ms']:.6f}",
            "drafting_cuda_kernel_count": phases["bass.round.assistant_drafting"]["kernel_count"],
            "drafting_cuda_kernel_ms":
                f"{phases['bass.round.assistant_drafting']['kernel_execution_ms']:.6f}",
            "verification_cuda_kernel_count": phases["bass.round.target_verification"]["kernel_count"],
            "verification_cuda_kernel_ms":
                f"{phases['bass.round.target_verification']['kernel_execution_ms']:.6f}",
        })
    write_csv("baseline_profile_7b.csv", list(rows[0]), rows)
    return rows


def fused_profile() -> list[dict]:
    source = read_json("fused_profile_phases_14b.json")
    rows = []
    for record in source["traces"]:
        name = record["trace"]
        variant = "fused_ragged" if "fused_ragged" in name else "full_mask_single_stream"
        batch = int(name.removesuffix(".json").split("_bs")[-1])
        phases = record["phases"]
        rows.append({
            "batch_size": batch,
            "variant": variant,
            "total_cuda_kernel_count": record["total_kernel_count"],
            "total_cuda_kernel_ms": f"{record['total_kernel_execution_ms']:.6f}",
            "gqa_expand_cuda_kernel_count": phases.get("bass.split.gqa_expand", {}).get("kernel_count", 0),
            "gqa_expand_cuda_kernel_ms":
                f"{phases.get('bass.split.gqa_expand', {}).get('kernel_ms', 0):.6f}",
            "sdpa_cuda_kernel_count": phases.get("bass.split.sdpa", {}).get("kernel_count", 0),
            "sdpa_cuda_kernel_ms": f"{phases.get('bass.split.sdpa', {}).get('kernel_ms', 0):.6f}",
            "fused_attention_cuda_kernel_count":
                phases.get("bass.split.fused_ragged", {}).get("kernel_count", 0),
            "fused_attention_cuda_kernel_ms":
                f"{phases.get('bass.split.fused_ragged', {}).get('kernel_ms', 0):.6f}",
        })
    write_csv("fused_profile_14b.csv", list(rows[0]), rows)
    return rows


def fused_paired() -> list[dict]:
    with (SOURCE / "fused_paired_timing_14b.csv").open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    if len(raw) != 6:
        raise ValueError("Expected two SPLIT variants for each of batch sizes 4, 8, 16")
    indexed = {(int(r["batch size"]), r["methods"]): r for r in raw}
    rows = []
    for batch in (4, 8, 16):
        old = indexed[batch, "split_full_mask_single_stream"]
        ref_rate = float(old["e2e throughput"])
        for variant in ("split_full_mask_single_stream", "split_fused_ragged"):
            record = indexed[batch, variant]
            rate = float(record["e2e throughput"])
            rows.append({
                "batch_size": batch,
                "variant": variant,
                "gamma": int(record["draft length"]),
                "e2e_output_tokens_per_second": f"{rate:.6f}",
                "speedup_vs_full_mask_single_stream": f"{rate / ref_rate:.6f}",
                "first_round_output_tokens_per_second": record["first round throughput"],
                "later_rounds_output_tokens_per_second": record["after first round throughput"],
                "mean_accepted_draft_length": record["acceptance length"],
                "pass_at_1": record["pass@1"],
                "all_mean_ptl_ms_per_token": record["mean PTL all (ms/token)"],
            })
    write_csv("fused_paired_14b.csv", list(rows[0]), rows)
    return rows


def plot_ablations(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    labels = ["Compact\n+ streams", "Full mask\n+ streams", "K/V view\n+ streams",
              "Compact\n1 stream", "Native GQA\n+ streams", "Full mask\n1 stream", "K/V view\n1 stream"]
    for ax, workload in zip(axes, ("similar", "mixed"), strict=True):
        subset = {(r["batch_size"], r["variant"]): r for r in rows if r["workload"] == workload}
        x = np.arange(len(VARIANTS))
        width = 0.38
        for batch, offset, alpha in ((4, -width / 2, 0.75), (8, width / 2, 1.0)):
            values = [float(subset[batch, v]["speedup_vs_compact_baseline"]) for v in VARIANTS]
            ax.bar(x + offset, values, width, label=f"BS{batch}",
                   color=[COLORS[v] for v in VARIANTS], alpha=alpha,
                   edgecolor="#263238" if batch == 8 else "none", linewidth=0.6)
        ax.axhline(1, color="#4a5568", ls="--", lw=1)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylabel("E2E speedup vs compact SPLIT")
        ax.set_ylim(0, 2.05)
        ax.set_title(f"{workload.capitalize()} prompts")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("7B attention ablations · BF16 eager · γ4 · 32 new tokens", fontsize=14)
    save(fig, "attention_ablations_7b")


def plot_fused(rows: list[dict]) -> None:
    indexed = {(r["batch_size"], r["variant"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(8.4, 5.4), layout="constrained")
    x = np.arange(3)
    width = 0.34
    for variant, offset, color, label in (
        ("split_full_mask_single_stream", -width / 2, COLORS["full_mask_single_stream"], "Full mask, one stream"),
        ("split_fused_ragged", width / 2, COLORS["fused"], "Fused ragged attention"),
    ):
        values = [float(indexed[b, variant]["e2e_output_tokens_per_second"]) for b in (4, 8, 16)]
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        for bar, value in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 3, f"{value:.1f}",
                    ha="center", va="bottom", fontsize=9)
    for index, batch in enumerate((4, 8, 16)):
        ratio = float(indexed[batch, "split_fused_ragged"]["speedup_vs_full_mask_single_stream"])
        top = float(indexed[batch, "split_fused_ragged"]["e2e_output_tokens_per_second"])
        ax.text(index + width / 2, top + 18, f"{ratio:.2f}×", ha="center", color=COLORS["fused"], weight="bold")
    ax.set_xticks(x, ["4", "8", "16"])
    ax.set_xlabel("Batch size")
    ax.set_ylabel("E2E output throughput (tokens/s)")
    ax.set_ylim(0, 290)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("14B paired HumanEval · BF16 eager · γ3 · 160 tasks · 256-token cap")
    save(fig, "fused_paired_14b")


def plot_kernels(rows: list[dict]) -> None:
    indexed = {(r["batch_size"], r["variant"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, batch in zip(axes, (4, 8), strict=True):
        values = [int(indexed[batch, v]["total_cuda_kernel_count"])
                  for v in ("full_mask_single_stream", "fused_ragged")]
        bars = ax.bar([0, 1], values, color=[COLORS["full_mask_single_stream"], COLORS["fused"]], width=0.55)
        ax.set_xticks([0, 1], ["Full mask\none stream", "Fused ragged"])
        ax.set_ylabel("CUDA kernel launches in profiled trace")
        ax.set_title(f"BS{batch}: {values[0] / values[1]:.2f}× fewer launches")
        ax.set_ylim(0, max(values) * 1.18)
        ax.grid(axis="y", alpha=0.2)
        for bar, value in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.02,
                    f"{value:,}", ha="center", fontsize=9)
    fig.suptitle("14B short-run profile · 32-token cap · γ4 · same inputs", fontsize=13)
    save(fig, "fused_kernel_counts_14b")


def main() -> None:
    ablations = seven_billion()
    baseline_profile()
    fused = fused_paired()
    profiled = fused_profile()
    plot_ablations(ablations)
    plot_fused(fused)
    plot_kernels(profiled)
    print(f"Wrote SPLIT optimization CSVs and figures to {HERE}")


if __name__ == "__main__":
    main()
