"""Render metric-specific tables and figures from the 27-configuration A100 run.

Run from any directory:
    python results/plot_metric_results.py
    python results/plot_metric_results.py --source PATH --output-root PATH
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


RESULTS = Path(__file__).resolve().parent
SOURCE = (
    RESULTS / "optimization_evolution" / "20261208_27_config_qwen14b_eager_holes"
    / "table_extended.csv"
)
BATCHES = (4, 8, 16)
METHODS = (
    "AR", "PAD γ2", "PAD γ3", "PAD γ4", "PAD γ5",
    "SPLIT γ2", "SPLIT γ3", "SPLIT γ4", "SPLIT γ5",
)
SHORT = ("AR", "P2", "P3", "P4", "P5", "S2", "S3", "S4", "S5")
COLORS = {
    "AR": "#4a5568",
    "PAD": "#2b6cb0",
    "SPLIT": "#c05621",
}
SUBTITLE = (
    "160 HumanEval tasks · greedy · Qwen2.5-14B / 0.5B · BF16 SDPA · "
    "A100 SXM4 80GB · eager · cache holes · one repetition · max 256 new tokens"
)


def method_name(raw: str) -> str:
    if raw == "ar":
        return "AR"
    match = re.fullmatch(r"(pad|split_fused_ragged) \(gamma=(\d+)\)", raw)
    if match:
        family = "PAD" if match[1] == "pad" else "SPLIT"
        return f"{family} γ{match[2]}"
    raise ValueError(f"Unexpected method: {raw}")


def method_gamma(method: str, raw: dict) -> tuple[str, str]:
    if method == "AR":
        return "AR", ""
    family, gamma = method.split(" γ", 1)
    if gamma != raw["draft length"]:
        raise ValueError(f"Gamma differs from saved draft length: {method}")
    return family, gamma


def load_rows(source: Path) -> dict[tuple[int, str], dict]:
    with source.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    rows = {}
    for record in records:
        key = (int(record["batch size"]), method_name(record["methods"]))
        if key in rows:
            raise ValueError(f"Duplicate configuration: {key}")
        rows[key] = record
    expected = {(batch, method) for batch in BATCHES for method in METHODS}
    if set(rows) != expected:
        raise ValueError(f"Unexpected configurations: missing={expected - set(rows)}, extra={set(rows) - expected}")
    return rows


def family_color(method: str) -> str:
    if method in COLORS:
        return COLORS[method]
    return COLORS["PAD" if method.startswith("PAD ") else "SPLIT"]


def save_figure(fig, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(destination.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bar_grid(rows, field: str, ylabel: str, title: str, destination: Path,
             *, best_is_minimum: bool = False) -> None:
    fig, axes = plt.subplots(1, len(BATCHES), figsize=(17, 5.8), layout="constrained")
    for ax, batch in zip(axes, BATCHES, strict=True):
        values = [float(rows[batch, method][field]) for method in METHODS]
        bars = ax.bar(range(len(METHODS)), values, color=[family_color(m) for m in METHODS], width=0.75)
        winner = min(range(len(values)), key=values.__getitem__) if best_is_minimum else max(range(len(values)), key=values.__getitem__)
        bars[winner].set_edgecolor("black")
        bars[winner].set_linewidth(2)
        ax.axhline(values[0], color=COLORS["AR"], linestyle="--", linewidth=1, alpha=0.7)
        ax.set_title(f"Batch {batch}", fontsize=12, weight="bold")
        ax.set_xticks(range(len(METHODS)), SHORT, fontsize=8, rotation=35, ha="right")
        ax.set_ylim(0, max(values) * 1.16)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.set_ylabel(ylabel)
        for index, (bar, value) in enumerate(zip(bars, values, strict=True)):
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.018,
                    f"{value:.0f}", ha="center", va="bottom", fontsize=8,
                    weight="bold" if index == winner else "normal")
    fig.suptitle(title, fontsize=16, weight="bold")
    fig.legend(handles=[Patch(color=color, label="Fused SPLIT" if label == "SPLIT" else label)
                        for label, color in COLORS.items()],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.text(0.5, -0.15, SUBTITLE, ha="center", fontsize=9, color="#4a5568")
    save_figure(fig, destination)


def phase_grid(rows, fields: tuple[tuple[str, str], ...], *, title: str,
               destination: Path, fmt: str) -> None:
    """Each panel includes every method and batch, with values printed in cells."""
    import numpy as np

    fig, axes = plt.subplots(1, len(fields), figsize=(15.5, 6.8), layout="constrained")
    for ax, (column, panel) in zip(axes, fields, strict=True):
        values = np.array([[float(rows[batch, method][column]) for batch in BATCHES]
                           for method in METHODS])
        image = ax.imshow(values, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(BATCHES)), [str(batch) for batch in BATCHES])
        ax.set_yticks(range(len(METHODS)), METHODS)
        ax.set_xlabel("Batch size")
        ax.set_title(panel, weight="bold")
        midpoint = (values.min() + values.max()) / 2
        for row in range(len(METHODS)):
            for col in range(len(BATCHES)):
                value = values[row, col]
                ax.text(col, row, format(value, fmt), ha="center", va="center",
                        color="white" if value > midpoint else "black", fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.045, pad=0.025)
    fig.suptitle(title, fontsize=15, weight="bold")
    fig.text(0.5, -0.045, SUBTITLE, ha="center", fontsize=8, color="#4a5568")
    save_figure(fig, destination)


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def update_readme_table(path: Path, table: str) -> None:
    start = "<!-- BEGIN MAIN TABLE -->"
    end = "<!-- END MAIN TABLE -->"
    content = path.read_text(encoding="utf-8")
    if content.count(start) != 1 or content.count(end) != 1:
        raise ValueError(f"Missing or repeated table markers in {path}")
    before, remainder = content.split(start, 1)
    _, after = remainder.split(end, 1)
    path.write_text(f"{before}{start}\n{table}\n{end}{after}", encoding="utf-8")


def markdown_tables(rows: dict[tuple[int, str], dict], output_root: Path) -> None:
    def cell(raw: dict, value: str, ratio: str, *, digits: int = 1) -> str:
        return f"{float(raw[value]):.{digits}f} ({float(raw[ratio]):.2f}×)"

    tables = {
        "throughput": [
            "| Batch | Method | γ | E2E tok/s | First round tok/s | Later tok/s | Mean accepted length | Pass@1 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ],
        "per_token_latency": [
            "| Batch | Method | γ | First PTL, ms/token | Last PTL, ms/token | All PTL, ms/token | Mean accepted length | Pass@1 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ],
    }
    for batch in BATCHES:
        best_throughput = max(METHODS, key=lambda method: float(rows[batch, method]["e2e throughput"]))
        best_latency = min(METHODS, key=lambda method: float(rows[batch, method]["mean PTL all (ms/token)"]))
        for method in METHODS:
            raw = rows[batch, method]
            family, gamma = method_gamma(method, raw)
            name = "Fused SPLIT" if family == "SPLIT" else family
            identity = [str(batch), name, gamma or "—"]
            tail = [
                f"{float(raw['acceptance length']):.2f}" if raw["acceptance length"] else "—",
                f"{round(float(raw['pass@1']) * 160)}/160",
            ]
            throughput = identity + [
                cell(raw, "e2e throughput", "e2e speedup vs ar"),
                cell(raw, "first round throughput", "first round speedup vs ar"),
                cell(raw, "after first round throughput", "after first round speedup vs ar"),
            ] + tail
            latency = identity + [
                cell(raw, "mean PTL first (ms/token)", "mean PTL first speedup vs ar"),
                cell(raw, "mean PTL last (ms/token)", "mean PTL last speedup vs ar"),
                cell(raw, "mean PTL all (ms/token)", "mean PTL all speedup vs ar"),
            ] + tail
            for key, cells, winner in (
                ("throughput", throughput, best_throughput),
                ("per_token_latency", latency, best_latency),
            ):
                if method == winner:
                    cells = [f"**{value}**" for value in cells]
                tables[key].append("| " + " | ".join(cells) + " |")
    for key, lines in tables.items():
        path = output_root / key / "README.md"
        if path.exists():
            update_readme_table(path, "\n".join(lines))


def main() -> None:
    global SUBTITLE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--subtitle", help="Run settings to show below new figures")
    args = parser.parse_args()
    if args.subtitle:
        SUBTITLE = args.subtitle
    rows = load_rows(args.source)
    throughput = []
    latency = []
    for batch in BATCHES:
        for method in METHODS:
            raw = rows[batch, method]
            method_label, gamma = method_gamma(method, raw)
            identity = {"batch_size": batch, "method": method_label, "gamma": gamma}
            throughput.append({**identity,
                "e2e_tokens_per_second": raw["e2e throughput"],
                "e2e_speedup_vs_ar": raw["e2e speedup vs ar"],
                "first_round_tokens_per_second": raw["first round throughput"],
                "first_round_speedup_vs_ar": raw["first round speedup vs ar"],
                "later_rounds_tokens_per_second": raw["after first round throughput"],
                "later_rounds_speedup_vs_ar": raw["after first round speedup vs ar"],
                "mean_accepted_draft_length": raw["acceptance length"],
                "pass_at_1": raw["pass@1"],
            })
            latency.append({**identity,
                "first_mean_ms_per_token": raw["mean PTL first (ms/token)"],
                "first_speedup_vs_ar": raw["mean PTL first speedup vs ar"],
                "last_mean_ms_per_token": raw["mean PTL last (ms/token)"],
                "last_speedup_vs_ar": raw["mean PTL last speedup vs ar"],
                "all_mean_ms_per_token": raw["mean PTL all (ms/token)"],
                "all_speedup_vs_ar": raw["mean PTL all speedup vs ar"],
                "mean_accepted_draft_length": raw["acceptance length"],
                "pass_at_1": raw["pass@1"],
            })
    out = args.output_root
    write_csv(out / "throughput" / "table.csv", throughput)
    write_csv(out / "per_token_latency" / "table.csv", latency)
    bar_grid(rows, "e2e throughput", "Output tokens/s", "End-to-end output throughput",
             out / "throughput" / "e2e_throughput")
    phase_grid(rows, (
        ("e2e speedup vs ar", "End-to-end"),
        ("first round speedup vs ar", "First round"),
        ("after first round speedup vs ar", "Later rounds"),
    ), title="Throughput speedup over AR (higher is better)",
        destination=out / "throughput" / "phase_speedup", fmt=".2f")
    bar_grid(rows, "mean PTL all (ms/token)", "ms/generated token (lower is better)",
             "Mean per-token latency across requests", out / "per_token_latency" / "all_mean_ptl",
             best_is_minimum=True)
    phase_grid(rows, (
        ("mean PTL first (ms/token)", "First finished request"),
        ("mean PTL last (ms/token)", "Last finished request"),
        ("mean PTL all (ms/token)", "All requests"),
    ), title="Per-token latency in ms/token (lower is better)",
        destination=out / "per_token_latency" / "first_last_all_ptl", fmt=".1f")
    markdown_tables(rows, out)
    print(f"Generated two 27-row tables and four figures from {args.source}")


if __name__ == "__main__":
    main()
