#!/usr/bin/env python3
"""Fill slides 23-27 of the BASS reproduction deck from recorded artifacts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "presentation" / "LV-LAB_ BASS REPRODUCTION.pptx"
BACKUP = ROOT / "presentation" / "LV-LAB_ BASS REPRODUCTION.before-results.pptx"
GENERATED = ROOT / "presentation" / "generated"

PERF_DIR = ROOT / "kaggle-output" / "20261126-102115-artifacts"
TRACE_DIR = ROOT / "kaggle-output" / "20261126-215010-artifacts"
ADAPT_DIR = ROOT / "kaggle-output" / "20261125-161737-artifacts"
CORRECT_DIR = ROOT / "kaggle-output" / "20261125-204555-artifacts"

FONT = "Google Sans"
NAVY = RGBColor(40, 48, 70)
PURPLE = RGBColor(92, 45, 145)
PURPLE_LIGHT = RGBColor(239, 232, 248)
BLUE = RGBColor(76, 120, 168)
BLUE_LIGHT = RGBColor(230, 239, 249)
ORANGE = RGBColor(245, 124, 0)
ORANGE_LIGHT = RGBColor(255, 239, 220)
GREEN = RGBColor(76, 159, 80)
GREEN_LIGHT = RGBColor(229, 244, 230)
RED = RGBColor(194, 68, 68)
GRAY = RGBColor(97, 105, 120)
LIGHT_GRAY = RGBColor(244, 246, 249)
MID_GRAY = RGBColor(218, 222, 229)
WHITE = RGBColor(255, 255, 255)


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def remove_body(slide):
    """Keep the existing title shape and remove all placeholder slide content."""
    for shape in list(slide.shapes)[1:]:
        element = shape._element
        element.getparent().remove(element)


def set_text_style(paragraph, size=12, color=NAVY, bold=False, align=PP_ALIGN.LEFT):
    paragraph.alignment = align
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)
    paragraph.line_spacing = 1.0
    for run in paragraph.runs:
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color


def add_text(slide, text, x, y, w, h, *, size=12, color=NAVY, bold=False,
             align=PP_ALIGN.LEFT, fill=None, line=None, margin=0.08,
             valign=MSO_ANCHOR.MIDDLE, radius=False):
    if fill is not None or line is not None:
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
        if fill is None:
            shape.fill.background()
        else:
            shape.fill.solid()
            shape.fill.fore_color.rgb = fill
        if line is None:
            shape.line.fill.background()
        else:
            shape.line.color.rgb = line
            shape.line.width = Pt(1)
        tf = shape.text_frame
    else:
        shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin / 2)
    tf.vertical_anchor = valign
    lines = text.split("\n")
    for index, line_text in enumerate(lines):
        paragraph = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        paragraph.text = line_text
        set_text_style(paragraph, size=size, color=color, bold=bold, align=align)
    return shape


def add_arrow(slide, x1, y1, x2, y2, color=GRAY):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    line.line.color.rgb = color
    line.line.width = Pt(1.5)
    line.line.end_arrowhead = True
    return line


def format_cell(cell, text, *, size=10, bold=False, color=NAVY, fill=WHITE,
                align=PP_ALIGN.CENTER):
    cell.text = str(text)
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    cell.margin_left = cell.margin_right = Inches(0.03)
    cell.margin_top = cell.margin_bottom = Inches(0.02)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for paragraph in cell.text_frame.paragraphs:
        set_text_style(paragraph, size=size, color=color, bold=bold, align=align)


def add_table(slide, x, y, w, h, headers, rows, widths=None, row_colors=None,
              font_size=10):
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h)
    )
    table = shape.table
    if widths:
        for column, width in zip(table.columns, widths):
            column.width = Inches(width)
    for j, header in enumerate(headers):
        format_cell(table.cell(0, j), header, size=font_size, bold=True, color=WHITE, fill=PURPLE)
    for i, row in enumerate(rows, start=1):
        fill = row_colors[i - 1] if row_colors else (WHITE if i % 2 else LIGHT_GRAY)
        for j, value in enumerate(row):
            format_cell(
                table.cell(i, j), value, size=font_size,
                bold=(j == 0), fill=fill,
                align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER,
            )
    return table


def add_metric(slide, x, y, w, h, value, label, color):
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_GRAY
    box.line.color.rgb = MID_GRAY
    tf = box.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.05)
    p = tf.paragraphs[0]
    p.text = value
    set_text_style(p, size=20, color=color, bold=True, align=PP_ALIGN.CENTER)
    p2 = tf.add_paragraph()
    p2.text = label
    set_text_style(p2, size=9, color=GRAY, align=PP_ALIGN.CENTER)


def build_adaptive_figure(adaptive, path: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
    })
    fig = plt.figure(figsize=(15.5, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85])
    ax_sweep = fig.add_subplot(gs[0, 0])
    ax_test = fig.add_subplot(gs[0, 1])
    ax_trace = fig.add_subplot(gs[1, :])

    colors = {"similar": "#4C78A8", "mixed": "#F58518"}
    for workload in ("similar", "mixed"):
        records = [r for r in adaptive["development_sweep"] if r["workload"] == workload]
        records.sort(key=lambda r: r["gamma"])
        xs = [r["gamma"] for r in records]
        ys = [r["output_tokens_per_second"] for r in records]
        ax_sweep.plot(xs, ys, marker="o", linewidth=2.2, color=colors[workload], label=workload.title())
        chosen = adaptive["selected_fixed_gamma"][workload]
        record = next(r for r in records if r["gamma"] == chosen)
        ax_sweep.scatter([chosen], [record["output_tokens_per_second"]], s=130,
                         facecolors="none", edgecolors=colors[workload], linewidths=2.5)
        ax_sweep.annotate(f"selected γ={chosen}", (chosen, record["output_tokens_per_second"]),
                          xytext=(7, 7), textcoords="offset points", color=colors[workload], fontsize=8)
    ax_sweep.set_title("Development sweep (16 prompts/workload, 1 run)")
    ax_sweep.set_xlabel("Fixed draft length γ")
    ax_sweep.set_ylabel("Output tokens/s")
    ax_sweep.set_xticks(range(1, 9))
    ax_sweep.grid(axis="y", alpha=0.25)
    ax_sweep.legend(frameon=False)

    workloads = ["similar", "mixed"]
    fixed = []
    dynamic = []
    ratios = []
    for workload in workloads:
        fr = next(r for r in adaptive["test_comparison"]
                  if r["workload"] == workload and r["policy"] == "selected_fixed")
        ar = next(r for r in adaptive["test_comparison"]
                  if r["workload"] == workload and r["policy"] == "adaptive")
        fixed.append(fr["median_output_tokens_per_second"])
        dynamic.append(ar["median_output_tokens_per_second"])
        ratios.append(ar["speedup_over_selected_fixed"])
    x = np.arange(2)
    width = 0.34
    bars_fixed = ax_test.bar(x - width / 2, fixed, width, color="#4C78A8", label="Selected fixed γ")
    bars_dynamic = ax_test.bar(x + width / 2, dynamic, width, color="#54A24B", label="Adaptive Algorithm 1")
    ax_test.set_xticks(x, ["Similar", "Mixed"])
    ax_test.set_ylabel("Median output tokens/s")
    ax_test.set_title("Held-out test (64 prompts/workload, median of 3)")
    ax_test.grid(axis="y", alpha=0.25)
    ax_test.legend(frameon=False)
    for bars in (bars_fixed, bars_dynamic):
        ax_test.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    for i, ratio in enumerate(ratios):
        ax_test.text(i + width / 2, dynamic[i] * 0.50, f"{ratio:.3f}× fixed",
                     ha="center", va="center", rotation=90, color="white", fontsize=8, fontweight="bold")

    for workload in workloads:
        trace = adaptive["gamma_traces"][workload][:16]
        rounds = [r["round"] for r in trace]
        gamma_after = [r["gamma_after"] for r in trace]
        ax_trace.step(rounds, gamma_after, where="post", linewidth=2.1,
                      color=colors[workload], label=workload.title())
        ax_trace.scatter(rounds, gamma_after, s=18, color=colors[workload])
    ax_trace.set_title("Short Algorithm 1 trace (γ after each round)")
    ax_trace.set_xlabel("Speculative round")
    ax_trace.set_ylabel("Next γ")
    ax_trace.set_yticks(range(1, 9))
    ax_trace.set_ylim(0.5, 8.5)
    ax_trace.grid(alpha=0.25)
    ax_trace.legend(frameon=False, ncol=2, loc="lower right")

    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def fill_correctness(slide, correctness):
    remove_body(slide)
    steps = [
        "32 prompts\nBS 1 / 4 / 8",
        "Compare AR, PAD, SPLIT\nfind first mismatch",
        "Capture logits, cache,\nmask and positions",
        "Compare disputed attention\nwith float64 reference",
    ]
    xs = [0.35, 2.75, 5.15, 7.55]
    fills = [BLUE_LIGHT, ORANGE_LIGHT, PURPLE_LIGHT, GREEN_LIGHT]
    lines = [BLUE, ORANGE, PURPLE, GREEN]
    for i, (text, x, fill, line) in enumerate(zip(steps, xs, fills, lines)):
        add_text(slide, text, x, 1.05, 2.05, 0.62, size=10, bold=True,
                 align=PP_ALIGN.CENTER, fill=fill, line=line, radius=True)
        if i < len(steps) - 1:
            add_arrow(slide, x + 2.07, 1.36, xs[i + 1] - 0.07, 1.36)

    exact = {"PAD": {1: [0, 0], 4: [0, 0], 8: [0, 0]},
             "SPLIT": {1: [0, 0], 4: [0, 0], 8: [0, 0]}}
    for batch in correctness["batches"]:
        bs = batch["batch_size"]
        for method in exact:
            values = list(batch["mismatches"][method].values())
            exact[method][bs][0] += sum(v is None for v in values)
            exact[method][bs][1] += len(values)
    rows = [
        ["Target-only AR", "8 / 8", "8 / 8", "16 / 16"],
        ["PAD", *(f"{exact['PAD'][bs][0]} / {exact['PAD'][bs][1]}" for bs in (1, 4, 8))],
        ["SPLIT", *(f"{exact['SPLIT'][bs][0]} / {exact['SPLIT'][bs][1]}" for bs in (1, 4, 8))],
    ]
    add_text(slide, "Exact token-ID matches vs target-only AR", 0.35, 1.82, 4.55, 0.30,
             size=12, bold=True)
    add_table(slide, 0.35, 2.12, 4.55, 1.62,
              ["Method", "BS1", "BS4", "BS8"], rows,
              widths=[1.65, 0.95, 0.95, 1.0], font_size=10)

    summary = correctness["summary"]
    add_text(slide, "First-mismatch evidence", 5.15, 1.82, 4.5, 0.30,
             size=12, bold=True)
    add_metric(slide, 5.15, 2.12, 2.08, 0.72, str(summary["mismatch_records"]), "mismatch records", PURPLE)
    add_metric(slide, 7.42, 2.12, 2.08, 0.72, str(summary["numerically_supported"]), "numerically supported", GREEN)
    add_metric(slide, 5.15, 3.02, 2.08, 0.72, str(summary["structural_failures"]), "structural failures", RED)
    add_metric(slide, 7.42, 3.02, 2.08, 0.72, str(summary["unexplained"]), "unexplained", RED)

    add_text(
        slide,
        "Result: exact sequence equality is frequently broken by BF16 near-tie argmax flips, "
        "but every observed first mismatch had an identical committed prefix, valid cache/mask/position "
        "geometry, and numerical support from the disputed-query attention/logit evidence.",
        0.35, 4.05, 9.30, 0.80, size=10.5, color=NAVY, fill=GREEN_LIGHT, line=GREEN, radius=True,
    )
    add_text(slide, "Evidence: bass_mismatch_evidence_32.json · 47/47 classified, 0 structural failures",
             0.35, 4.94, 9.30, 0.28, size=8.5, color=GRAY, align=PP_ALIGN.CENTER)


def fill_performance(slide, perf):
    remove_body(slide)
    image = PERF_DIR / "bass_main_throughput.png"
    slide.shapes.add_picture(str(image), Inches(0.35), Inches(1.02), width=Inches(9.30))
    add_text(
        slide,
        "T4 BF16 · 64 held-out prompts/workload · γ=4 · 3 repetitions. "
        "PAD peaks at 1.080× AR (similar BS4) and 1.049× (mixed BS4); "
        "SPLIT remains launch/compaction bound.",
        0.35, 4.72, 9.30, 0.55, size=9.5, color=NAVY,
        fill=BLUE_LIGHT, line=BLUE, radius=True, align=PP_ALIGN.CENTER,
    )


def fill_microbenchmark(slide, perf):
    remove_body(slide)
    image = PERF_DIR / "bass_attention_microbenchmark.png"
    slide.shapes.add_picture(str(image), Inches(0.20), Inches(1.02), height=Inches(4.12))

    records = perf["table_2_attention_microbenchmark"]
    def find(pattern, query, backend):
        return next(r for r in records if r["batch_size"] == 8 and r["pattern"] == pattern
                    and r["query_length"] == query and r["backend"] == backend)

    rows = []
    for pattern, label in (("uniform", "U"), ("mixed", "M")):
        for query in (1, 5):
            pad = find(pattern, query, "PAD")
            split = find(pattern, query, "SPLIT")
            rows.append([
                f"{label}, Q={query}",
                f"{pad['padding_fraction']:.0%}",
                f"{pad['elapsed_microseconds']/1000:.3f}",
                f"{split['elapsed_microseconds']/1000:.3f}",
                f"{split['ratio_over_pad']:.2f}×",
            ])
    add_text(slide, "BS8 latency summary (ms/call)", 6.58, 1.10, 3.10, 0.32,
             size=11.5, bold=True, align=PP_ALIGN.CENTER)
    add_table(slide, 6.58, 1.45, 3.10, 1.72,
              ["KV", "pad", "PAD", "SPLIT", "S/P"], rows,
              widths=[0.72, 0.52, 0.60, 0.70, 0.56], font_size=8.5)
    max_pad_error = max(r["relative_l2_error"] for r in records if r["backend"] == "PAD")
    max_split_error = max(r["relative_l2_error"] for r in records if r["backend"] == "SPLIT")
    add_text(
        slide,
        f"Numerical check\nPAD max relative L2: {max_pad_error:.2e}\n"
        f"SPLIT max relative L2: {max_split_error:.1e}\n\n"
        "Uniform KV: 0% padding\nMixed KV: [128,256,640,1024], 50% padding",
        6.58, 3.38, 3.10, 1.48, size=9.3, color=NAVY,
        fill=GREEN_LIGHT, line=GREEN, radius=True, align=PP_ALIGN.CENTER,
    )
    add_text(slide, "SPLIT launches 8 attention kernels/call versus PAD's 1; saved padding work does not repay launch overhead on T4.",
             6.58, 4.96, 3.10, 0.34, size=8.4, color=GRAY, align=PP_ALIGN.CENTER)


def fill_bottleneck(slide, trace):
    remove_body(slide)
    rows = []
    for workload in ("similar", "mixed"):
        for method in ("pad", "split"):
            record = next(r for r in trace["configurations"]
                          if r["workload"] == workload and r["method"] == method)
            step = record["decoding_step_summary"]
            rows.append([
                workload.title(), method.upper(),
                step["physical_batched_target_forward_calls"],
                f"{step['tokens_per_logical_target_step']:.2f}",
                f"{step['logical_target_step_reduction_vs_ar']:.1%}",
                f"{step['draft_acceptance_rate']:.1%}",
                f"{record['median_output_tokens_per_second']:.2f}",
                f"{record['speedup_over_same_batch_ar']:.3f}×",
            ])
    add_table(
        slide, 0.30, 1.08, 9.40, 1.82,
        ["Workload", "Method", "Target\nforwards", "Tokens /\nstep", "Step\nreduction", "Draft\naccept.", "Tokens/s", "vs AR"],
        rows, widths=[1.25, 0.95, 1.30, 1.15, 1.35, 1.25, 1.15, 1.00], font_size=8.8,
        row_colors=[ORANGE_LIGHT, GREEN_LIGHT, ORANGE_LIGHT, GREEN_LIGHT],
    )

    add_text(slide, "Draft quality is not the primary failure", 0.30, 3.16, 2.92, 0.36,
             size=10.5, bold=True, color=WHITE, fill=PURPLE, line=PURPLE, radius=True, align=PP_ALIGN.CENTER)
    add_text(slide, "PAD/SPLIT generate 2.98–3.12 tokens per logical target step and remove 66–68% of AR target steps.",
             0.30, 3.52, 2.92, 1.05, size=9.4, fill=PURPLE_LIGHT, line=PURPLE, radius=True, align=PP_ALIGN.CENTER)

    add_text(slide, "PAD residual cost", 3.54, 3.16, 2.92, 0.36,
             size=10.5, bold=True, color=WHITE, fill=ORANGE, line=ORANGE, radius=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Assistant drafting, γ+1 verification, cache/token packing and Python scalar synchronizations offset fewer target calls.",
             3.54, 3.52, 2.92, 1.05, size=9.4, fill=ORANGE_LIGHT, line=ORANGE, radius=True, align=PP_ALIGN.CENTER)

    add_text(slide, "SPLIT-specific cost", 6.78, 3.16, 2.92, 0.36,
             size=10.5, bold=True, color=WHITE, fill=GREEN, line=GREEN, radius=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Each layer pays 8 row selections/compactions, 8 SDPA launches, stream joins and concatenation; microbench: 2.93–6.15× PAD attention.",
             6.78, 3.52, 2.92, 1.05, size=9.2, fill=GREEN_LIGHT, line=GREEN, radius=True, align=PP_ALIGN.CENTER)

    add_text(slide, "Focused trace: BS8, one 16-token batch/workload, T4. Use for diagnosis; slide 24 contains final 128-token throughput.",
             0.35, 4.86, 9.30, 0.30, size=8.5, color=GRAY, align=PP_ALIGN.CENTER)


def fill_adaptive(slide, adaptive, figure_path):
    remove_body(slide)
    slide.shapes.add_picture(str(figure_path), Inches(0.35), Inches(1.02), width=Inches(9.30))
    add_text(
        slide,
        "Selected fixed γ: similar=1, mixed=2. Adaptive is deterministic but slower: "
        "0.759× and 0.841× selected fixed, respectively.",
        0.35, 5.00, 9.30, 0.32, size=8.8, color=GRAY, align=PP_ALIGN.CENTER,
    )


def main():
    GENERATED.mkdir(parents=True, exist_ok=True)
    performance = load_json(PERF_DIR / "bass_performance_tables.json")
    trace = load_json(TRACE_DIR / "bass_trace_timing_results.json")
    adaptive = load_json(ADAPT_DIR / "bass_adaptive_results.json")
    correctness = load_json(CORRECT_DIR / "bass_mismatch_evidence_32.json")

    adaptive_figure = GENERATED / "adaptive_results.png"
    build_adaptive_figure(adaptive, adaptive_figure)

    if not BACKUP.exists():
        shutil.copy2(DECK, BACKUP)

    presentation = Presentation(DECK)
    fill_correctness(presentation.slides[22], correctness)
    fill_performance(presentation.slides[23], performance)
    fill_microbenchmark(presentation.slides[24], performance)
    fill_bottleneck(presentation.slides[25], trace)
    fill_adaptive(presentation.slides[26], adaptive, adaptive_figure)

    temporary = DECK.with_suffix(".tmp.pptx")
    presentation.save(temporary)
    temporary.replace(DECK)
    print(DECK)


if __name__ == "__main__":
    main()
