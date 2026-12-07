#!/usr/bin/env python3
"""Render token-aligned, human-readable 3B pilot outputs beside AR."""

import argparse
import html
import json
from pathlib import Path

from tokenizers import Tokenizer


METHODS = ("ar", "upstream", "batch", "pad", "split")
LABELS = {"ar": "AR", "upstream": "Upstream", "batch": "BATCH",
          "pad": "PAD", "split": "SPLIT"}


def marked_parts(ids, reference, tokenizer):
    parts = []
    for position, token_id in enumerate(ids):
        text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
        different = position >= len(reference) or token_id != reference[position]
        parts.append((position, int(token_id), text, different))
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/qwen3b_focused/raw.json"))
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/qwen3b_focused"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    assert data["target"] == "Qwen/Qwen2.5-3B-Instruct"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    css = """body{font:14px system-ui,sans-serif;max-width:1600px;margin:auto;padding:24px;color:#243043}
    h1,h2{color:#193b62} .note{background:#edf4fa;padding:12px;border-radius:8px}
    .group{margin:28px 0 40px} .grid{display:grid;grid-template-columns:repeat(5,minmax(280px,1fr));gap:9px;overflow-x:auto}
    .card{border:1px solid #cbd5e1;border-radius:8px;padding:12px;min-height:120px}
    .name{font-weight:bold;margin-bottom:8px}.tokens{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.65 ui-monospace,monospace}
    .diff{background:#ffe8ac;color:#7b3300;font-weight:bold}.same{color:#536475}
    .summary{border-collapse:collapse}.summary td,.summary th{padding:6px 12px;border:1px solid #cbd5e1;text-align:left}
    """
    page = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
            "<title>Qwen2.5-3B generated-text comparison</title>", f"<style>{css}</style>",
            "<h1>Qwen2.5-3B: generated text beside AR</h1>",
            "<p class='note'>Each bracketed span [text] is a token ID that differs from AR at the "
            "same generated-token index. Hover over a token to see its ID and position. "
            "Differences after the first mismatch are positional, not an edit-distance alignment. "
            "Special tokens are shown. Each cell contains generated text only.</p>"]
    markdown = ["# Qwen2.5-3B generated text compared with AR", "",
                "Each `[text]` marks a token ID that differs from AR at the same generated-token index. "
                "Later differences are positional; special tokens are shown. All cells contain generated text only.", ""]
    summary = []
    for workload in ("similar", "mixed"):
        for batch_size in (1, 4, 8):
            rows = {row["method"]: row for row in data["rows"]
                    if row["workload"] == workload and row["batch_size"] == batch_size}
            for request in range(batch_size):
                source_id = rows["ar"]["source_ids"][request]
                reference = rows["ar"]["generated_token_ids"][request]
                title = f"{workload.title()} · BS{batch_size} · row {request} · source {source_id}"
                page.append(f"<section class='group'><h2>{html.escape(title)}</h2><div class='grid'>")
                markdown.extend([f"## {title}", "", "| AR | Upstream | BATCH | PAD | SPLIT |",
                                 "|---|---|---|---|---|"])
                md_cells = []
                for method in METHODS:
                    ids = rows[method]["generated_token_ids"][request]
                    parts = marked_parts(ids, reference, tokenizer)
                    first = next((pos for pos, _, _, differs in parts if differs), None)
                    if first is None and len(ids) != len(reference):
                        first = min(len(ids), len(reference))
                    if first is not None:
                        summary.append((workload, batch_size, request, method, first))
                    badge = "same IDs" if first is None else f"first difference: token {first}"
                    page.append(f"<div class='card'><div class='name'>{LABELS[method]} — {badge}</div><div class='tokens'>")
                    snippets = []
                    for position, token_id, text, different in parts:
                        visible = f"[{text}]" if different else text
                        snippets.append(visible)
                        class_name = "diff" if different else "same"
                        page.append(f"<span class='{class_name}' title='index {position}, ID {token_id}'>"
                                    f"{html.escape(visible)}</span>")
                    page.append("</div></div>")
                    md_cells.append("<code>" + html.escape("".join(snippets)) + "</code>")
                page.append("</div></section>")
                markdown.extend(["| " + " | ".join(md_cells) + " |", ""])

    page.insert(5, f"<p>{len(summary)} method/request mismatches across 26 request instances.</p>")
    page.append("<h2>First mismatches</h2><table class='summary'><tr><th>Workload</th>"
                "<th>Batch</th><th>Row</th><th>Method</th><th>Token index</th></tr>")
    markdown.extend(["## First mismatches", "", "| Workload | Batch | Row | Method | Token index |",
                     "|---|---:|---:|---|---:|"])
    for workload, batch_size, request, method, first in summary:
        page.append(f"<tr><td>{workload}</td><td>{batch_size}</td><td>{request}</td>"
                    f"<td>{LABELS[method]}</td><td>{first}</td></tr>")
        markdown.append(f"| {workload} | {batch_size} | {request} | {LABELS[method]} | {first} |")
    page.append("</table></html>")
    html_path = args.output_dir / "text_comparison.html"
    md_path = args.output_dir / "text_comparison.md"
    html_path.write_text("\n".join(page) + "\n")
    md_path.write_text("\n".join(markdown) + "\n")
    print(f"Rendered {len(summary)} method/request mismatches: {html_path}, {md_path}")


if __name__ == "__main__":
    main()
