"""Rebuild the timing table locally from downloaded per-batch JSONL records.

Usage: python -m experiments.timing.aggregate_raw_timing modal_runner/output/RUN_ID/RUN_ID
The optional HumanEval pass@1 report is discovered in the same run directory.
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def _raw_path(path: Path) -> Path:
    if path.is_file():
        return path
    matches = sorted(path.glob("*_timing_results.raw_batches.jsonl"))
    if len(matches) != 1:
        raise ValueError(f"Expected one raw timing file in {path}; found {len(matches)}")
    return matches[0]


def _read_records(path: Path, allow_partial: bool):
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records or records[0].get("kind") != "metadata" or records[0].get("schema_version") != 1:
        raise ValueError("Missing raw timing metadata or unsupported schema")
    metadata = records[0]
    batches = [record for record in records[1:] if record.get("kind") == "batch"]
    footers = [record for record in records[1:] if record.get("kind") == "complete"]
    if len(footers) > 1 or any(record.get("kind") not in {"batch", "complete"} for record in records[1:]):
        raise ValueError("Invalid raw timing record sequence")
    if not allow_partial:
        if len(footers) != 1 or records[-1] is not footers[0]:
            raise ValueError("Raw timing run is incomplete; use --allow-partial to inspect finished batches")
        if footers[0]["batch_records"] != len(batches):
            raise ValueError("Raw timing footer count differs from batch records")
    return metadata, batches


def _check_batch(record):
    counts = record["generated_token_counts"]
    times = record["completion_seconds"]
    prompts = record["prompt_token_counts"]
    ids = record["source_ids"]
    if not counts or len(counts) != len(times) or len(counts) != len(prompts) or len(counts) != len(ids):
        raise ValueError("Request counts, times, prompt lengths, and IDs differ")
    if any(n <= 0 for n in counts) or any(n <= 0 for n in prompts):
        raise ValueError("All requests need positive prompt and output lengths")
    elapsed = record["batch_elapsed_seconds"]
    if elapsed <= 0 or any(not math.isfinite(t) or t < 0 or t > elapsed + 0.001 for t in times):
        raise ValueError("Invalid completion time")
    if record["batch_size"] < len(counts) or len(set(ids)) != len(ids):
        raise ValueError("Invalid batch size or duplicate source ID")
    first_tokens = record["first_round_generated_tokens"]
    later_tokens = record["later_generated_tokens"]
    if first_tokens is not None and (
        later_tokens is None or sum(counts) != first_tokens + later_tokens
    ):
        raise ValueError("First and later token totals differ from generated tokens")


def _scores(path: Path | None):
    if path is None:
        return {}
    report = json.loads(path.read_text())
    result = {}
    for score in report["scores"]:
        key = (score["workload"], score["batch_size"], score["method"], score["gamma"], score["repetition"])
        if key in result:
            raise ValueError(f"Duplicate pass@1 score: {key}")
        result[key] = score["pass_at_1"]
    return result


def aggregate(path: Path, scores_path: Path | None = None, allow_partial: bool = False):
    path = _raw_path(path)
    metadata, batches = _read_records(path, allow_partial)
    protocol = metadata["protocol"]
    grouped = defaultdict(list)
    for batch in batches:
        _check_batch(batch)
        key = (batch["workload"], batch["batch_size"], batch["method"], batch["gamma"], batch["repetition"])
        grouped[key].append(batch)

    if not allow_partial:
        expected = {
            (workload, batch_size, method, gamma, repetition)
            for workload, batch_size in protocol["selected_workload_batch_pairs"]
            for method in protocol["methods"]
            for gamma in (
                [None] if method == "ar"
                else [protocol["adaptive_initial_draft_length"]]
                if method in protocol.get("adaptive_methods", [])
                else protocol["gammas"]
            )
            for repetition in range(protocol["repetitions"])
        }
        if set(grouped) != expected:
            raise ValueError(f"Raw timing configurations differ: missing={expected - set(grouped)}, extra={set(grouped) - expected}")

    if scores_path is None and path.parent.is_dir():
        found = sorted(path.parent.glob("bass_humaneval_pass1_*/bass_humaneval_pass1_report.json"))
        scores_path = found[0] if len(found) == 1 else None
    scores = _scores(scores_path)
    per_rep = {}
    for key, rows in grouped.items():
        workload, batch_size, method, gamma, repetition = key
        rows.sort(key=lambda row: row["input_batch"])
        if [row["input_batch"] for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"Missing or duplicate input batch for {key}")
        ids = [source for row in rows for source in row["source_ids"]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Repeated source ID in {key}")
        expected_inputs = protocol["timed_inputs_by_batch_size"][str(batch_size)]
        if not allow_partial and len(ids) != expected_inputs:
            raise ValueError(f"Expected {expected_inputs} inputs for {key}; found {len(ids)}")
        elapsed = sum(row["batch_elapsed_seconds"] for row in rows)
        output_tokens = sum(sum(row["generated_token_counts"]) for row in rows)
        first_seconds = [row["first_round_seconds"] for row in rows]
        later_seconds = [row["later_seconds"] for row in rows]
        ptl_first, ptl_last, ptl_all = [], [], []
        for row in rows:
            ptl = [1000 * t / n for t, n in zip(row["completion_seconds"], row["generated_token_counts"], strict=True)]
            first = min(range(len(ptl)), key=lambda i: (row["completion_seconds"][i], i))
            last = max(range(len(ptl)), key=lambda i: (row["completion_seconds"][i], i))
            ptl_first.append(ptl[first])
            ptl_last.append(ptl[last])
            ptl_all.extend(ptl)
        acceptance = [row["acceptance_summary"]["e2e"] for row in rows if row["acceptance_summary"] is not None]
        acceptance_rounds = sum(part["request_rounds"] for part in acceptance)
        accepted_drafts = sum(part["accepted_draft_tokens"] for part in acceptance)
        per_rep[key] = {
            "e2e throughput": output_tokens / elapsed,
            "first round throughput": (
                sum(row["first_round_generated_tokens"] for row in rows) / sum(first_seconds)
                if all(value is not None and value > 0 for value in first_seconds) else None
            ),
            "after first round throughput": (
                sum(row["later_generated_tokens"] for row in rows) / sum(later_seconds)
                if all(value is not None and value > 0 for value in later_seconds)
                and sum(row["later_generated_tokens"] for row in rows) > 0 else None
            ),
            "mean PTL first (ms/token)": statistics.mean(ptl_first),
            "mean PTL last (ms/token)": statistics.mean(ptl_last),
            "mean PTL all (ms/token)": statistics.mean(ptl_all),
            "acceptance length": (
                accepted_drafts / acceptance_rounds
                if acceptance_rounds else None
            ),
            "accepted draft tokens": accepted_drafts,
            "acceptance request rounds": acceptance_rounds,
            "pass@1": scores.get(key),
            "inputs": len(ids),
        }

    configs = defaultdict(list)
    for key, metrics in per_rep.items():
        configs[key[:4]].append(metrics)
    table = []
    for (workload, batch_size, method, gamma), repetitions in sorted(
        configs.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] != "ar", item[0][2], item[0][3] or 0)
    ):
        def combine(field, operation):
            values = [record[field] for record in repetitions]
            return operation(values) if all(value is not None for value in values) else ""

        table.append({
            "methods": method,
            "batch size": batch_size,
            "workload": workload,
            "gamma": gamma if gamma is not None else "",
            "repetitions": len(repetitions),
            "inputs per repetition": repetitions[0]["inputs"],
            "e2e throughput": combine("e2e throughput", statistics.median),
            "first round throughput": combine("first round throughput", statistics.median),
            "after first round throughput": combine("after first round throughput", statistics.median),
            "mean PTL first (ms/token)": combine("mean PTL first (ms/token)", statistics.mean),
            "mean PTL last (ms/token)": combine("mean PTL last (ms/token)", statistics.mean),
            "mean PTL all (ms/token)": combine("mean PTL all (ms/token)", statistics.mean),
            "acceptance length": (
                sum(record["accepted draft tokens"] for record in repetitions)
                / sum(record["acceptance request rounds"] for record in repetitions)
                if sum(record["acceptance request rounds"] for record in repetitions) else ""
            ),
            "pass@1": combine("pass@1", statistics.mean),
        })
    baselines = {
        (row["workload"], row["batch size"]): row
        for row in table if row["methods"] == "ar"
    }
    for row in table:
        baseline = baselines.get((row["workload"], row["batch size"]))
        for field, label in (
            ("e2e throughput", "e2e speedup vs ar"),
            ("first round throughput", "first round speedup vs ar"),
            ("after first round throughput", "after first round speedup vs ar"),
        ):
            value = row[field]
            reference = baseline[field] if baseline else ""
            row[label] = value / reference if value not in ("", None) and reference not in ("", None, 0) else ""
        for phase in ("first", "last", "all"):
            field = f"mean PTL {phase} (ms/token)"
            value = row[field]
            reference = baseline[field] if baseline else ""
            row[f"mean PTL {phase} speedup vs ar"] = (
                reference / value if value not in ("", None, 0) and reference not in ("", None) else ""
            )
    return table


def _throughput(value, baseline=None):
    if value == "" or value is None:
        return "n/a"
    label = f"{value:.1f} tok/s"
    if baseline not in ("", None, 0):
        label += f" ({value / baseline:.2f}×)"
    return label


def _ptl_pair(ar, pad, phase):
    name = f"mean PTL {phase} (ms/token)"
    ar_value = ar[name] if ar else ""
    pad_value = pad[name] if pad else ""
    if ar_value == "" and pad_value == "":
        return "n/a"
    ar_label = f"{ar_value:.2f}" if ar_value != "" else "n/a"
    pad_label = f"{pad_value:.2f}" if pad_value != "" else "n/a"
    speedup = f" ({ar_value / pad_value:.2f}×)" if ar_value not in ("", 0) and pad_value not in ("", 0) else ""
    return f"AR {ar_label} / PAD {pad_label} ms/token{speedup}"


def comparison_table(by_method):
    """Pair PAD and target-only AR at each batch size for presentation."""
    baseline = {(row["workload"], row["batch size"]): row for row in by_method if row["methods"] == "ar"}
    pad_rows = [row for row in by_method if row["methods"] == "pad"]
    workloads = {row["workload"] for row in by_method}
    gammas = {row["gamma"] for row in pad_rows}
    result = []
    for pad in pad_rows:
        ar = baseline.get((pad["workload"], pad["batch size"]))
        row = {"Batch": pad["batch size"]}
        if len(workloads) > 1:
            row["Workload"] = pad["workload"]
        if len(gammas) > 1:
            row["Gamma"] = pad["gamma"]
        for label, field in (
            ("E2E", "e2e throughput"),
            ("first round", "first round throughput"),
            ("later", "after first round throughput"),
        ):
            baseline_value = ar[field] if ar else None
            row[f"AR {label}"] = _throughput(baseline_value)
            row[f"PAD {label}"] = _throughput(pad[field], baseline_value)
        for phase in ("first", "last", "all"):
            row[f"{phase.capitalize()} mean PTL"] = _ptl_pair(ar, pad, phase)
        result.append(row)
    return result


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Raw JSONL file or downloaded run directory")
    parser.add_argument("--scores", type=Path, help="Optional pass@1 report JSON")
    parser.add_argument("--output", type=Path, help="Output CSV (default: next to raw JSONL)")
    parser.add_argument("--allow-partial", action="store_true", help="Aggregate batches from an interrupted run")
    args = parser.parse_args()
    raw = _raw_path(args.raw)
    table = aggregate(raw, args.scores, args.allow_partial)
    if not table:
        raise ValueError("No complete batch records found")
    output = args.output or raw.with_name("bass_recomputed_timing.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison = comparison_table(table)
    if not comparison:
        raise ValueError("No PAD configuration found for the paired AR/PAD table")
    _write_csv(output, comparison)
    numeric_output = output.with_name(output.stem + "_by_method.csv")
    _write_csv(numeric_output, table)
    markdown_output = output.with_suffix(".md")
    headers = list(comparison[0])
    markdown_output.write_text(
        "| " + " | ".join(headers) + " |\n"
        + "| " + " | ".join(["---"] * len(headers)) + " |\n"
        + "".join("| " + " | ".join(str(row[header]) for header in headers) + " |\n" for row in comparison),
        encoding="utf-8",
    )
    print(f"Recomputed {len(table)} configurations from {raw}")
    print(f"Saved paired table: {output}")
    print(f"Saved numeric by-method table: {numeric_output}")
    print(f"Saved Markdown table: {markdown_output}")


if __name__ == "__main__":
    main()
