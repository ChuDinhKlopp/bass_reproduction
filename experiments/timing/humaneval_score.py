"""Score saved AR/PAD/SPLIT continuations with the official HumanEval pass@1 evaluator.

Run after timing so decoding, text conversion, and test execution do not enter
the measured inference intervals. One saved continuation is one attempt.
"""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

from human_eval.data import read_problems, stream_jsonl
from human_eval.evaluation import evaluate_functional_correctness

SCORED_METHODS = {
    "ar", "pad", "pad_cache_no_zero_ablation", "pad_target_cache_holes", "pad_cache_packed", "split",
    "split_fused_ragged", "split_full_mask_single_stream",
    "pad_adaptive", "split_adaptive",
}


def _completion_for_humaneval(raw_text: str, entry_point: str) -> str:
    """Convert a chat answer into the suffix expected by HumanEval's prompt.

    Keep all generated code. Remove only an opening Markdown fence, its
    closing fence, and a duplicate first-line definition of the same function.
    """
    code = raw_text
    if code.lstrip().startswith("```"):
        fenced = code.lstrip().split("\n", 1)
        code = fenced[1].split("```", 1)[0] if len(fenced) == 2 else ""
    code = code.lstrip("\n")
    duplicate_definition = re.match(rf"def\s+{re.escape(entry_point)}\b[^\n]*:\s*\n", code)
    if duplicate_definition:
        code = code[duplicate_definition.end():]
    return code


def _rate(value, baseline=None):
    if value is None:
        return "n/a"
    result = f"{value:.1f} tok/s"
    if baseline is not None:
        result += f" ({value / baseline:.2f}x)"
    return result


def _speedup(value, baseline, *, lower_is_better=False):
    if value in (None, "", 0) or baseline in (None, "", 0):
        return ""
    return baseline / value if lower_is_better else value / baseline


def score_timing_results(timing_path: Path, output_dir: Path):
    timing = json.loads(timing_path.read_text())
    protocol = timing["protocol"]
    task_count = protocol["available_test_inputs_per_workload"]
    if not protocol["all_humaneval_rows"] or task_count not in (160, 164):
        raise ValueError("HumanEval pass@1 requires the selected 160- or 164-task timing run")
    problems = read_problems()
    if len(problems) != 164:
        raise RuntimeError("The official HumanEval evaluator did not load 164 problems")

    output_dir.mkdir(parents=True, exist_ok=True)
    task_ids = list(problems)[:task_count]
    if task_ids != [f"HumanEval/{index}" for index in range(task_count)]:
        raise RuntimeError("Official HumanEval task order does not match the frozen first-task selection")
    evaluator_kwargs = {}
    if task_count < len(problems):
        # The official evaluator requires every problem in its problem file to
        # have a completion. Keep its original test cases for the selected tasks.
        selected_problems = output_dir / f"HumanEval_first{task_count}_problems.jsonl"
        with selected_problems.open("w", encoding="utf-8") as handle:
            for task_id in task_ids:
                handle.write(json.dumps(problems[task_id], ensure_ascii=False) + "\n")
        evaluator_kwargs["problem_file"] = str(selected_problems)
    scored = []
    for config in timing["configurations"]:
        if config["method"] not in SCORED_METHODS:
            continue
        for repetition, sample_file in enumerate(config["completion_files"]):
            samples = list(stream_jsonl(sample_file))
            if len(samples) != task_count or {sample["task_id"] for sample in samples} != set(task_ids):
                raise ValueError(f"Samples must contain exactly one completion per task: {sample_file}")
            evaluated_file = output_dir / (Path(sample_file).stem + ".normalized.jsonl")
            with evaluated_file.open("w", encoding="utf-8") as handle:
                for sample in samples:
                    raw = sample["completion"]
                    normalized = _completion_for_humaneval(
                        raw, problems[sample["task_id"]]["entry_point"]
                    )
                    handle.write(json.dumps({
                        **sample, "raw_completion": raw, "completion": normalized
                    }, ensure_ascii=False) + "\n")
            gamma_label = (
                "adaptive (initial 4)" if config["method"] in {"pad_adaptive", "split_adaptive"}
                else config["gamma"] if config["gamma"] is not None else "n/a"
            )
            print(
                f"HUMANEVAL SCORE START {config['method']} gamma={gamma_label} "
                f"BS={config['batch_size']} rep={repetition}", flush=True,
            )
            estimate = evaluate_functional_correctness(
                str(evaluated_file), k=[1], n_workers=4, timeout=3.0, **evaluator_kwargs
            )
            result_file = str(evaluated_file) + "_results.jsonl"
            results = list(stream_jsonl(result_file))
            passed = sum(bool(row["passed"]) for row in results)
            pass_at_1 = float(estimate["pass@1"])
            if len(results) != task_count or abs(pass_at_1 - passed / task_count) > 1e-12:
                raise RuntimeError(f"HumanEval evaluator result count disagrees with pass@1: {sample_file}")
            scored.append({
                "method": config["method"], "batch_size": config["batch_size"],
                "workload": config["workload"], "gamma": config["gamma"],
                "repetition": repetition, "passed": passed, "total": task_count,
                "pass_at_1": pass_at_1, "samples": sample_file,
                "evaluated_samples": str(evaluated_file), "results": result_file,
            })
            print(f"HUMANEVAL SCORE {config['method']} gamma={gamma_label} BS={config['batch_size']} "
                  f"rep={repetition} pass@1={passed}/{task_count} ({pass_at_1:.2%})", flush=True)

    ar_by_pair = {
        (item["workload"], item["batch_size"]): item
        for item in timing["configurations"] if item["method"] == "ar"
    }
    multiple_gammas = len({
        item["gamma"] for item in timing["configurations"]
        if item["method"] in SCORED_METHODS - {"ar"}
    }) > 1
    adaptive_variants = any(
        item["method"] in {"pad_adaptive", "split_adaptive"}
        for item in timing["configurations"]
    )
    generic_table = adaptive_variants or any(
        item["method"] not in {"ar", "pad"} for item in timing["configurations"]
    ) or not any(item["method"] == "pad" for item in timing["configurations"])
    table_rows = []
    for pad in (
        item for item in timing["configurations"]
        if item["method"] == "pad" and not generic_table
    ):
        ar = ar_by_pair.get((pad["workload"], pad["batch_size"]))

        def pass1(method):
            values = [item["pass_at_1"] for item in scored
                      if item["method"] == method and item["batch_size"] == pad["batch_size"]
                      and item["workload"] == pad["workload"]
                      and (method == "ar" or item["gamma"] == pad["gamma"])]
            if len(values) != protocol["repetitions"]:
                raise RuntimeError(f"Missing pass@1 repetitions for {method} BS={pad['batch_size']}")
            return statistics.mean(values)

        ar_pass, pad_pass = (pass1("ar") if ar is not None else None), pass1("pad")
        ar_e2e = ar["median_output_tokens_per_second"] if ar is not None else None
        pad_e2e = pad["median_output_tokens_per_second"]
        ar_prefill = ar["median_prefill_prompt_tokens_per_second"] if ar is not None else None
        pad_prefill = pad["median_prefill_prompt_tokens_per_second"]
        ar_decode = ar["median_decode_output_tokens_per_second"] if ar is not None else None
        pad_decode = pad["median_decode_output_tokens_per_second"]
        ar_first = (
            statistics.median(rep["first_round_output_tokens_per_second"] for rep in ar["repetitions"])
            if ar is not None else None
        )
        pad_first = statistics.median(
            rep["first_round_output_tokens_per_second"] for rep in pad["repetitions"]
        )
        ar_ptl = ar.get("mean_per_token_latency_ms") if ar is not None else None
        pad_ptl = pad.get("mean_per_token_latency_ms")

        def ptl_pair(phase):
            if ar_ptl is None or pad_ptl is None:
                return "n/a"
            ar_value, pad_value = ar_ptl[phase], pad_ptl[phase]
            return f"AR {ar_value:.2f} / PAD {pad_value:.2f} ms/token ({ar_value / pad_value:.2f}x)"

        table_rows.append({
            "batch": pad["batch_size"], "workload": pad["workload"], "gamma": pad["gamma"],
            "ar_e2e": _rate(ar_e2e), "pad_e2e": _rate(pad_e2e, ar_e2e),
            "ar_prefill": _rate(ar_prefill), "pad_prefill": _rate(pad_prefill, ar_prefill),
            "ar_decode": _rate(ar_decode), "pad_decode": _rate(pad_decode, ar_decode),
            "ar_first": _rate(ar_first), "pad_first": _rate(pad_first, ar_first),
            "ar_later": _rate(ar_decode), "pad_later": _rate(pad_decode, ar_decode),
            "first_ptl": ptl_pair("first"),
            "last_ptl": ptl_pair("last"),
            "all_ptl": ptl_pair("all"),
            "pass@1": (
                f"AR {ar_pass:.2%} / PAD {pad_pass:.2%}"
                if ar_pass is not None else f"PAD {pad_pass:.2%}"
            ),
            "ar_pass_at_1": ar_pass, "pad_pass_at_1": pad_pass,
        })

    if generic_table:
        for config in timing["configurations"]:
            if config["method"] not in SCORED_METHODS:
                continue
            matching_scores = [
                item["pass_at_1"] for item in scored
                if item["method"] == config["method"]
                and item["batch_size"] == config["batch_size"]
                and item["workload"] == config["workload"]
                and item["gamma"] == config["gamma"]
            ]
            if len(matching_scores) != protocol["repetitions"]:
                raise RuntimeError(f"Missing pass@1 for {config['method']} BS={config['batch_size']}")
            repetitions = config["repetitions"]
            acceptance = config.get("acceptance_summary")
            table_rows.append({
                "method": config["method"],
                "draft_length": (
                    f"adaptive (initial {protocol.get('adaptive_initial_draft_length', config['gamma'])})"
                    if config.get("adaptive_draft_length")
                    else config["gamma"] if config["gamma"] is not None else "n/a"
                ),
                "batch": config["batch_size"],
                "e2e": _rate(config["median_output_tokens_per_second"]),
                "first_round": _rate(statistics.median(
                    rep["first_round_output_tokens_per_second"] for rep in repetitions
                )),
                "later": _rate(config["median_decode_output_tokens_per_second"]),
                "acceptance_length": (
                    acceptance["e2e"]["mean_accepted_draft_length"]
                    if acceptance is not None else "n/a"
                ),
                "pass@1": f"{statistics.mean(matching_scores):.2%}",
            })

    payload = {
        "evaluator": f"openai/human-eval 1.0.3, first {task_count} official tasks and tests",
        "task_count": task_count,
        "completion_policy": "raw text preserved; remove enclosing Markdown code fence and a repeated leading definition of the task entry point before appending to the official prompt",
        "timeout_seconds_per_task": 3.0, "cpu_workers": 4,
        "timing_result": str(timing_path), "scores": scored, "table": table_rows,
    }
    json_path = output_dir / "bass_humaneval_pass1_report.json"
    markdown_path = output_dir / "bass_humaneval_pass1_report.md"
    csv_path = output_dir / "bass_humaneval_pass1_report.csv"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    if generic_table:
        columns = ["method", "draft_length", "batch", "e2e", "first_round", "later", "acceptance_length", "pass@1"]
        headers = ["Method", "Draft length", "Batch", "E2E", "First round", "Later rounds", "Mean accepted draft length", "pass@1"]
    else:
        columns = ["batch", "ar_e2e", "pad_e2e", "ar_first", "pad_first",
                   "ar_later", "pad_later", "first_ptl", "last_ptl", "all_ptl", "pass@1"]
        headers = ["Batch", "AR E2E", "PAD E2E", "AR first round", "PAD first round",
                   "AR later", "PAD later", "First mean PTL", "Last mean PTL", "All mean PTL",
                   "pass@1 (AR / PAD)" if ar_by_pair else "pass@1 (PAD)"]
    if multiple_gammas and not generic_table:
        columns.insert(1, "gamma")
        headers.insert(1, "Draft length")
    lines = [f"# HumanEval timing and pass@1 (first {task_count} tasks)", "",
             f"Decoding: {protocol['sampling']}. One continuation per task per repetition. E2E, first-round, and later throughput use generated tokens/s; PTL uses ms/generated token.",
             "Pass@1 removes a Markdown code fence and a repeated leading function definition before appending the generated code to the official HumanEval prompt. Raw text is preserved.", "",
             "| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in table_rows:
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    markdown_path.write_text("\n".join(lines) + "\n")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in table_rows:
            writer.writerow(dict(zip(headers, (row[column] for column in columns), strict=True)))
    draft_mode = (
        "fixed_and_adaptive" if adaptive_variants and any(
            item["method"] in {"pad", "split", "split_fused_ragged"}
            for item in timing["configurations"]
        ) else "adaptive" if protocol.get("adaptive_draft_length") else "fixed"
    )
    subset_label = f"first{task_count}_" if task_count != 164 else ""
    detailed_path = output_dir.parent / f"bass_humaneval_{subset_label}{draft_mode}_timing_{protocol['sampling']}.csv"
    extended_path = detailed_path.with_name(detailed_path.stem + "_extended.csv")
    detailed_columns = [
        "methods", "gamma", "batch size", "e2e throughput", "first round throughput",
        "after first round throughput", "acceptance length", "pass@1",
    ]
    extended_columns = [
        "methods", "draft length", "batch size", "e2e throughput", "e2e speedup vs ar",
        "first round throughput", "first round speedup vs ar",
        "after first round throughput", "after first round speedup vs ar",
        "acceptance length", "pass@1",
        "mean PTL first (ms/token)", "mean PTL first speedup vs ar",
        "mean PTL last (ms/token)", "mean PTL last speedup vs ar",
        "mean PTL all (ms/token)", "mean PTL all speedup vs ar",
    ]
    with detailed_path.open("w", newline="") as handle, extended_path.open("w", newline="") as extended_handle:
        writer = csv.DictWriter(handle, fieldnames=detailed_columns)
        extended_writer = csv.DictWriter(extended_handle, fieldnames=extended_columns)
        writer.writeheader()
        extended_writer.writeheader()
        for config in timing["configurations"]:
            if config["method"] not in SCORED_METHODS:
                continue
            repetitions = config["repetitions"]
            first_rates = [
                record["first_round_output_tokens_per_second"]
                for record in repetitions
            ]
            later_rates = [
                record["decode_output_tokens_per_second"]
                for record in repetitions
            ]
            matching_scores = [
                item["pass_at_1"] for item in scored
                if item["method"] == config["method"]
                and item["batch_size"] == config["batch_size"]
                and item["workload"] == config["workload"]
                and item["gamma"] == config["gamma"]
            ]
            if len(matching_scores) != len(repetitions):
                raise RuntimeError(f"Missing pass@1 scores for {config['method']} BS={config['batch_size']}")
            acceptance = config.get("acceptance_summary")
            per_token_latency = config.get("mean_per_token_latency_ms") or {}
            baseline = ar_by_pair.get((config["workload"], config["batch_size"]))
            baseline_reps = baseline["repetitions"] if baseline is not None else []
            baseline_first = (
                statistics.median(item["first_round_output_tokens_per_second"] for item in baseline_reps)
                if baseline_reps else None
            )
            baseline_later_rates = [
                item["decode_output_tokens_per_second"] for item in baseline_reps
                if item["decode_output_tokens_per_second"] is not None
            ]
            baseline_later = statistics.median(baseline_later_rates) if baseline_later_rates else None
            first_rate = statistics.median(first_rates)
            later_rate = (
                statistics.median(rate for rate in later_rates if rate is not None)
                if any(rate is not None for rate in later_rates) else ""
            )
            baseline_ptl = baseline.get("mean_per_token_latency_ms") or {} if baseline else {}
            method_label = config["method"]
            if (multiple_gammas and config["method"] in SCORED_METHODS - {"ar"}
                    and not config.get("adaptive_draft_length")):
                method_label += f" (gamma={config['gamma']})"
            row = {
                "methods": method_label,
                "draft length": config["gamma"] if config["gamma"] is not None else "",
                "batch size": config["batch_size"],
                "e2e throughput": config["median_output_tokens_per_second"],
                "e2e speedup vs ar": _speedup(
                    config["median_output_tokens_per_second"],
                    baseline["median_output_tokens_per_second"] if baseline else None,
                ),
                "first round throughput": first_rate,
                "first round speedup vs ar": _speedup(first_rate, baseline_first),
                "after first round throughput": later_rate,
                "after first round speedup vs ar": _speedup(later_rate, baseline_later),
                "acceptance length": (
                    acceptance["e2e"]["mean_accepted_draft_length"]
                    if acceptance is not None else ""
                ),
                "pass@1": statistics.mean(matching_scores),
                "mean PTL first (ms/token)": per_token_latency.get("first", ""),
                "mean PTL first speedup vs ar": _speedup(
                    per_token_latency.get("first"), baseline_ptl.get("first"), lower_is_better=True
                ),
                "mean PTL last (ms/token)": per_token_latency.get("last", ""),
                "mean PTL last speedup vs ar": _speedup(
                    per_token_latency.get("last"), baseline_ptl.get("last"), lower_is_better=True
                ),
                "mean PTL all (ms/token)": per_token_latency.get("all", ""),
                "mean PTL all speedup vs ar": _speedup(
                    per_token_latency.get("all"), baseline_ptl.get("all"), lower_is_better=True
                ),
            }
            writer.writerow({
                **{column: row[column] for column in detailed_columns if column not in {"methods", "gamma"}},
                "methods": config["method"],
                "gamma": config["gamma"] if config["gamma"] is not None else "",
            })
            extended_writer.writerow(row)
            print("HUMANEVAL TIMING ROW", row, flush=True)
    print("HUMANEVAL REPORT TABLE:\n" + markdown_path.read_text(), flush=True)
    print("HUMANEVAL REPORT FILES:", json_path, markdown_path, csv_path, detailed_path, extended_path, flush=True)
    return payload


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m experiments.timing.humaneval_score TIMING_JSON OUTPUT_DIR")
    score_timing_results(Path(sys.argv[1]), Path(sys.argv[2]))
