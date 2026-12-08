"""Compare warmed-up AR and PAD first/later rounds in a short trace."""

import json
from pathlib import Path

from experiments.profiling.summarize_gpu_phases import summarize_archive


PAD_STAGES = (
    "bass.round.draft_budget",
    "bass.round.assistant_drafting",
    "bass.round.target_input_prep",
    "bass.round.target_verification",
    "bass.round.verification_logits",
    "bass.round.acceptance",
    "bass.round.token_pack",
    "bass.round.target_cache_pack",
    "bass.round.candidate_strategy",
    "bass.round.generation_update",
    "bass.round.assistant_cache_sync",
    "bass.round.stopping",
)


def _phase(phase):
    if phase is None:
        return None
    return {
        "instances": phase["instances"],
        "host_instances": phase["host_instances"],
        "host_scope_ms": phase["host_scope_ms"],
        "kernel_execution_ms": phase["kernel_execution_ms"],
    }


def build_report(timing_results, trace_archive: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    parsed = summarize_archive(trace_archive, output_dir / "bass_first_round_gpu_phases.json")
    traces = {item["trace"]: item for item in parsed["configurations"]}
    report = {
        "interpretation": (
            "Host scopes include launch overhead and synchronization waits. Kernel durations "
            "are assigned to the narrowest same-stream annotation; they do not add up to "
            "end-to-end latency. Later values are totals and per-instance means. "
            "AR's first range encloses its first target forward; PAD's first range "
            "encloses its whole first speculative round, including assistant and target "
            "prompt prefill. These first ranges have different boundaries."
        ),
        "environment": timing_results["environment"],
        "protocol": timing_results["protocol"],
        "prompt_lengths": timing_results["protocol"]["trace_prompt_lengths"],
        "configurations": [],
    }
    for config in timing_results["configurations"]:
        method = config["method"]
        if method not in {"ar", "pad"}:
            continue
        trace = traces[f"similar_{method}_bs{config['batch_size']}.json"]
        phases = trace["phases"]
        if method == "ar":
            first = phases["bass.ar.prefill_and_first_token"]
            later = phases["bass.ar.decode_forward"]
            row = {
                "method": method,
                "first": _phase(first),
                "later": _phase(later),
                "later_mean_host_scope_ms": later["host_scope_ms"] / later["host_instances"],
                "later_mean_kernel_execution_ms": later["kernel_execution_ms"] / later["instances"],
            }
        else:
            first = phases["bass.speculative_round.first"]
            later = phases["bass.speculative_round.later"]
            stages = {}
            for name in PAD_STAGES:
                phase = phases.get(name)
                if phase is None:
                    continue
                stages[name] = {
                    "first_host_scope_ms": phase["first_host_scope_ms"],
                    "later_host_scope_ms": phase["host_scope_ms"] - phase["first_host_scope_ms"],
                    "later_mean_host_scope_ms": (
                        (phase["host_scope_ms"] - phase["first_host_scope_ms"])
                        / (phase["host_instances"] - 1)
                        if phase["host_instances"] > 1 else None
                    ),
                    "first_kernel_execution_ms": phase.get("first_kernel_execution_ms", 0.0),
                    "later_kernel_execution_ms": phase.get("later_kernel_execution_ms", 0.0),
                    "later_mean_kernel_execution_ms": (
                        phase["later_kernel_execution_ms"] / (phase["instances"] - 1)
                        if phase["instances"] > 1 else None
                    ),
                }
            row = {
                "method": method,
                "first": _phase(first),
                "later": _phase(later),
                "later_mean_host_scope_ms": later["host_scope_ms"] / later["host_instances"],
                "later_mean_kernel_execution_ms": later["kernel_execution_ms"] / later["instances"],
                "stages": stages,
                "acceptance_summary": config.get("acceptance_summary"),
            }
        row.update({
            "batch_size": config["batch_size"],
            "elapsed_seconds": config["repetitions"][0]["elapsed_seconds"],
            "output_tokens": config["repetitions"][0]["output_tokens"],
            "total_cuda_kernels": trace["total_kernel_count"],
        })
        report["configurations"].append(row)
        print(
            "FIRST/LATER PROFILE",
            f"method={method}",
            f"first_host_ms={row['first']['host_scope_ms']:.3f}",
            f"first_kernel_ms={row['first']['kernel_execution_ms']:.3f}",
            f"later_mean_host_ms={row['later_mean_host_scope_ms']:.3f}",
            f"later_mean_kernel_ms={row['later_mean_kernel_execution_ms']:.3f}",
            flush=True,
        )
        if method == "pad":
            for name, stage in stages.items():
                print(
                    "FIRST/LATER STAGE",
                    name,
                    f"first_host_ms={stage['first_host_scope_ms']:.3f}",
                    f"first_kernel_ms={stage['first_kernel_execution_ms']:.3f}",
                    f"later_mean_host_ms={stage['later_mean_host_scope_ms']}",
                    f"later_mean_kernel_ms={stage['later_mean_kernel_execution_ms']}",
                    flush=True,
                )
    if {row["method"] for row in report["configurations"]} != {"ar", "pad"}:
        raise RuntimeError("Focused report requires one AR and one PAD trace")
    path = output_dir / "bass_first_round_profile_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("FIRST/LATER PROFILE RESULTS", path, flush=True)
    return report
