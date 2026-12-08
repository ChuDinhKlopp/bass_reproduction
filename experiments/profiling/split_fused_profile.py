"""Profile current and fused SPLIT on identical HumanEval prompt batches.

Warm each path, measure one unprofiled generation, then export a separate
annotated PyTorch trace. Report first/later round and attention costs without
mistaking profiler overhead or summed kernel time for end-to-end latency.
"""

from __future__ import annotations

import copy
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import torch

import bass.pad_assisted_decoding as profile_pad
import bass.split_assisted_decoding as profile_split
from bass.integration import patched_assisted_decoder, same_tokenizer_validation
from bass.split_assisted_decoding import _split_assisted_decoding, split_attention_ablation
from experiments.profiling.summarize_gpu_phases import _iter_events, summarize_member


OUTPUT_DIR = Path("/kaggle/working")
TRACE_ARCHIVE = OUTPUT_DIR / "bass_split_fused_profile_traces.zip"
PHASE_PATH = OUTPUT_DIR / "bass_split_fused_profile_phases.json"
REPORT_PATH = OUTPUT_DIR / "bass_split_fused_profile_report.json"
FROZEN_PATH = Path("experiments/inputs/frozen_humaneval_all164_7b.json")
BATCH_SIZES = (4, 8)
MAX_NEW_TOKENS = 32
GAMMA = 4
VARIANTS = ("full_mask_single_stream", "fused_ragged")

if DEVICE.type != "cuda":
    raise RuntimeError("SPLIT profiling requires a CUDA GPU")
if profile_pad.PAD_PROFILE_RANGES or profile_split.SPLIT_PROFILE_RANGES:
    raise RuntimeError("SPLIT profiling requires phase ranges disabled before the run")

frozen = json.loads(FROZEN_PATH.read_text())
records = frozen["records"]
if len(records) != 164 or any(
    record["source_id"] != f"HumanEval/{index}"
    for index, record in enumerate(records)
):
    raise ValueError("Expected the complete ordered HumanEval frozen inputs")
if not frozen["tokenizer"].startswith("Qwen/Qwen2.5-"):
    raise ValueError("Expected frozen inputs from the Qwen2.5 tokenizer family")
if any(token < 0 or token >= len(tokenizer) for row in records[:8] for token in row["similar_ids"]):
    raise ValueError("Frozen input contains IDs outside the current tokenizer vocabulary")

config = copy.deepcopy(target_cfg)
config.max_new_tokens = MAX_NEW_TOKENS
config.do_sample = False
config.num_assistant_tokens = GAMMA
eos = config.eos_token_id
eos_ids = set() if eos is None else ({int(eos)} if isinstance(eos, int) else set(map(int, eos)))

report = {
    "target": TARGET_ID,
    "assistant": ASSISTANT_ID,
    "dtype": str(next(model.parameters()).dtype),
    "gpu": torch.cuda.get_device_name(DEVICE),
    "input_file": str(FROZEN_PATH),
    "input_sha256": frozen["sha256"],
    "batch_sizes": list(BATCH_SIZES),
    "max_new_tokens": MAX_NEW_TOKENS,
    "draft_length": GAMMA,
    "compiled": False,
    "manual_cuda_graph": False,
    "unprofiled": [],
    "profiled": [],
    "comparisons": [],
    "trace_archive": str(TRACE_ARCHIVE),
    "phase_summary": str(PHASE_PATH),
    "status": "running",
}


def save():
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")


def inputs_for(batch_size):
    ids = [row["similar_ids"] for row in records[:batch_size]]
    return tokenizer.pad(
        {"input_ids": ids}, padding=True,
        return_attention_mask=True, return_tensors="pt",
    ).to(DEVICE)


def continuations(output, inputs):
    sequences = output.sequences if hasattr(output, "sequences") else output
    result = []
    for row in range(sequences.shape[0]):
        prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].tolist()
        tokens = sequences[row].tolist()
        start = 0
        while start < len(tokens) and tokens[start] == tokenizer.pad_token_id:
            start += 1
        if tokens[start : start + len(prompt)] != prompt:
            raise AssertionError(f"Row {row}: returned prompt prefix differs")
        generated = tokens[start + len(prompt) : start + len(prompt) + MAX_NEW_TOKENS]
        for index, token in enumerate(generated):
            if token in eos_ids:
                generated = generated[: index + 1]
                break
        result.append(generated)
    return result


def first_mismatch(left, right):
    for index in range(max(len(left), len(right))):
        if index >= len(left) or index >= len(right) or left[index] != right[index]:
            return index
    return None


@torch.inference_mode()
def generate(variant, inputs, *, annotated=False):
    old_pad_ranges = profile_pad.PAD_PROFILE_RANGES
    old_split_ranges = profile_split.SPLIT_PROFILE_RANGES
    old_gamma = assistant_model.generation_config.num_assistant_tokens
    profile_pad.PAD_PROFILE_RANGES = annotated
    profile_split.SPLIT_PROFILE_RANGES = annotated
    assistant_model.generation_config.num_assistant_tokens = GAMMA
    try:
        torch.cuda.synchronize(DEVICE)
        started = time.perf_counter()
        with split_attention_ablation(variant), patched_assisted_decoder(
            model, _split_assisted_decoding
        ), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
        ):
            output = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                generation_config=config,
                assistant_model=assistant_model,
            )
        torch.cuda.synchronize(DEVICE)
        return output, time.perf_counter() - started
    finally:
        profile_pad.PAD_PROFILE_RANGES = old_pad_ranges
        profile_split.SPLIT_PROFILE_RANGES = old_split_ranges
        assistant_model.generation_config.num_assistant_tokens = old_gamma


def phase_row(phase):
    if phase is None:
        return None
    return {
        "host_ms": phase["host_scope_ms"],
        "kernel_ms": phase["kernel_execution_ms"],
        "gpu_stream_ms": phase["gpu_stream_interval_ms"],
        "host_instances": phase["host_instances"],
        "kernel_count": phase["kernel_count"],
    }


def top_kernel_names(archive, member, count=10):
    durations = defaultdict(float)
    launches = defaultdict(int)
    with archive.open(member) as source:
        for event in _iter_events(source):
            if event["cat"] == "kernel":
                durations[event["name"]] += event["dur"] / 1000
                launches[event["name"]] += 1
    return [
        {"name": name, "kernel_execution_ms": duration, "launches": launches[name]}
        for name, duration in sorted(durations.items(), key=lambda item: -item[1])[:count]
    ]


save()
trace_summaries = []
outputs_by_batch = {}
try:
    with zipfile.ZipFile(TRACE_ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for batch_size in BATCH_SIZES:
            inputs = inputs_for(batch_size)
            for variant in VARIANTS:
                torch.manual_seed(SEED)
                print(f"SPLIT PROFILE WARMUP variant={variant} BS={batch_size}", flush=True)
                generate(variant, inputs)

                torch.manual_seed(SEED)
                output, elapsed = generate(variant, inputs)
                logical = continuations(output, inputs)
                outputs_by_batch[(batch_size, variant)] = logical
                unprofiled = {
                    "variant": variant,
                    "batch_size": batch_size,
                    "elapsed_seconds": elapsed,
                    "generated_tokens": sum(map(len, logical)),
                    "output_tokens_per_second": sum(map(len, logical)) / elapsed,
                    "per_request_generated_tokens": list(map(len, logical)),
                    "source_ids": [row["source_id"] for row in records[:batch_size]],
                    "prompt_lengths": [len(row["similar_ids"]) for row in records[:batch_size]],
                }
                report["unprofiled"].append(unprofiled)
                save()
                print("SPLIT UNPROFILED", json.dumps(unprofiled), flush=True)

                torch.manual_seed(SEED)
                trace_name = f"split_{variant}_bs{batch_size}.json"
                trace_path = OUTPUT_DIR / trace_name
                print(f"SPLIT TRACE START variant={variant} BS={batch_size}", flush=True)
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False, profile_memory=False, with_stack=False,
                ) as profiler:
                    profiled_output, profiled_elapsed = generate(variant, inputs, annotated=True)
                profiled_logical = continuations(profiled_output, inputs)
                profile_differences = [
                    {"row": row, "first_mismatch": first_mismatch(left, right)}
                    for row, (left, right) in enumerate(zip(logical, profiled_logical))
                    if left != right
                ]
                profiler.export_chrome_trace(str(trace_path))
                archive.write(trace_path, trace_name)
                trace_path.unlink()
                del profiler
                row = {"variant": variant, "batch_size": batch_size,
                       "elapsed_seconds_with_profiler": profiled_elapsed,
                       "profile_vs_unprofiled_differences": profile_differences,
                       "trace_member": trace_name}
                report["profiled"].append(row)
                save()
                print("SPLIT TRACE SAVED", json.dumps(row), flush=True)

            current = outputs_by_batch[(batch_size, VARIANTS[0])]
            fused = outputs_by_batch[(batch_size, VARIANTS[1])]
            differences = []
            for row, (left, right) in enumerate(zip(current, fused)):
                index = first_mismatch(left, right)
                if index is not None:
                    differences.append({"row": row, "first_mismatch": index,
                                        "current_token": left[index] if index < len(left) else None,
                                        "fused_token": right[index] if index < len(right) else None})
            current_record, fused_record = report["unprofiled"][-2:]
            comparison = {
                "batch_size": batch_size,
                "exact_rows": batch_size - len(differences),
                "differences": differences,
                "unprofiled_speedup": current_record["elapsed_seconds"] / fused_record["elapsed_seconds"],
            }
            report["comparisons"].append(comparison)
            save()
            print("SPLIT PROFILE COMPARISON", json.dumps(comparison), flush=True)

    with zipfile.ZipFile(TRACE_ARCHIVE) as archive:
        for member in archive.namelist():
            parsed = summarize_member(archive, member)
            phases = parsed["phases"]
            stage_names = sorted(
                name for name in phases
                if name.startswith(("bass.round.", "bass.split.", "bass.speculative_round."))
            )
            trace_summaries.append({
                "trace": member,
                "total_kernel_execution_ms": parsed["total_kernel_execution_ms"],
                "total_kernel_count": parsed["total_kernel_count"],
                "phases": {name: phase_row(phases[name]) for name in stage_names},
                "top_kernels_by_execution": top_kernel_names(archive, member),
            })
    PHASE_PATH.write_text(json.dumps({"traces": trace_summaries}, indent=2) + "\n")
    for item in trace_summaries:
        phases = item["phases"]
        print("SPLIT PROFILE PHASES", item["trace"],
              json.dumps({name: phases.get(name) for name in (
                  "bass.speculative_round.first", "bass.speculative_round.later",
                  "bass.round.assistant_drafting", "bass.round.target_verification",
                  "bass.round.acceptance", "bass.round.target_cache_pack",
                  "bass.split.gqa_expand", "bass.split.sdpa", "bass.split.fused_ragged",
              ) if phases.get(name) is not None}), flush=True)
    report["status"] = "complete"
    save()
    print("SPLIT PROFILE COMPLETE", TRACE_ARCHIVE, PHASE_PATH, REPORT_PATH, flush=True)
except Exception as error:
    report["status"] = "failed"
    report["failure"] = f"{type(error).__name__}: {error}"
    save()
    raise
