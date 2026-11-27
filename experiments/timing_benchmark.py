import copy
import hashlib
import json
import os
import shutil
import statistics
from itertools import islice
from pathlib import Path

import torch
import transformers
from transformers import StoppingCriteria, StoppingCriteriaList

import bass.pad_assisted_decoding as timing_pad_module
import bass.split_assisted_decoding as timing_split_module


# `main` is the assignment protocol. `optimization` keeps all 18 configurations
# but times one batch once. `trace` profiles one configured batch for
# AR/PAD/SPLIT in both workloads. `diagnostic` also includes the legacy BATCH control while
# sampling only selected batch-scaling and padding-sensitive cases.
TIMING_PROFILE = os.environ.get("BASS_TIMING_PROFILE", "main").strip().lower()
if TIMING_PROFILE not in {"main", "optimization", "trace", "diagnostic"}:
    raise ValueError(f"Unknown BASS_TIMING_PROFILE={TIMING_PROFILE!r}")

TIMING_REPETITIONS = 3 if TIMING_PROFILE == "main" else 1
TIMING_MAX_NEW_TOKENS = 16 if TIMING_PROFILE == "trace" else 128
TIMING_GAMMA = 4
TIMING_TRACE_BATCH_SIZE = int(os.environ.get("BASS_TRACE_BATCH_SIZE", "8"))
if TIMING_TRACE_BATCH_SIZE not in {1, 4, 8}:
    raise ValueError("BASS_TRACE_BATCH_SIZE must be one of 1, 4, or 8")
TIMING_BATCH_SIZES = (
    (TIMING_TRACE_BATCH_SIZE,) if TIMING_PROFILE == "trace" else (1, 4, 8)
)
TIMING_METHODS = (
    ("ar", "pad", "split")
    if TIMING_PROFILE in {"main", "optimization", "trace"}
    else ("ar", "batch", "pad", "split")
)
TIMING_WORKLOADS = ("similar", "mixed")
TIMING_DEV_INPUTS = 16
TIMING_TEST_INPUTS = 64 if TIMING_PROFILE == "main" else 8
TIMING_BATCHES_PER_CONFIGURATION = (
    1 if TIMING_PROFILE in {"optimization", "trace"} else None
)
TIMING_FROZEN_TEST_INPUTS = 64
TIMING_TOTAL_INPUTS = TIMING_DEV_INPUTS + TIMING_FROZEN_TEST_INPUTS
TIMING_SIMILAR_LENGTH = 512
TIMING_MIXED_LENGTHS = (128, 256, 640, 1024)
TIMING_SELECTED_PAIRS = (
    {(workload, batch_size) for workload in TIMING_WORKLOADS for batch_size in TIMING_BATCH_SIZES}
    if TIMING_PROFILE in {"main", "optimization", "trace"}
    else {("mixed", 1), ("mixed", 4), ("mixed", 8), ("similar", 8)}
)
TIMING_INPUT_PATH = Path("experiments/frozen_timing_inputs.json")
TIMING_RESULT_PATH = Path(f"/kaggle/working/bass_{TIMING_PROFILE}_timing_results.json")
TIMING_TRACE_DIR = Path(
    f"/kaggle/working/bass_torch_traces_bs{TIMING_TRACE_BATCH_SIZE}"
)
TIMING_TRACE_ARCHIVE = Path(
    f"/kaggle/working/bass_torch_traces_bs{TIMING_TRACE_BATCH_SIZE}.zip"
)

if DEVICE.type != "cuda":
    raise RuntimeError("The final timing experiment requires a CUDA GPU")

try:
    from datasets import load_dataset
except ImportError as error:
    raise RuntimeError("Install the Hugging Face `datasets` package before running timing_benchmark") from error


def _timing_chat_ids(article_ids, article_token_count):
    excerpt = tokenizer.decode(
        article_ids[:article_token_count],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    messages = [
        {
            "role": "user",
            "content": "Summarize the following news article clearly and concisely.\n\n" + excerpt,
        }
    ]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    # Transformers 5.20 returns BatchEncoding here; len(BatchEncoding) is the
    # number of fields, not the model-input token count.
    return encoded["input_ids"] if hasattr(encoded, "keys") else encoded


def _fit_timing_prompt(article_ids, target_length):
    low, high = 0, len(article_ids)
    best = None
    while low <= high:
        middle = (low + high) // 2
        candidate = _timing_chat_ids(article_ids, middle)
        if len(candidate) <= target_length:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    if best is None or len(best) < target_length - 8:
        return None
    return [int(token_id) for token_id in best]


def _timing_payload_hash(payload):
    without_hash = {key: value for key, value in payload.items() if key != "sha256"}
    encoded = json.dumps(without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _prepare_frozen_timing_inputs():
    if TIMING_INPUT_PATH.exists():
        payload = json.loads(TIMING_INPUT_PATH.read_text())
        if payload.get("sha256") != _timing_payload_hash(payload):
            raise RuntimeError("Frozen timing-input hash mismatch")
        if payload.get("tokenizer") != TARGET_ID:
            raise RuntimeError("Frozen timing-input tokenizer mismatch")
        if payload.get("dev_count") != TIMING_DEV_INPUTS:
            raise RuntimeError("Frozen timing-input development split mismatch")
        if payload.get("test_count") != TIMING_FROZEN_TEST_INPUTS:
            raise RuntimeError("Frozen timing-input test split mismatch")
        if len(payload.get("records", [])) != TIMING_TOTAL_INPUTS:
            raise RuntimeError("Frozen timing-input record count mismatch")
        print("Reusing frozen timing inputs:", TIMING_INPUT_PATH, flush=True)
        return payload

    stream = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train", streaming=True)
    records = []
    for source in stream:
        index = len(records)
        mixed_target = TIMING_MIXED_LENGTHS[index % len(TIMING_MIXED_LENGTHS)]
        article_ids = tokenizer.encode(source["article"], add_special_tokens=False)
        similar_ids = _fit_timing_prompt(article_ids, TIMING_SIMILAR_LENGTH)
        mixed_ids = _fit_timing_prompt(article_ids, mixed_target)
        if similar_ids is None or mixed_ids is None:
            continue
        records.append(
            {
                "source_id": str(source.get("id", index)),
                "similar_ids": similar_ids,
                "mixed_ids": mixed_ids,
                "similar_length": len(similar_ids),
                "mixed_length": len(mixed_ids),
                "mixed_target": mixed_target,
            }
        )
        if len(records) % 4 == 0 or len(records) == TIMING_TOTAL_INPUTS:
            print(
                f"Prepared timing inputs: {len(records)}/{TIMING_TOTAL_INPUTS}",
                flush=True,
            )
        if len(records) == TIMING_TOTAL_INPUTS:
            break
    if len(records) != TIMING_TOTAL_INPUTS:
        raise RuntimeError(f"Only prepared {len(records)} of {TIMING_TOTAL_INPUTS} required inputs")

    payload = {
        "dataset": "abisee/cnn_dailymail/3.0.0 train streaming",
        "selection": "first deterministic stream rows satisfying both requested token lengths",
        "tokenizer": TARGET_ID,
        "dev_count": TIMING_DEV_INPUTS,
        "test_count": TIMING_FROZEN_TEST_INPUTS,
        "records": records,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    TIMING_INPUT_PATH.write_text(json.dumps(payload, indent=2))
    return payload


timing_inputs = _prepare_frozen_timing_inputs()
timing_test_records = timing_inputs["records"][
    TIMING_DEV_INPUTS : TIMING_DEV_INPUTS + TIMING_TEST_INPUTS
]
assert len(timing_test_records) == TIMING_TEST_INPUTS
print("Frozen timing inputs:", TIMING_INPUT_PATH)
print("Input SHA256:", timing_inputs["sha256"])
print(
    "Similar input lengths:",
    min(record["similar_length"] for record in timing_test_records),
    max(record["similar_length"] for record in timing_test_records),
)
print("Mixed input lengths (first batch of four):", [r["mixed_length"] for r in timing_test_records[:4]])


def _timing_batches(workload, batch_size):
    key = f"{workload}_ids"
    ids = [record[key] for record in timing_test_records]
    assert len(ids) % batch_size == 0
    batches = [ids[start : start + batch_size] for start in range(0, len(ids), batch_size)]
    if TIMING_BATCHES_PER_CONFIGURATION is not None:
        batches = batches[:TIMING_BATCHES_PER_CONFIGURATION]
    return batches


def _collate_timing_batch(rows):
    encoded = tokenizer.pad(
        {"input_ids": rows},
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    return encoded.to(DEVICE)


def _timing_eos_ids():
    value = target_cfg.eos_token_id
    if value is None:
        return set()
    return {int(value)} if isinstance(value, int) else {int(token_id) for token_id in value}


def _extract_timing_outputs(output, inputs):
    eos_ids = _timing_eos_ids()
    results = []
    for row in range(output.shape[0]):
        prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].detach().cpu().tolist()
        tokens = output[row].detach().cpu().tolist()
        while tokens and tokens[0] == tokenizer.pad_token_id:
            tokens.pop(0)
        if tokens[: len(prompt)] != prompt:
            raise RuntimeError(f"Timing row {row}: returned prompt differs from input")
        generated = tokens[len(prompt) : len(prompt) + TIMING_MAX_NEW_TOKENS]
        for index, token_id in enumerate(generated):
            if token_id in eos_ids:
                generated = generated[: index + 1]
                break
        results.append(generated)
    return results


class _ARStepEvents(StoppingCriteria):
    """Record one asynchronous event per AR token without synchronizing."""

    def __init__(self):
        self.events = []

    def __call__(self, input_ids, scores, **kwargs):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append(event)
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class _AssistedCompletionEvents:
    """Record asynchronous completion state at each PAD/SPLIT round."""

    def __init__(self, collect_round_details=False):
        self.events = []
        self.unfinished = []
        self.collect_round_details = collect_round_details
        self.round_active = []
        self.accepted_lengths = []
        self.accepted_draft_tokens = []
        self.proposed_draft_tokens = []

    def __call__(self, record):
        if self.collect_round_details and record["stage"] == "round_start":
            self.round_active.append(record["unfinished_sequences"].detach().bool().clone())
            return
        if self.collect_round_details and record["stage"] == "per_row_acceptance":
            accepted_lengths = record["accepted_lengths"].detach().clone()
            raw_n_matches = record["raw_n_matches"].detach().clone()
            active = accepted_lengths > 0
            self.accepted_lengths.append(accepted_lengths)
            self.accepted_draft_tokens.append(torch.minimum(raw_n_matches, accepted_lengths))
            self.proposed_draft_tokens.append(
                active.long() * int(record["candidate_length"])
            )
            return
        if record["stage"] != "stopping_output":
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append(event)
        self.unfinished.append(record["unfinished_sequences"].detach().clone())


def _timing_config():
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = TIMING_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = TIMING_GAMMA
    return config


@torch.inference_mode()
def _time_one_batch(method, row_ids):
    inputs = _collate_timing_batch(row_ids)
    config = _timing_config()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ar_steps = _ARStepEvents() if method == "ar" else None
    assisted_steps = (
        _AssistedCompletionEvents(collect_round_details=TIMING_PROFILE == "trace")
        if method in {"pad", "split"}
        else None
    )
    old_flow = timing_pad_module.PAD_FLOW_TRACE
    old_pad_profile_ranges = timing_pad_module.PAD_PROFILE_RANGES
    old_split_profile_ranges = timing_split_module.SPLIT_PROFILE_RANGES

    generation_kwargs = {
        "input_ids": inputs.input_ids,
        "attention_mask": inputs.attention_mask,
        "generation_config": config,
    }
    if method == "ar":
        generation_kwargs["stopping_criteria"] = StoppingCriteriaList([ar_steps])
        context = None
    elif method in {"batch", "pad", "split"}:
        generation_kwargs["assistant_model"] = assistant_model
        decoder = {
            "batch": _batch_assisted_decoding,
            "pad": _pad_assisted_decoding,
            "split": _split_assisted_decoding,
        }[method]
        context = patched_decoder(decoder)
        if assisted_steps is not None:
            timing_pad_module.PAD_FLOW_TRACE = assisted_steps
            timing_pad_module.PAD_PROFILE_RANGES = TIMING_PROFILE == "trace"
            timing_split_module.SPLIT_PROFILE_RANGES = (
                TIMING_PROFILE == "trace" and method == "split"
            )
    else:
        raise ValueError(f"Unknown timing method {method!r}")

    torch.cuda.synchronize()
    start.record()
    try:
        if context is None:
            output = model.generate(**generation_kwargs)
        else:
            with context:
                output = model.generate(**generation_kwargs)
    finally:
        timing_pad_module.PAD_FLOW_TRACE = old_flow
        timing_pad_module.PAD_PROFILE_RANGES = old_pad_profile_ranges
        timing_split_module.SPLIT_PROFILE_RANGES = old_split_profile_ranges
    end.record()
    torch.cuda.synchronize()

    elapsed_seconds = start.elapsed_time(end) / 1000.0
    generated = _extract_timing_outputs(output, inputs)
    completion_seconds = []
    if method == "ar":
        for tokens in generated:
            assert tokens and len(tokens) <= len(ar_steps.events)
            completion_seconds.append(start.elapsed_time(ar_steps.events[len(tokens) - 1]) / 1000.0)
    elif method == "batch":
        # BATCH advances the whole batch together, so its request completion
        # time is the synchronized batch completion time.
        completion_seconds = [elapsed_seconds] * len(generated)
    else:
        unfinished = torch.stack(assisted_steps.unfinished).cpu()
        for row in range(len(generated)):
            finished_rounds = (~unfinished[:, row].bool()).nonzero().flatten()
            assert finished_rounds.numel() > 0
            finish_round = int(finished_rounds[0])
            completion_seconds.append(start.elapsed_time(assisted_steps.events[finish_round]) / 1000.0)

    request_step_metrics = []
    target_forward_calls = None
    if TIMING_PROFILE == "trace" and method == "ar":
        target_forward_calls = len(ar_steps.events)
        request_step_metrics = [
            {
                "request": row,
                "generated_tokens": len(tokens),
                "logical_target_steps": len(tokens),
                "tokens_per_target_step": 1.0,
                "target_step_reduction_vs_ar": 0.0,
                "accepted_draft_tokens": None,
                "proposed_draft_tokens": None,
                "draft_acceptance_rate": None,
                "advancement_per_step": [1] * len(tokens),
            }
            for row, tokens in enumerate(generated)
        ]
    elif TIMING_PROFILE == "trace" and method in {"pad", "split"}:
        if not (
            len(assisted_steps.round_active)
            == len(assisted_steps.accepted_lengths)
            == len(assisted_steps.accepted_draft_tokens)
            == len(assisted_steps.proposed_draft_tokens)
        ):
            raise RuntimeError("Incomplete PAD/SPLIT round accounting in trace profile")
        active = torch.stack(assisted_steps.round_active).cpu()
        accepted = torch.stack(assisted_steps.accepted_lengths).cpu()
        accepted_drafts = torch.stack(assisted_steps.accepted_draft_tokens).cpu()
        proposed_drafts = torch.stack(assisted_steps.proposed_draft_tokens).cpu()
        target_forward_calls = active.shape[0]
        for row, tokens in enumerate(generated):
            row_active = active[:, row]
            advancement = accepted[:, row][row_active].tolist()
            logical_steps = int(row_active.sum())
            accepted_draft_count = int(accepted_drafts[:, row][row_active].sum())
            proposed_draft_count = int(proposed_drafts[:, row][row_active].sum())
            if sum(advancement) != len(tokens):
                raise RuntimeError(
                    f"Request {row}: round advancement {sum(advancement)} != generated tokens {len(tokens)}"
                )
            request_step_metrics.append(
                {
                    "request": row,
                    "generated_tokens": len(tokens),
                    "logical_target_steps": logical_steps,
                    "tokens_per_target_step": len(tokens) / logical_steps,
                    "target_step_reduction_vs_ar": 1.0 - logical_steps / len(tokens),
                    "accepted_draft_tokens": accepted_draft_count,
                    "proposed_draft_tokens": proposed_draft_count,
                    "draft_acceptance_rate": (
                        accepted_draft_count / proposed_draft_count
                        if proposed_draft_count
                        else 0.0
                    ),
                    "advancement_per_step": advancement,
                }
            )

    return {
        "generated": generated,
        "elapsed_seconds": elapsed_seconds,
        "completion_seconds": completion_seconds,
        "output_tokens": sum(len(tokens) for tokens in generated),
        "target_forward_calls": target_forward_calls,
        "request_step_metrics": request_step_metrics,
    }


def _padding_fraction(batches):
    valid = 0
    allocated = 0
    for rows in batches:
        lengths = [len(row) for row in rows]
        valid += sum(lengths)
        allocated += len(lengths) * max(lengths)
    return 1.0 - valid / allocated


timing_results = {
    "protocol": {
        "profile": TIMING_PROFILE,
        "methods": list(TIMING_METHODS),
        "batch_sizes": list(TIMING_BATCH_SIZES),
        "workloads": list(TIMING_WORKLOADS),
        "selected_workload_batch_pairs": sorted([list(pair) for pair in TIMING_SELECTED_PAIRS]),
        "gamma": TIMING_GAMMA,
        "max_new_tokens": TIMING_MAX_NEW_TOKENS,
        "warmups_per_configuration": 1,
        "repetitions": TIMING_REPETITIONS,
        "available_test_inputs_per_workload": TIMING_TEST_INPUTS,
        "timed_batches_per_configuration": TIMING_BATCHES_PER_CONFIGURATION,
        "timed_inputs_by_batch_size": {
            str(batch_size): len(_timing_batches("similar", batch_size)) * batch_size
            for batch_size in TIMING_BATCH_SIZES
        },
        "timing_boundary": "fresh caches immediately before target prefill through synchronized batch completion",
    },
    "environment": {
        "gpu": torch.cuda.get_device_name(DEVICE),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target": TARGET_ID,
        "assistant": ASSISTANT_ID,
        "target_dtype": str(next(model.parameters()).dtype),
        "assistant_dtype": str(next(assistant_model.parameters()).dtype),
        "seed": SEED,
        "input_sha256": timing_inputs["sha256"],
    },
    "configurations": [],
}
reference_outputs = {}
trace_members = []
if TIMING_PROFILE == "trace":
    if TIMING_TRACE_DIR.exists():
        shutil.rmtree(TIMING_TRACE_DIR)
    TIMING_TRACE_DIR.mkdir(parents=True)

print(
    "TIMING PROFILE:",
    TIMING_PROFILE,
    "selected pairs=",
    sorted(TIMING_SELECTED_PAIRS),
    "test inputs=",
    TIMING_TEST_INPUTS,
    "timed batches/configuration=",
    TIMING_BATCHES_PER_CONFIGURATION,
    "repetitions=",
    TIMING_REPETITIONS,
)

for workload in TIMING_WORKLOADS:
    for batch_size in TIMING_BATCH_SIZES:
        if (workload, batch_size) not in TIMING_SELECTED_PAIRS:
            continue
        batches = _timing_batches(workload, batch_size)
        for method in TIMING_METHODS:
            print(
                f"WARMUP START method={method} batch={batch_size} workload={workload}",
                flush=True,
            )
            torch.manual_seed(SEED)
            _time_one_batch(method, batches[0])
            print(
                f"WARMUP COMPLETE method={method} batch={batch_size} workload={workload}",
                flush=True,
            )

            repetitions = []
            repetition_output_sets = []
            for repetition in range(TIMING_REPETITIONS):
                torch.manual_seed(SEED)
                torch.cuda.reset_peak_memory_stats(DEVICE)
                elapsed_total = 0.0
                output_tokens = 0
                completion_times = []
                repetition_outputs = []
                target_forward_calls = 0
                request_step_metrics = []
                for rows in batches:
                    if TIMING_PROFILE == "trace":
                        trace_name = f"{workload}_{method}_bs{batch_size}.json"
                        trace_path = TIMING_TRACE_DIR / trace_name
                        print(
                            f"TORCH TRACE CAPTURE START method={method} batch={batch_size} workload={workload}",
                            flush=True,
                        )
                        with torch.profiler.profile(
                            activities=[
                                torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA,
                            ],
                            record_shapes=True,
                            profile_memory=False,
                            with_stack=False,
                        ) as profiler:
                            measurement = _time_one_batch(method, rows)
                        print(
                            f"TORCH TRACE CAPTURE COMPLETE method={method} batch={batch_size} workload={workload}",
                            flush=True,
                        )
                        print(
                            f"TORCH TRACE EXPORT START method={method} batch={batch_size} workload={workload}",
                            flush=True,
                        )
                        profiler.export_chrome_trace(str(trace_path))
                        print(
                            f"TORCH TRACE EXPORT COMPLETE method={method} batch={batch_size} workload={workload}",
                            flush=True,
                        )
                        trace_members.append(trace_name)
                        print(f"TORCH TRACE method={method} batch={batch_size} workload={workload} path={trace_path}")
                        del profiler
                    else:
                        measurement = _time_one_batch(method, rows)
                    elapsed_total += measurement["elapsed_seconds"]
                    output_tokens += measurement["output_tokens"]
                    completion_times.extend(measurement["completion_seconds"])
                    repetition_outputs.extend(measurement["generated"])
                    if measurement["target_forward_calls"] is not None:
                        target_forward_calls += measurement["target_forward_calls"]
                    request_step_metrics.extend(measurement["request_step_metrics"])
                peak_memory = int(torch.cuda.max_memory_allocated(DEVICE))
                throughput = output_tokens / elapsed_total
                repetitions.append(
                    {
                        "repetition": repetition,
                        "elapsed_seconds": elapsed_total,
                        "output_tokens": output_tokens,
                        "output_tokens_per_second": throughput,
                        "mean_request_completion_seconds": statistics.mean(completion_times),
                        "peak_memory_bytes": peak_memory,
                        "target_forward_calls": (
                            target_forward_calls if TIMING_PROFILE == "trace" else None
                        ),
                        "request_step_metrics": request_step_metrics,
                    }
                )
                repetition_output_sets.append(repetition_outputs)
                print(
                    f"TIMING method={method} batch={batch_size} workload={workload} "
                    f"rep={repetition} tok/s={throughput:.4f} exact_pending peak={peak_memory}"
                )
                if TIMING_PROFILE == "trace":
                    for metric in request_step_metrics:
                        print(
                            "DECODING STEPS"
                            f" method={method} batch={batch_size} workload={workload}"
                            f" request={metric['request']}"
                            f" generated={metric['generated_tokens']}"
                            f" target_steps={metric['logical_target_steps']}"
                            f" tokens/step={metric['tokens_per_target_step']:.4f}"
                            f" reduction={metric['target_step_reduction_vs_ar']:.4f}"
                            f" accepted_drafts={metric['accepted_draft_tokens']}"
                            f" proposed_drafts={metric['proposed_draft_tokens']}"
                            f" acceptance={metric['draft_acceptance_rate']}"
                            f" advancement={metric['advancement_per_step']}",
                            flush=True,
                        )

            reference_key = (workload, batch_size)
            if method == "ar":
                reference_outputs[reference_key] = repetition_output_sets[0]
                exact_reference = all(
                    outputs == repetition_output_sets[0] for outputs in repetition_output_sets
                )
            else:
                reference = reference_outputs[reference_key]
                exact_reference = all(outputs == reference for outputs in repetition_output_sets)

            throughputs = [record["output_tokens_per_second"] for record in repetitions]
            configuration = {
                "method": method,
                "batch_size": batch_size,
                "workload": workload,
                "input_padding_fraction": _padding_fraction(batches),
                "exact_same_batch_ar": exact_reference,
                "repetitions": repetitions,
                "median_output_tokens_per_second": statistics.median(throughputs),
                "range_output_tokens_per_second": [min(throughputs), max(throughputs)],
            }
            if TIMING_PROFILE == "trace":
                metrics = repetitions[0]["request_step_metrics"]
                total_generated = sum(metric["generated_tokens"] for metric in metrics)
                total_steps = sum(metric["logical_target_steps"] for metric in metrics)
                configuration["decoding_step_summary"] = {
                    "physical_batched_target_forward_calls": repetitions[0]["target_forward_calls"],
                    "logical_per_request_target_steps": total_steps,
                    "generated_tokens": total_generated,
                    "tokens_per_logical_target_step": total_generated / total_steps,
                    "logical_target_step_reduction_vs_ar": 1.0 - total_steps / total_generated,
                    "accepted_draft_tokens": (
                        None
                        if method == "ar"
                        else sum(metric["accepted_draft_tokens"] for metric in metrics)
                    ),
                    "proposed_draft_tokens": (
                        None
                        if method == "ar"
                        else sum(metric["proposed_draft_tokens"] for metric in metrics)
                    ),
                }
                accepted_total = configuration["decoding_step_summary"]["accepted_draft_tokens"]
                proposed_total = configuration["decoding_step_summary"]["proposed_draft_tokens"]
                configuration["decoding_step_summary"]["draft_acceptance_rate"] = (
                    None if method == "ar" else accepted_total / proposed_total
                )
                summary = configuration["decoding_step_summary"]
                print(
                    "DECODING STEP SUMMARY"
                    f" method={method} batch={batch_size} workload={workload}"
                    f" physical_target_forwards={summary['physical_batched_target_forward_calls']}"
                    f" logical_request_steps={summary['logical_per_request_target_steps']}"
                    f" generated={summary['generated_tokens']}"
                    f" tokens/step={summary['tokens_per_logical_target_step']:.4f}"
                    f" reduction={summary['logical_target_step_reduction_vs_ar']:.4f}"
                    f" accepted_drafts={summary['accepted_draft_tokens']}"
                    f" proposed_drafts={summary['proposed_draft_tokens']}"
                    f" acceptance={summary['draft_acceptance_rate']}",
                    flush=True,
                )
            timing_results["configurations"].append(configuration)


ar_medians = {
    (record["workload"], record["batch_size"]): record["median_output_tokens_per_second"]
    for record in timing_results["configurations"]
    if record["method"] == "ar"
}
for record in timing_results["configurations"]:
    baseline = ar_medians[(record["workload"], record["batch_size"])]
    record["speedup_over_same_batch_ar"] = record["median_output_tokens_per_second"] / baseline

if TIMING_PROFILE == "trace":
    archive_path = shutil.make_archive(
        str(TIMING_TRACE_ARCHIVE.with_suffix("")),
        "zip",
        root_dir=TIMING_TRACE_DIR,
    )
    timing_results["torch_trace"] = {
        "archive": archive_path,
        "format": "Chrome Trace Event JSON",
        "members": trace_members,
        "activities": ["CPU", "CUDA"],
        "record_shapes": True,
        "profile_memory": False,
        "with_stack": False,
        "semantic_ranges": [
            "bass.speculative_round",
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
            "bass.split.row_compaction",
            "bass.split.gqa_expand",
            "bass.split.sdpa",
            "bass.split.stream_submit",
            "bass.split.stream_join",
            "bass.split.output_concat",
        ],
    }
    shutil.rmtree(TIMING_TRACE_DIR)
    print("TORCH TRACE ARCHIVE:", archive_path)

TIMING_RESULT_PATH.write_text(json.dumps(timing_results, indent=2))
print("Timing results:", TIMING_RESULT_PATH)
for record in timing_results["configurations"]:
    print(
        "TIMING SUMMARY",
        record["method"],
        f"BS={record['batch_size']}",
        record["workload"],
        f"median={record['median_output_tokens_per_second']:.4f} tok/s",
        f"range={record['range_output_tokens_per_second']}",
        f"speedup={record['speedup_over_same_batch_ar']:.4f}",
        f"exact_AR={record['exact_same_batch_ar']}",
    )

failed_qualification = [
    (record["method"], record["batch_size"], record["workload"])
    for record in timing_results["configurations"]
    if record["method"] != "ar" and not record["exact_same_batch_ar"]
]
if failed_qualification:
    print("TIMING RESULTS ARE NOT CORRECTNESS-QUALIFIED:", failed_qualification)
else:
    print("FINAL CORRECTNESS-QUALIFIED TIMING EXPERIMENT: PASS")
