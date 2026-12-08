import copy
import hashlib
import json
import statistics
from pathlib import Path

import torch

import bass.pad_assisted_decoding as adaptive_benchmark_pad_module


ADAPTIVE_BENCH_BATCH_SIZE = 8
ADAPTIVE_BENCH_MAX_NEW_TOKENS = 128
ADAPTIVE_BENCH_DEV_INPUTS = 16
ADAPTIVE_BENCH_TEST_INPUTS = 64
ADAPTIVE_BENCH_TOTAL_INPUTS = ADAPTIVE_BENCH_DEV_INPUTS + ADAPTIVE_BENCH_TEST_INPUTS
ADAPTIVE_BENCH_SIMILAR_LENGTH = 512
ADAPTIVE_BENCH_MIXED_LENGTHS = (128, 256, 640, 1024)
ADAPTIVE_BENCH_FIXED_GAMMAS = tuple(range(1, 9))
ADAPTIVE_BENCH_TEST_REPETITIONS = 3
ADAPTIVE_BENCH_INPUT_PATH = Path("experiments/inputs/frozen_timing_inputs.json")
ADAPTIVE_BENCH_RESULT_PATH = Path("/kaggle/working/bass_adaptive_results.json")

if DEVICE.type != "cuda":
    raise RuntimeError("adaptive_bs8_benchmark requires a CUDA GPU")

try:
    from datasets import load_dataset
except ImportError as error:
    raise RuntimeError("Install datasets before running adaptive_bs8_benchmark") from error


def _adaptive_chat_ids(article, article_token_count):
    article_ids = tokenizer.encode(article, add_special_tokens=False)
    excerpt = tokenizer.decode(
        article_ids[:article_token_count],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    encoded = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Summarize the following news article clearly and concisely.\n\n" + excerpt,
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
    )
    # Transformers 5.20 returns BatchEncoding here; downstream length fitting
    # must inspect the token IDs rather than the number of encoded fields.
    return encoded["input_ids"] if hasattr(encoded, "keys") else encoded


def _fit_adaptive_prompt(article, target_length):
    article_ids = tokenizer.encode(article, add_special_tokens=False)
    low, high = 0, len(article_ids)
    best = None
    while low <= high:
        middle = (low + high) // 2
        candidate = _adaptive_chat_ids(article, middle)
        if len(candidate) <= target_length:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    if best is None or len(best) < target_length - 8:
        return None
    return [int(token_id) for token_id in best]


def _adaptive_payload_hash(payload):
    without_hash = {key: value for key, value in payload.items() if key != "sha256"}
    encoded = json.dumps(without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _prepare_adaptive_inputs():
    if ADAPTIVE_BENCH_INPUT_PATH.exists():
        payload = json.loads(ADAPTIVE_BENCH_INPUT_PATH.read_text())
        assert payload["sha256"] == _adaptive_payload_hash(payload)
        assert payload["tokenizer"] == TARGET_ID
        assert len(payload["records"]) == ADAPTIVE_BENCH_TOTAL_INPUTS
        return payload

    stream = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train", streaming=True)
    records = []
    for source in stream:
        index = len(records)
        mixed_target = ADAPTIVE_BENCH_MIXED_LENGTHS[
            index % len(ADAPTIVE_BENCH_MIXED_LENGTHS)
        ]
        similar_ids = _fit_adaptive_prompt(source["article"], ADAPTIVE_BENCH_SIMILAR_LENGTH)
        mixed_ids = _fit_adaptive_prompt(source["article"], mixed_target)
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
        if len(records) == ADAPTIVE_BENCH_TOTAL_INPUTS:
            break
    if len(records) != ADAPTIVE_BENCH_TOTAL_INPUTS:
        raise RuntimeError(
            f"Prepared {len(records)} of {ADAPTIVE_BENCH_TOTAL_INPUTS} required inputs"
        )

    source_ids = [record["source_id"] for record in records]
    assert len(source_ids) == len(set(source_ids))
    payload = {
        "dataset": "abisee/cnn_dailymail/3.0.0 train streaming",
        "selection": "first deterministic rows satisfying both requested token lengths",
        "tokenizer": TARGET_ID,
        "development_count": ADAPTIVE_BENCH_DEV_INPUTS,
        "test_count": ADAPTIVE_BENCH_TEST_INPUTS,
        "split": "records[0:16] development; records[16:80] test",
        "records": records,
    }
    payload["sha256"] = _adaptive_payload_hash(payload)
    ADAPTIVE_BENCH_INPUT_PATH.write_text(json.dumps(payload, indent=2))
    return payload


def _adaptive_batches(records, workload):
    key = f"{workload}_ids"
    rows = [record[key] for record in records]
    assert len(rows) % ADAPTIVE_BENCH_BATCH_SIZE == 0
    return [
        rows[start : start + ADAPTIVE_BENCH_BATCH_SIZE]
        for start in range(0, len(rows), ADAPTIVE_BENCH_BATCH_SIZE)
    ]


def _adaptive_collate(rows):
    return tokenizer.pad(
        {"input_ids": rows},
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    ).to(DEVICE)


def _adaptive_eos_ids():
    value = target_cfg.eos_token_id
    if value is None:
        return set()
    if isinstance(value, int):
        return {int(value)}
    return {int(token_id) for token_id in value}


def _extract_adaptive_outputs(output, inputs):
    eos_ids = _adaptive_eos_ids()
    results = []
    for row in range(output.shape[0]):
        prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].detach().cpu().tolist()
        tokens = output[row].detach().cpu().tolist()
        while tokens and tokens[0] == tokenizer.pad_token_id:
            tokens.pop(0)
        if tokens[: len(prompt)] != prompt:
            raise RuntimeError(f"Adaptive row {row}: returned prompt differs from input")
        # Logical output is capped before scanning physical tail padding. This
        # prevents a 129th PAD/EOS placeholder from being counted as output.
        generated = tokens[len(prompt) : len(prompt) + ADAPTIVE_BENCH_MAX_NEW_TOKENS]
        for index, token_id in enumerate(generated):
            if token_id in eos_ids:
                generated = generated[: index + 1]
                break
        results.append(generated)
    return results


def _adaptive_config(gamma, adaptive):
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = ADAPTIVE_BENCH_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = int(gamma)
    config.bass_adaptive_draft_length = bool(adaptive)
    return config


@torch.inference_mode()
def _adaptive_one_batch(rows, gamma, adaptive, flow_trace=None, timed=True):
    inputs = _adaptive_collate(rows)
    config = _adaptive_config(gamma, adaptive)
    old_gamma = assistant_model.generation_config.num_assistant_tokens
    old_flow = adaptive_benchmark_pad_module.PAD_FLOW_TRACE
    assistant_model.generation_config.num_assistant_tokens = int(gamma)
    adaptive_benchmark_pad_module.PAD_FLOW_TRACE = flow_trace
    start = torch.cuda.Event(enable_timing=True) if timed else None
    end = torch.cuda.Event(enable_timing=True) if timed else None
    try:
        if timed:
            torch.cuda.synchronize()
            start.record()
        with patched_decoder(_pad_assisted_decoding):
            output = model.generate(
                **inputs,
                generation_config=config,
                assistant_model=assistant_model,
            )
        if timed:
            end.record()
            torch.cuda.synchronize()
            elapsed = start.elapsed_time(end) / 1000.0
        else:
            torch.cuda.synchronize()
            elapsed = None
    finally:
        assistant_model.generation_config.num_assistant_tokens = old_gamma
        adaptive_benchmark_pad_module.PAD_FLOW_TRACE = old_flow
    generated = _extract_adaptive_outputs(output, inputs)
    return {
        "elapsed_seconds": elapsed,
        "generated": generated,
        "output_tokens": sum(len(tokens) for tokens in generated),
    }


def _adaptive_warmup(rows, gamma, adaptive):
    torch.manual_seed(SEED)
    _adaptive_one_batch(rows, gamma, adaptive, timed=True)


def _adaptive_measure(batches, gamma, adaptive, progress_label):
    elapsed = 0.0
    output_tokens = 0
    outputs = []
    for batch_index, rows in enumerate(batches, start=1):
        print(
            f"ADAPTIVE PROGRESS: {progress_label} "
            f"batch={batch_index}/{len(batches)} START",
            flush=True,
        )
        measurement = _adaptive_one_batch(rows, gamma, adaptive, timed=True)
        elapsed += measurement["elapsed_seconds"]
        output_tokens += measurement["output_tokens"]
        outputs.extend(measurement["generated"])
        print(
            f"ADAPTIVE PROGRESS: {progress_label} "
            f"batch={batch_index}/{len(batches)} COMPLETE "
            f"elapsed={measurement['elapsed_seconds']:.3f}s "
            f"tokens={measurement['output_tokens']}",
            flush=True,
        )
    return {
        "elapsed_seconds": elapsed,
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / elapsed,
        "outputs": outputs,
    }


adaptive_inputs = _prepare_adaptive_inputs()
records = adaptive_inputs["records"]
development_records = records[:ADAPTIVE_BENCH_DEV_INPUTS]
test_records = records[ADAPTIVE_BENCH_DEV_INPUTS:]
assert len(development_records) == 16 and len(test_records) == 64
assert not (
    {record["source_id"] for record in development_records}
    & {record["source_id"] for record in test_records}
)
print(
    f"ADAPTIVE PROGRESS: loaded frozen inputs development={len(development_records)} "
    f"test={len(test_records)}",
    flush=True,
)

adaptive_results = {
    "protocol": {
        "method": "PAD",
        "batch_size": ADAPTIVE_BENCH_BATCH_SIZE,
        "workloads": ["similar", "mixed"],
        "development_fixed_gammas": list(ADAPTIVE_BENCH_FIXED_GAMMAS),
        "development_repetitions": 1,
        "test_repetitions": ADAPTIVE_BENCH_TEST_REPETITIONS,
        "max_new_tokens": ADAPTIVE_BENCH_MAX_NEW_TOKENS,
        "timing_boundary": "fresh caches immediately before prefill through synchronized batch completion",
        "trace_timing": "separate and excluded",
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
        "input_sha256": adaptive_inputs["sha256"],
    },
    "development_sweep": [],
    "selected_fixed_gamma": {},
    "test_comparison": [],
    "gamma_traces": {},
}

for workload in ("similar", "mixed"):
    development_batches = _adaptive_batches(development_records, workload)
    sweep = []
    for gamma in ADAPTIVE_BENCH_FIXED_GAMMAS:
        label = f"development workload={workload} gamma={gamma}"
        print(f"ADAPTIVE PROGRESS: {label} warmup START", flush=True)
        _adaptive_warmup(development_batches[0], gamma, adaptive=False)
        print(f"ADAPTIVE PROGRESS: {label} warmup COMPLETE", flush=True)
        torch.manual_seed(SEED)
        measurement = _adaptive_measure(
            development_batches,
            gamma,
            adaptive=False,
            progress_label=label,
        )
        record = {
            "workload": workload,
            "gamma": gamma,
            "elapsed_seconds": measurement["elapsed_seconds"],
            "output_tokens": measurement["output_tokens"],
            "output_tokens_per_second": measurement["output_tokens_per_second"],
        }
        adaptive_results["development_sweep"].append(record)
        sweep.append(record)
        print("ADAPTIVE DEVELOPMENT SWEEP:", record)
    selected = max(sweep, key=lambda record: record["output_tokens_per_second"])["gamma"]
    adaptive_results["selected_fixed_gamma"][workload] = selected
    print(f"ADAPTIVE SELECTED FIXED GAMMA workload={workload}: {selected}")

    test_batches = _adaptive_batches(test_records, workload)
    policy_outputs = {}
    for policy, gamma, adaptive in (
        ("selected_fixed", selected, False),
        ("adaptive", 4, True),
    ):
        policy_label = f"test workload={workload} policy={policy}"
        print(f"ADAPTIVE PROGRESS: {policy_label} warmup START", flush=True)
        _adaptive_warmup(test_batches[0], gamma, adaptive)
        print(f"ADAPTIVE PROGRESS: {policy_label} warmup COMPLETE", flush=True)
        repetitions = []
        outputs = []
        for repetition in range(ADAPTIVE_BENCH_TEST_REPETITIONS):
            repetition_label = f"{policy_label} repetition={repetition + 1}/{ADAPTIVE_BENCH_TEST_REPETITIONS}"
            print(f"ADAPTIVE PROGRESS: {repetition_label} START", flush=True)
            torch.manual_seed(SEED)
            measurement = _adaptive_measure(
                test_batches,
                gamma,
                adaptive,
                progress_label=repetition_label,
            )
            repetitions.append(
                {
                    "repetition": repetition,
                    "elapsed_seconds": measurement["elapsed_seconds"],
                    "output_tokens": measurement["output_tokens"],
                    "output_tokens_per_second": measurement["output_tokens_per_second"],
                }
            )
            outputs.append(measurement["outputs"])
            print(
                f"ADAPTIVE PROGRESS: {repetition_label} COMPLETE "
                f"elapsed={measurement['elapsed_seconds']:.3f}s "
                f"tok/s={measurement['output_tokens_per_second']:.4f}",
                flush=True,
            )
        assert all(output == outputs[0] for output in outputs), (
            workload,
            policy,
            "nondeterministic output",
        )
        policy_outputs[policy] = outputs[0]
        throughputs = [record["output_tokens_per_second"] for record in repetitions]
        result = {
            "workload": workload,
            "policy": policy,
            "gamma": gamma if not adaptive else "BASS Algorithm 1 (initial 4)",
            "repetitions": repetitions,
            "median_output_tokens_per_second": statistics.median(throughputs),
            "range_output_tokens_per_second": [min(throughputs), max(throughputs)],
            "deterministic": True,
            "output_lengths": [len(tokens) for tokens in outputs[0]],
            "output_sha256": hashlib.sha256(
                json.dumps(outputs[0], separators=(",", ":")).encode()
            ).hexdigest(),
        }
        adaptive_results["test_comparison"].append(result)
        print("ADAPTIVE TEST RESULT:", result)

    exact_fixed = policy_outputs["adaptive"] == policy_outputs["selected_fixed"]
    workload_results = [
        result
        for result in adaptive_results["test_comparison"]
        if result["workload"] == workload
    ]
    fixed_median = next(
        result["median_output_tokens_per_second"]
        for result in workload_results
        if result["policy"] == "selected_fixed"
    )
    for result in adaptive_results["test_comparison"]:
        if result["workload"] == workload and result["policy"] == "adaptive":
            result["exact_selected_fixed_output"] = exact_fixed
            result["speedup_over_selected_fixed"] = (
                result["median_output_tokens_per_second"] / fixed_median
            )

    # Collect one readable trace after timing. Tensor fields are converted to
    # plain lists and this callback is never active in measured runs.
    gamma_trace = []

    def trace_callback(event):
        if event["stage"] != "adaptive_draft_update":
            return
        gamma_trace.append(
            {
                "round": int(event["round"]),
                "gamma_before": int(event["gamma_before"]),
                "accepted_draft_counts": event["accepted_draft_counts"].detach().cpu().tolist(),
                "actual_tokens_advanced": event["accepted_lengths"].detach().cpu().tolist(),
                "maximum_accepted_drafts": int(event["maximum_accepted_drafts"]),
                "branch": event["branch"],
                "gamma_after": int(event["gamma_after"]),
                "state_after": int(event["state_after"]),
            }
        )

    torch.manual_seed(SEED)
    print(f"ADAPTIVE PROGRESS: workload={workload} gamma trace START", flush=True)
    _adaptive_one_batch(
        test_batches[0],
        gamma=4,
        adaptive=True,
        flow_trace=trace_callback,
        timed=False,
    )
    adaptive_results["gamma_traces"][workload] = gamma_trace
    print(f"ADAPTIVE PROGRESS: workload={workload} gamma trace COMPLETE", flush=True)
    print(f"ADAPTIVE GAMMA TRACE workload={workload}:", gamma_trace)

ADAPTIVE_BENCH_RESULT_PATH.write_text(json.dumps(adaptive_results, indent=2))
print("Adaptive frozen inputs:", ADAPTIVE_BENCH_INPUT_PATH)
print("Adaptive results:", ADAPTIVE_BENCH_RESULT_PATH)
print("PAD BS8 ADAPTIVE DEVELOPMENT/TEST EXPERIMENT: PASS")
