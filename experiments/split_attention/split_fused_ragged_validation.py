"""A100 correctness and latency check for fused SPLIT attention.

Compare against full-mask single-stream attention; report differing token IDs
alongside attention-value and causal-offset checks.
"""

import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from bass.integration import patched_assisted_decoder, same_tokenizer_validation
from bass.split_assisted_decoding import (
    _split_assisted_decoding,
    split_attention_ablation,
    split_sdpa_attention_forward,
)


RESULT_PATH = Path("/kaggle/working/bass_split_fused_ragged_validation.json")
SHORT_PROMPTS = (
    "Explain why matrix multiplication benefits from a GPU.",
    "A box contains 17 red balls and 9 blue balls. How many balls are there?",
    "Describe the difference between latency and throughput.",
    "Continue the story: When the laboratory door opened, the robot",
    "Write a Python function that returns the sum of a list of integers.",
    "What causes the phases of the Moon?",
    "Summarize the purpose of a key-value cache in language model inference.",
    "Continue this sentence: The scientist checked the instrument and found",
)
if DEVICE.type != "cuda":
    raise RuntimeError("Fused SPLIT validation requires CUDA")

dtype = next(model.parameters()).dtype
heads = int(model.config.num_attention_heads)
kv_heads = int(model.config.num_key_value_heads)
head_dim = int(model.config.hidden_size // heads)
module = SimpleNamespace(
    num_key_value_groups=heads // kv_heads,
    layer_idx=0,
    config=SimpleNamespace(hidden_size=int(model.config.hidden_size)),
)
report = {
    "target": TARGET_ID,
    "assistant": ASSISTANT_ID,
    "gpu": torch.cuda.get_device_name(DEVICE),
    "dtype": str(dtype),
    "reference": "full_mask_single_stream",
    "candidate": "fused_ragged",
    "attention": [],
    "causal_oracle": None,
    "short_generation": [],
    "qualified": False,
}


def save():
    RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")


def attention(variant, query, key, value, mask):
    with split_attention_ablation(variant):
        return split_sdpa_attention_forward(
            module, query, key, value, mask, dropout=0.0, scaling=head_dim**-0.5
        )[0]


def mask_for(lengths, query_length, kind):
    width = max(lengths)
    allowed = torch.zeros((len(lengths), 1, query_length, width), dtype=torch.bool, device=DEVICE)
    for row, length in enumerate(lengths):
        start = width - length
        for q in range(query_length):
            allowed[row, 0, q, start : start + length - query_length + q + 1] = True
    if kind == "bool":
        return allowed
    return torch.where(allowed, 0.0, torch.finfo(dtype).min).to(dtype)


def latency(variant, query, key, value, mask):
    for _ in range(3):
        attention(variant, query, key, value, mask)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    before = time.perf_counter()
    start.record()
    for _ in range(10):
        attention(variant, query, key, value, mask)
    end.record()
    torch.cuda.synchronize()
    return {
        "wall_ms_per_call": 1000 * (time.perf_counter() - before) / 10,
        "gpu_ms_per_call": start.elapsed_time(end) / 10,
    }


def generated_tokens(output, inputs, row, eos_ids):
    """Extract the logical continuation without notebook correctness globals."""
    sequences = output.sequences if hasattr(output, "sequences") else output
    prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].tolist()
    tokens = sequences[row].tolist()
    start = 0
    while start < len(tokens) and tokens[start] == tokenizer.pad_token_id:
        start += 1
    if tokens[start : start + len(prompt)] != prompt:
        raise AssertionError(f"Row {row}: returned prompt prefix differs")
    continuation = tokens[start + len(prompt) : start + len(prompt) + 24]
    for index, token in enumerate(continuation):
        if token in eos_ids:
            return continuation[: index + 1]
    return continuation


def first_mismatch(left, right):
    for index in range(max(len(left), len(right))):
        if index >= len(left) or index >= len(right) or left[index] != right[index]:
            return index
    return None


try:
    with torch.inference_mode():
        torch.manual_seed(SEED)
        for batch_size in (4, 8):
            for workload in ("similar", "mixed"):
                lengths = ([256] * batch_size if workload == "similar" else [128, 192, 224, 256] * (batch_size // 4))
                for query_length in (1, 5, 17):
                    # HF projects [B, Q, H, D] and transposes to [B, H, Q, D].
                    # Preserve those non-contiguous strides in the check.
                    query = torch.randn(batch_size, query_length, heads, head_dim, dtype=dtype, device=DEVICE).transpose(1, 2)
                    key = torch.randn(batch_size, 256, kv_heads, head_dim, dtype=dtype, device=DEVICE).transpose(1, 2)
                    value = torch.randn_like(key)
                    for kind in ("bool", "additive"):
                        mask = mask_for(lengths, query_length, kind)
                        expected = attention("full_mask_single_stream", query, key, value, mask)
                        actual = attention("fused_ragged", query, key, value, mask)
                        error = float((actual.float() - expected.float()).norm().div(expected.float().norm().clamp_min(1e-12)).item())
                        finite = bool(torch.isfinite(actual).all().item())
                        record = {
                            "batch_size": batch_size, "workload": workload,
                            "query_length": query_length, "mask": kind,
                            "relative_l2": error, "finite": finite,
                            "fallback": query_length > 16,
                        }
                        if query_length <= 5:
                            record["reference"] = latency("full_mask_single_stream", query, key, value, mask)
                            record["fused"] = latency("fused_ragged", query, key, value, mask)
                            record["gpu_speedup"] = record["reference"]["gpu_ms_per_call"] / record["fused"]["gpu_ms_per_call"]
                        report["attention"].append(record)
                        save()
                        print("FUSED SPLIT ATTENTION", json.dumps(record), flush=True)
                        assert finite and error <= 0.02, record

        # With no materialized mask, HF SDPA uses upper-left causal alignment.
        query = torch.randn(4, 5, heads, head_dim, dtype=dtype, device=DEVICE).transpose(1, 2)
        key = torch.randn(4, 32, kv_heads, head_dim, dtype=dtype, device=DEVICE).transpose(1, 2)
        value = torch.randn_like(key)
        expected = attention("full_mask_single_stream", query, key, value, None)
        actual = attention("fused_ragged", query, key, value, None)
        no_mask_error = float((actual.float() - expected.float()).norm().div(expected.float().norm().clamp_min(1e-12)).item())
        report["no_mask_relative_l2"] = no_mask_error
        save()
        assert no_mask_error <= 0.02, no_mask_error

        # The existing oracle checks per-request lower-right causal offsets,
        # assistant and target cached attention, and a float64 reference.
        path = Path("experiments/split_correctness/causal_offset_oracle.py")
        namespace = dict(globals())
        with split_attention_ablation("fused_ragged"), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
        ):
            exec(compile(path.read_text(), str(path), "exec"), namespace, namespace)
        report["causal_oracle"] = {
            "status": "pass", "checked_events": len(namespace["causal_records"]),
        }
        save()

        # Short end-to-end smoke on the same prompts. Exact token agreement is
        # reported, since BF16 near ties can legitimately change an argmax.
        config = copy.deepcopy(target_cfg)
        config.max_new_tokens = 24
        config.do_sample = False
        config.num_assistant_tokens = 4
        eos = config.eos_token_id
        eos_ids = set() if eos is None else ({int(eos)} if isinstance(eos, int) else set(map(int, eos)))

        def generate(variant, batch_size):
            prompts = SHORT_PROMPTS[:batch_size]
            inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
            def run_once():
                with split_attention_ablation(variant), patched_assisted_decoder(model, _split_assisted_decoding), same_tokenizer_validation(
                    model, assistant_model, tokenizer, assistant_tokenizer,
                    encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
                ):
                    return model.generate(**inputs, generation_config=config, assistant_model=assistant_model)

            run_once()  # Exclude first-use Triton compilation from measured latency.
            torch.cuda.synchronize()
            before = time.perf_counter()
            output = run_once()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - before
            logical = [generated_tokens(output, inputs, row, eos_ids) for row in range(batch_size)]
            return logical, elapsed

        for batch_size in (4, 8):
            reference, reference_seconds = generate("full_mask_single_stream", batch_size)
            candidate, fused_seconds = generate("fused_ragged", batch_size)
            matches = [left == right for left, right in zip(reference, candidate)]
            differences = []
            for row, (left, right) in enumerate(zip(reference, candidate)):
                index = first_mismatch(left, right)
                if index is None:
                    continue
                start = max(0, index - 4)
                differences.append({
                    "row": row,
                    "first_mismatch": index,
                    "reference_token": left[index] if index < len(left) else None,
                    "fused_token": right[index] if index < len(right) else None,
                    "reference_context": tokenizer.decode(left[start : index + 5], skip_special_tokens=False),
                    "fused_context": tokenizer.decode(right[start : index + 5], skip_special_tokens=False),
                })
            record = {
                "batch_size": batch_size,
                "reference_seconds": reference_seconds,
                "fused_seconds": fused_seconds,
                "reference_generated_tokens": [len(row) for row in reference],
                "fused_generated_tokens": [len(row) for row in candidate],
                "exact_rows": matches,
                "differences": differences,
            }
            report["short_generation"].append(record)
            save()
            print("FUSED SPLIT SHORT GENERATION", json.dumps(record), flush=True)
            assert all(len(row) > 0 for row in candidate), record

    report["attention_qualified"] = True
    report["exact_generation_rows"] = sum(sum(row["exact_rows"]) for row in report["short_generation"])
    report["generation_rows"] = sum(row["batch_size"] for row in report["short_generation"])
    report["qualified"] = report["exact_generation_rows"] == report["generation_rows"]
    save()
    print("FUSED SPLIT VALIDATION COMPLETE", json.dumps({
        "attention_qualified": report["attention_qualified"],
        "exact_generation_rows": report["exact_generation_rows"],
        "generation_rows": report["generation_rows"],
        "qualified": report["qualified"],
        "result": str(RESULT_PATH),
    }), flush=True)
except Exception as error:
    report["failure"] = f"{type(error).__name__}: {error}"
    save()
    raise
