"""Isolated SPLIT attention ablations with output checks and short generation runs.

Uses the existing HF generate/PAD/SPLIT paths. Each variant is selected only
within a context; fused_ragged is the default outside this experiment.
"""

import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from bass.integration import patched_assisted_decoder, same_tokenizer_validation
from bass.pad_assisted_decoding import _pad_assisted_decoding
from bass.split_assisted_decoding import (
    SPLIT_SLICE_CACHE_STATS,
    _split_assisted_decoding,
    split_attention_ablation,
    split_sdpa_attention_forward,
)


ABLATION_VARIANTS = (
    "baseline", "full_mask", "view_slice", "full_mask_single_stream",
    "view_slice_single_stream", "native_gqa", "single_stream",
)
ABLATION_LENGTHS = {
    "similar": {4: [512] * 4, 8: [512] * 8},
    "mixed": {4: [128, 256, 640, 1024], 8: [128, 256, 640, 1024] * 2},
}
ABLATION_NEW_TOKENS = 32
ABLATION_GAMMA = 4
ABLATION_RESULT = Path("/kaggle/working/bass_split_attention_ablations.json")

if DEVICE.type != "cuda":
    raise RuntimeError("SPLIT attention ablations require a CUDA GPU")

heads = int(model.config.num_attention_heads)
kv_heads = int(model.config.num_key_value_heads)
head_dim = int(model.config.hidden_size // heads)
groups = heads // kv_heads
dtype = next(model.parameters()).dtype
attention_module = SimpleNamespace(
    num_key_value_groups=groups,
    layer_idx=0,
    config=SimpleNamespace(hidden_size=int(model.config.hidden_size)),
)
results = {
    "model": TARGET_ID,
    "assistant": ASSISTANT_ID,
    "gpu": torch.cuda.get_device_name(DEVICE),
    "dtype": str(dtype),
    "variants": list(ABLATION_VARIANTS),
    "max_new_tokens": ABLATION_NEW_TOKENS,
    "gamma": ABLATION_GAMMA,
    "compiled_forwards": False,
    "microbenchmark": [],
    "generation": [],
    "invalid_variants": {},
}


def _write_result():
    ABLATION_RESULT.write_text(json.dumps(results, indent=2) + "\n")


def _mask(lengths, query_length, kind):
    width = max(lengths)
    allowed = torch.zeros(
        (len(lengths), 1, query_length, width), dtype=torch.bool, device=DEVICE
    )
    for row, length in enumerate(lengths):
        start = width - length
        for query_index in range(query_length):
            allowed[row, 0, query_index, start : start + length - query_length + query_index + 1] = True
    if kind == "bool":
        return allowed
    return torch.where(allowed, 0.0, torch.finfo(dtype).min).to(dtype)


def _attention(variant, query, key, value, mask):
    with split_attention_ablation(variant):
        return split_sdpa_attention_forward(
            attention_module,
            query,
            key,
            value,
            mask,
            dropout=0.0,
            scaling=head_dim**-0.5,
        )[0]


def _relative_l2(actual, reference):
    actual, reference = actual.float(), reference.float()
    return float((actual - reference).norm().div(reference.norm().clamp_min(1e-12)).item())


def _attention_time(variant, query, key, value, mask):
    for _ in range(3):
        _attention(variant, query, key, value, mask)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    host_start = time.perf_counter()
    start.record()
    for _ in range(20):
        _attention(variant, query, key, value, mask)
    end.record()
    torch.cuda.synchronize()
    return {
        "wall_ms_per_call": (time.perf_counter() - host_start) * 1000 / 20,
        "cuda_event_ms_per_call": start.elapsed_time(end) / 20,
    }


torch.manual_seed(SEED)
for workload, sizes in ABLATION_LENGTHS.items():
    for batch_size, lengths in sizes.items():
        for query_length in (1, ABLATION_GAMMA + 1):
            width = max(lengths)
            query = torch.randn(batch_size, heads, query_length, head_dim, device=DEVICE, dtype=dtype)
            key = torch.randn(batch_size, kv_heads, width, head_dim, device=DEVICE, dtype=dtype)
            value = torch.randn_like(key)
            for mask_kind in ("bool", "additive"):
                mask = _mask(lengths, query_length, mask_kind)
                reference = _attention("baseline", query, key, value, mask)
                for variant in ABLATION_VARIANTS:
                    if variant in results["invalid_variants"]:
                        continue
                    try:
                        output = _attention(variant, query, key, value, mask)
                        error = _relative_l2(output, reference)
                        if not bool(torch.isfinite(output).all().item()) or error > 0.02:
                            raise AssertionError(
                                f"{workload} BS{batch_size} Q={query_length} "
                                f"mask={mask_kind} relative_l2={error}"
                            )
                    except (RuntimeError, NotImplementedError, AssertionError) as exc:
                        if variant == "baseline":
                            raise
                        results["invalid_variants"][variant] = f"{type(exc).__name__}: {exc}"
                        _write_result()
                        print(f"SPLIT ABLATION INVALID {variant}: {exc}", flush=True)
                        continue
                    timing = _attention_time(variant, query, key, value, mask)
                    record = {
                        "workload": workload,
                        "batch_size": batch_size,
                        "kv_lengths": lengths,
                        "query_length": query_length,
                        "mask_kind": mask_kind,
                        "variant": variant,
                        "relative_l2_vs_baseline": error,
                        **timing,
                    }
                    results["microbenchmark"].append(record)
                    _write_result()
                    print("SPLIT ATTENTION ABLATION", record, flush=True)


frozen = json.loads(Path("experiments/inputs/frozen_timing_inputs.json").read_text())
assert "cnn_dailymail" in frozen["dataset"].lower()
assert frozen["test_count"] >= 8
results["input_sha256"] = frozen["sha256"]
records = frozen["records"][frozen["dev_count"] :]
config = copy.deepcopy(target_cfg)
config.max_new_tokens = ABLATION_NEW_TOKENS
config.do_sample = False
config.num_assistant_tokens = ABLATION_GAMMA


def _generated(output, inputs):
    eos = config.eos_token_id
    eos_ids = set() if eos is None else ({int(eos)} if isinstance(eos, int) else set(map(int, eos)))
    generated = []
    for row in range(output.shape[0]):
        prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].tolist()
        tokens = output[row].tolist()
        while tokens and tokens[0] == tokenizer.pad_token_id:
            tokens.pop(0)
        if tokens[: len(prompt)] != prompt:
            raise AssertionError(f"SPLIT ablation row {row}: returned prompt differs")
        new_tokens = tokens[len(prompt) : len(prompt) + ABLATION_NEW_TOKENS]
        for index, token_id in enumerate(new_tokens):
            if token_id in eos_ids:
                new_tokens = new_tokens[: index + 1]
                break
        generated.append(new_tokens)
    return generated


@torch.inference_mode()
def _generate(method, variant, inputs):
    decoder = _pad_assisted_decoding if method == "pad" else _split_assisted_decoding
    with split_attention_ablation(variant), patched_assisted_decoder(model, decoder), same_tokenizer_validation(
        model, assistant_model, tokenizer, assistant_tokenizer,
        encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
    ):
        return model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            generation_config=config,
            assistant_model=assistant_model,
        )


for workload, sizes in ABLATION_LENGTHS.items():
    for batch_size in sizes:
        ids = [record[f"{workload}_ids"] for record in records[:batch_size]]
        inputs = tokenizer.pad(
            {"input_ids": ids}, padding=True, return_attention_mask=True, return_tensors="pt"
        ).to(DEVICE)
        outputs = {}
        for method, variant in (("pad", "baseline"), *(("split", v) for v in ABLATION_VARIANTS)):
            if method == "split" and variant in results["invalid_variants"]:
                continue
            cache_before = dict(SPLIT_SLICE_CACHE_STATS)
            print(f"SPLIT ABLATION WARMUP START {workload} BS{batch_size} {method}/{variant}", flush=True)
            torch.manual_seed(SEED)
            warmup_output = _generate(method, variant, inputs)
            torch.cuda.synchronize()
            warmup_generated = _generated(warmup_output, inputs)
            print(f"SPLIT ABLATION WARMUP COMPLETE {workload} BS{batch_size} {method}/{variant}", flush=True)
            torch.manual_seed(SEED)
            started = time.perf_counter()
            output = _generate(method, variant, inputs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            generated = _generated(output, inputs)
            if generated != warmup_generated:
                raise AssertionError(f"SPLIT {method}/{variant} warmup and timed outputs differ")
            label = "pad" if method == "pad" else variant
            outputs[label] = generated
            baseline = outputs.get("baseline")
            mismatches = None if baseline is None else [
                next((i for i, (a, b) in enumerate(zip(base, other)) if a != b),
                     min(len(base), len(other)) if len(base) != len(other) else None)
                for base, other in zip(baseline, generated)
            ]
            pad_mismatches = [
                next((i for i, (a, b) in enumerate(zip(base, other)) if a != b),
                     min(len(base), len(other)) if len(base) != len(other) else None)
                for base, other in zip(outputs["pad"], generated)
            ]
            record = {
                "workload": workload,
                "batch_size": batch_size,
                "method": method,
                "variant": variant,
                "elapsed_seconds": elapsed,
                "generated_token_count": sum(map(len, generated)),
                "tokens_per_second": sum(map(len, generated)) / elapsed,
                "first_mismatch_vs_split_baseline": mismatches,
                "exact_split_baseline": None if mismatches is None else all(x is None for x in mismatches),
                "first_mismatch_vs_pad": pad_mismatches,
            }
            if variant in {"view_slice", "view_slice_single_stream"}:
                record["slice_cache_stats"] = {
                    name: value - cache_before[name]
                    for name, value in SPLIT_SLICE_CACHE_STATS.items()
                }
            results["generation"].append(record)
            _write_result()
            print("SPLIT GENERATION ABLATION", record, flush=True)

print("SPLIT ATTENTION ABLATIONS COMPLETE", ABLATION_RESULT, flush=True)
