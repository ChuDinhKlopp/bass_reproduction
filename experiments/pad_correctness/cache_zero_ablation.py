"""Validate and time target K/V packing without zeroing masked slots.

Run through the notebook's ``pad_cache_no_zero_ablation`` experiment. Both
cases explicitly select the historical packed target-cache layout.
"""

import copy
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import bass.pad_assisted_decoding as pad_module
from bass.integration import patched_assisted_decoder, same_tokenizer_validation


PROMPTS = [
    "Explain in one sentence why a GPU helps matrix multiplication.",
    "A box has 17 red balls and 9 blue balls. How many are there?",
    "Continue this story: The laboratory door opened and the robot",
    "Describe the difference between latency and throughput in an inference server.",
]


def _fake_cache(keys, values):
    return SimpleNamespace(
        layers=[
            SimpleNamespace(keys=k, values=v, is_sliding=False,
                            is_croppable=True, is_initialized=True)
            for k, v in zip(keys, values)
        ]
    )


def _synthetic_correctness(device):
    valid = torch.tensor(
        [[0, 1, 1, 0, 1], [1, 0, 1, 0, 0]],
        device=device, dtype=torch.bool,
    )
    keys = torch.arange(2 * 2 * 5 * 3, device=device).reshape(2, 2, 5, 3).float()
    values = -keys.clone()
    keys.masked_fill_(~valid[:, None, :, None], 1000)
    values.masked_fill_(~valid[:, None, :, None], -1000)
    baseline = _fake_cache([keys], [values])
    variant = _fake_cache([keys], [values])
    baseline_mask = pad_module._pad_pack_dynamic_cache(baseline, valid, zero_invalid=True)
    variant_mask = pad_module._pad_pack_dynamic_cache(variant, valid, zero_invalid=False)
    assert torch.equal(baseline_mask, variant_mask)
    assert bool((~variant_mask).any().item())
    for name, sentinel in (("keys", 1000), ("values", -1000)):
        original = getattr(baseline.layers[0], name)
        changed = getattr(variant.layers[0], name)
        assert torch.equal(
            original.masked_select(variant_mask[:, None, :, None]),
            changed.masked_select(variant_mask[:, None, :, None]),
        ), f"valid {name} changed"
        assert bool((original.masked_select(~variant_mask[:, None, :, None]) == 0).all().item())
        assert bool((changed.masked_select(~variant_mask[:, None, :, None]) == sentinel).all().item())
    return int((~variant_mask).sum().item())


@torch.inference_mode()
def _generate(
    model, assistant_model, tokenizer, assistant_tokenizer,
    encoding_equal_at_load, config, *, skip_zeroing,
):
    inputs = tokenizer(PROMPTS, padding=True, return_tensors="pt").to(model.device)
    accepted = []
    observations = {"nonzero_invalid_rounds": 0, "poisoned_holes": 0, "rounds": 0}
    original_pack = pad_module._pad_pack_dynamic_cache
    old_flag = pad_module.PAD_SKIP_TARGET_CACHE_ZEROING
    old_holes = pad_module.PAD_KEEP_TARGET_CACHE_HOLES
    old_trace = pad_module.PAD_ASSISTED_DECODING_TRACE
    old_flow = pad_module.PAD_FLOW_TRACE

    def poison_then_pack(cache, valid_mask, output_length=None, *, zero_invalid=True):
        if not zero_invalid:
            invalid = ~valid_mask.bool()
            seen_valid = valid_mask.bool().cummax(dim=-1).values
            observations["poisoned_holes"] += int((invalid & seen_valid).sum().item())
            for layer in cache.layers:
                layer.keys.masked_fill_(invalid[:, None, :, None], 1000)
                layer.values.masked_fill_(invalid[:, None, :, None], -1000)
        return original_pack(cache, valid_mask, output_length, zero_invalid=zero_invalid)

    def observe(event):
        if event["stage"] != "target_cache_pack_output":
            return
        observations["rounds"] += 1
        invalid = ~event["cached_valid_after_pack"].bool()
        if not bool(invalid.any().item()):
            return
        layer = event["target_cache"].layers[0]
        nonzero = layer.keys.masked_select(invalid[:, None, :, None])
        if bool((nonzero != 0).any().item()):
            observations["nonzero_invalid_rounds"] += 1

    def record_acceptance(event):
        accepted.append((event["raw_n_matches"].tolist(), event["accepted_lengths"].tolist()))

    try:
        pad_module.PAD_KEEP_TARGET_CACHE_HOLES = False
        pad_module.PAD_SKIP_TARGET_CACHE_ZEROING = skip_zeroing
        pad_module.PAD_ASSISTED_DECODING_TRACE = record_acceptance
        pad_module.PAD_FLOW_TRACE = observe
        if skip_zeroing:
            pad_module._pad_pack_dynamic_cache = poison_then_pack
        with patched_assisted_decoder(model, pad_module._pad_assisted_decoding), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=encoding_equal_at_load,
        ):
            output = model.generate(
                **inputs,
                generation_config=copy.deepcopy(config),
                assistant_model=assistant_model,
            )
    finally:
        pad_module._pad_pack_dynamic_cache = original_pack
        pad_module.PAD_SKIP_TARGET_CACHE_ZEROING = old_flag
        pad_module.PAD_KEEP_TARGET_CACHE_HOLES = old_holes
        pad_module.PAD_ASSISTED_DECODING_TRACE = old_trace
        pad_module.PAD_FLOW_TRACE = old_flow
    return output.cpu(), accepted, observations


def _pack_benchmark(model):
    config = model.config
    device = model.device
    dtype = next(model.parameters()).dtype
    batch, width = 4, 256
    heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    layers = config.num_hidden_layers
    valid = torch.zeros((batch, width), device=device, dtype=torch.bool)
    for row, (left, right) in enumerate(((0, 0), (8, 3), (24, 10), (40, 16))):
        valid[row, left:width-right if right else width] = True
    keys = [torch.randn((batch, heads, width, head_dim), device=device, dtype=dtype)
            for _ in range(layers)]
    values = [torch.randn_like(k) for k in keys]
    cache = _fake_cache(keys, values)
    results = {"zero_invalid_ms": [], "keep_invalid_ms": []}
    for index in range(16):
        zero_invalid = index % 2 == 0
        for layer, key, value in zip(cache.layers, keys, values):
            layer.keys, layer.values = key, value
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        pad_module._pad_pack_dynamic_cache(cache, valid, zero_invalid=zero_invalid)
        torch.cuda.synchronize(device)
        if index >= 4:
            name = "zero_invalid_ms" if zero_invalid else "keep_invalid_ms"
            results[name].append((time.perf_counter() - start) * 1000)
    return {name: statistics.median(values) for name, values in results.items()}


def run(
    model, assistant_model, tokenizer, assistant_tokenizer,
    encoding_equal_at_load, target_cfg, output_path,
):
    assert model.device.type == "cuda", "Run the full ablation on a GPU"
    assert not pad_module.PAD_SKIP_TARGET_CACHE_ZEROING
    synthetic_invalid = _synthetic_correctness(model.device)
    config = copy.deepcopy(target_cfg)
    config.do_sample = False
    config.max_new_tokens = 24
    config.num_assistant_tokens = 4
    torch.manual_seed(1234)
    baseline, baseline_acceptance, baseline_observations = _generate(
        model, assistant_model, tokenizer, assistant_tokenizer,
        encoding_equal_at_load, config, skip_zeroing=False,
    )
    torch.manual_seed(1234)
    variant, variant_acceptance, variant_observations = _generate(
        model, assistant_model, tokenizer, assistant_tokenizer,
        encoding_equal_at_load, config, skip_zeroing=True,
    )
    assert torch.equal(baseline, variant), "PAD outputs changed without target-cache zeroing"
    assert baseline_acceptance == variant_acceptance, "Acceptance decisions changed"
    assert variant_observations["rounds"] >= 2, "Next-round cache reuse was not exercised"
    assert variant_observations["poisoned_holes"] > 0, "No rejected/invalid draft K/V was poisoned"
    assert variant_observations["nonzero_invalid_rounds"] > 0, "Invalid K/V was still zeroed"
    timings = _pack_benchmark(model)
    result = {
        "status": "pass",
        "model": getattr(model.config, "_name_or_path", ""),
        "batch_size": len(PROMPTS),
        "gamma": 4,
        "max_new_tokens": 24,
        "synthetic_invalid_slots": synthetic_invalid,
        "baseline_rounds": baseline_observations["rounds"],
        "variant": variant_observations,
        "pack_benchmark_batch": 4,
        "pack_benchmark_width": 256,
        "pack_benchmark_layers": model.config.num_hidden_layers,
        "pack_benchmark_ms": timings,
    }
    output_path = Path(output_path)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print("PAD CACHE NO-ZERO ABLATION", json.dumps(result))
    return result
