import copy

import torch
import torch.nn.functional as F

import bass.pad_assisted_decoding as pad_module
import bass.split_assisted_decoding as split_cache_module


ASSISTANT_CACHE_TEST_MAX_NEW_TOKENS = 16
ASSISTANT_CACHE_TEST_PROMPTS = [
    "Explain why matrix multiplication benefits from a GPU.",
    "A box contains 17 red balls and 9 blue balls. How many balls are there?",
    "Describe the difference between latency and throughput.",
    "Continue the story: When the laboratory door opened, the robot",
]


cache_validation_records = []


@torch.inference_mode()
def _validate_synchronized_assistant_cache(event):
    generator = event["candidate_generator"]
    kwargs = generator.assistant_kwargs
    assistant_cache = kwargs.get("past_key_values")
    target_cache = event["target_cache"]
    committed_ids = event["committed_input_ids"]
    committed_mask = event["committed_mask"].bool()
    expected_positions = pad_module._pad_position_ids(committed_mask)

    assert assistant_cache is not None, "Assistant cache unexpectedly reset instead of taking the reusable path"
    assert assistant_cache is not target_cache
    assert torch.equal(kwargs["attention_mask"].bool().cpu(), committed_mask.cpu())
    assert torch.equal(kwargs["position_ids"].cpu(), expected_positions.cpu())

    prefix_length = max(committed_ids.shape[1] - 2, 0)
    prefix_mask = committed_mask[:, :prefix_length]
    assert assistant_cache.get_seq_length() == prefix_length
    assert len(assistant_cache.layers) == len(assistant_model.model.layers)

    round_max_abs = 0.0
    round_min_cosine = 1.0
    round_max_relative_l2 = 0.0
    round_invalid_max = 0.0
    compared_values = 0

    # Independent oracle: recompute each row from its exact valid committed
    # prefix, without passing any existing cache or physical padding.
    for row in range(committed_ids.shape[0]):
        row_ids = committed_ids[row, :prefix_length][prefix_mask[row]].unsqueeze(0)
        if row_ids.shape[1] == 0:
            continue
        row_mask = torch.ones_like(row_ids, dtype=torch.long)
        row_positions = torch.arange(row_ids.shape[1], device=row_ids.device).unsqueeze(0)
        fresh = assistant_model(
            input_ids=row_ids,
            attention_mask=row_mask,
            position_ids=row_positions,
            past_key_values=None,
            use_cache=True,
            return_dict=True,
        ).past_key_values

        for actual_layer, fresh_layer in zip(assistant_cache.layers, fresh.layers):
            for name in ("keys", "values"):
                actual_full = getattr(actual_layer, name)[row : row + 1]
                actual = actual_full[:, :, prefix_mask[row], :].float()
                expected = getattr(fresh_layer, name).float()
                assert actual.shape == expected.shape
                assert torch.isfinite(actual).all() and torch.isfinite(expected).all()

                difference = (actual - expected).abs()
                max_abs = float(difference.max().item())
                cosine = float(F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0).item())
                relative_l2 = float(
                    (actual - expected).norm().div(expected.norm().clamp_min(1e-12)).item()
                )
                round_max_abs = max(round_max_abs, max_abs)
                round_min_cosine = min(round_min_cosine, cosine)
                round_max_relative_l2 = max(round_max_relative_l2, relative_l2)
                compared_values += actual.numel()

                invalid = actual_full[:, :, ~prefix_mask[row], :].float()
                if invalid.numel():
                    round_invalid_max = max(round_invalid_max, float(invalid.abs().max().item()))

    # These tolerances allow BF16 differences between a batched cached decode
    # and a single-row fresh prefill, while detecting stale, misordered, or
    # cross-row K/V. The log reports the observed error so they are auditable.
    print(
        f"cache round {event['round']}: max_abs={round_max_abs:.6g} "
        f"max_relative_l2={round_max_relative_l2:.6g} min_cosine={round_min_cosine:.9f} "
        f"invalid_max={round_invalid_max:.6g}"
    )
    assert round_max_relative_l2 <= 0.02, (
        f"assistant K/V relative-L2 error is too large: {round_max_relative_l2}"
    )
    assert round_min_cosine >= 0.995, f"assistant K/V cosine is too low: {round_min_cosine}"
    assert round_invalid_max == 0.0, f"assistant invalid cache slots are nonzero: {round_invalid_max}"

    cache_validation_records.append(
        {
            "round": int(event["round"]),
            "cache_length": prefix_length,
            "accepted_lengths": event["accepted_lengths"].cpu().tolist(),
            "max_abs": round_max_abs,
            "min_cosine": round_min_cosine,
            "max_relative_l2": round_max_relative_l2,
            "invalid_max": round_invalid_max,
            "compared_values": compared_values,
        }
    )


cache_config = copy.deepcopy(target_cfg)
cache_config.max_new_tokens = ASSISTANT_CACHE_TEST_MAX_NEW_TOKENS
cache_config.do_sample = False
cache_config.num_assistant_tokens = 4
cache_inputs = tokenizer(
    ASSISTANT_CACHE_TEST_PROMPTS, padding=True, return_tensors="pt"
).to(DEVICE)

split_cache_attention_calls = []
old_cache_trace = pad_module.PAD_ASSISTANT_CACHE_TRACE
old_split_cache_trace = split_cache_module.SPLIT_ATTENTION_TRACE
pad_module.PAD_ASSISTANT_CACHE_TRACE = _validate_synchronized_assistant_cache
split_cache_module.SPLIT_ATTENTION_TRACE = (
    lambda event: split_cache_attention_calls.append(event["layer_idx"])
    if event["layer_idx"] == 0
    else None
)
try:
    with patched_decoder(_split_assisted_decoding):
        model.generate(
            **cache_inputs,
            generation_config=cache_config,
            assistant_model=assistant_model,
        )
finally:
    pad_module.PAD_ASSISTANT_CACHE_TRACE = old_cache_trace
    split_cache_module.SPLIT_ATTENTION_TRACE = old_split_cache_trace

assert split_cache_attention_calls, "SPLIT attention backend was not exercised"
assert len(cache_validation_records) >= 2, "Need at least two rounds to validate cache reuse"
assert any(
    len(set(record["accepted_lengths"])) > 1 for record in cache_validation_records
), "The test did not exercise unequal per-request advancement"

worst_max_abs = max(record["max_abs"] for record in cache_validation_records)
worst_min_cosine = min(record["min_cosine"] for record in cache_validation_records)
worst_relative_l2 = max(record["max_relative_l2"] for record in cache_validation_records)
total_compared = sum(record["compared_values"] for record in cache_validation_records)

print("SPLIT ASSISTANT CACHE VALUE/SYNCHRONIZATION: PASS")
print("validated rounds:", len(cache_validation_records))
print("accepted lengths by round:", [record["accepted_lengths"] for record in cache_validation_records])
print("cache lengths:", [record["cache_length"] for record in cache_validation_records])
print("compared valid K/V scalar values:", total_compared)
print("worst max absolute difference:", worst_max_abs)
print("worst relative-L2 difference:", worst_relative_l2)
print("worst cosine similarity:", worst_min_cosine)
print("invalid packed-slot maximum:", max(record["invalid_max"] for record in cache_validation_records))
