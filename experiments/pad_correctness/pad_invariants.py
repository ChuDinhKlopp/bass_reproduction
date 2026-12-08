import copy
from contextlib import contextmanager

import torch
from transformers import LogitsProcessor, LogitsProcessorList

import bass.pad_assisted_decoding as invariant_pad_module


INVARIANT_GAMMA = 4
INVARIANT_EOS = int(tokenizer.eos_token_id)
INVARIANT_PAD = int(tokenizer.pad_token_id)
INVARIANT_PROMPTS = [
    "Explain why matrix multiplication benefits from a GPU.",
    "A box contains 17 red balls and 9 blue balls. How many balls are there?",
    "Describe the difference between latency and throughput.",
    "Continue the story: When the laboratory door opened, the robot",
]


def _ordinary_ids(count):
    excluded = {INVARIANT_EOS, INVARIANT_PAD}
    found = []
    for text in (" alpha", " beta", " gamma", " delta", " one", " two"):
        for token_id in tokenizer.encode(text, add_special_tokens=False):
            token_id = int(token_id)
            if token_id not in excluded and token_id not in found:
                found.append(token_id)
                if len(found) == count:
                    return found
    raise AssertionError("Could not find ordinary control token IDs")


INVARIANT_A, INVARIANT_B, INVARIANT_C = _ordinary_ids(3)


class _ForceRowsAtWidths(LogitsProcessor):
    """Force one token per row at selected physical context widths."""

    def __init__(self, script):
        self.script = {
            int(width): torch.tensor(tokens, dtype=torch.long)
            for width, tokens in script.items()
        }

    def __call__(self, input_ids, scores):
        tokens = self.script.get(int(input_ids.shape[-1]))
        if tokens is None:
            return scores
        assert tokens.numel() == scores.shape[0]
        forced = torch.full_like(scores, -torch.inf)
        rows = torch.arange(scores.shape[0], device=scores.device)
        forced[rows, tokens.to(scores.device)] = 0
        return forced


def _invariant_config(max_new_tokens):
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = int(max_new_tokens)
    config.do_sample = False
    config.num_assistant_tokens = INVARIANT_GAMMA
    return config


def _snapshot_flow_event(event):
    stage = event["stage"]
    result = {"stage": stage, "round": int(event["round"])}
    if stage == "generation_state_output":
        for name in ("input_ids", "attention_mask", "committed_attention_mask", "position_ids"):
            value = event[name]
            result[name] = value.detach().cpu().clone()
        target_cache = event["target_cache"]
        assistant_cache = event["assistant_cache"]
        result["target_cache_length"] = target_cache.get_seq_length()
        result["assistant_cache_length"] = None if assistant_cache is None else assistant_cache.get_seq_length()
    elif stage == "stopping_output":
        result["generated_counts"] = event["generated_counts"].detach().cpu().clone()
        result["unfinished_sequences"] = event["unfinished_sequences"].detach().cpu().clone()
    return result


@torch.inference_mode()
def _run_pad_capture(prompts, max_new_tokens, processor=None, flow_callback=None):
    encoded = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
    prompt_counts = encoded.attention_mask.sum(dim=-1).cpu().tolist()
    acceptance = []
    flow = []

    def combined_flow(event):
        if event["stage"] in {"generation_state_output", "stopping_output"}:
            flow.append(_snapshot_flow_event(event))
        if flow_callback is not None:
            flow_callback(event)

    old_acceptance = invariant_pad_module.PAD_ASSISTED_DECODING_TRACE
    old_flow = invariant_pad_module.PAD_FLOW_TRACE
    invariant_pad_module.PAD_ASSISTED_DECODING_TRACE = acceptance.append
    invariant_pad_module.PAD_FLOW_TRACE = combined_flow
    try:
        kwargs = {}
        if processor is not None:
            kwargs["logits_processor"] = LogitsProcessorList([processor])
        with patched_decoder(_pad_assisted_decoding):
            output = model.generate(
                **encoded,
                generation_config=_invariant_config(max_new_tokens),
                assistant_model=assistant_model,
                **kwargs,
            )
    finally:
        invariant_pad_module.PAD_ASSISTED_DECODING_TRACE = old_acceptance
        invariant_pad_module.PAD_FLOW_TRACE = old_flow

    states = [event for event in flow if event["stage"] == "generation_state_output"]
    assert states, "PAD produced no generation-state trace"
    final = states[-1]
    generated = []
    for row, prompt_count in enumerate(prompt_counts):
        valid_ids = final["input_ids"][row][final["committed_attention_mask"][row].bool()].tolist()
        generated.append(valid_ids[int(prompt_count):])
    return {
        "output": output.detach().cpu(),
        "acceptance": acceptance,
        "flow": flow,
        "states": states,
        "generated": generated,
        "prompt_width": int(encoded.input_ids.shape[-1]),
    }


def _acceptance_signature(records):
    signature = []
    for record in records:
        signature.append(
            {
                "candidate_tokens": record["candidate_tokens"].tolist(),
                "selected_tokens": record["selected_tokens"].tolist(),
                "raw_n_matches": record["raw_n_matches"].tolist(),
                "accepted_lengths": record["accepted_lengths"].tolist(),
                "committed_tokens": record["committed_tokens"].tolist(),
                "commit_kinds": list(record["commit_kinds"]),
            }
        )
    return signature


# ---------------------------------------------------------------------------
# 1. Assistant-cache reset and fresh-prefill fallback.
# ---------------------------------------------------------------------------

FALLBACK_PROMPT = "Continue briefly: A telescope gathers light"
fallback_encoded = tokenizer([FALLBACK_PROMPT], return_tensors="pt")
fallback_width = int(fallback_encoded.input_ids.shape[-1])
fallback_script = {
    fallback_width + offset: [INVARIANT_A]
    for offset in range(10)
}


@contextmanager
def _observe_assistant_prefill(reuse_flags):
    candidate_class = invariant_pad_module.AssistedCandidateGenerator
    original = candidate_class._generate_candidates

    def wrapped(generator, generation_args):
        reuse_flags.append(generator.assistant_kwargs.get("past_key_values") is not None)
        return original(generator, generation_args)

    candidate_class._generate_candidates = wrapped
    try:
        yield
    finally:
        candidate_class._generate_candidates = original


baseline_reuse = []
with _observe_assistant_prefill(baseline_reuse):
    fallback_baseline = _run_pad_capture(
        [FALLBACK_PROMPT], 10, _ForceRowsAtWidths(fallback_script)
    )

reset_reuse = []
reset_events = []
original_sync = invariant_pad_module._pad_sync_assistant_cache


def _force_first_sync_reset(candidate_generator, **kwargs):
    cache = candidate_generator.assistant_kwargs.get("past_key_values")
    if not reset_events:
        assert cache is not None and cache.get_seq_length() > 0
        cache.crop(-1)  # violate expected geometry so the real helper takes its reset path
    original_sync(candidate_generator, **kwargs)
    reset_events.append(candidate_generator.assistant_kwargs.get("past_key_values") is None)


invariant_pad_module._pad_sync_assistant_cache = _force_first_sync_reset
try:
    with _observe_assistant_prefill(reset_reuse):
        fallback_reset = _run_pad_capture(
            [FALLBACK_PROMPT], 10, _ForceRowsAtWidths(fallback_script)
        )
finally:
    invariant_pad_module._pad_sync_assistant_cache = original_sync

assert baseline_reuse[:2] == [False, True], baseline_reuse
assert reset_events[0] is True, "Malformed assistant cache was not dropped"
assert reset_reuse[:2] == [False, False], reset_reuse
assert fallback_reset["generated"] == fallback_baseline["generated"] == [[INVARIANT_A] * 10]
assert _acceptance_signature(fallback_reset["acceptance"]) == _acceptance_signature(
    fallback_baseline["acceptance"]
)
print("ASSISTANT CACHE RESET/FRESH PREFILL FALLBACK: PASS")
print("baseline cache-present flags before assistant calls:", baseline_reuse)
print("forced-reset cache-present flags before assistant calls:", reset_reuse)


# ---------------------------------------------------------------------------
# 2. Poison invalid target and assistant K/V slots; valid output must not move.
# ---------------------------------------------------------------------------

torch.manual_seed(SEED)
poison_baseline = _run_pad_capture(INVARIANT_PROMPTS, 12)
poison_counts = {"target_slots": 0, "assistant_slots": 0}


def _poison_invalid(cache, valid_mask, counter_name):
    if cache is None:
        return
    valid_mask = valid_mask.to(torch.bool)
    assert cache.get_seq_length() == valid_mask.shape[-1]
    invalid = ~valid_mask
    poison_counts[counter_name] += int(invalid.sum().item())
    for layer in cache.layers:
        for name, sentinel in (("keys", 1000.0), ("values", -1000.0)):
            states = getattr(layer, name)
            states.masked_fill_(invalid[:, None, :, None].to(states.device), sentinel)


def _poison_flow(event):
    if event["stage"] == "target_cache_pack_output":
        _poison_invalid(
            event["target_cache"],
            event["cached_valid_after_pack"],
            "target_slots",
        )
    elif event["stage"] == "generation_state_output":
        cache = event["assistant_cache"]
        if cache is not None:
            length = cache.get_seq_length()
            valid = event["assistant_attention_mask"][:, :length]
            _poison_invalid(cache, valid, "assistant_slots")


torch.manual_seed(SEED)
poisoned = _run_pad_capture(INVARIANT_PROMPTS, 12, flow_callback=_poison_flow)
assert poison_counts["target_slots"] > 0, "No invalid target K/V slots were exercised"
assert poison_counts["assistant_slots"] > 0, "No invalid assistant K/V slots were exercised"
assert poisoned["generated"] == poison_baseline["generated"]
assert _acceptance_signature(poisoned["acceptance"]) == _acceptance_signature(
    poison_baseline["acceptance"]
)
print("INVALID TARGET/ASSISTANT K/V-TAIL POISONING ISOLATION: PASS")
print("poisoned invalid slot counts:", poison_counts)


# ---------------------------------------------------------------------------
# 3. Permuting rows must not alter each request's valid generated sequence.
# ---------------------------------------------------------------------------

PERMUTATION = [2, 0, 3, 1]
torch.manual_seed(SEED)
ordered = _run_pad_capture(INVARIANT_PROMPTS, 12)
torch.manual_seed(SEED)
permuted = _run_pad_capture([INVARIANT_PROMPTS[index] for index in PERMUTATION], 12)
restored = [None] * len(PERMUTATION)
for permuted_row, original_row in enumerate(PERMUTATION):
    restored[original_row] = permuted["generated"][permuted_row]
assert restored == ordered["generated"]
print("BATCH-ROW PERMUTATION INVARIANCE: PASS")
print("permutation:", PERMUTATION)


# ---------------------------------------------------------------------------
# 4. Controlled mixed batch, with first and second round state assertions.
# ---------------------------------------------------------------------------

MIXED_PROMPTS = ["Continue: The signal arrived"] * 4
mixed_width = int(tokenizer([MIXED_PROMPTS[0]], return_tensors="pt").input_ids.shape[-1])
mixed_script = {
    mixed_width + 0: [INVARIANT_A, INVARIANT_A, INVARIANT_A, INVARIANT_A],
    mixed_width + 1: [INVARIANT_A, INVARIANT_A, INVARIANT_A, INVARIANT_EOS],
    mixed_width + 2: [INVARIANT_A, INVARIANT_A, INVARIANT_A, INVARIANT_A],
    mixed_width + 3: [INVARIANT_A, INVARIANT_A, INVARIANT_A, INVARIANT_A],
    mixed_width + 4: [INVARIANT_A, INVARIANT_A, INVARIANT_C, INVARIANT_A],
    mixed_width + 5: [INVARIANT_A] * 4,
    mixed_width + 6: [INVARIANT_A] * 4,
    mixed_width + 7: [INVARIANT_A] * 4,
    mixed_width + 8: [INVARIANT_A] * 4,
    mixed_width + 9: [INVARIANT_EOS, INVARIANT_EOS, INVARIANT_C, INVARIANT_A],
}

candidate_class = invariant_pad_module.AssistedCandidateGenerator
original_get_candidates = candidate_class.get_candidates
mixed_candidate_calls = 0


def _mixed_candidates(generator, input_ids, **kwargs):
    global mixed_candidate_calls
    candidate_ids, candidate_logits = original_get_candidates(generator, input_ids, **kwargs)
    if mixed_candidate_calls == 0:
        base = input_ids.shape[-1]
        candidate_ids = candidate_ids.clone()
        candidate_ids[0, base + 0] = INVARIANT_B  # first-token rejection
        candidate_ids[1, base + 2] = INVARIANT_B  # middle rejection
    mixed_candidate_calls += 1
    return candidate_ids, candidate_logits


candidate_class.get_candidates = _mixed_candidates
try:
    mixed = _run_pad_capture(
        MIXED_PROMPTS,
        10,
        _ForceRowsAtWidths(mixed_script),
    )
finally:
    candidate_class.get_candidates = original_get_candidates

assert len(mixed["acceptance"]) == 2
round0, round1 = mixed["acceptance"]
assert round0["raw_n_matches"].tolist() == [0, 2, 4, 2]
assert round0["accepted_lengths"].tolist() == [1, 3, 5, 2]
assert round0["commit_kinds"] == ["correction", "correction", "bonus", "truncated"]
assert round1["raw_n_matches"].tolist() == [4, 4, 4, 4]
assert round1["accepted_lengths"].tolist() == [5, 5, 5, 0]
assert round1["commit_kinds"] == ["bonus", "bonus", "bonus", "finished"]

assert len(mixed["states"]) == 2
for state in mixed["states"]:
    width = state["input_ids"].shape[-1]
    assert state["target_cache_length"] == width - 1
    assert torch.equal(
        state["position_ids"],
        invariant_pad_module._pad_position_ids(state["attention_mask"]),
    )

stops = [event for event in mixed["flow"] if event["stage"] == "stopping_output"]
assert stops[0]["generated_counts"].tolist() == [1, 3, 5, 2]
assert stops[0]["unfinished_sequences"].tolist() == [1, 1, 1, 0]
assert stops[1]["generated_counts"].tolist() == [6, 8, 10, 2]
assert stops[1]["unfinished_sequences"].tolist() == [0, 0, 0, 0]
assert mixed["generated"] == [
    [INVARIANT_A] + [INVARIANT_A] * 4 + [INVARIANT_EOS],
    [INVARIANT_A] * 3 + [INVARIANT_A] * 4 + [INVARIANT_EOS],
    [INVARIANT_A] * 4 + [INVARIANT_C] + [INVARIANT_A] * 4 + [INVARIANT_C],
    [INVARIANT_A, INVARIANT_EOS],
]
print("CONTROLLED MIXED TWO-ROUND BATCH: PASS")
print("round 0 matches/accepted:", round0["raw_n_matches"].tolist(), round0["accepted_lengths"].tolist())
print("round 1 matches/accepted:", round1["raw_n_matches"].tolist(), round1["accepted_lengths"].tolist())
print("PAD REMAINING INVARIANT TESTS: PASS")
