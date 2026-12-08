import copy
from contextlib import contextmanager

import torch
from transformers import LogitsProcessor, LogitsProcessorList

import bass.pad_assisted_decoding as invariant_pad_module
import bass.split_assisted_decoding as invariant_split_module
from bass.integration import same_tokenizer_validation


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
def _run_split_capture(prompts, max_new_tokens, processor=None, flow_callback=None):
    encoded = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
    prompt_counts = encoded.attention_mask.sum(dim=-1).cpu().tolist()
    acceptance = []
    flow = []

    def combined_flow(event):
        if event["stage"] in {"generation_state_output", "stopping_output"}:
            flow.append(_snapshot_flow_event(event))
        if flow_callback is not None:
            flow_callback(event)

    split_attention_calls = []
    old_acceptance = invariant_pad_module.PAD_ASSISTED_DECODING_TRACE
    old_flow = invariant_pad_module.PAD_FLOW_TRACE
    old_split_trace = invariant_split_module.SPLIT_ATTENTION_TRACE
    invariant_pad_module.PAD_ASSISTED_DECODING_TRACE = acceptance.append
    invariant_pad_module.PAD_FLOW_TRACE = combined_flow
    invariant_split_module.SPLIT_ATTENTION_TRACE = (
        lambda event: split_attention_calls.append(event["layer_idx"])
        if event["layer_idx"] == 0
        else None
    )
    try:
        kwargs = {}
        if processor is not None:
            kwargs["logits_processor"] = LogitsProcessorList([processor])
        with patched_decoder(_split_assisted_decoding), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
        ):
            output = model.generate(
                **encoded,
                generation_config=_invariant_config(max_new_tokens),
                assistant_model=assistant_model,
                **kwargs,
            )
    finally:
        invariant_pad_module.PAD_ASSISTED_DECODING_TRACE = old_acceptance
        invariant_pad_module.PAD_FLOW_TRACE = old_flow
        invariant_split_module.SPLIT_ATTENTION_TRACE = old_split_trace

    assert split_attention_calls, "SPLIT attention backend was not exercised"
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
# 2. Poison invalid target and assistant K/V slots; valid output must not move.
# ---------------------------------------------------------------------------

torch.manual_seed(SEED)
poison_baseline = _run_split_capture(INVARIANT_PROMPTS, 12)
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
poisoned = _run_split_capture(INVARIANT_PROMPTS, 12, flow_callback=_poison_flow)
assert poison_counts["target_slots"] > 0, "No invalid target K/V slots were exercised"
assert poison_counts["assistant_slots"] > 0, "No invalid assistant K/V slots were exercised"
assert poisoned["generated"] == poison_baseline["generated"]
assert _acceptance_signature(poisoned["acceptance"]) == _acceptance_signature(
    poison_baseline["acceptance"]
)
print("SPLIT INVALID TARGET/ASSISTANT K/V-TAIL POISONING ISOLATION: PASS")
print("poisoned invalid slot counts:", poison_counts)


# ---------------------------------------------------------------------------
# 3. Permuting rows must not alter each request's valid generated sequence.
# ---------------------------------------------------------------------------

PERMUTATION = [2, 0, 3, 1]
torch.manual_seed(SEED)
ordered = _run_split_capture(INVARIANT_PROMPTS, 12)
torch.manual_seed(SEED)
permuted = _run_split_capture([INVARIANT_PROMPTS[index] for index in PERMUTATION], 12)
restored = [None] * len(PERMUTATION)
for permuted_row, original_row in enumerate(PERMUTATION):
    restored[original_row] = permuted["generated"][permuted_row]
assert restored == ordered["generated"]
print("SPLIT BATCH-ROW PERMUTATION INVARIANCE: PASS")
print("permutation:", PERMUTATION)



print("SPLIT REQUEST-ISOLATION INVARIANTS: PASS")
