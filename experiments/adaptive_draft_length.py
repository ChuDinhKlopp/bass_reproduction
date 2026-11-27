import copy
from contextlib import contextmanager

import torch
from transformers import LogitsProcessor, LogitsProcessorList

import bass.pad_assisted_decoding as adaptive_pad_module
import bass.split_assisted_decoding as adaptive_split_module


ADAPTIVE_PROMPTS = ["Continue briefly: The signal arrived"] * 4
ADAPTIVE_MAX_NEW_TOKENS = 12


def _ordinary_token_ids(count):
    excluded = {int(tokenizer.pad_token_id), int(tokenizer.eos_token_id)}
    result = []
    for text in (" alpha", " beta", " one"):
        for token_id in tokenizer.encode(text, add_special_tokens=False):
            token_id = int(token_id)
            if token_id not in excluded and token_id not in result:
                result.append(token_id)
                if len(result) == count:
                    return result
    raise AssertionError("Could not find enough ordinary control tokens")


ADAPTIVE_CONTROL_TOKEN, ADAPTIVE_REJECTED_TOKEN = _ordinary_token_ids(2)


class _ForceOneToken(LogitsProcessor):
    def __init__(self, token_id):
        self.token_id = int(token_id)

    def __call__(self, input_ids, scores):
        forced = torch.full_like(scores, -torch.inf)
        forced[:, self.token_id] = 0
        return forced


@contextmanager
def _replace_first_draft_token(token_id=None):
    candidate_class = adaptive_pad_module.AssistedCandidateGenerator
    original = candidate_class.get_candidates
    if token_id is None:
        yield
        return

    def wrapped(candidate_generator, input_ids, **kwargs):
        candidate_ids, candidate_logits = original(candidate_generator, input_ids, **kwargs)
        first_draft = input_ids.shape[-1]
        assert candidate_ids.shape[-1] > first_draft
        candidate_ids = candidate_ids.clone()
        candidate_ids[:, first_draft] = int(token_id)
        return candidate_ids, candidate_logits

    candidate_class.get_candidates = wrapped
    try:
        yield
    finally:
        candidate_class.get_candidates = original


def _snapshot_adaptive_event(event):
    result = {}
    for key, value in event.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.detach().cpu().clone()
        else:
            result[key] = value
    return result


def _assert_algorithm_trace(events):
    assert events, "No adaptive draft updates were recorded"
    assert events[0]["gamma_before"] == 4
    assert events[0]["state_before"] == 0
    for index, event in enumerate(events):
        active = event["active_mask"].bool()
        raw = event["raw_n_matches"]
        accepted = event["accepted_lengths"]
        expected_counts = torch.minimum(raw, accepted).masked_fill(~active, 0)
        assert torch.equal(event["accepted_draft_counts"], expected_counts)

        expected_gamma, expected_state = adaptive_pad_module._bass_update_draft_length(
            int(event["gamma_before"]),
            int(event["state_before"]),
            expected_counts,
            active,
        )
        assert int(event["gamma_after"]) == expected_gamma
        assert int(event["state_after"]) == expected_state
        assert int(event["maximum_accepted_drafts"]) == int(expected_counts[active].max())
        assert event["branch"] == (
            "increase"
            if int(event["maximum_accepted_drafts"]) == int(event["gamma_before"])
            else "decrease"
        )
        assert 1 <= int(event["gamma_after"]) <= 8
        if index + 1 < len(events):
            assert int(events[index + 1]["gamma_before"]) == int(event["gamma_after"])
            assert int(events[index + 1]["state_before"]) == int(event["state_after"])

    assert any(
        int(event["gamma_after"]) != int(event["gamma_before"])
        for event in events
    ), "The integration run did not exercise a changing gamma"


# Exact Algorithm 1 transitions, including the assignment bounds and the
# stronger second consecutive decrease.
active4 = torch.ones(4, dtype=torch.bool)
gamma, state = adaptive_pad_module._bass_update_draft_length(
    4, 0, torch.tensor([0, 2, 4, 2]), active4
)
assert (gamma, state) == (6, 0)
gamma, state = adaptive_pad_module._bass_update_draft_length(
    gamma, state, torch.tensor([2, 5, 1, 3]), active4
)
assert (gamma, state) == (5, 1)
gamma, state = adaptive_pad_module._bass_update_draft_length(
    gamma, state, torch.tensor([2, 1, 0, 2]), active4
)
assert (gamma, state) == (3, 1)
gamma, state = adaptive_pad_module._bass_update_draft_length(
    gamma, state, torch.tensor([3, 0, 1, 2]), active4
)
assert (gamma, state) == (5, 0)
gamma, state = adaptive_pad_module._bass_update_draft_length(
    8, 1, torch.tensor([7, 2, 1, 0]), active4
)
assert (gamma, state) == (7, 1)
gamma, state = adaptive_pad_module._bass_update_draft_length(
    8, 0, torch.tensor([8, 0, 0, 0]), active4
)
assert (gamma, state) == (8, 0)
gamma, state = adaptive_pad_module._bass_update_draft_length(
    4,
    0,
    torch.tensor([0, 4, 4, 4]),
    torch.tensor([True, False, False, False]),
)
assert (gamma, state) == (3, 1), "Finished rows must not affect the active-batch update"
print("BASS ADAPTIVE ALGORITHM 1 TRANSITIONS: PASS")


# Direct correction/bonus exclusion examples, including EOS/limit truncation
# and a row that was already finished before this round.
accounting = adaptive_pad_module._bass_accepted_draft_counts(
    raw_n_matches=torch.tensor([0, 2, 4, 4, 2, 4, 4]),
    accepted_lengths=torch.tensor([1, 3, 5, 2, 3, 5, 5]),
    previous_finished=torch.tensor([False, False, False, False, False, False, True]),
)
assert accounting.tolist() == [0, 2, 4, 2, 2, 4, 0]
print("BASS ADAPTIVE CORRECTION/BONUS COUNTING: PASS")


@torch.inference_mode()
def _run_controlled_accounting(replacement, max_new_tokens):
    inputs = tokenizer(ADAPTIVE_PROMPTS, padding=True, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = int(max_new_tokens)
    config.do_sample = False
    config.num_assistant_tokens = 4
    config.bass_adaptive_draft_length = True
    events = []
    old_flow = adaptive_pad_module.PAD_FLOW_TRACE
    adaptive_pad_module.PAD_FLOW_TRACE = (
        lambda event: events.append(_snapshot_adaptive_event(event))
        if event["stage"] == "adaptive_draft_update"
        else None
    )
    try:
        with _replace_first_draft_token(replacement):
            with patched_decoder(_pad_assisted_decoding):
                model.generate(
                    **inputs,
                    generation_config=config,
                    assistant_model=assistant_model,
                    logits_processor=LogitsProcessorList(
                        [_ForceOneToken(ADAPTIVE_CONTROL_TOKEN)]
                    ),
                )
    finally:
        adaptive_pad_module.PAD_FLOW_TRACE = old_flow
    assert events
    return events[0]


rejection_event = _run_controlled_accounting(ADAPTIVE_REJECTED_TOKEN, 1)
assert rejection_event["raw_n_matches"].tolist() == [0, 0, 0, 0]
assert rejection_event["accepted_lengths"].tolist() == [1, 1, 1, 1]
assert rejection_event["accepted_draft_counts"].tolist() == [0, 0, 0, 0]
assert (rejection_event["gamma_before"], rejection_event["gamma_after"]) == (4, 3)
print("BASS ADAPTIVE CONTROLLED FIRST-REJECTION ROUND: PASS")

full_event = _run_controlled_accounting(None, 5)
assert full_event["raw_n_matches"].tolist() == [4, 4, 4, 4]
assert full_event["accepted_lengths"].tolist() == [5, 5, 5, 5]
assert full_event["accepted_draft_counts"].tolist() == [4, 4, 4, 4]
assert (full_event["gamma_before"], full_event["gamma_after"]) == (4, 6)
print("BASS ADAPTIVE CONTROLLED FULL-ACCEPTANCE/BONUS ROUND: PASS")


@torch.inference_mode()
def _run_adaptive(decoder):
    inputs = tokenizer(ADAPTIVE_PROMPTS, padding=True, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = ADAPTIVE_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    config.bass_adaptive_draft_length = True
    processor = LogitsProcessorList([_ForceOneToken(ADAPTIVE_CONTROL_TOKEN)])

    adaptive_events = []
    split_attention_calls = []
    old_flow = adaptive_pad_module.PAD_FLOW_TRACE
    old_split = adaptive_split_module.SPLIT_ATTENTION_TRACE

    def flow_trace(event):
        if event["stage"] == "adaptive_draft_update":
            adaptive_events.append(_snapshot_adaptive_event(event))

    adaptive_pad_module.PAD_FLOW_TRACE = flow_trace
    adaptive_split_module.SPLIT_ATTENTION_TRACE = (
        lambda event: split_attention_calls.append(event["layer_idx"])
        if event["layer_idx"] == 0
        else None
    )
    try:
        torch.manual_seed(SEED)
        with patched_decoder(decoder):
            output = model.generate(
                **inputs,
                generation_config=config,
                assistant_model=assistant_model,
                logits_processor=processor,
            ).cpu()
    finally:
        adaptive_pad_module.PAD_FLOW_TRACE = old_flow
        adaptive_split_module.SPLIT_ATTENTION_TRACE = old_split

    prompt_width = inputs.input_ids.shape[1]
    generated = output[:, prompt_width : prompt_width + ADAPTIVE_MAX_NEW_TOKENS]
    assert generated.shape == (len(ADAPTIVE_PROMPTS), ADAPTIVE_MAX_NEW_TOKENS)
    assert torch.equal(
        generated,
        torch.full_like(generated, ADAPTIVE_CONTROL_TOKEN),
    )
    _assert_algorithm_trace(adaptive_events)
    return output, adaptive_events, split_attention_calls


# Two independent calls per backend prove deterministic output and that each
# new batch resets Algorithm 1 to gamma=4, s=0.
pad_output_1, pad_trace_1, _ = _run_adaptive(_pad_assisted_decoding)
pad_output_2, pad_trace_2, _ = _run_adaptive(_pad_assisted_decoding)
assert torch.equal(pad_output_1, pad_output_2)
assert pad_trace_1[0]["gamma_before"] == pad_trace_2[0]["gamma_before"] == 4
assert pad_trace_1[0]["state_before"] == pad_trace_2[0]["state_before"] == 0
print("PAD ADAPTIVE RESET/DETERMINISM: PASS")
print(
    "PAD gamma trace:",
    [(event["gamma_before"], event["gamma_after"]) for event in pad_trace_1],
)

split_output_1, split_trace_1, split_calls_1 = _run_adaptive(_split_assisted_decoding)
split_output_2, split_trace_2, split_calls_2 = _run_adaptive(_split_assisted_decoding)
assert torch.equal(split_output_1, split_output_2)
assert torch.equal(split_output_1, pad_output_1)
assert split_calls_1 and split_calls_2, "SPLIT attention was not exercised"
assert split_trace_1[0]["gamma_before"] == split_trace_2[0]["gamma_before"] == 4
assert split_trace_1[0]["state_before"] == split_trace_2[0]["state_before"] == 0
print("SPLIT ADAPTIVE RESET/DETERMINISM/CONTROLLED CORRECTNESS: PASS")
print(
    "SPLIT gamma trace:",
    [(event["gamma_before"], event["gamma_after"]) for event in split_trace_1],
)
print("BASS ADAPTIVE DRAFT-LENGTH INTEGRATION: PASS")
