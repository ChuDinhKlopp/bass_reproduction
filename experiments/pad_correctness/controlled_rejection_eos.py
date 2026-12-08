import copy
from contextlib import contextmanager

import torch
from transformers import LogitsProcessor, LogitsProcessorList

import bass.pad_assisted_decoding as controlled_pad_module


CONTROLLED_PROMPT = "Continue with one short sentence: The observatory opened"
CONTROLLED_GAMMA = 4
CONTROLLED_EOS_ID = int(tokenizer.eos_token_id)


def _regular_token_ids(count):
    excluded = {CONTROLLED_EOS_ID, int(tokenizer.pad_token_id)}
    result = []
    for text in (" alpha", " beta", " gamma", " delta", " one", " two"):
        for token_id in tokenizer.encode(text, add_special_tokens=False):
            token_id = int(token_id)
            if token_id not in excluded and token_id not in result:
                result.append(token_id)
                if len(result) == count:
                    return result
    raise AssertionError("Could not find enough ordinary control token IDs")


CONTROL_TOKEN_A, CONTROL_TOKEN_B = _regular_token_ids(2)


class _ForceTokensAtContextLengths(LogitsProcessor):
    """Force one token when the current physical context has a scripted width."""

    def __init__(self, forced_tokens):
        self.forced_tokens = {int(length): int(token_id) for length, token_id in forced_tokens.items()}

    def __call__(self, input_ids, scores):
        token_id = self.forced_tokens.get(int(input_ids.shape[-1]))
        if token_id is None:
            return scores
        forced = torch.full_like(scores, -torch.inf)
        forced[:, token_id] = 0
        return forced


@contextmanager
def _replace_first_draft_token(token_id=None):
    """Test-only candidate mutation used to force a known first-position rejection."""

    candidate_class = controlled_pad_module.AssistedCandidateGenerator
    original = candidate_class.get_candidates

    if token_id is None:
        yield
        return

    def wrapped(candidate_generator, input_ids, **kwargs):
        candidate_ids, candidate_logits = original(candidate_generator, input_ids, **kwargs)
        first_draft = input_ids.shape[-1]
        assert candidate_ids.shape[-1] > first_draft, "Assistant returned no controlled draft token"
        candidate_ids = candidate_ids.clone()
        candidate_ids[:, first_draft] = int(token_id)
        return candidate_ids, candidate_logits

    candidate_class.get_candidates = wrapped
    try:
        yield
    finally:
        candidate_class.get_candidates = original


def _controlled_config(max_new_tokens):
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = int(max_new_tokens)
    config.do_sample = False
    config.num_assistant_tokens = CONTROLLED_GAMMA
    return config


@torch.inference_mode()
def _run_controlled_case(*, forced_offsets, max_new_tokens, replacement=None):
    encoded = tokenizer([CONTROLLED_PROMPT], padding=True, return_tensors="pt").to(DEVICE)
    prompt_width = int(encoded.input_ids.shape[-1])
    forced_lengths = {prompt_width + offset: token_id for offset, token_id in forced_offsets.items()}
    processor = _ForceTokensAtContextLengths(forced_lengths)
    records = []
    old_trace = controlled_pad_module.PAD_ASSISTED_DECODING_TRACE
    controlled_pad_module.PAD_ASSISTED_DECODING_TRACE = records.append
    try:
        with _replace_first_draft_token(replacement):
            with patched_decoder(_pad_assisted_decoding):
                output = model.generate(
                    **encoded,
                    generation_config=_controlled_config(max_new_tokens),
                    assistant_model=assistant_model,
                    logits_processor=LogitsProcessorList([processor]),
                )
    finally:
        controlled_pad_module.PAD_ASSISTED_DECODING_TRACE = old_trace
    return output, records, prompt_width


def _committed(record):
    length = int(record["accepted_lengths"][0])
    return record["committed_tokens"][0, :length].tolist()


def _assert_stopped_at_eos(output, records):
    assert len(records) == 1, f"Expected EOS to stop after one round, got {len(records)} rounds"
    assert int(output[0, -1]) == CONTROLLED_EOS_ID


# 1. First draft is forced to B, while target verification is forced to A.
first_output, first_records, _ = _run_controlled_case(
    forced_offsets={0: CONTROL_TOKEN_A},
    max_new_tokens=1,
    replacement=CONTROL_TOKEN_B,
)
first = first_records[0]
assert first["candidate_length"] == 1
assert int(first["raw_n_matches"][0]) == 0
assert first["commit_kinds"][0] == "correction"
assert int(first["candidate_tokens"][0, 0]) == CONTROL_TOKEN_B
assert int(first["selected_tokens"][0, 0]) == CONTROL_TOKEN_A
assert _committed(first) == [CONTROL_TOKEN_A]
assert int(first_output[0, -1]) == CONTROL_TOKEN_A
print("CONTROLLED FIRST-DRAFT REJECTION: PASS")


# 2. Script one accepted ordinary draft followed by an accepted draft EOS.
draft_eos_output, draft_eos_records, _ = _run_controlled_case(
    forced_offsets={0: CONTROL_TOKEN_A, 1: CONTROLLED_EOS_ID},
    max_new_tokens=CONTROLLED_GAMMA + 1,
)
draft_eos = draft_eos_records[0]
assert draft_eos["candidate_length"] == 2
assert int(draft_eos["raw_n_matches"][0]) == 2
assert draft_eos["candidate_tokens"][0, :2].tolist() == [CONTROL_TOKEN_A, CONTROLLED_EOS_ID]
assert _committed(draft_eos) == [CONTROL_TOKEN_A, CONTROLLED_EOS_ID]
assert draft_eos["commit_kinds"][0] == "truncated"
_assert_stopped_at_eos(draft_eos_output, draft_eos_records)
print("CONTROLLED ACCEPTED-DRAFT EOS: PASS")


# 3. Assistant drafts B, but the target correction at the first rejection is EOS.
correction_eos_output, correction_eos_records, _ = _run_controlled_case(
    forced_offsets={0: CONTROLLED_EOS_ID},
    max_new_tokens=CONTROLLED_GAMMA + 1,
    replacement=CONTROL_TOKEN_B,
)
correction_eos = correction_eos_records[0]
assert int(correction_eos["raw_n_matches"][0]) == 0
assert correction_eos["commit_kinds"][0] == "correction"
assert int(correction_eos["candidate_tokens"][0, 0]) == CONTROL_TOKEN_B
assert int(correction_eos["selected_tokens"][0, 0]) == CONTROLLED_EOS_ID
assert _committed(correction_eos) == [CONTROLLED_EOS_ID]
_assert_stopped_at_eos(correction_eos_output, correction_eos_records)
print("CONTROLLED CORRECTION-TOKEN EOS: PASS")


# 4. All four scripted drafts match; the target-only fifth (bonus) token is EOS.
bonus_script = {offset: CONTROL_TOKEN_A for offset in range(CONTROLLED_GAMMA)}
bonus_script[CONTROLLED_GAMMA] = CONTROLLED_EOS_ID
bonus_eos_output, bonus_eos_records, _ = _run_controlled_case(
    forced_offsets=bonus_script,
    max_new_tokens=CONTROLLED_GAMMA + 1,
)
bonus_eos = bonus_eos_records[0]
assert bonus_eos["candidate_length"] == CONTROLLED_GAMMA
assert int(bonus_eos["raw_n_matches"][0]) == CONTROLLED_GAMMA
assert bonus_eos["commit_kinds"][0] == "bonus"
assert bonus_eos["candidate_tokens"][0].tolist() == [CONTROL_TOKEN_A] * CONTROLLED_GAMMA
assert bonus_eos["selected_tokens"][0, CONTROLLED_GAMMA].item() == CONTROLLED_EOS_ID
assert _committed(bonus_eos) == [CONTROL_TOKEN_A] * CONTROLLED_GAMMA + [CONTROLLED_EOS_ID]
_assert_stopped_at_eos(bonus_eos_output, bonus_eos_records)
print("CONTROLLED BONUS-TOKEN EOS: PASS")
print("CONTROLLED REJECTION/EOS TESTS: PASS")
