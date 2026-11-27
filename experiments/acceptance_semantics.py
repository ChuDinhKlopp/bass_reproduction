import copy

import torch

import bass.pad_assisted_decoding as pad_module


ACCEPTANCE_TEST_MAX_NEW_TOKENS = 24
ACCEPTANCE_TEST_PROMPTS = [
    "Explain why matrix multiplication benefits from a GPU.",
    "A box contains 17 red balls and 9 blue balls. How many balls are there?",
    "Describe the difference between latency and throughput.",
    "Continue the story: When the laboratory door opened, the robot",
]


def _acceptance_config():
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = ACCEPTANCE_TEST_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    return config


@torch.inference_mode()
def _run_pad_with_trace(prompts, draft_model):
    encoded = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
    records = []
    old_trace = pad_module.PAD_ASSISTED_DECODING_TRACE
    pad_module.PAD_ASSISTED_DECODING_TRACE = records.append
    try:
        with patched_decoder(_pad_assisted_decoding):
            output = model.generate(
                **encoded,
                generation_config=_acceptance_config(),
                assistant_model=draft_model,
            )
    finally:
        pad_module.PAD_ASSISTED_DECODING_TRACE = old_trace
    return output, records


def _row_tokens(record, row):
    accepted = int(record["accepted_lengths"][row])
    return record["committed_tokens"][row, :accepted].tolist()


def _assert_correction(record, row):
    gamma = record["candidate_length"]
    matches = int(record["raw_n_matches"][row])
    committed = _row_tokens(record, row)
    candidates = record["candidate_tokens"][row].tolist()
    selected = record["selected_tokens"][row].tolist()

    assert record["commit_kinds"][row] == "correction"
    assert matches < gamma
    assert len(committed) == matches + 1
    assert committed[:matches] == candidates[:matches]
    assert committed[:matches] == selected[:matches]
    assert candidates[matches] != selected[matches]
    assert committed[matches] == selected[matches]
    return matches, candidates, selected, committed


def _assert_bonus(record, row):
    gamma = record["candidate_length"]
    matches = int(record["raw_n_matches"][row])
    committed = _row_tokens(record, row)
    candidates = record["candidate_tokens"][row].tolist()
    selected = record["selected_tokens"][row].tolist()

    assert record["commit_kinds"][row] == "bonus"
    assert matches == gamma
    assert len(committed) == gamma + 1
    assert committed[:gamma] == candidates
    assert committed[:gamma] == selected[:gamma]
    assert committed[gamma] == selected[gamma]
    return candidates, selected, committed


# Rejection path: the smaller assistant should naturally disagree with the target.
_, correction_records = _run_pad_with_trace(ACCEPTANCE_TEST_PROMPTS, assistant_model)
correction_cases = [
    (round_index, row, record)
    for round_index, record in enumerate(correction_records)
    for row, kind in enumerate(record["commit_kinds"])
    if kind == "correction"
]
assert correction_cases, "No correction case was observed"
correction_round, correction_row, correction_record = correction_cases[0]
matches, candidates, selected, committed = _assert_correction(correction_record, correction_row)

print("CORRECTION PASS")
print(f"round={correction_round} row={correction_row} matched_drafts={matches}")
print("candidate IDs:", candidates)
print("target IDs:   ", selected)
print("committed IDs:", committed)
print("committed text:", tokenizer.decode(committed, skip_special_tokens=False))


# Full-acceptance path: using the target as its own assistant deterministically
# produces accepted draft prefixes. Require a later round to prove that target
# and assistant caches remain usable after committing the bonus token.
saved_target_assistant_settings = {
    "num_assistant_tokens": model.generation_config.num_assistant_tokens,
    "num_assistant_tokens_schedule": model.generation_config.num_assistant_tokens_schedule,
    "assistant_confidence_threshold": model.generation_config.assistant_confidence_threshold,
}
try:
    model.generation_config.num_assistant_tokens = 4
    model.generation_config.num_assistant_tokens_schedule = "constant"
    model.generation_config.assistant_confidence_threshold = 0.0
    _, bonus_records = _run_pad_with_trace(
        ["A student has twelve apples and gives four away. How many apples remain?"],
        model,
    )
finally:
    for name, value in saved_target_assistant_settings.items():
        setattr(model.generation_config, name, value)

bonus_cases = [
    (round_index, record)
    for round_index, record in enumerate(bonus_records[:-1])
    if record["commit_kinds"][0] == "bonus"
]
assert bonus_cases, "No non-final bonus case was observed"
bonus_round, bonus_record = bonus_cases[0]
candidates, selected, committed = _assert_bonus(bonus_record, 0)

print("BONUS PASS")
print(f"round={bonus_round}; round {bonus_round + 1} completed after cache catch-up")
print("candidate IDs:", candidates)
print("target IDs:   ", selected)
print("committed IDs:", committed)
print("bonus token ID:", committed[-1])
print("committed text:", tokenizer.decode(committed, skip_special_tokens=False))
print("ACCEPTANCE SEMANTICS TESTS: PASS")
