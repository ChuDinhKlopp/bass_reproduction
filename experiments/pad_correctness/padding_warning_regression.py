import copy
import json
import logging
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList

import bass.pad_assisted_decoding as warning_pad_module
from bass.pad_assisted_decoding import (
    _pad_assistant_seed_attention_mask,
    _pad_assistant_seed_ids,
)


RIGHT_PADDING_WARNING = "right-padding was detected"
WARNING_MAX_NEW_TOKENS = 8


class _CaptureRightPaddingWarnings(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        message = record.getMessage()
        if RIGHT_PADDING_WARNING in message:
            self.messages.append(message)


class _FinishFirstRow(LogitsProcessor):
    """Finish row 0 immediately while keeping every other row active."""

    def __init__(self, eos_token_id, continuation_token_id):
        self.eos_token_id = int(eos_token_id)
        self.continuation_token_id = int(continuation_token_id)

    def __call__(self, input_ids, scores):
        forced = torch.full_like(scores, -torch.inf)
        forced[0, self.eos_token_id] = 0
        forced[1:, self.continuation_token_id] = 0
        return forced


def _warning_regular_token_id():
    excluded = {int(tokenizer.eos_token_id), int(tokenizer.pad_token_id)}
    for token_id in tokenizer.encode(" continue", add_special_tokens=False):
        if int(token_id) not in excluded:
            return int(token_id)
    raise AssertionError("Could not find a regular continuation token")


# Tensor-level regression: only a finished row's masked trailing slot is made
# safe for assistant generation. The committed ID and mask tensors are untouched.
_pad = int(tokenizer.pad_token_id)
_seed = torch.tensor(
    [[11, 12, _pad], [_pad, 21, 22], [31, 32, _pad]], device=DEVICE
)
_mask = torch.tensor(
    [[1, 1, 0], [0, 1, 1], [1, 1, 0]], dtype=torch.bool, device=DEVICE
)
_finished = torch.tensor([True, False, False], device=DEVICE)
_assistant_seed = _pad_assistant_seed_ids(
    _seed,
    _mask,
    _finished,
    _pad,
    int(assistant_model.config.vocab_size),
)
assert int(_assistant_seed[0, -1]) != _pad
assert torch.equal(_assistant_seed[0, :-1], _seed[0, :-1])
assert torch.equal(_assistant_seed[1], _seed[1])
assert torch.equal(_assistant_seed[2], _seed[2])
assert int(_seed[0, -1]) == _pad
assert int(_seed[2, -1]) == _pad
_assistant_seed_mask = _pad_assistant_seed_attention_mask(_mask, _finished)
assert _assistant_seed_mask[0, -1]
assert _assistant_seed_mask[1, -1]
assert not _assistant_seed_mask[2, -1]
assert torch.equal(_mask, torch.tensor(
    [[1, 1, 0], [0, 1, 1], [1, 1, 0]], dtype=torch.bool, device=DEVICE
))
print("FINISHED-ROW ASSISTANT DUMMY STATE: PASS")


@torch.inference_mode()
def _run_warning_regression(name, decoder):
    prompts = [
        "Reply with one token.",
        "Continue this sentence for several words: the telescope observed",
    ]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
    assert tokenizer.padding_side == "left"
    assert inputs.attention_mask[:, -1].bool().all()

    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = WARNING_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    processor = _FinishFirstRow(tokenizer.eos_token_id, _warning_regular_token_id())

    flow_records = []
    old_trace = warning_pad_module.PAD_FLOW_TRACE
    warning_pad_module.PAD_FLOW_TRACE = flow_records.append
    handler = _CaptureRightPaddingWarnings()
    transformers_logger = logging.getLogger("transformers")
    transformers_logger.addHandler(handler)
    try:
        with patched_decoder(decoder):
            model.generate(
                **inputs,
                generation_config=config,
                assistant_model=assistant_model,
                logits_processor=LogitsProcessorList([processor]),
            )
    finally:
        transformers_logger.removeHandler(handler)
        warning_pad_module.PAD_FLOW_TRACE = old_trace

    stopping = [record for record in flow_records if record["stage"] == "stopping_output"]
    assistant_seeds = [record for record in flow_records if record["stage"] == "assistant_seed_input"]
    assistant_restores = [record for record in flow_records if record["stage"] == "assistant_seed_restore"]
    assert len(stopping) >= 2, f"{name}: test did not enter a post-EOS round"
    assert stopping[0]["unfinished_sequences"].tolist() == [0, 1]
    assert stopping[-1]["generated_counts"].tolist() == [1, WARNING_MAX_NEW_TOKENS]
    assert stopping[-1]["unfinished_sequences"].tolist() == [0, 0]
    post_eos_seeds = [
        record
        for record in assistant_seeds
        if record["previous_finished"].tolist() == [True, False]
    ]
    assert post_eos_seeds, f"{name}: no assistant draft ran with one finished row"
    temporary_dummy_rounds = 0
    for record in post_eos_seeds:
        if not record["committed_attention_mask"][0, -1]:
            temporary_dummy_rounds += 1
            assert record["assistant_seed_attention_mask"][0, -1]
        assert torch.equal(
            record["assistant_seed_attention_mask"][1],
            record["committed_attention_mask"][1],
        )
    post_eos_restores = [
        record
        for record in assistant_restores
        if record["previous_finished"].tolist() == [True, False]
    ]
    assert len(post_eos_restores) == len(post_eos_seeds)
    assert all(
        torch.equal(
            record["assistant_attention_mask"],
            record["committed_attention_mask"],
        )
        for record in post_eos_restores
    ), f"{name}: real assistant mask was not restored"
    assert not handler.messages, f"{name}: {handler.messages}"
    print(
        f"{name} FINISHED-ROW WARNING REGRESSION: PASS "
        f"rounds={len(stopping)} post_eos_drafts={len(post_eos_seeds)} "
        f"temporary_dummy_rounds={temporary_dummy_rounds} warnings=0"
    )


@torch.inference_mode()
def _run_timing_batch_warning_regression(name, decoder):
    """Replay the first frozen BS4-similar batch that warned in the main run."""

    frozen = json.loads(Path("experiments/inputs/frozen_timing_inputs.json").read_text())
    rows = [record["similar_ids"] for record in frozen["records"][16:20]]
    inputs = tokenizer.pad(
        {"input_ids": rows},
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    ).to(DEVICE)
    assert tokenizer.padding_side == "left"
    assert inputs.attention_mask[:, -1].bool().all()

    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = 128
    config.do_sample = False
    config.num_assistant_tokens = 4

    flow_records = []
    old_trace = warning_pad_module.PAD_FLOW_TRACE
    warning_pad_module.PAD_FLOW_TRACE = flow_records.append
    handler = _CaptureRightPaddingWarnings()
    transformers_logger = logging.getLogger("transformers")
    transformers_logger.addHandler(handler)
    try:
        with patched_decoder(decoder):
            model.generate(
                **inputs,
                generation_config=config,
                assistant_model=assistant_model,
            )
    finally:
        transformers_logger.removeHandler(handler)
        warning_pad_module.PAD_FLOW_TRACE = old_trace

    seed_records = [
        record for record in flow_records if record["stage"] == "assistant_seed_input"
    ]
    restore_by_round = {
        record["round"]: record
        for record in flow_records
        if record["stage"] == "assistant_seed_restore"
    }
    masked_finished_rounds = []
    for record in seed_records:
        finished = record["previous_finished"].bool()
        real_mask = record["committed_attention_mask"].bool()
        needs_dummy = finished & ~real_mask[:, -1]
        if not needs_dummy.any():
            continue
        masked_finished_rounds.append(record["round"])
        temporary_mask = record["assistant_seed_attention_mask"].bool()
        assert temporary_mask[needs_dummy, -1].all()
        assert torch.equal(temporary_mask[~needs_dummy], real_mask[~needs_dummy])
        restored = restore_by_round[record["round"]]
        assert torch.equal(
            restored["assistant_attention_mask"],
            restored["committed_attention_mask"],
        )

    assert masked_finished_rounds, (
        f"{name}: frozen timing batch did not exercise a masked finished row"
    )
    assert not handler.messages, f"{name}: {handler.messages}"
    print(
        f"{name} FROZEN BS4 FINISHED-ROW REGRESSION: PASS "
        f"dummy_rounds={len(masked_finished_rounds)} warnings=0"
    )


_run_warning_regression("PAD", _pad_assisted_decoding)
_run_warning_regression("SPLIT", _split_assisted_decoding)
_run_timing_batch_warning_regression("PAD", _pad_assisted_decoding)
_run_timing_batch_warning_regression("SPLIT", _split_assisted_decoding)
print("PADDING WARNING REGRESSION: PASS")
