import copy

import torch

import bass.pad_assisted_decoding as fixed_pad_module
import bass.split_assisted_decoding as fixed_split_module


FIXED_REGRESSION_PROMPTS = [
    "Explain why a GPU is useful for matrix multiplication.",
    "A basket contains twelve apples and four are removed.",
    "Describe the difference between latency and throughput.",
    "Continue briefly: When the observatory opened,",
]
FIXED_REGRESSION_MAX_NEW_TOKENS = 16


@torch.inference_mode()
def _run_fixed_regression(decoder, explicit_false):
    inputs = tokenizer(FIXED_REGRESSION_PROMPTS, padding=True, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = FIXED_REGRESSION_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    if explicit_false:
        config.bass_adaptive_draft_length = False
    elif hasattr(config, "bass_adaptive_draft_length"):
        delattr(config, "bass_adaptive_draft_length")

    round_draft_lengths = []
    adaptive_events = []
    split_calls = []
    old_flow = fixed_pad_module.PAD_FLOW_TRACE
    old_split = fixed_split_module.SPLIT_ATTENTION_TRACE

    def flow_trace(event):
        if event["stage"] == "round_start":
            round_draft_lengths.append(int(event["draft_length"]))
        elif event["stage"] == "adaptive_draft_update":
            adaptive_events.append(event)

    fixed_pad_module.PAD_FLOW_TRACE = flow_trace
    fixed_split_module.SPLIT_ATTENTION_TRACE = (
        lambda event: split_calls.append(event["layer_idx"])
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
            ).cpu()
    finally:
        fixed_pad_module.PAD_FLOW_TRACE = old_flow
        fixed_split_module.SPLIT_ATTENTION_TRACE = old_split

    assert round_draft_lengths
    assert set(round_draft_lengths) == {4}
    assert not adaptive_events
    return output, split_calls


pad_absent, _ = _run_fixed_regression(_pad_assisted_decoding, explicit_false=False)
pad_false, _ = _run_fixed_regression(_pad_assisted_decoding, explicit_false=True)
assert torch.equal(pad_absent, pad_false)
print("PAD FIXED-GAMMA FLAG-ABSENT VERSUS FALSE: PASS")

split_absent, split_calls_absent = _run_fixed_regression(
    _split_assisted_decoding, explicit_false=False
)
split_false, split_calls_false = _run_fixed_regression(
    _split_assisted_decoding, explicit_false=True
)
assert torch.equal(split_absent, split_false)
assert split_calls_absent and split_calls_false
print("SPLIT FIXED-GAMMA FLAG-ABSENT VERSUS FALSE: PASS")
print("FIXED-GAMMA REGRESSION: PASS")
