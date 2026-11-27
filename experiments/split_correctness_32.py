import copy

import torch

import bass.split_assisted_decoding as split32_module


SPLIT32_GROUPS = (
    (1, CORRECTNESS_PROMPTS[:8]),
    (4, CORRECTNESS_PROMPTS[8:16]),
    (8, CORRECTNESS_PROMPTS[16:]),
)
SPLIT32_REPEATS = 2
split32_attention_calls = []
split32_failures = []
split32_nondeterministic = []
split32_premature = []
split32_total_requests = 0


@torch.inference_mode()
def _split32_ar(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = CORRECTNESS_MAX_NEW_TOKENS
    config.do_sample = False
    output = model.generate(**inputs, generation_config=config).cpu()
    return _extract_completed_output(output, inputs, 0)


@torch.inference_mode()
def _split32_batch(prompts, trace_split=False):
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = CORRECTNESS_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    old_trace = split32_module.SPLIT_ATTENTION_TRACE
    if trace_split:
        split32_module.SPLIT_ATTENTION_TRACE = (
            lambda event: split32_attention_calls.append(event["layer_idx"])
            if event["layer_idx"] == 0
            else None
        )
    try:
        with patched_decoder(_split_assisted_decoding):
            output = model.generate(
                **inputs,
                generation_config=config,
                assistant_model=assistant_model,
            ).cpu()
    finally:
        split32_module.SPLIT_ATTENTION_TRACE = old_trace
    return [
        _extract_completed_output(output, inputs, row)
        for row in range(len(prompts))
    ]


traced_split = False
for batch_size, prompts in SPLIT32_GROUPS:
    assert len(prompts) % batch_size == 0
    print(f"\nSPLIT32 batch size {batch_size}: {len(prompts)} distinct requests")
    for offset in range(0, len(prompts), batch_size):
        group = prompts[offset : offset + batch_size]
        references = [_split32_ar(prompt) for prompt in group]
        split_runs = []
        for repeat in range(SPLIT32_REPEATS):
            torch.manual_seed(SEED)
            split_runs.append(_split32_batch(group, trace_split=not traced_split))
            traced_split = True

        for row, prompt in enumerate(group):
            split32_total_requests += 1
            first = split_runs[0][row]
            second = split_runs[1][row]
            reference = references[row]
            global_index = sum(len(items) for size, items in SPLIT32_GROUPS if size < batch_size) + offset + row
            deterministic = first == second
            exact = first == reference and second == reference
            stop_reason = _correctness_stop_reason(first)
            if not deterministic:
                split32_nondeterministic.append((batch_size, global_index))
            if not exact:
                split32_failures.append(
                    {
                        "batch_size": batch_size,
                        "case": global_index,
                        "first_mismatch": _token_diff(reference, first)["first"],
                        "ar_length": len(reference),
                        "split_length": len(first),
                    }
                )
            if stop_reason == "ended before EOS/limit":
                split32_premature.append((batch_size, global_index, len(first)))
            print(
                f"case={global_index:02d} exact_AR={exact} deterministic={deterministic} "
                f"AR_len={len(reference)} SPLIT_len={len(first)} stop={stop_reason}"
            )

assert split32_total_requests == 32
assert split32_attention_calls, "SPLIT attention backend was not exercised"
print("\nSPLIT 32-INPUT SUMMARY")
print("requests:", split32_total_requests)
print("exact failures:", split32_failures)
print("nondeterministic requests:", split32_nondeterministic)
print("premature requests:", split32_premature)
assert not split32_nondeterministic, split32_nondeterministic
assert not split32_premature, split32_premature
assert not split32_failures, split32_failures
print("SPLIT COMPLETE 32-INPUT CORRECTNESS: PASS")
