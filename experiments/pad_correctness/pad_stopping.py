import copy

import torch
from transformers import StoppingCriteria, StoppingCriteriaList


PAD_STOPPING_PROMPTS = [
    "Explain what happens when a compiler optimizes a simple loop.",
    "A cyclist rides 18 kilometers in one hour and then 12 kilometers in the next. Find the total distance.",
    "Describe the differences between latency and throughput in a computer system.",
    "Continue the following story: The door of the old library was unlocked, and inside",
]
PAD_STOPPING_MAX_NEW_TOKENS = 128


def _eos_ids():
    value = target_cfg.eos_token_id
    if value is None:
        return set()
    return {value} if isinstance(value, int) else set(value)


def _extract_generated_ids(output_ids, padded_inputs, row):
    prompt = padded_inputs["input_ids"][row][
        padded_inputs["attention_mask"][row].bool()
    ].detach().cpu().tolist()
    tokens = output_ids[row].detach().cpu().tolist()
    while tokens and tokens[0] == tokenizer.pad_token_id:
        tokens.pop(0)
    if tokens[: len(prompt)] != prompt:
        raise RuntimeError(f"row {row}: returned prompt does not match input")
    # Physical PAD placeholders may use the EOS ID after a row reaches its
    # output limit. They are outside the request's valid 128-token output.
    generated = tokens[len(prompt) : len(prompt) + PAD_STOPPING_MAX_NEW_TOKENS]
    eos = _eos_ids()
    for index, token_id in enumerate(generated):
        if token_id in eos:
            return generated[: index + 1]
    return generated


def _stop_reason(generated):
    if generated and generated[-1] in _eos_ids():
        return "EOS"
    if len(generated) == PAD_STOPPING_MAX_NEW_TOKENS:
        return "128-token limit"
    return "PREMATURE"


class PadLengthTrace(StoppingCriteria):
    """Observe PAD's packed output without changing its stopping decision."""

    def __init__(self, prompt_lengths, initial_width, max_new_tokens, pad_token_id):
        self.prompt_lengths = torch.tensor(prompt_lengths, dtype=torch.long)
        self.initial_width = int(initial_width)
        self.physical_max_length = self.initial_width + int(max_new_tokens)
        self.pad_token_id = int(pad_token_id)
        self.records = []

    def __call__(self, input_ids, scores, **kwargs):
        ids = input_ids.detach().cpu()
        valid_counts = (ids != self.pad_token_id).sum(dim=-1)
        # Qwen uses the same ID for PAD and EOS. A committed EOS (and PAD's
        # later trailing placeholder for that finished row) occupies the
        # right edge, while tokenizer padding is on the left.
        if self.pad_token_id in _eos_ids():
            valid_counts = valid_counts + (ids[:, -1] == self.pad_token_id).long()
        generated_counts = (valid_counts - self.prompt_lengths).clamp(
            max=PAD_STOPPING_MAX_NEW_TOKENS
        )
        previous_counts = (
            torch.zeros_like(generated_counts)
            if not self.records
            else self.records[-1]["generated_counts"]
        )
        self.records.append(
            {
                "round": len(self.records) + 1,
                "physical_width": int(ids.shape[-1]),
                "physical_growth": int(ids.shape[-1]) - self.initial_width,
                "generated_counts": generated_counts.clone(),
                "advances": generated_counts - previous_counts,
                "remaining": PAD_STOPPING_MAX_NEW_TOKENS - generated_counts,
            }
        )
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


@torch.inference_mode()
def _generate_ar(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = PAD_STOPPING_MAX_NEW_TOKENS
    config.do_sample = False
    output = model.generate(**inputs, generation_config=config)
    return output[0, inputs["input_ids"].shape[-1] :].detach().cpu().tolist()


@torch.inference_mode()
def _generate_pad(padded_inputs, trace):
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = PAD_STOPPING_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    arguments = {
        **{key: value.clone().to(DEVICE) for key, value in padded_inputs.items()},
        "generation_config": config,
        "assistant_model": assistant_model,
        "stopping_criteria": StoppingCriteriaList([trace]),
    }
    with patched_decoder(_pad_assisted_decoding):
        return model.generate(**arguments)


print("\n==== PAD physical-width versus valid-token stopping diagnostic ====")
print("Prompts:")
for row, prompt in enumerate(PAD_STOPPING_PROMPTS):
    print(f"  row {row}: {prompt}")

print("\nGenerating four individual target-only AR references...")
ar_outputs = [_generate_ar(prompt) for prompt in PAD_STOPPING_PROMPTS]
for row, generated in enumerate(ar_outputs):
    print(
        f"AR row {row}: generated={len(generated)}, reason={_stop_reason(generated)}, "
        f"last_id={generated[-1] if generated else None}"
    )

padded_inputs = tokenizer(
    PAD_STOPPING_PROMPTS, padding=True, return_tensors="pt"
).to(DEVICE)
prompt_lengths = padded_inputs["attention_mask"].sum(dim=-1).detach().cpu().tolist()
initial_width = int(padded_inputs["input_ids"].shape[-1])
trace = PadLengthTrace(
    prompt_lengths=prompt_lengths,
    initial_width=initial_width,
    max_new_tokens=PAD_STOPPING_MAX_NEW_TOKENS,
    pad_token_id=tokenizer.pad_token_id,
)

print("\nPAD initial state:")
print("  prompt_lengths:", prompt_lengths)
print("  physical_prompt_width:", initial_width)
print("  physical_max_length:", trace.physical_max_length)
print("  per_request_new_token_limit:", PAD_STOPPING_MAX_NEW_TOKENS)
print("  pad_token_id:", tokenizer.pad_token_id)
print("  eos_token_ids:", sorted(_eos_ids()))

old_print_options = torch._tensor_str.PRINT_OPTS
torch.set_printoptions(threshold=80, edgeitems=2, linewidth=120)
try:
    pad_output = _generate_pad(padded_inputs, trace)
finally:
    torch.set_printoptions(
        precision=old_print_options.precision,
        threshold=old_print_options.threshold,
        edgeitems=old_print_options.edgeitems,
        linewidth=old_print_options.linewidth,
        sci_mode=old_print_options.sci_mode,
    )

pad_outputs = [
    _extract_generated_ids(pad_output, padded_inputs, row)
    for row in range(len(PAD_STOPPING_PROMPTS))
]

print("\n---- Round-by-round PAD state ----")
print(
    "round | physical_width | physical_growth | generated_counts | "
    "per_row_advances | per_row_remaining"
)
for record in trace.records:
    print(
        f"{record['round']:>5} | {record['physical_width']:>14} | "
        f"{record['physical_growth']:>15} | "
        f"{record['generated_counts'].tolist()} | "
        f"{record['advances'].tolist()} | {record['remaining'].tolist()}"
    )

print("\n---- Final returned outputs ----")
for row, (expected, actual) in enumerate(zip(ar_outputs, pad_outputs)):
    common = 0
    for expected_id, actual_id in zip(expected, actual):
        if expected_id != actual_id:
            break
        common += 1
    print(
        f"row {row}: AR={len(expected)} ({_stop_reason(expected)}), "
        f"PAD={len(actual)} ({_stop_reason(actual)}), matching_prefix={common}, "
        f"missing={len(expected) - len(actual)}"
    )

final_width = int(pad_output.shape[-1])
final_valid_generated = [len(output) for output in pad_outputs]
print("\n---- Stopping invariant ----")
print("final_physical_width:", final_width)
print("physical_max_length:", trace.physical_max_length)
print("final_valid_generated_counts:", final_valid_generated)
print(
    "rows_stopped_before_eos_or_128:",
    [
        row
        for row, output in enumerate(pad_outputs)
        if _stop_reason(output) == "PREMATURE"
    ],
)
print(
    "physical_width_hit_limit:",
    final_width >= trace.physical_max_length,
)
print("\nDiagnostic complete.")
