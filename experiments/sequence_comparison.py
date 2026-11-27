import copy
from difflib import SequenceMatcher
from html import escape
from pathlib import Path

import torch
from IPython.display import HTML, display


COMPARISON_MAX_NEW_TOKENS = 128
COMPARISON_PROMPTS = [
    "Complete the sentence: The main advantage of a GPU over a CPU for matrix multiplication is",
    "Explain the difference between caching and recomputation in one paragraph.",
    "What happens when the temperature of a glass of water drops below freezing?",
    "A student has twelve apples and gives four away. How many apples remain?",
    "Describe the role of the attention mechanism in a transformer model.",
    "Write two sentences about how the internet routes packets between networks.",
    "The first time I traveled alone by train, I noticed that",
    "Give a short explanation of why the sky appears blue during the day.",
    "Explain what happens when a compiler optimizes a simple loop.",
    "A cyclist rides 18 kilometers in one hour and then 12 kilometers in the next. Find the total distance.",
    "Describe the differences between latency and throughput in a computer system.",
    "Continue the following story: The door of the old library was unlocked, and inside",
    "What is the purpose of a checksum when transmitting data over a network?",
    "Briefly compare supervised learning and unsupervised learning with examples.",
    "Explain what a database index does and why it can accelerate queries.",
    "In a forest after a storm, the first thing the ranger discovered was",
    "Why does batching several neural-network requests sometimes improve GPU utilization?",
    "A rectangle has a length of 9 centimeters and a width of 4 centimeters. What is its area?",
    "What is the difference between TCP and UDP? Explain in plain language.",
    "Describe how the scientific method could be used to test a hypothesis about plant growth.",
    "Write a short paragraph explaining the role of memory bandwidth in large language model inference.",
    "A spacecraft receives a signal after a delay. List two reasons the signal could be delayed.",
    "Explain the concept of a hash table and the purpose of collision handling.",
    "Complete the story: On the morning of the competition, the team realized that",
    "Compare breadth-first search and depth-first search for graph traversal.",
    "What are the steps involved in brewing a cup of tea from loose leaves?",
    "Explain why numerical precision matters when computing a long sequence of operations.",
    "A library contains 120 books, and 15 are borrowed. How many books remain on the shelves?",
    "Describe the relationship between input sequence length and KV-cache memory use.",
    "Write a brief explanation of how an electrical generator produces current.",
    "What is speculative decoding in language models, and what is the draft model used for?",
    "A group of friends plans a hike at sunrise. Continue: Before they reached the summit,",
]
COMPARISON_LAYOUT = ((1, 0, 8), (4, 8, 16), (8, 16, 32))
assert len(COMPARISON_PROMPTS) == len(set(COMPARISON_PROMPTS)) == 32


def _comparison_eos_ids():
    value = target_cfg.eos_token_id
    if value is None:
        return set()
    return {value} if isinstance(value, int) else set(value)


def _extract_comparison_output(output_ids, padded_inputs, row):
    prompt = padded_inputs["input_ids"][row][
        padded_inputs["attention_mask"][row].bool()
    ].detach().cpu().tolist()
    tokens = output_ids[row].detach().cpu().tolist()
    while tokens and tokens[0] == tokenizer.pad_token_id:
        tokens.pop(0)
    if tokens[: len(prompt)] != prompt:
        raise RuntimeError(f"row {row}: returned prompt differs from input")

    # Ignore rectangular placeholders after this request's valid output limit.
    generated = tokens[len(prompt) : len(prompt) + COMPARISON_MAX_NEW_TOKENS]
    eos_ids = _comparison_eos_ids()
    for index, token_id in enumerate(generated):
        if token_id in eos_ids:
            return generated[: index + 1]
    return generated


def _aligned_difference(reference, actual):
    changed_actual = set()
    actual_gaps = {}
    first_direct_mismatch = None
    for index, (expected, observed) in enumerate(
        zip(reference, actual)
    ):
        if expected != observed:
            first_direct_mismatch = index
            break
    if first_direct_mismatch is None and len(reference) != len(actual):
        first_direct_mismatch = min(len(reference), len(actual))

    for tag, ref_start, ref_end, actual_start, actual_end in SequenceMatcher(
        a=reference, b=actual, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        changed_actual.update(range(actual_start, actual_end))
        if tag == "delete":
            actual_gaps.setdefault(actual_start, []).append(
                f"missing {ref_end - ref_start} AR token(s)"
            )
        elif tag == "replace" and actual_start == actual_end:
            actual_gaps.setdefault(actual_start, []).append(
                f"missing {ref_end - ref_start} AR token(s)"
            )

    return {
        "changed_actual": changed_actual,
        "actual_gaps": actual_gaps,
        "first": first_direct_mismatch,
    }


def _decode_highlighted(token_ids, changed=(), gaps=None):
    changed = set(changed)
    gaps = gaps or {}
    full_text = tokenizer.decode(
        token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    prefixes = [
        tokenizer.decode(
            token_ids[:index],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        for index in range(len(token_ids) + 1)
    ]
    stable = (
        prefixes[-1] == full_text
        and all(full_text.startswith(prefix) for prefix in prefixes)
        and all(len(left) <= len(right) for left, right in zip(prefixes, prefixes[1:]))
    )
    if stable:
        pieces = [
            full_text[len(prefixes[index]) : len(prefixes[index + 1])]
            for index in range(len(token_ids))
        ]
    else:
        pieces = [
            tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for token_id in token_ids
        ]

    rendered = []
    highlighting = False
    for index in range(len(token_ids) + 1):
        if index in gaps:
            if highlighting:
                rendered.append("</span>")
                highlighting = False
            marker = "; ".join(gaps[index])
            rendered.append(
                '<span style="background:#fecaca;color:#991b1b;font-weight:700;">'
                f"[{escape(marker)}]</span>"
            )
        if index == len(token_ids):
            break

        should_highlight = index in changed
        if should_highlight != highlighting:
            rendered.append(
                '<span style="background:#fecaca;color:#991b1b;font-weight:700;">'
                if should_highlight
                else "</span>"
            )
            highlighting = should_highlight
        piece = pieces[index]
        if should_highlight and not piece:
            piece = f"[token {token_ids[index]}]"
        rendered.append(escape(piece))

    if highlighting:
        rendered.append("</span>")
    return "".join(rendered)


def _comparison_card(name, token_ids, reference=None):
    if reference is None:
        status = "AR reference"
        body = _decode_highlighted(token_ids)
        color = "#e5e7eb"
    else:
        difference = _aligned_difference(reference, token_ids)
        exact = token_ids == reference
        status = (
            "PASS — exact AR match"
            if exact
            else f"FAIL — first direct mismatch at token {difference['first']}"
        )
        body = _decode_highlighted(
            token_ids,
            changed=difference["changed_actual"],
            gaps=difference["actual_gaps"],
        )
        color = "#bbf7d0" if exact else "#fecaca"

    return f"""
    <div style="border:1px solid #d1d5db;border-radius:7px;min-width:310px;overflow:hidden;">
      <div style="padding:7px 9px;background:{color};font-weight:700;">
        {escape(name)} — {len(token_ids)} tokens
      </div>
      <div style="padding:5px 9px;color:#4b5563;font-size:0.9em;">{escape(status)}</div>
      <div style="padding:9px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;">
        {body}
      </div>
    </div>
    """


@torch.inference_mode()
def _generate_comparison_ar(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = COMPARISON_MAX_NEW_TOKENS
    config.do_sample = False
    output = model.generate(**inputs, generation_config=config)
    return _extract_comparison_output(output, inputs, 0)


@torch.inference_mode()
def _generate_comparison_assisted(padded_inputs, decoder=None):
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = COMPARISON_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    arguments = {
        **{key: value.clone().to(DEVICE) for key, value in padded_inputs.items()},
        "generation_config": config,
        "assistant_model": assistant_model,
    }
    if decoder is None:
        output = model.generate(**arguments)
    else:
        with patched_decoder(decoder):
            output = model.generate(**arguments)
    return [
        _extract_comparison_output(output, padded_inputs, row)
        for row in range(padded_inputs["input_ids"].shape[0])
    ]


def _render_comparison_batch(batch_size, case_numbers, prompts, references, method_outputs):
    method_names = list(method_outputs)
    columns = 1 + len(method_names)
    blocks = [
        f'<h2 style="margin-top:26px;">Batch size {batch_size}</h2>',
        '<div style="color:#7f1d1d;margin-bottom:10px;">'
        'Red marks every assisted token insertion/replacement and every missing AR span.'
        '</div>',
    ]
    for row, (case_number, prompt) in enumerate(zip(case_numbers, prompts)):
        blocks.append(
            f'<h3 style="margin:18px 0 7px;">Case {case_number}, row {row}: {escape(prompt)}</h3>'
        )
        cards = [_comparison_card("AR", references[row])]
        for method_name in method_names:
            cards.append(
                _comparison_card(
                    method_name,
                    method_outputs[method_name][row],
                    reference=references[row],
                )
            )
        blocks.append(
            f'<div style="overflow-x:auto;"><div style="display:grid;grid-template-columns:'
            f'repeat({columns},minmax(310px,1fr));gap:10px;min-width:{columns * 320}px;">'
            + "".join(cards)
            + "</div></div>"
        )
    display(HTML("".join(blocks)))


old_print_options = torch._tensor_str.PRINT_OPTS
torch.set_printoptions(threshold=60, edgeitems=2, linewidth=120)
comparison_markdown = [
    "# AR/BATCH/PAD/SPLIT — 32-prompt exact-token comparison",
    "",
    f"Greedy decoding, fixed draft length 4, maximum {COMPARISON_MAX_NEW_TOKENS} generated tokens.",
    "",
]
try:
    for batch_size, case_start, case_end in COMPARISON_LAYOUT:
        for batch_start in range(case_start, case_end, batch_size):
            case_numbers = list(range(batch_start, batch_start + batch_size))
            prompts = COMPARISON_PROMPTS[batch_start : batch_start + batch_size]
            print(
                f"\n==== Generating side-by-side comparison: batch size {batch_size}, "
                f"cases {case_numbers} ====",
                flush=True,
            )
            references = [_generate_comparison_ar(prompt) for prompt in prompts]
            padded_inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)

            method_outputs = {
                "BATCH": _generate_comparison_assisted(
                    padded_inputs, decoder=_batch_assisted_decoding
                ),
                "PAD": _generate_comparison_assisted(
                    padded_inputs, decoder=_pad_assisted_decoding
                ),
                "SPLIT": _generate_comparison_assisted(
                    padded_inputs, decoder=_split_assisted_decoding
                ),
            }

            for row, (case_number, prompt, reference) in enumerate(
                zip(case_numbers, prompts, references)
            ):
                summary = []
                comparison_markdown.extend(
                    [f"## Case {case_number} — batch size {batch_size}, row {row}", "", f"**Prompt:** {prompt}", ""]
                )
                print(f"\nCASE {case_number} PROMPT: {prompt}")
                decoded_by_method = {"AR": tokenizer.decode(reference, skip_special_tokens=False)}
                for method_name, outputs in method_outputs.items():
                    difference = _aligned_difference(reference, outputs[row])
                    summary.append(
                        f"{method_name}={'PASS' if outputs[row] == reference else 'FAIL'}"
                        f"(first={difference['first']},len={len(outputs[row])})"
                    )
                    decoded_by_method[method_name] = tokenizer.decode(
                        outputs[row], skip_special_tokens=False
                    )
                print(f"CASE {case_number} SUMMARY: AR_len={len(reference)}; " + "; ".join(summary))
                for method_name, decoded_text in decoded_by_method.items():
                    print(f"CASE {case_number} {method_name} TEXT:\n{decoded_text}\n")
                    comparison_markdown.extend(
                        [f"### {method_name}", "", "```text", decoded_text.replace("```", "` ` `"), "```", ""]
                    )
                comparison_markdown.extend(["**Exact-token summary:** " + "; ".join(summary), ""])

            _render_comparison_batch(
                batch_size, case_numbers, prompts, references, method_outputs
            )
finally:
    torch.set_printoptions(
        precision=old_print_options.precision,
        threshold=old_print_options.threshold,
        edgeitems=old_print_options.edgeitems,
        linewidth=old_print_options.linewidth,
        sci_mode=old_print_options.sci_mode,
    )

comparison_output_dir = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("kaggle-output")
comparison_output_dir.mkdir(parents=True, exist_ok=True)
comparison_output_path = comparison_output_dir / "bass_32_prompt_text_comparison.md"
comparison_output_path.write_text("\n".join(comparison_markdown))
print("\nSide-by-side sequence comparison complete.")
print("Text comparison artifact:", comparison_output_path)
