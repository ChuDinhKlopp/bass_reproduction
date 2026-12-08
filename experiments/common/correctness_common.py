# Shared batch-1 / batch-4 / batch-8 correctness harness.
# Runs each method twice, with independent generate() calls and a fixed seed.
# No changes to the decoding implementations or the assistant debug prints.

CORRECTNESS_MAX_NEW_TOKENS = 128
NUM_REPEATS = 2

CORRECTNESS_PROMPTS = [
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
assert len(CORRECTNESS_PROMPTS) == len(set(CORRECTNESS_PROMPTS)) == 32



def _correctness_eos_ids():
    value = target_cfg.eos_token_id
    if value is None:
        return set()
    return {value} if isinstance(value, int) else set(value)


def _extract_completed_output(output_ids, padded_inputs, row):
    """Strip tokenizer-added left pads and stop at committed EOS."""
    original_prompt = padded_inputs["input_ids"][row][
        padded_inputs["attention_mask"][row].bool()
    ].cpu().tolist()
    tokens = output_ids[row].tolist()
    start = 0
    while start < len(tokens) and tokens[start] == tokenizer.pad_token_id:
        start += 1
    if tokens[start:start + len(original_prompt)] != original_prompt:
        raise ValueError(f"Row {row}: returned prompt prefix differs from input")
    generated = tokens[start + len(original_prompt):]
    for i, tid in enumerate(generated):
        if tid in _correctness_eos_ids():
            return generated[:i + 1]
    return generated


def _correctness_stop_reason(ids):
    if ids and ids[-1] in _correctness_eos_ids():
        return "EOS"
    if len(ids) >= CORRECTNESS_MAX_NEW_TOKENS:
        return f"generation cap ({CORRECTNESS_MAX_NEW_TOKENS})"
    return "ended before EOS/limit"


def _token_diff(expected, actual):
    """Align token IDs; record ALL replacements, insertions and deletions."""
    ref_changed, actual_changed = set(), set()
    ref_gaps, actual_gaps = {}, {}
    first = None
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        a=expected, b=actual, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        if first is None:
            first = j1
        ref_changed.update(range(i1, i2))
        actual_changed.update(range(j1, j2))
        if tag == "insert":
            ref_gaps[i1] = "[extra token(s) in Actual here]"
        elif tag == "delete":
            actual_gaps[j1] = f"[missing {i2 - i1} token(s) here]"
    return {
        "first": first,
        "ref_changed": ref_changed,
        "actual_changed": actual_changed,
        "ref_gaps": ref_gaps,
        "actual_gaps": actual_gaps,
    }


def _highlight_all(ids, changed=(), gaps=None):
    """Color all changed tokens in the entire decoded output; show missing-token markers.

    Token indices come from the exact-token diff, not from differences in text.
    Prefix decoding preserves normal Qwen2.5 rendering where possible.
    """
    changed = set(changed)
    gaps = gaps or {}
    full = _decode_all(ids)
    prefixes = [_decode_all(ids[:i]) for i in range(len(ids) + 1)]
    stable_prefixes = (
        prefixes[-1] == full
        and all(full.startswith(p) for p in prefixes)
        and all(len(a) <= len(b) for a, b in zip(prefixes, prefixes[1:]))
    )
    if stable_prefixes:
        pieces = [full[len(prefixes[i]):len(prefixes[i + 1])]
                  for i in range(len(ids))]
    else:
        # Some byte-token sequences do not decode prefix-by-prefix.
        # Highlighting is still token-exact; individual-token text is fallback.
        pieces = [_decode_all([tid]) for tid in ids]

    out = []
    active_red = False
    for i in range(len(ids) + 1):
        if i in gaps:
            if active_red:
                out.append("</span>")
                active_red = False
            out.append(
                '<span style="background:#fecaca;color:#991b1b;font-weight:700;">'
                + escape(str(gaps[i])) + "</span>"
            )
        if i == len(ids):
            break
        is_changed = i in changed
        if is_changed != active_red:
            out.append(
                '<span style="background:#fecaca;color:#991b1b;font-weight:700;">'
                if is_changed else "</span>"
            )
            active_red = is_changed
        fragment = pieces[i]
        if is_changed and not fragment:
            fragment = f"[token ID {ids[i]}: no visible text]"
        out.append(escape(fragment))
    if active_red:
        out.append("</span>")
    return "".join(out)


def _display_text_block(title, label, html):
    return (
        '<div style="margin:8px 0 4px">'
        f'<strong>{escape(title)}</strong> '
        f'<span style="color:#777">({escape(label)})</span></div>'
        '<div style="white-space:pre-wrap;overflow-wrap:anywhere;'
        'font-family:monospace;line-height:1.6;'
        'border:1px solid #ddd;padding:8px 10px;border-radius:5px">'
        + html + '</div>'
    )


def _render_twice_case(case_number, prompt, refs, by_method):
    """One prompt per display, two runs per method and full-text token differences."""
    elements = [
        '<div style="margin:20px 0 8px">'
        f'<strong>Case {case_number}</strong> — {escape(prompt)}</div>'
    ]
    valid_refs = all(isinstance(r, list) for r in refs)
    ref_repeat_equal = valid_refs and refs[0] == refs[1]
    if valid_refs:
        elements.append(
            f'<div><strong>Target-only AR repeat:</strong> '
            f'{"SAME (2/2)" if ref_repeat_equal else "DIFFERENT"}</div>'
        )
    else:
        elements.append('<div style="color:#b91c1c">AR reference error</div>')

    # Gather all mismatches to highlight the shared AR reference once.
    diffs = {}
    for name in ("BATCH", "PAD FIX"):
        for repeat in range(NUM_REPEATS):
            item = by_method[name][repeat]
            if isinstance(refs[repeat], list) and isinstance(item, list):
                diffs[(name, repeat)] = _token_diff(refs[repeat], item)

    if ref_repeat_equal:
        marks, gaps = set(), {}
        for diff in diffs.values():
            marks.update(diff["ref_changed"])
            gaps.update(diff["ref_gaps"])
        elements.append(_display_text_block(
            "Expected — target-only AR (runs 1 & 2)",
            f"{len(refs[0])} tokens; {_correctness_stop_reason(refs[0])}",
            _highlight_all(refs[0], marks, gaps),
        ))
    else:
        for repeat in range(NUM_REPEATS):
            reference = refs[repeat]
            if isinstance(reference, Exception):
                elements.append(
                    f'<div style="color:#b91c1c">AR run {repeat + 1}: '
                    f'{escape(str(reference))}</div>'
                )
                continue
            marks, gaps = set(), {}
            if isinstance(refs[1-repeat], list):
                ar_diff = _token_diff(reference, refs[1-repeat])
                marks.update(ar_diff["ref_changed"])
                gaps.update(ar_diff["ref_gaps"])
            for name in ("BATCH", "PAD FIX"):
                diff = diffs.get((name, repeat))
                if diff is not None:
                    marks.update(diff["ref_changed"])
                    gaps.update(diff["ref_gaps"])
            elements.append(_display_text_block(
                f"Expected — AR run {repeat + 1}",
                f"{len(reference)} tokens; {_correctness_stop_reason(reference)}",
                _highlight_all(reference, marks, gaps),
            ))

    for name in ("BATCH", "PAD FIX"):
        runs = by_method[name]
        both_valid = all(isinstance(run, list) for run in runs)
        same = both_valid and runs[0] == runs[1]
        repeat_label = ("SAME (2/2)" if same else
                        "DIFFERENT" if both_valid else "UNAVAILABLE")
        elements.append(
            f'<div style="margin-top:12px"><strong>{escape(name)} repeat:</strong> '
            f'{repeat_label}</div>'
        )
        for repeat, actual in enumerate(runs):
            if isinstance(actual, Exception):
                elements.append(
                    f'<div style="color:#b91c1c">Run {repeat + 1}: ERROR — '
                    f'{escape(type(actual).__name__)}: {escape(str(actual))}</div>'
                )
                continue
            if not isinstance(refs[repeat], list):
                elements.append(
                    f'<div>Run {repeat + 1}: cannot compare — AR reference error</div>'
                )
                continue
            diff = diffs[(name, repeat)]
            if diff["first"] is None:
                result = "PASS"
            else:
                result = (
                    '<span style="color:#b91c1c;font-weight:700">FAIL</span>'
                    f' at generated token index {diff["first"]}; '
                    f'{len(diff["actual_changed"])} differing Actual token(s)'
                )
            elements.append(f'<div>Run {repeat + 1}: {result}</div>')

            # The second run really executed; skip repeated full text only when
            # its token sequence matches the already displayed first run.
            if repeat == 1 and same:
                elements.append(
                    '<div style="color:#777;font-size:0.92em">'
                    'Full output identical to Run 1 (not repeated).</div>'
                )
                continue
            elements.append(_display_text_block(
                f"{name} Actual — run {repeat + 1}",
                f"{len(actual)} tokens; {_correctness_stop_reason(actual)}",
                _highlight_all(actual, diff["actual_changed"], diff["actual_gaps"]),
            ))
    display(HTML("".join(elements)))


@torch.inference_mode()
def _correctness_generate(padded_inputs, assistant=None, decoder=None):
    # The seed is reset independently before every run. Greedy decoding itself
    # does not sample; this also keeps potential auxiliary RNG use repeatable.
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = CORRECTNESS_MAX_NEW_TOKENS
    config.do_sample = False
    config.temperature = None
    config.top_p = None
    config.top_k = None
    config.num_assistant_tokens = 4

    arguments = dict(
        **{k: v.clone().to(DEVICE) for k, v in padded_inputs.items()},
        generation_config=config,
        assistant_model=assistant,
    )
    if decoder is None:
        return model.generate(**arguments).cpu()
    with patched_decoder(decoder):
        return model.generate(**arguments).cpu()


def check_batch_size(batch_size, test_prompts):
    assert len(test_prompts) % batch_size == 0
    print(f"\n==== Correctness: batch size {batch_size} "
          f"({len(test_prompts)} distinct prompts, {NUM_REPEATS} runs each) ====")
    totals = {name: {"pass": 0, "fail": 0, "error": 0, "repeat_same": 0,
                     "repeat_different": 0}
              for name in ("BATCH", "PAD FIX")}
    ar_same, ar_different = 0, 0

    for offset in range(0, len(test_prompts), batch_size):
        group = test_prompts[offset:offset + batch_size]
        print(f"\nBatch {offset // batch_size + 1} ({len(group)} requests)")

        # TWO independent target-only AR runs for EACH individual prompt.
        reference_runs = [[] for _ in group]
        for repeat in range(NUM_REPEATS):
            for row, prompt in enumerate(group):
                single_inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
                try:
                    output = _correctness_generate(single_inputs)
                    tokens = _extract_completed_output(output, single_inputs, 0)
                    reference_runs[row].append(tokens)
                except Exception as exc:
                    reference_runs[row].append(exc)

        # TWO independent batch generations for each assisted decoding method.
        padded_inputs = tokenizer(group, padding=True, return_tensors="pt").to(DEVICE)
        method_runs = {name: [] for name in ("BATCH", "PAD FIX")}
        for name, decoder in (("BATCH", _batch_assisted_decoding),
                              ("PAD FIX", _pad_assisted_decoding)):
            for repeat in range(NUM_REPEATS):
                try:
                    result = _correctness_generate(padded_inputs, assistant_model, decoder)
                    row_tokens = []
                    for row in range(len(group)):
                        try:
                            row_tokens.append(_extract_completed_output(result, padded_inputs, row))
                        except Exception as exc:
                            row_tokens.append(exc)
                    method_runs[name].append(row_tokens)
                except Exception as exc:
                    method_runs[name].append([exc for _ in group])

        for row, prompt in enumerate(group):
            references = reference_runs[row]
            case_data = {name: [method_runs[name][r][row]
                                for r in range(NUM_REPEATS)]
                         for name in ("BATCH", "PAD FIX")}
            if all(isinstance(x, list) for x in references):
                ar_same += references[0] == references[1]
                ar_different += references[0] != references[1]
            for name in ("BATCH", "PAD FIX"):
                both_runs = case_data[name]
                if all(isinstance(x, list) for x in both_runs):
                    totals[name]["repeat_same" if both_runs[0] == both_runs[1]
                                 else "repeat_different"] += 1
                for repeat in range(NUM_REPEATS):
                    expected, actual = references[repeat], both_runs[repeat]
                    if not isinstance(expected, list) or not isinstance(actual, list):
                        totals[name]["error"] += 1
                    else:
                        totals[name]["pass" if expected == actual else "fail"] += 1
            _render_twice_case(offset + row, prompt, references, case_data)

    print(f"\nBatch size {batch_size} results (counts across both runs):", totals)
    print(f"AR repeatability: {ar_same} same, {ar_different} different")
    return totals
