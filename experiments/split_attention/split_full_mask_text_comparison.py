"""Show AR, compact SPLIT, and full-mask SPLIT outputs for all 32 prompts."""

import copy
import json
from difflib import SequenceMatcher
from html import escape
from pathlib import Path

import torch
from IPython.display import Markdown, display

from bass.integration import patched_assisted_decoder, same_tokenizer_validation
from bass.split_assisted_decoding import _split_assisted_decoding, split_attention_ablation


OUTPUT_DIR = Path("/kaggle/working")
JSON_PATH = OUTPUT_DIR / "bass_split_full_mask_text_comparison.json"
MARKDOWN_PATH = OUTPUT_DIR / "bass_split_full_mask_text_comparison.md"
MAX_NEW_TOKENS = CORRECTNESS_MAX_NEW_TOKENS
GROUPS = ((1, 0, 8), (4, 8, 16), (8, 16, 32))


def _first_mismatch(reference, actual):
    for index in range(max(len(reference), len(actual))):
        if index >= len(reference) or index >= len(actual) or reference[index] != actual[index]:
            return index
    return None


def _highlight(reference, actual):
    """Bracket token-level differences while preserving whole-prefix decoding."""
    changed = set()
    missing = {}
    for tag, ref_start, ref_end, actual_start, actual_end in SequenceMatcher(
        a=reference, b=actual, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        changed.update(range(actual_start, actual_end))
        if tag == "delete" or (tag == "replace" and actual_start == actual_end):
            missing[actual_start] = f"[missing {ref_end - ref_start} AR token(s)]"

    decoded = tokenizer.decode(actual, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    prefixes = [
        tokenizer.decode(actual[:index], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for index in range(len(actual) + 1)
    ]
    if all(decoded.startswith(part) for part in prefixes):
        pieces = [decoded[len(prefixes[index]):len(prefixes[index + 1])] for index in range(len(actual))]
    else:
        pieces = [
            tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for token in actual
        ]

    rendered = []
    open_bracket = False
    for index in range(len(actual) + 1):
        if index in missing:
            if open_bracket:
                rendered.append("]")
                open_bracket = False
            rendered.append(missing[index])
        if index == len(actual):
            break
        differing = index in changed
        if differing != open_bracket:
            rendered.append("[" if differing else "]")
            open_bracket = differing
        piece = pieces[index]
        rendered.append(piece if piece else (f"token {actual[index]}" if differing else ""))
    if open_bracket:
        rendered.append("]")
    return "".join(rendered)


@torch.inference_mode()
def _generate(prompts, variant):
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    torch.manual_seed(SEED)
    if variant == "ar":
        output = model.generate(**inputs, generation_config=config).cpu()
    else:
        with split_attention_ablation(variant), patched_assisted_decoder(
            model, _split_assisted_decoding
        ), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
        ):
            output = model.generate(
                **inputs, generation_config=config, assistant_model=assistant_model
            ).cpu()
    return [
        _extract_completed_output(output, inputs, row)[:MAX_NEW_TOKENS]
        for row in range(len(prompts))
    ]


report = {
    "model": TARGET_ID,
    "assistant": ASSISTANT_ID,
    "dtype": str(next(model.parameters()).dtype),
    "max_new_tokens": MAX_NEW_TOKENS,
    "gamma": 4,
    "cases": [],
}
cards = [
    "# AR / compact SPLIT / full-mask SPLIT — 32 prompts",
    "",
    "Square brackets mark token-ID differences from AR. The JSON contains exact token IDs.",
    "",
]
for batch_size, begin, end in GROUPS:
    for offset in range(begin, end, batch_size):
        prompts = CORRECTNESS_PROMPTS[offset:offset + batch_size]
        ar = [_generate([prompt], "ar")[0] for prompt in prompts]
        compact = _generate(prompts, "baseline")
        full_mask = _generate(prompts, "full_mask")
        for row, prompt in enumerate(prompts):
            outputs = {"ar": ar[row], "compact_split": compact[row], "full_mask_split": full_mask[row]}
            texts = {
                name: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                for name, ids in outputs.items()
            }
            first = {
                "compact_vs_ar": _first_mismatch(ar[row], compact[row]),
                "full_mask_vs_ar": _first_mismatch(ar[row], full_mask[row]),
                "full_mask_vs_compact": _first_mismatch(compact[row], full_mask[row]),
            }
            case = {
                "case": offset + row, "batch_size": batch_size, "row": row,
                "prompt": prompt, "first_mismatch": first,
                "token_ids": outputs, "texts": texts,
            }
            report["cases"].append(case)
            print(f"TEXT COMPARISON CASE {offset + row} BS{batch_size} {first}", flush=True)
            print("AR:", texts["ar"], flush=True)
            print("COMPACT SPLIT:", _highlight(ar[row], compact[row]), flush=True)
            print("FULL-MASK SPLIT:", _highlight(ar[row], full_mask[row]), flush=True)
            cards.extend([
                f"## Case {offset + row} — batch size {batch_size}, row {row}", "",
                f"**Prompt:** {escape(prompt)}", "",
                "<table><tr><th>AR</th><th>Compact SPLIT</th><th>Full-mask SPLIT</th></tr><tr>",
                f"<td><pre style=\"white-space:pre-wrap\">{escape(texts['ar'])}</pre></td>",
                f"<td><pre style=\"white-space:pre-wrap\">{escape(_highlight(ar[row], compact[row]))}</pre></td>",
                f"<td><pre style=\"white-space:pre-wrap\">{escape(_highlight(ar[row], full_mask[row]))}</pre></td>",
                "</tr></table>", "",
                f"First differing token: compact vs AR `{first['compact_vs_ar']}`; "
                f"full-mask vs AR `{first['full_mask_vs_ar']}`; "
                f"full-mask vs compact `{first['full_mask_vs_compact']}`.", "",
            ])
        JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        MARKDOWN_PATH.write_text("\n".join(cards) + "\n")

assert len(report["cases"]) == 32
print("Text comparison JSON:", JSON_PATH, flush=True)
print("Text comparison Markdown:", MARKDOWN_PATH, flush=True)
display(Markdown("\n".join(cards)))
