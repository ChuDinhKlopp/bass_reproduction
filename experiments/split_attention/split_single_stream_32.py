"""Compare single-stream SPLIT against multi-stream full-mask SPLIT."""

import copy
import json
from pathlib import Path

import torch

from bass.integration import patched_assisted_decoder, same_tokenizer_validation
from bass.split_assisted_decoding import _split_assisted_decoding, split_attention_ablation


RESULT_PATH = Path("/kaggle/working/bass_split_single_stream_32.json")
report = {
    "model": TARGET_ID,
    "assistant": ASSISTANT_ID,
    "max_new_tokens": CORRECTNESS_MAX_NEW_TOKENS,
    "gamma": 4,
    "oracles": {},
    "cases": [],
}


def _first_mismatch(left, right):
    for index in range(max(len(left), len(right))):
        if index >= len(left) or index >= len(right) or left[index] != right[index]:
            return index
    return None


@torch.inference_mode()
def _generate(prompts, variant):
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = CORRECTNESS_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    torch.manual_seed(SEED)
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
        _extract_completed_output(output, inputs, row)[:CORRECTNESS_MAX_NEW_TOKENS]
        for row in range(len(prompts))
    ]


for source_name in (
    "split_controlled_semantics.py",
    "split_isolation_invariants.py",
    "causal_offset_oracle.py",
):
    path = Path("experiments/split_correctness") / source_name
    namespace = dict(globals())
    print("SINGLE-STREAM ORACLE START", source_name, flush=True)
    try:
        with split_attention_ablation("full_mask_single_stream"), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
        ):
            exec(compile(path.read_text(), str(path), "exec"), namespace, namespace)
    except Exception as error:
        report["oracles"][source_name] = f"FAIL: {type(error).__name__}: {error}"
        RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")
        raise
    report["oracles"][source_name] = "PASS"
    RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print("SINGLE-STREAM ORACLE PASS", source_name, flush=True)


for batch_size, begin, end in ((1, 0, 8), (4, 8, 16), (8, 16, 32)):
    for offset in range(begin, end, batch_size):
        prompts = CORRECTNESS_PROMPTS[offset : offset + batch_size]
        reference = _generate(prompts, "full_mask")
        single = _generate(prompts, "full_mask_single_stream")
        repeated = _generate(prompts, "full_mask_single_stream")
        for row in range(batch_size):
            record = {
                "case": offset + row,
                "batch_size": batch_size,
                "first_mismatch_vs_full_mask": _first_mismatch(reference[row], single[row]),
                "single_stream_deterministic": single[row] == repeated[row],
                "full_mask_length": len(reference[row]),
                "single_stream_length": len(single[row]),
                "single_stream_stop": _correctness_stop_reason(single[row]),
            }
            report["cases"].append(record)
            print("SINGLE-STREAM CASE", json.dumps(record), flush=True)
        RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")

assert len(report["cases"]) == 32
report["summary"] = {
    "exact_matches": sum(x["first_mismatch_vs_full_mask"] is None for x in report["cases"]),
    "nondeterministic": [x["case"] for x in report["cases"] if not x["single_stream_deterministic"]],
    "premature": [
        x["case"] for x in report["cases"]
        if x["single_stream_stop"] == "ended before EOS/limit"
    ],
}
RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")
print("SINGLE-STREAM 32 SUMMARY", json.dumps(report["summary"]), flush=True)
assert report["summary"]["exact_matches"] == 32, report["summary"]
assert not report["summary"]["nondeterministic"], report["summary"]
assert not report["summary"]["premature"], report["summary"]
print("SINGLE-STREAM 32 CORRECTNESS: PASS", flush=True)
