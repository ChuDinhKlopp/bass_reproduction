"""Exercise the existing SPLIT correctness oracles with full-mask attention."""

import copy
import json
from pathlib import Path

import torch

from bass.integration import patched_assisted_decoder, same_tokenizer_validation
from bass.split_assisted_decoding import _split_assisted_decoding, split_attention_ablation


RESULT_PATH = Path("/kaggle/working/bass_split_full_mask_suite.json")
report = {
    "model": TARGET_ID,
    "assistant": ASSISTANT_ID,
    "dtype": str(next(model.parameters()).dtype),
    "max_new_tokens": CORRECTNESS_MAX_NEW_TOKENS,
    "gamma": 4,
    "invariants": {},
    "cases": [],
}


def _first_mismatch(left, right):
    for index in range(max(len(left), len(right))):
        if index >= len(left) or index >= len(right) or left[index] != right[index]:
            return index
    return None

# Run the existing tests unchanged. Each script gets its own namespace while
# the attention ablation is selected for the duration of its executions.
for source_name in (
    "split_controlled_semantics.py",
    "split_assistant_cache_validation.py",
    "split_isolation_invariants.py",
    "causal_offset_oracle.py",
):
    path = Path("experiments/split_correctness") / source_name
    print(f"FULL-MASK SUITE START {source_name}", flush=True)
    namespace = dict(globals())
    try:
        with split_attention_ablation("full_mask"), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
        ):
            exec(compile(path.read_text(), str(path), "exec"), namespace, namespace)
    except Exception as error:
        report["invariants"][source_name] = f"FAIL: {type(error).__name__}: {error}"
        print(f"FULL-MASK SUITE FAIL {source_name}: {error}", flush=True)
    else:
        report["invariants"][source_name] = "PASS"
        print(f"FULL-MASK SUITE PASS {source_name}", flush=True)
    RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")


@torch.inference_mode()
def _generate(prompts, variant):
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = CORRECTNESS_MAX_NEW_TOKENS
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
        _extract_completed_output(output, inputs, row)[:CORRECTNESS_MAX_NEW_TOKENS]
        for row in range(len(prompts))
    ]


groups = ((1, 0, 8), (4, 8, 16), (8, 16, 32))
for batch_size, begin, end in groups:
    for offset in range(begin, end, batch_size):
        prompts = CORRECTNESS_PROMPTS[offset : offset + batch_size]
        ar = [_generate([prompt], "ar")[0] for prompt in prompts]
        baseline = _generate(prompts, "baseline")
        full_mask = _generate(prompts, "full_mask")
        repeated = _generate(prompts, "full_mask")
        for row in range(batch_size):
            result = {
                "case": offset + row,
                "batch_size": batch_size,
                "baseline_vs_ar": _first_mismatch(baseline[row], ar[row]),
                "full_mask_vs_ar": _first_mismatch(full_mask[row], ar[row]),
                "full_mask_vs_baseline": _first_mismatch(full_mask[row], baseline[row]),
                "full_mask_deterministic": full_mask[row] == repeated[row],
                "baseline_length": len(baseline[row]),
                "full_mask_length": len(full_mask[row]),
                "full_mask_stop": _correctness_stop_reason(full_mask[row]),
            }
            report["cases"].append(result)
            print("FULL-MASK SUITE CASE", json.dumps(result), flush=True)
        RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")

assert len(report["cases"]) == 32
report["summary"] = {
    "invariants_passed": sum(value == "PASS" for value in report["invariants"].values()),
    "baseline_vs_ar_mismatches": sum(case["baseline_vs_ar"] is not None for case in report["cases"]),
    "full_mask_vs_ar_mismatches": sum(case["full_mask_vs_ar"] is not None for case in report["cases"]),
    "full_mask_vs_baseline_mismatches": sum(case["full_mask_vs_baseline"] is not None for case in report["cases"]),
    "nondeterministic": [case["case"] for case in report["cases"] if not case["full_mask_deterministic"]],
    "premature": [case["case"] for case in report["cases"] if case["full_mask_stop"] == "ended before EOS/limit"],
}
RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")
print("FULL-MASK SUITE SUMMARY", json.dumps(report["summary"]), flush=True)
assert report["summary"]["invariants_passed"] == len(report["invariants"]), report["invariants"]
assert not report["summary"]["nondeterministic"], report["summary"]
assert not report["summary"]["premature"], report["summary"]
