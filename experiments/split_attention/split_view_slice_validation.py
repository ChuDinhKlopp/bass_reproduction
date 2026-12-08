"""Validate zero-copy K/V views and existing SPLIT oracles before timing."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from bass.integration import same_tokenizer_validation
from bass.split_assisted_decoding import (
    SPLIT_SLICE_CACHE_STATS,
    _split_clear_slice_spans,
    _split_slice_starts,
    split_attention_ablation,
    split_sdpa_attention_forward,
)


RESULT_PATH = Path("/kaggle/working/bass_split_view_slice_validation.json")
report = {"model": TARGET_ID, "assistant": ASSISTANT_ID, "attention": [], "oracles": {}}
torch.manual_seed(SEED)
dtype = next(model.parameters()).dtype
query = torch.randn(4, 4, 3, 32, device=DEVICE, dtype=dtype)
key = torch.randn(4, 2, 14, 32, device=DEVICE, dtype=dtype)
value = torch.randn_like(key)
module = SimpleNamespace(num_key_value_groups=2)
visible_by_row = (
    list(range(2, 14)),
    list(range(4, 14)),
    [2, 4, 6, 8, 10, 12],
    list(range(0, 9)),
)

for mask_kind in ("bool", "additive"):
    allowed = torch.zeros(4, 1, 3, 14, device=DEVICE, dtype=torch.bool)
    for row, visible in enumerate(visible_by_row):
        for q in range(3):
            allowed[row, 0, q, visible[: max(1, len(visible) - 2 + q)]] = True
    mask = (
        allowed if mask_kind == "bool"
        else torch.where(allowed, 0.0, torch.finfo(dtype).min).to(dtype)
    )
    starts = _split_slice_starts(mask)
    assert starts == (2, 4, None, None), (mask_kind, starts)
    before = dict(SPLIT_SLICE_CACHE_STATS)
    assert _split_slice_starts(mask) == starts
    assert SPLIT_SLICE_CACHE_STATS["hits"] == before["hits"] + 1

    outputs = {}
    for variant in ("full_mask", "view_slice", "full_mask_single_stream", "view_slice_single_stream"):
        with split_attention_ablation(variant):
            outputs[variant] = split_sdpa_attention_forward(
                module, query, key, value, mask, dropout=0.0, scaling=32 ** -0.5
            )[0]
        assert torch.isfinite(outputs[variant]).all(), variant
    reference = outputs["full_mask"].float()
    errors = {
        variant: float(
            (output.float() - reference).norm().div(reference.norm().clamp_min(1e-12)).item()
        )
        for variant, output in outputs.items()
    }
    assert all(error <= 0.02 for error in errors.values()), (mask_kind, errors)
    report["attention"].append({"mask": mask_kind, "slice_starts": starts, "relative_l2": errors})
    print("SPLIT VIEW-SLICE ATTENTION", report["attention"][-1], flush=True)
    previous_misses = SPLIT_SLICE_CACHE_STATS["misses"]
    mask[0, :, :, 0] = True if mask_kind == "bool" else 0.0
    assert _split_slice_starts(mask)[0] is None, "Changed mask reused stale slice metadata"
    assert SPLIT_SLICE_CACHE_STATS["misses"] == previous_misses + 1

with torch.inference_mode():
    inference_mask = allowed.clone()
    assert _split_slice_starts(inference_mask) == (2, 4, None, None)
    _split_clear_slice_spans(None, None, None)
    inference_mask[0, :, :, 0] = True
    assert _split_slice_starts(inference_mask)[0] is None
print("SPLIT VIEW-SLICE INFERENCE MASK CACHE: PASS", flush=True)

stats_before_generation = dict(SPLIT_SLICE_CACHE_STATS)
for source_name in (
    "split_controlled_semantics.py",
    "split_isolation_invariants.py",
    "causal_offset_oracle.py",
):
    path = Path("experiments/split_correctness") / source_name
    namespace = dict(globals())
    print("SPLIT VIEW-SLICE ORACLE START", source_name, flush=True)
    try:
        with split_attention_ablation("view_slice"), same_tokenizer_validation(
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
    print("SPLIT VIEW-SLICE ORACLE PASS", source_name, flush=True)

report["generation_slice_cache_stats"] = {
    name: value - stats_before_generation[name]
    for name, value in SPLIT_SLICE_CACHE_STATS.items()
}
RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")
print("SPLIT VIEW-SLICE CACHE STATS", report["generation_slice_cache_stats"], flush=True)
assert report["generation_slice_cache_stats"]["hits"] > 0, "No cross-layer mask reuse observed"
assert report["generation_slice_cache_stats"]["misses"] > 0, "No cached model attention mask observed"
print("SPLIT VIEW-SLICE VALIDATION: PASS", flush=True)
