"""Two-pass first-mismatch evidence for compacted versus full-mask SPLIT."""

import copy
import json
import math
from pathlib import Path

import torch

import bass.pad_assisted_decoding as pad_module
import bass.split_assisted_decoding as split_module
from bass.integration import patched_assisted_decoder, same_tokenizer_validation


RESULT_PATH = Path("/kaggle/working/bass_split_full_mask_mismatch.json")
MODES = ("pad", "baseline", "full_mask")
EXPECTED = {4: (0, 24), 8: (4, 31)}
MAX_NEW_TOKENS = 32
frozen = json.loads(Path("experiments/inputs/frozen_timing_inputs.json").read_text())
assert "cnn_dailymail" in frozen["dataset"].lower()
test_records = frozen["records"][frozen["dev_count"] :]
config = copy.deepcopy(target_cfg)
config.max_new_tokens = MAX_NEW_TOKENS
config.do_sample = False
config.num_assistant_tokens = 4


def _inputs(batch_size):
    rows = [record["similar_ids"] for record in test_records[:batch_size]]
    return tokenizer.pad(
        {"input_ids": rows}, padding=True, return_attention_mask=True, return_tensors="pt"
    ).to(DEVICE)


def _generated(output, inputs):
    eos = config.eos_token_id
    eos_ids = set() if eos is None else ({int(eos)} if isinstance(eos, int) else set(map(int, eos)))
    rows = []
    for row in range(output.shape[0]):
        prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].tolist()
        tokens = output[row].tolist()
        while tokens and tokens[0] == tokenizer.pad_token_id:
            tokens.pop(0)
        assert tokens[: len(prompt)] == prompt
        generated = tokens[len(prompt) : len(prompt) + MAX_NEW_TOKENS]
        for index, token_id in enumerate(generated):
            if token_id in eos_ids:
                generated = generated[: index + 1]
                break
        rows.append(generated)
    return rows


def _first_mismatch(left, right):
    for index in range(max(len(left), len(right))):
        if index >= len(left) or index >= len(right) or left[index] != right[index]:
            return index
    return None


def _round_record(event, row):
    return {
        "round": int(event["round"]),
        "start": int(event["generated_counts_before"][row]),
        "accepted": int(event["accepted_lengths"][row]),
        "candidate_length": int(event["candidate_length"]),
        "candidate_tokens": event["candidate_tokens"][row].tolist(),
        "selected_tokens": event["selected_tokens"][row].tolist(),
    }


@torch.inference_mode()
def _run(mode, inputs, row, capture=None):
    records = []
    old_round_trace = pad_module.PAD_ASSISTED_DECODING_TRACE
    old_attention_trace = split_module.SPLIT_ATTENTION_TRACE
    decoder = pad_module._pad_assisted_decoding if mode == "pad" else split_module._split_assisted_decoding
    variant = "baseline" if mode == "pad" else mode

    def round_callback(event):
        record = _round_record(event, row)
        records.append(record)
        if capture is not None:
            capture.round_record(record)

    pad_module.PAD_ASSISTED_DECODING_TRACE = round_callback
    split_module.SPLIT_ATTENTION_TRACE = None if capture is None else capture.attention_event
    try:
        with split_module.split_attention_ablation(variant), patched_assisted_decoder(
            model, decoder
        ), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
        ):
            if capture is None:
                output = model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    generation_config=config,
                    assistant_model=assistant_model,
                )
            else:
                pre = model.register_forward_pre_hook(capture.pre_hook, with_kwargs=True)
                post = model.register_forward_hook(capture.post_hook, with_kwargs=True)
                try:
                    output = model.generate(
                        input_ids=inputs.input_ids,
                        attention_mask=inputs.attention_mask,
                        generation_config=config,
                        assistant_model=assistant_model,
                    )
                finally:
                    pre.remove()
                    post.remove()
    finally:
        pad_module.PAD_ASSISTED_DECODING_TRACE = old_round_trace
        split_module.SPLIT_ATTENTION_TRACE = old_attention_trace
    return _generated(output, inputs), records


def _find_round(records, row, mismatch):
    for record in records:
        if record["start"] <= mismatch < record["start"] + record["accepted"]:
            return {
                "round": record["round"],
                "slot": mismatch - record["start"],
                "candidate_length": record["candidate_length"],
                "start": record["start"],
                "candidate_tokens": record["candidate_tokens"],
            }
    raise AssertionError(f"row {row}: no committed round contains generated token {mismatch}")


def _snapshot_cache(cache, row, attention_mask):
    if cache is None or cache.get_seq_length() == 0:
        return {"physical_length": 0, "valid_length": 0, "layers": []}
    physical = int(cache.get_seq_length())
    valid = attention_mask[row, :physical].bool()
    layers = []
    for layer in cache.layers:
        if not getattr(layer, "is_initialized", False):
            continue
        layers.append((
            layer.keys[row, :, valid, :].detach().float().cpu().clone(),
            layer.values[row, :, valid, :].detach().float().cpu().clone(),
        ))
    return {"physical_length": physical, "valid_length": int(valid.sum()), "layers": layers}


def _allowed(mask):
    if mask.dtype == torch.bool:
        return mask
    threshold = torch.finfo(mask.dtype).min / 2
    return torch.isfinite(mask) & (mask > threshold)


class _Capture:
    def __init__(self, mode, row, mismatch, plan, prompt_length):
        self.mode = mode
        self.row = row
        self.mismatch = mismatch
        self.plan = plan
        self.prompt_length = prompt_length
        self.call_index = 0
        self.active = False
        self.hit = None
        self.round_match = None
        self.layers = []

    def pre_hook(self, module, args, kwargs):
        round_index = self.call_index
        self.call_index += 1
        self.active = round_index == self.plan["round"]
        if not self.active:
            return
        mask = kwargs.get("attention_mask")
        assert mask is not None and mask.ndim == 2
        positions = kwargs.get("position_ids")
        cache = kwargs.get("past_key_values")
        self.hit = {
            "round": round_index,
            "input_ids": kwargs["input_ids"][self.row].detach().cpu().tolist(),
            "attention_mask": None if mask is None else mask[self.row].detach().cpu().tolist(),
            "position_ids": None if positions is None else positions[self.row].detach().cpu().tolist(),
            "cache_position": None if kwargs.get("cache_position") is None
            else kwargs["cache_position"].detach().cpu().tolist(),
            "cache": _snapshot_cache(cache, self.row, mask),
        }

    def post_hook(self, module, args, kwargs, output):
        if not self.active:
            return
        count = self.plan["candidate_length"] + 1
        relevant = output.logits[self.row, -count:].detach().float().cpu()
        assert self.plan["slot"] < relevant.shape[0]
        self.hit["logits"] = relevant[self.plan["slot"]].clone()
        self.active = False

    def round_record(self, record):
        if record["round"] == self.plan["round"]:
            self.round_match = record

    def attention_event(self, event):
        if not self.active or event["hidden_size"] != model.config.hidden_size:
            return
        row = self.row
        query = event["query"]
        key = event["key"]
        value = event["value"]
        mask = event["attention_mask"]
        assert mask is not None, "Disputed target verification must have a causal mask"
        query_index = query.shape[-2] - self.plan["candidate_length"] - 1 + self.plan["slot"]
        assert query_index >= 0
        visible = _allowed(mask[row, 0, query_index])
        expected_count = self.prompt_length + self.mismatch
        actual_count = int(visible.sum())
        assert actual_count == expected_count, (
            self.mode, event["layer_idx"], actual_count, expected_count
        )
        heads = query.shape[1]
        groups = heads // key.shape[1]
        row_query = query[row, :, query_index, :].double()
        row_key = key[row][:, visible, :].double().repeat_interleave(groups, dim=0)
        row_value = value[row][:, visible, :].double().repeat_interleave(groups, dim=0)
        scores = (row_query[:, None, :] * row_key).sum(dim=-1) * (
            query.shape[-1] ** -0.5
        )
        reference = (torch.softmax(scores, dim=-1)[..., None] * row_value).sum(dim=1)
        actual = event["output"][row, query_index].double()
        relative_l2 = float(
            (actual - reference).norm().div(reference.norm().clamp_min(1e-12)).item()
        )
        self.layers.append({
            "layer": int(event["layer_idx"]),
            "visible_keys": actual_count,
            "relative_l2_vs_float64": relative_l2,
            "output": actual.float().cpu().clone(),
        })


def _cache_difference(left, right):
    if left["valid_length"] != right["valid_length"]:
        return {"comparable": False, "reason": "different valid cache lengths"}
    if len(left["layers"]) != len(right["layers"]):
        return {"comparable": False, "reason": "different initialized layer counts"}
    maximum = total = count = 0
    for (left_k, left_v), (right_k, right_v) in zip(left["layers"], right["layers"]):
        for a, b in ((left_k, right_k), (left_v, right_v)):
            if a.shape != b.shape:
                return {"comparable": False, "reason": "different valid K/V shapes"}
            delta = (a - b).abs()
            if delta.numel():
                maximum = max(maximum, float(delta.max()))
                total += float(delta.sum())
                count += delta.numel()
    return {"comparable": True, "max_abs": maximum, "mean_abs": total / max(count, 1)}


def _top5(logits):
    values, ids = logits.topk(5)
    return [
        {"id": int(token_id), "logit": float(value),
         "text": tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)}
        for value, token_id in zip(values, ids)
    ]


def _bf16_ulp(value):
    magnitude = abs(float(value))
    return 2.0 ** -133 if magnitude == 0 else 2.0 ** (math.floor(math.log2(magnitude)) - 7)


@torch.inference_mode()
def _fresh_prefix_logits(prefix):
    tokens = torch.tensor([prefix], device=DEVICE, dtype=torch.long)
    output = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                   use_cache=False, logits_to_keep=1)
    return output.logits[0, -1].detach().float().cpu().clone()


report = {"input_sha256": frozen["sha256"], "max_new_tokens": MAX_NEW_TOKENS, "cases": []}
for batch_size, (row, previous_mismatch) in EXPECTED.items():
    inputs = _inputs(batch_size)
    prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].tolist()
    discoveries = {}
    for mode in MODES:
        print(f"FULL-MASK EVIDENCE DISCOVERY BS{batch_size} {mode}", flush=True)
        torch.manual_seed(SEED)
        outputs, records = _run(mode, inputs, row)
        discoveries[mode] = {"outputs": outputs, "rounds": records}
    baseline = discoveries["baseline"]["outputs"][row]
    full_mask = discoveries["full_mask"]["outputs"][row]
    mismatch = _first_mismatch(baseline, full_mask)
    assert mismatch is not None, f"BS{batch_size} row{row}: no SPLIT variant mismatch to investigate"
    assert baseline[:mismatch] == full_mask[:mismatch]
    assert mismatch < len(baseline) and mismatch < len(full_mask)
    assert discoveries["pad"]["outputs"][row][:mismatch] == baseline[:mismatch]
    print(f"FULL-MASK EVIDENCE FIRST MISMATCH BS{batch_size} row={row} "
          f"index={mismatch} previous={previous_mismatch}", flush=True)

    captures = {}
    plans = {}
    for mode in MODES:
        plan = _find_round(discoveries[mode]["rounds"], row, mismatch)
        plans[mode] = plan
        capture = _Capture(mode, row, mismatch, plan, len(prompt))
        print(f"FULL-MASK EVIDENCE CAPTURE BS{batch_size} {mode} round={plan['round']} "
              f"slot={plan['slot']}", flush=True)
        torch.manual_seed(SEED)
        replay_outputs, replay_records = _run(mode, inputs, row, capture)
        assert replay_outputs == discoveries[mode]["outputs"]
        assert _find_round(replay_records, row, mismatch) == plan
        assert capture.hit is not None and capture.round_match is not None
        assert capture.round_match["selected_tokens"][plan["slot"]] == replay_outputs[row][mismatch]
        assert int(capture.hit["logits"].argmax()) == replay_outputs[row][mismatch]
        assert len(capture.layers) == (0 if mode == "pad" else model.config.num_hidden_layers)
        candidate_prefix = prompt + replay_outputs[row][:plan["start"]] + plan["candidate_tokens"][:plan["slot"]]
        assert candidate_prefix == prompt + replay_outputs[row][:mismatch]
        captures[mode] = capture

    token_a, token_b = baseline[mismatch], full_mask[mismatch]
    fresh = _fresh_prefix_logits(prompt + baseline[:mismatch])
    case = {
        "batch_size": batch_size,
        "row": row,
        "mismatch_index": mismatch,
        "previous_run_index": previous_mismatch,
        "same_committed_prefix": True,
        "candidate_tokens": {mode: plans[mode]["candidate_tokens"] for mode in MODES},
        "disputed_token_ids": {"baseline": token_a, "full_mask": token_b,
                               "pad": discoveries["pad"]["outputs"][row][mismatch]},
        "fresh_prefix": {
            "argmax": int(fresh.argmax()),
            "top5": _top5(fresh),
            "disputed_logits": {str(token_a): float(fresh[token_a]), str(token_b): float(fresh[token_b])},
            "disputed_gap_a_minus_b": float(fresh[token_a] - fresh[token_b]),
        },
        "modes": {},
        "cache_differences_vs_baseline": {},
        "attention_output_differences_vs_baseline": {},
    }
    for mode, capture in captures.items():
        hit = capture.hit
        logits = hit["logits"]
        slot = plans[mode]["slot"]
        position_ids = hit["position_ids"]
        selected_position = None if position_ids is None else position_ids[-plans[mode]["candidate_length"] - 1 + slot]
        expected_position = len(prompt) + mismatch - 1
        mask = hit["attention_mask"]
        case["modes"][mode] = {
            "round": plans[mode]["round"], "slot": slot,
            "candidate_length": plans[mode]["candidate_length"],
            "argmax": int(logits.argmax()), "top5": _top5(logits),
            "top1_top2_margin": float(logits.topk(2).values[0] - logits.topk(2).values[1]),
            "disputed_logits": {str(token_a): float(logits[token_a]), str(token_b): float(logits[token_b])},
            "disputed_gap_a_minus_b": float(logits[token_a] - logits[token_b]),
            "bf16_ulp_at_disputed_logits": _bf16_ulp(max(
                abs(float(logits[token_a])), abs(float(logits[token_b]))
            )),
            "logits_vs_baseline_max_abs": float((logits - captures["baseline"].hit["logits"]).abs().max()),
            "logits_vs_baseline_mean_abs": float((logits - captures["baseline"].hit["logits"]).abs().mean()),
            "selected_position_id": selected_position,
            "expected_position_id": expected_position,
            "position_id_valid": selected_position == expected_position,
            "attention_mask_width": None if mask is None else len(mask),
            "attention_mask_valid_count": None if mask is None else sum(bool(x) for x in mask),
            "cache_position": hit["cache_position"],
            "target_forward_input_ids": hit["input_ids"],
            "cache_physical_length": hit["cache"]["physical_length"],
            "cache_valid_length": hit["cache"]["valid_length"],
            "expected_cache_valid_length": len(prompt) + plans[mode]["start"] - 1,
            "attention_layers_checked": len(capture.layers),
            "max_attention_relative_l2_vs_float64": max(
                (layer["relative_l2_vs_float64"] for layer in capture.layers), default=None
            ),
            "all_layer_causal_counts_valid": all(
                layer["visible_keys"] == len(prompt) + mismatch for layer in capture.layers
            ),
        }
        if mode != "baseline":
            case["cache_differences_vs_baseline"][mode] = _cache_difference(
                captures["baseline"].hit["cache"], hit["cache"]
            )
            if capture.layers:
                base_layers = captures["baseline"].layers
                assert [x["layer"] for x in capture.layers] == [x["layer"] for x in base_layers]
                case["attention_output_differences_vs_baseline"][mode] = {
                    "max_abs": max(
                        float((a["output"] - b["output"]).abs().max())
                        for a, b in zip(base_layers, capture.layers)
                    ),
                    "worst_layers": sorted(
                        [{"layer": a["layer"],
                          "max_abs": float((a["output"] - b["output"]).abs().max())}
                         for a, b in zip(base_layers, capture.layers)],
                        key=lambda item: item["max_abs"], reverse=True,
                    )[:3],
                }
    assert all(mode["position_id_valid"] for mode in case["modes"].values())
    assert all(mode["cache_valid_length"] == mode["expected_cache_valid_length"]
               for mode in case["modes"].values())
    report["cases"].append(case)
    RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print("FULL-MASK FIRST-MISMATCH EVIDENCE", json.dumps(case), flush=True)

print("SPLIT FULL-MASK MISMATCH EVIDENCE COMPLETE", RESULT_PATH, flush=True)
