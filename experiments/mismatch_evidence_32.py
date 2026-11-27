"""Collect first-mismatch numerical and state evidence for all 32 prompts."""

import copy
import itertools
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import bass.pad_assisted_decoding as evidence_pad_module
import bass.split_assisted_decoding as evidence_split_module


EVIDENCE_MAX_NEW_TOKENS = 128
EVIDENCE_LAYOUT = ((1, 0, 8), (4, 8, 16), (8, 16, 32))
EVIDENCE_METHODS = (
    ("PAD", _pad_assisted_decoding),
    ("SPLIT", _split_assisted_decoding),
)
EVIDENCE_OUTPUT_DIR = (
    Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("kaggle-output")
)
EVIDENCE_JSON_PATH = EVIDENCE_OUTPUT_DIR / "bass_mismatch_evidence_32.json"
EVIDENCE_MARKDOWN_PATH = EVIDENCE_OUTPUT_DIR / "bass_mismatch_evidence_32.md"

assert len(CORRECTNESS_PROMPTS) == 32


def _evidence_eos_ids():
    value = target_cfg.eos_token_id
    if value is None:
        return set()
    return {int(value)} if isinstance(value, int) else {int(token_id) for token_id in value}


def _evidence_first_mismatch(reference, actual):
    for index, (expected, observed) in enumerate(itertools.zip_longest(reference, actual)):
        if expected != observed:
            return index
    return None


def _evidence_extract_rows(output, padded_inputs):
    rows = []
    eos_ids = _evidence_eos_ids()
    for row in range(output.shape[0]):
        prompt = padded_inputs["input_ids"][row][
            padded_inputs["attention_mask"][row].bool()
        ].detach().cpu().tolist()
        tokens = output[row].detach().cpu().tolist()
        while tokens and tokens[0] == tokenizer.pad_token_id:
            tokens.pop(0)
        if tokens[: len(prompt)] != prompt:
            raise RuntimeError(f"row {row}: returned prompt differs from input")
        generated = tokens[len(prompt) : len(prompt) + EVIDENCE_MAX_NEW_TOKENS]
        for index, token_id in enumerate(generated):
            if token_id in eos_ids:
                generated = generated[: index + 1]
                break
        rows.append(generated)
    return rows


def _evidence_config(max_new_tokens=EVIDENCE_MAX_NEW_TOKENS):
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = int(max_new_tokens)
    config.do_sample = False
    config.temperature = None
    config.top_p = None
    config.top_k = None
    config.num_assistant_tokens = 4
    config.bass_adaptive_draft_length = False
    return config


def _evidence_seed():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def _evidence_cache_length(cache):
    return 0 if cache is None else int(cache.get_seq_length())


def _evidence_snapshot_cache(cache, row, attention_mask):
    physical_length = _evidence_cache_length(cache)
    snapshot = {"physical_length": physical_length, "valid_length": 0, "layers": []}
    if cache is None or not hasattr(cache, "layers") or physical_length == 0:
        return snapshot
    if attention_mask is None:
        valid = torch.ones(
            physical_length,
            dtype=torch.bool,
            device=cache.layers[0].keys.device,
        )
    else:
        valid = attention_mask[row, :physical_length].bool()
    snapshot["valid_length"] = int(valid.sum())
    for layer_index, layer in enumerate(cache.layers):
        if not getattr(layer, "is_initialized", False):
            continue
        snapshot["layers"].append(
            {
                "index": layer_index,
                "keys": layer.keys[row, :, valid, :].detach().float().cpu().clone(),
                "values": layer.values[row, :, valid, :].detach().float().cpu().clone(),
            }
        )
    return snapshot


def _evidence_cache_difference(left, right):
    if left["valid_length"] != right["valid_length"]:
        return {
            "comparable": False,
            "reason": "valid lengths differ",
            "left": left["valid_length"],
            "right": right["valid_length"],
        }
    left_layers = {layer["index"]: layer for layer in left["layers"]}
    right_layers = {layer["index"]: layer for layer in right["layers"]}
    if left_layers.keys() != right_layers.keys():
        return {"comparable": False, "reason": "initialized layer sets differ"}
    maximum = total = 0.0
    count = 0
    worst = []
    for layer_index in left_layers:
        layer_maximum = 0.0
        for state_name in ("keys", "values"):
            left_state = left_layers[layer_index][state_name]
            right_state = right_layers[layer_index][state_name]
            if left_state.shape != right_state.shape:
                return {
                    "comparable": False,
                    "reason": f"layer {layer_index} {state_name} shapes differ",
                }
            difference = (left_state - right_state).abs()
            if difference.numel():
                state_maximum = float(difference.max())
                maximum = max(maximum, state_maximum)
                layer_maximum = max(layer_maximum, state_maximum)
                total += float(difference.sum())
                count += difference.numel()
        worst.append((layer_index, layer_maximum))
    return {
        "comparable": True,
        "max_abs": maximum,
        "mean_abs": total / max(count, 1),
        "worst_layers": sorted(worst, key=lambda item: item[1], reverse=True)[:3],
    }


def _evidence_crop_cache_snapshot(snapshot, valid_length):
    """Crop a logical per-row snapshot without relying on physical cache width."""

    valid_length = int(valid_length)
    if snapshot["valid_length"] < valid_length:
        return None
    return {
        "physical_length": valid_length,
        "valid_length": valid_length,
        "layers": [
            {
                "index": layer["index"],
                "keys": layer["keys"][:, :valid_length, :],
                "values": layer["values"][:, :valid_length, :],
            }
            for layer in snapshot["layers"]
        ],
    }


def _evidence_top_tokens(logits, count=5):
    values, indices = torch.topk(logits, count)
    return [
        {
            "id": int(token_id),
            "logit": float(value),
            "text": tokenizer.decode(
                [int(token_id)], clean_up_tokenization_spaces=False
            ),
        }
        for value, token_id in zip(values, indices)
    ]


def _evidence_bf16_ulp(value):
    magnitude = abs(float(value))
    if magnitude == 0:
        return 2.0 ** -133
    return 2.0 ** (math.floor(math.log2(magnitude)) - 7)


def _evidence_allowed(mask, query, key, is_causal):
    batch, _, query_length, _ = query.shape
    key_length = key.shape[-2]
    if mask is not None:
        if mask.dtype == torch.bool:
            return mask
        threshold = torch.finfo(mask.dtype).min / 2
        return torch.isfinite(mask) & (mask > threshold)
    if not is_causal:
        return torch.ones(
            (batch, 1, query_length, key_length),
            dtype=torch.bool,
            device=query.device,
        )
    query_positions = torch.arange(query_length, device=query.device)[:, None]
    key_positions = torch.arange(key_length, device=query.device)[None, :]
    lower_right_offset = key_length - query_length
    causal = key_positions <= query_positions + lower_right_offset
    return causal[None, None].expand(batch, 1, -1, -1)


@torch.inference_mode()
def _evidence_explicit_attention_row(
    query, key, value, allowed, scale, row, query_index
):
    groups = query.shape[1] // key.shape[1]
    selected_allowed = allowed[
        row : row + 1, :, query_index : query_index + 1, :
    ]
    visible = selected_allowed[0].any(dim=-2).squeeze(0)
    row_query = query[
        row : row + 1, :, query_index : query_index + 1, :
    ].double()
    row_key = key[row : row + 1, :, visible, :].double()
    row_value = value[row : row + 1, :, visible, :].double()
    row_mask = selected_allowed[:, :, :, visible]
    if groups > 1:
        row_key = row_key.repeat_interleave(groups, dim=1)
        row_value = row_value.repeat_interleave(groups, dim=1)
    scores = torch.matmul(row_query, row_key.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~row_mask, -torch.inf)
    return torch.matmul(torch.softmax(scores, dim=-1), row_value)


def _evidence_attention_record(
    plan,
    prompt_length,
    layer_index,
    query,
    key,
    value,
    mask,
    actual_output,
    is_causal,
    scale,
):
    allowed = _evidence_allowed(mask, query, key, is_causal)
    query_length = int(query.shape[-2])
    relevant_length = int(plan["candidate_length"]) + 1
    query_index = query_length - relevant_length + int(plan["slot"])
    if not 0 <= query_index < query_length:
        raise RuntimeError(
            f"case {plan['case']}: attention query index {query_index} outside Q={query_length}"
        )
    row = int(plan["row"])
    expected_visible = int(prompt_length) + int(plan["mismatch"])
    actual_visible = int(allowed[row, 0, query_index].sum())
    explicit = _evidence_explicit_attention_row(
        query, key, value, allowed, scale, row, query_index
    )
    actual_vector = actual_output[row, :, query_index].float()
    explicit_vector = explicit[0, :, 0].float()
    relative_l2 = float(
        (actual_vector - explicit_vector)
        .norm()
        .div(explicit_vector.norm().clamp_min(1e-12))
        .item()
    )
    return {
        "layer": int(layer_index),
        "query_length": query_length,
        "query_index": query_index,
        "physical_key_length": int(key.shape[-2]),
        "allowed_key_count": actual_visible,
        "expected_key_count": expected_visible,
        "causal_offset_valid": actual_visible == expected_visible,
        "relative_l2_vs_float64": relative_l2,
        "reference_pass": actual_visible == expected_visible and relative_l2 <= 0.02,
    }


class _RoundCapture:
    def __init__(self, plans, prompt_lengths, method):
        self.method = method
        self.prompt_lengths = prompt_lengths
        self.plans_by_round = {}
        for plan in plans:
            self.plans_by_round.setdefault(int(plan["round"]), []).append(plan)
        self.call_index = 0
        self.pending = []
        self.hits = {}
        self.attention = {}
        self.active_plans = []
        self.sdpa_call_index = 0

    def pre_hook(self, module, args, kwargs):
        round_index = self.call_index
        self.call_index += 1
        plans = self.plans_by_round.get(round_index, [])
        self.active_plans = plans
        self.sdpa_call_index = 0
        attention_mask = kwargs.get("attention_mask")
        entry = {"round": round_index, "plans": plans, "rows": {}}
        for plan in plans:
            row = int(plan["row"])
            entry["rows"][row] = {
                "input_ids": kwargs["input_ids"][row].detach().cpu().clone(),
                "attention_mask": (
                    None
                    if attention_mask is None
                    else attention_mask[row].detach().cpu().clone()
                ),
                "position_ids": (
                    None
                    if kwargs.get("position_ids") is None
                    else kwargs["position_ids"][row].detach().cpu().clone()
                ),
                "cache_position": (
                    None
                    if kwargs.get("cache_position") is None
                    else kwargs["cache_position"].detach().cpu().clone()
                ),
                "pre_cache": _evidence_snapshot_cache(
                    kwargs.get("past_key_values"), row, attention_mask
                ),
            }
        self.pending.append(entry)

    def post_hook(self, module, args, kwargs, outputs):
        entry = self.pending.pop()
        if entry["plans"]:
            for plan in entry["plans"]:
                row = int(plan["row"])
                relevant = outputs.logits[:, -int(plan["candidate_length"]) - 1 :]
                slot = int(plan["slot"])
                if slot >= relevant.shape[1]:
                    raise RuntimeError(
                        f"case {plan['case']}: slot {slot} exceeds returned logits"
                    )
                row_entry = entry["rows"][row]
                row_entry["logits"] = (
                    relevant[row, slot].detach().float().cpu().clone()
                )
                layer_records = self.attention.get(row, [])
                worst_layers = sorted(
                    layer_records,
                    key=lambda record: record["relative_l2_vs_float64"],
                    reverse=True,
                )[:3]
                expected_layers = int(model.config.num_hidden_layers)
                row_entry["attention"] = {
                    "layers_checked": len(layer_records),
                    "expected_layers": expected_layers,
                    "all_layers_checked": len(layer_records) == expected_layers,
                    "all_causal_offsets_valid": bool(layer_records)
                    and all(record["causal_offset_valid"] for record in layer_records),
                    "max_relative_l2_vs_float64": max(
                        (
                            record["relative_l2_vs_float64"]
                            for record in layer_records
                        ),
                        default=float("inf"),
                    ),
                    "worst_layers": worst_layers,
                    "reference_pass": len(layer_records) == expected_layers
                    and all(record["reference_pass"] for record in layer_records),
                }
                self.hits[row] = row_entry
        self.active_plans = []

    def record_pad_sdpa(self, query, key, value, mask, output, is_causal, scale):
        layer_index = self.sdpa_call_index
        self.sdpa_call_index += 1
        if not self.active_plans:
            return
        effective_scale = float(scale) if scale is not None else query.shape[-1] ** -0.5
        for plan in self.active_plans:
            row = int(plan["row"])
            self.attention.setdefault(row, []).append(_evidence_attention_record(
                plan,
                self.prompt_lengths[row],
                layer_index,
                query,
                key,
                value,
                mask,
                output,
                bool(is_causal),
                effective_scale,
            ))

    def record_split_event(self, event):
        if (
            not self.active_plans
            or event["hidden_size"] != model.config.hidden_size
        ):
            return
        query = event["query"]
        key = event["key"]
        value = event["value"]
        mask = event["attention_mask"]
        output = event["output"].transpose(1, 2)
        # SPLIT only uses an implicit causal mask when no materialized mask is
        # supplied and Q > 1, matching split_sdpa_attention_forward.
        is_causal = query.shape[-2] > 1 and mask is None
        for plan in self.active_plans:
            row = int(plan["row"])
            self.attention.setdefault(row, []).append(_evidence_attention_record(
                plan,
                self.prompt_lengths[row],
                event["layer_idx"],
                query,
                key,
                value,
                mask,
                output,
                is_causal,
                query.shape[-1] ** -0.5,
            ))


class _ARCapture:
    def __init__(self, indices):
        self.indices = set(indices)
        self.call_index = 0
        self.pending = []
        self.hits = {}

    def pre_hook(self, module, args, kwargs):
        index = self.call_index
        self.call_index += 1
        wanted = index in self.indices
        attention_mask = kwargs.get("attention_mask")
        self.pending.append(
            {
                "index": index,
                "wanted": wanted,
                "pre_cache": (
                    _evidence_snapshot_cache(
                        kwargs.get("past_key_values"), 0, attention_mask
                    )
                    if wanted
                    else None
                ),
            }
        )

    def post_hook(self, module, args, kwargs, outputs):
        entry = self.pending.pop()
        if entry["wanted"]:
            entry["logits"] = outputs.logits[0, -1].detach().float().cpu().clone()
            self.hits[entry["index"]] = entry


@torch.inference_mode()
def _evidence_generate_ar(prompt, capture_indices=None):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    capture = None
    pre_handle = post_handle = None
    if capture_indices:
        capture = _ARCapture(capture_indices)
        pre_handle = model.register_forward_pre_hook(capture.pre_hook, with_kwargs=True)
        post_handle = model.register_forward_hook(capture.post_hook, with_kwargs=True)
    _evidence_seed()
    try:
        output = model.generate(
            **inputs,
            generation_config=_evidence_config(
                max(capture_indices) + 1 if capture_indices else EVIDENCE_MAX_NEW_TOKENS
            ),
        )
    finally:
        if pre_handle is not None:
            pre_handle.remove()
            post_handle.remove()
    generated = _evidence_extract_rows(output, inputs)[0]
    return generated, {} if capture is None else capture.hits


@torch.inference_mode()
def _evidence_fresh_prefix(token_ids):
    ids = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)
    mask = torch.ones_like(ids)
    positions = torch.arange(ids.shape[1], device=DEVICE)[None]
    outputs = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=positions,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    return {
        "logits": outputs.logits[0, -1].detach().float().cpu().clone(),
        "cache": _evidence_snapshot_cache(outputs.past_key_values, 0, mask),
    }


@torch.inference_mode()
def _evidence_discover(padded_inputs, decoder):
    records = []

    def trace(record):
        records.append(
            {
                "round": int(record["round"]),
                "candidate_length": int(record["candidate_length"]),
                "accepted_lengths": record["accepted_lengths"].clone(),
            }
        )

    old_trace = evidence_pad_module.PAD_ASSISTED_DECODING_TRACE
    evidence_pad_module.PAD_ASSISTED_DECODING_TRACE = trace
    arguments = {
        **{key: value.clone().to(DEVICE) for key, value in padded_inputs.items()},
        "generation_config": _evidence_config(),
        "assistant_model": assistant_model,
    }
    _evidence_seed()
    try:
        with patched_decoder(decoder):
            output = model.generate(**arguments)
    finally:
        evidence_pad_module.PAD_ASSISTED_DECODING_TRACE = old_trace
    return _evidence_extract_rows(output, padded_inputs), records


def _evidence_locate(records, row, mismatch):
    generated_before = 0
    for record in records:
        accepted = int(record["accepted_lengths"][row])
        if generated_before <= mismatch < generated_before + accepted:
            return {
                "row": row,
                "round": int(record["round"]),
                "slot": mismatch - generated_before,
                "candidate_length": int(record["candidate_length"]),
                "generated_before": generated_before,
            }
        generated_before += accepted
    raise RuntimeError(f"row {row}: mismatch {mismatch} was not committed")


@torch.inference_mode()
def _evidence_capture(method, padded_inputs, decoder, plans, prompt_lengths):
    capture = _RoundCapture(plans, prompt_lengths, method)
    pre_handle = model.register_forward_pre_hook(capture.pre_hook, with_kwargs=True)
    post_handle = model.register_forward_hook(capture.post_hook, with_kwargs=True)
    old_split_trace = evidence_split_module.SPLIT_ATTENTION_TRACE
    original_sdpa = F.scaled_dot_product_attention

    if method == "SPLIT":
        evidence_split_module.SPLIT_ATTENTION_TRACE = capture.record_split_event
    elif method == "PAD":
        def traced_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                        is_causal=False, scale=None, enable_gqa=False):
            output = original_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
            if capture.active_plans:
                capture.record_pad_sdpa(
                    query,
                    key,
                    value,
                    attn_mask,
                    output,
                    is_causal,
                    scale,
                )
            return output

        F.scaled_dot_product_attention = traced_sdpa

    arguments = {
        **{key: value.clone().to(DEVICE) for key, value in padded_inputs.items()},
        "generation_config": _evidence_config(),
        "assistant_model": assistant_model,
    }
    _evidence_seed()
    try:
        with patched_decoder(decoder):
            output = model.generate(**arguments)
    finally:
        pre_handle.remove()
        post_handle.remove()
        evidence_split_module.SPLIT_ATTENTION_TRACE = old_split_trace
        F.scaled_dot_product_attention = original_sdpa
    generated = _evidence_extract_rows(output, padded_inputs)
    expected_rows = {int(plan["row"]) for plan in plans}
    if set(capture.hits) != expected_rows:
        raise RuntimeError(
            f"{method}: missing captures; expected {sorted(expected_rows)}, "
            f"found {sorted(capture.hits)}"
        )
    return generated, capture.hits


def _evidence_geometry(plan, hit, prompt_ids, ar_reference):
    mismatch = int(plan["mismatch"])
    slot = int(plan["slot"])
    cache_length = int(hit["pre_cache"]["valid_length"])
    expected_context = len(prompt_ids) + mismatch
    input_ids = hit["input_ids"].tolist()
    expected_history = prompt_ids + ar_reference[:mismatch]
    position_ids = None if hit["position_ids"] is None else hit["position_ids"].tolist()
    attention_mask = hit["attention_mask"]
    query_length = len(input_ids)
    query_index = query_length - int(plan["candidate_length"]) - 1 + slot
    if not 0 <= query_index < query_length:
        raise RuntimeError(
            f"case {plan['case']}: geometry query index {query_index} outside Q={query_length}"
        )

    selected_position = None if position_ids is None else int(position_ids[query_index])
    selected_token = int(input_ids[query_index])
    expected_position = expected_context - 1
    expected_token = int(expected_history[-1])

    if attention_mask is None:
        query_valid = [True] * query_length
        mask_width = None
        mask_valid = None
        query_mask_valid = query_length
        cache_mask_valid = cache_length
        mask_width_valid = True
    else:
        mask = attention_mask.bool().tolist()
        mask_width = len(mask)
        mask_valid = sum(mask)
        physical_cache_length = int(hit["pre_cache"]["physical_length"])
        query_valid = mask[-query_length:]
        query_mask_valid = sum(query_valid)
        cache_mask_valid = sum(mask[:physical_cache_length])
        mask_width_valid = mask_width == physical_cache_length + query_length

    supplied_checks = []
    if position_ids is not None:
        for index in range(query_index + 1):
            if not query_valid[index]:
                continue
            logical_position = int(position_ids[index])
            if logical_position >= expected_context:
                continue
            supplied_checks.append(
                {
                    "query_index": index,
                    "logical_position": logical_position,
                    "token": int(input_ids[index]),
                    "expected_token": int(expected_history[logical_position]),
                    "valid": int(input_ids[index])
                    == int(expected_history[logical_position]),
                }
            )
    supplied_tokens_valid = bool(supplied_checks) and all(
        check["valid"] for check in supplied_checks
    )
    position_valid = (
        selected_position is None or selected_position == expected_position
    )
    context_valid = selected_position is None or selected_position + 1 == expected_context
    expected_mask_valid = cache_length + query_mask_valid
    return {
        "expected_context_length": expected_context,
        "selected_query_index": query_index,
        "selected_position": selected_position,
        "expected_position": expected_position,
        "context_length_valid": context_valid,
        "selected_input_token": selected_token,
        "expected_input_token": expected_token,
        "selected_input_token_valid": selected_token == expected_token,
        "supplied_token_checks": supplied_checks,
        "supplied_tokens_valid": supplied_tokens_valid,
        "position_ids_valid": position_valid,
        "attention_mask_width": mask_width,
        "attention_mask_valid_count": mask_valid,
        "cache_attention_mask_valid_count": cache_mask_valid,
        "query_attention_mask_valid_count": query_mask_valid,
        "expected_attention_mask_valid_count": expected_mask_valid,
        "attention_mask_width_valid": mask_width_valid,
        "attention_mask_valid": mask_valid is None
        or (
            mask_width_valid
            and cache_mask_valid == cache_length
            and mask_valid == expected_mask_valid
        ),
    }


EVIDENCE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
evidence_report = {
    "protocol": {
        "cases": 32,
        "layout": EVIDENCE_LAYOUT,
        "methods": [name for name, _ in EVIDENCE_METHODS],
        "max_new_tokens": EVIDENCE_MAX_NEW_TOKENS,
        "draft_length": 4,
        "attention_reference": "exact disputed query in every target layer versus per-row float64 attention",
    },
    "batches": [],
    "records": [],
}

print("==== 32-PROMPT FIRST-MISMATCH EVIDENCE ====")
for batch_size, start, stop in EVIDENCE_LAYOUT:
    for batch_start in range(start, stop, batch_size):
        case_numbers = list(range(batch_start, min(batch_start + batch_size, stop)))
        prompts = [CORRECTNESS_PROMPTS[index] for index in case_numbers]
        print(f"EVIDENCE PROGRESS: cases={case_numbers} discovery START", flush=True)
        padded_inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(DEVICE)
        prompt_ids = [
            padded_inputs["input_ids"][row][padded_inputs["attention_mask"][row].bool()]
            .detach()
            .cpu()
            .tolist()
            for row in range(len(prompts))
        ]
        ar_references = []
        for prompt in prompts:
            generated, _ = _evidence_generate_ar(prompt)
            ar_references.append(generated)

        discovery_outputs = {}
        discovery_records = {}
        plans = {}
        for method, decoder in EVIDENCE_METHODS:
            outputs, records = _evidence_discover(padded_inputs, decoder)
            discovery_outputs[method] = outputs
            discovery_records[method] = records
            plans[method] = []
            for row, case_number in enumerate(case_numbers):
                mismatch = _evidence_first_mismatch(ar_references[row], outputs[row])
                if mismatch is None:
                    continue
                plan = _evidence_locate(records, row, mismatch)
                plan.update({"case": case_number, "mismatch": mismatch})
                plans[method].append(plan)

        requested_ar_indices = {
            row: sorted(
                {
                    int(plan["mismatch"])
                    for method_plans in plans.values()
                    for plan in method_plans
                    if int(plan["row"]) == row
                }
            )
            for row in range(len(prompts))
        }
        ar_hits = {}
        for row, indices in requested_ar_indices.items():
            if not indices:
                continue
            regenerated, hits = _evidence_generate_ar(prompts[row], indices)
            if regenerated[: max(indices) + 1] != ar_references[row][: max(indices) + 1]:
                raise RuntimeError(f"case {case_numbers[row]}: AR replay prefix changed")
            ar_hits[row] = hits

        batch_summary = {
            "batch_size": batch_size,
            "cases": case_numbers,
            "mismatches": {
                method: {
                    str(case_numbers[row]): _evidence_first_mismatch(
                        ar_references[row], discovery_outputs[method][row]
                    )
                    for row in range(len(prompts))
                }
                for method, _ in EVIDENCE_METHODS
            },
        }
        evidence_report["batches"].append(batch_summary)

        for method, decoder in EVIDENCE_METHODS:
            if not plans[method]:
                continue
            print(
                f"EVIDENCE PROGRESS: cases={case_numbers} method={method} capture START",
                flush=True,
            )
            captured_outputs, hits = _evidence_capture(
                method,
                padded_inputs,
                decoder,
                plans[method],
                [len(ids) for ids in prompt_ids],
            )
            for plan in plans[method]:
                row = int(plan["row"])
                mismatch = int(plan["mismatch"])
                case_number = int(plan["case"])
                hit = hits[row]
                method_logits = hit["logits"]
                ar_logits = ar_hits[row][mismatch]["logits"]
                expected_token = int(ar_references[row][mismatch])
                actual_token = int(discovery_outputs[method][row][mismatch])
                captured_token = int(method_logits.argmax())
                if captured_token != actual_token:
                    raise RuntimeError(
                        f"case {case_number} {method}: captured argmax {captured_token} "
                        f"does not equal committed token {actual_token}"
                    )
                prefix_equal = (
                    discovery_outputs[method][row][:mismatch]
                    == ar_references[row][:mismatch]
                )
                replay_prefix = prompt_ids[row] + ar_references[row][:mismatch]
                fresh_full = _evidence_fresh_prefix(replay_prefix)
                cache_length = int(hit["pre_cache"]["valid_length"])
                fresh_cache = (
                    {"physical_length": 0, "valid_length": 0, "layers": []}
                    if cache_length == 0
                    else _evidence_fresh_prefix(replay_prefix[:cache_length])["cache"]
                )
                cache_difference = _evidence_cache_difference(
                    hit["pre_cache"], fresh_cache
                )
                ar_cache = ar_hits[row][mismatch]["pre_cache"]
                cropped_ar_cache = _evidence_crop_cache_snapshot(
                    ar_cache, cache_length
                )
                if cropped_ar_cache is None:
                    cache_vs_ar = {
                        "comparable": False,
                        "reason": "AR cache is shorter than PAD/SPLIT cache",
                        "method_length": cache_length,
                        "ar_length": ar_cache["valid_length"],
                    }
                    ar_cache_vs_fresh = {
                        "comparable": False,
                        "reason": "AR cache prefix unavailable",
                    }
                else:
                    cache_vs_ar = _evidence_cache_difference(
                        hit["pre_cache"], cropped_ar_cache
                    )
                    ar_cache_vs_fresh = _evidence_cache_difference(
                        cropped_ar_cache, fresh_cache
                    )
                geometry = _evidence_geometry(
                    plan, hit, prompt_ids[row], ar_references[row]
                )
                geometry_valid = all(
                    geometry[key]
                    for key in (
                        "context_length_valid",
                        "selected_input_token_valid",
                        "supplied_tokens_valid",
                        "position_ids_valid",
                        "attention_mask_valid",
                    )
                )
                ar_expected = float(ar_logits[expected_token])
                ar_actual = float(ar_logits[actual_token])
                method_expected = float(method_logits[expected_token])
                method_actual = float(method_logits[actual_token])
                ulp = _evidence_bf16_ulp(
                    max(
                        abs(ar_expected),
                        abs(ar_actual),
                        abs(method_expected),
                        abs(method_actual),
                    )
                )
                candidate_gap = max(
                    abs(ar_expected - ar_actual),
                    abs(method_expected - method_actual),
                )
                attention = hit["attention"]
                attention_valid = attention is not None and attention["reference_pass"]
                near_tie = candidate_gap <= 2 * ulp + 1e-12
                numerical_evidence = bool(
                    prefix_equal
                    and geometry_valid
                    and attention_valid
                    and near_tie
                    and cache_difference.get("comparable", False)
                    and cache_vs_ar.get("comparable", False)
                    and ar_cache_vs_fresh.get("comparable", False)
                )
                record = {
                    "case": case_number,
                    "batch_size": batch_size,
                    "row": row,
                    "method": method,
                    "mismatch": mismatch,
                    "round": int(plan["round"]),
                    "slot": int(plan["slot"]),
                    "candidate_length": int(plan["candidate_length"]),
                    "prefix_equal": prefix_equal,
                    "expected_token": expected_token,
                    "actual_token": actual_token,
                    "captured_argmax": captured_token,
                    "ar_top5": _evidence_top_tokens(ar_logits),
                    "method_top5": _evidence_top_tokens(method_logits),
                    "fresh_prefix_top5": _evidence_top_tokens(fresh_full["logits"]),
                    "ar_expected_logit": ar_expected,
                    "ar_actual_logit": ar_actual,
                    "method_expected_logit": method_expected,
                    "method_actual_logit": method_actual,
                    "bf16_ulp": ulp,
                    "candidate_gap_max": candidate_gap,
                    "candidate_gap_in_ulp": candidate_gap / ulp,
                    "logits_vs_ar_max_abs": float((method_logits - ar_logits).abs().max()),
                    "logits_vs_ar_mean_abs": float((method_logits - ar_logits).abs().mean()),
                    "logits_vs_fresh_max_abs": float(
                        (method_logits - fresh_full["logits"]).abs().max()
                    ),
                    "logits_vs_fresh_mean_abs": float(
                        (method_logits - fresh_full["logits"]).abs().mean()
                    ),
                    "geometry": geometry,
                    "geometry_valid": geometry_valid,
                    "method_cache_valid_length": cache_length,
                    "ar_cache_valid_length": int(ar_cache["valid_length"]),
                    "cache_vs_fresh": cache_difference,
                    "cache_vs_ar_prefix": cache_vs_ar,
                    "ar_cache_prefix_vs_fresh": ar_cache_vs_fresh,
                    "attention": attention,
                    "near_tie_within_two_bf16_ulp": near_tie,
                    "numerically_supported": numerical_evidence,
                    "classification": (
                        "near_tie_numerical_candidate"
                        if numerical_evidence
                        else "structural_or_non_near_tie_requires_review"
                    ),
                }
                evidence_report["records"].append(record)
                print(
                    "MISMATCH EVIDENCE:",
                    {
                        "case": case_number,
                        "method": method,
                        "index": mismatch,
                        "prefix": prefix_equal,
                        "geometry": geometry_valid,
                        "cache_vs_ar": cache_vs_ar,
                        "cache_vs_fresh": cache_difference,
                        "attention": attention,
                        "gap_ulp": record["candidate_gap_in_ulp"],
                        "numerically_supported": numerical_evidence,
                    },
                    flush=True,
                )
            del hits
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"EVIDENCE PROGRESS: cases={case_numbers} method={method} capture COMPLETE",
                flush=True,
            )

        EVIDENCE_JSON_PATH.write_text(json.dumps(evidence_report, indent=2))
        print(f"EVIDENCE PROGRESS: cases={case_numbers} COMPLETE", flush=True)

records = evidence_report["records"]
unexplained = [record for record in records if not record["numerically_supported"]]
structural_failures = [
    record
    for record in records
    if not record["prefix_equal"]
    or not all(
        record["geometry"][key]
        for key in (
            "context_length_valid",
            "selected_input_token_valid",
            "supplied_tokens_valid",
            "position_ids_valid",
            "attention_mask_valid",
        )
    )
    or not record["attention"]
    or not record["attention"]["reference_pass"]
]
evidence_report["summary"] = {
    "mismatch_records": len(records),
    "numerically_supported": len(records) - len(unexplained),
    "unexplained": len(unexplained),
    "structural_failures": len(structural_failures),
    "unexplained_cases": [
        {"case": record["case"], "method": record["method"], "index": record["mismatch"]}
        for record in unexplained
    ],
}
EVIDENCE_JSON_PATH.write_text(json.dumps(evidence_report, indent=2))
markdown_lines = [
    "# BASS 32-prompt first-mismatch evidence",
    "",
    "| Case | BS | Row | Method | Index | Round:slot | Prefix | Geometry | Cache vs AR max | Attention max rel-L2 | Gap (BF16 ULP) | Classification |",
    "|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|---|",
]
for record in records:
    cache_max = record["cache_vs_ar_prefix"].get("max_abs")
    attention_max = record["attention"].get("max_relative_l2_vs_float64")
    markdown_lines.append(
        f"| {record['case']} | {record['batch_size']} | {record['row']} | "
        f"{record['method']} | {record['mismatch']} | {record['round']}:{record['slot']} | "
        f"{'yes' if record['prefix_equal'] else 'NO'} | "
        f"{'yes' if record['geometry_valid'] else 'NO'} | "
        f"{'n/a' if cache_max is None else f'{cache_max:.6g}'} | "
        f"{'n/a' if attention_max is None else f'{attention_max:.6g}'} | "
        f"{record['candidate_gap_in_ulp']:.3f} | {record['classification']} |"
    )
markdown_lines.extend(
    [
        "",
        f"Mismatch records: {len(records)}",
        f"Near-tie numerical candidates: {len(records) - len(unexplained)}",
        f"Records requiring review: {len(unexplained)}",
        f"Structural evidence failures: {len(structural_failures)}",
        "",
        "A completed collector is not itself a correctness pass; review every record not classified as a near-tie numerical candidate.",
    ]
)
EVIDENCE_MARKDOWN_PATH.write_text("\n".join(markdown_lines) + "\n")
print("MISMATCH EVIDENCE SUMMARY:", evidence_report["summary"])
print("Mismatch evidence JSON:", EVIDENCE_JSON_PATH)
print("Mismatch evidence Markdown:", EVIDENCE_MARKDOWN_PATH)
print("32-PROMPT FIRST-MISMATCH EVIDENCE: COLLECTION COMPLETE")
