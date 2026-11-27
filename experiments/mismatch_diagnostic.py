"""Two-pass first-mismatch diagnostic for the original BS4 cases 12--15."""

import copy
import itertools
import json
from pathlib import Path

import torch

import bass.pad_assisted_decoding as mismatch_pad_module


MISMATCH_CASE_NUMBERS = (12, 13, 14, 15)
MISMATCH_PROMPTS = [
    "What is the purpose of a checksum when transmitting data over a network?",
    "Briefly compare supervised learning and unsupervised learning with examples.",
    "Explain what a database index does and why it can accelerate queries.",
    "In a forest after a storm, the first thing the ranger discovered was",
]
MISMATCH_MAX_NEW_TOKENS = 128


def _eos_ids():
    value = target_cfg.eos_token_id
    if value is None:
        return set()
    return {int(value)} if isinstance(value, int) else {int(token_id) for token_id in value}


def _first_mismatch(reference, actual):
    for index, (expected, observed) in enumerate(itertools.zip_longest(reference, actual)):
        if expected != observed:
            return index
    return None


def _extract_rows(output, padded_inputs):
    rows = []
    eos = _eos_ids()
    for row in range(output.shape[0]):
        prompt = padded_inputs["input_ids"][row][padded_inputs["attention_mask"][row].bool()].cpu().tolist()
        tokens = output[row].detach().cpu().tolist()
        while tokens and tokens[0] == tokenizer.pad_token_id:
            tokens.pop(0)
        if tokens[: len(prompt)] != prompt:
            raise RuntimeError(f"row {row}: generated prompt prefix differs from input")
        generated = tokens[len(prompt) : len(prompt) + MISMATCH_MAX_NEW_TOKENS]
        for index, token_id in enumerate(generated):
            if token_id in eos:
                generated = generated[: index + 1]
                break
        rows.append(generated)
    return rows


def _config(max_new_tokens):
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = int(max_new_tokens)
    config.do_sample = False
    config.temperature = None
    config.top_p = None
    config.top_k = None
    config.num_assistant_tokens = 4
    return config


def _seed():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


@torch.inference_mode()
def _generate_ar(prompt, max_new_tokens=MISMATCH_MAX_NEW_TOKENS):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    _seed()
    output = model.generate(**inputs, generation_config=_config(max_new_tokens))
    return _extract_rows(output, inputs)[0]


class _BatchRoundDiscovery:
    """Recover BATCH's scalar advancement from target inputs and target logits."""

    def __init__(self):
        self.pending = []
        self.records = []

    def pre_hook(self, module, args, kwargs):
        self.pending.append(kwargs["input_ids"].detach().cpu().clone())

    def post_hook(self, module, args, kwargs, outputs):
        input_ids = self.pending.pop()
        selected = outputs.logits.detach().float().argmax(dim=-1).cpu()
        candidate_length = selected.shape[1] - 1
        if candidate_length < 0:
            raise RuntimeError("BATCH diagnostic received no target verification logits")
        if candidate_length == 0:
            n_matches = 0
        else:
            candidates = input_ids[:, -candidate_length:]
            matches = candidates == selected[:, :-1]
            row_matches = ((~matches).cumsum(dim=-1) == 0).sum(dim=-1)
            n_matches = int(row_matches.min())
        self.records.append(
            {
                "round": len(self.records),
                "candidate_length": candidate_length,
                "accepted_lengths": torch.full(
                    (selected.shape[0],), n_matches + 1, dtype=torch.long
                ),
            }
        )


@torch.inference_mode()
def _discovery_assisted(name, padded_inputs, decoder):
    records = []
    batch_discovery = None
    pre_handle = post_handle = None
    old_trace = mismatch_pad_module.PAD_ASSISTED_DECODING_TRACE
    if name == "BATCH":
        batch_discovery = _BatchRoundDiscovery()
        pre_handle = model.register_forward_pre_hook(batch_discovery.pre_hook, with_kwargs=True)
        post_handle = model.register_forward_hook(batch_discovery.post_hook, with_kwargs=True)
    else:
        def trace(record):
            records.append(
                {
                    "round": int(record["round"]),
                    "candidate_length": int(record["candidate_length"]),
                    "accepted_lengths": record["accepted_lengths"].clone(),
                }
            )

        mismatch_pad_module.PAD_ASSISTED_DECODING_TRACE = trace

    arguments = {
        **{key: value.clone().to(DEVICE) for key, value in padded_inputs.items()},
        "generation_config": _config(MISMATCH_MAX_NEW_TOKENS),
        "assistant_model": assistant_model,
    }
    _seed()
    try:
        with patched_decoder(decoder):
            output = model.generate(**arguments)
    finally:
        mismatch_pad_module.PAD_ASSISTED_DECODING_TRACE = old_trace
        if pre_handle is not None:
            pre_handle.remove()
            post_handle.remove()
    if batch_discovery is not None:
        records = batch_discovery.records
    return _extract_rows(output, padded_inputs), records


def _locate_round(records, row, mismatch_index):
    generated_before = 0
    for record in records:
        accepted = int(record["accepted_lengths"][row])
        if generated_before <= mismatch_index < generated_before + accepted:
            return {
                "row": row,
                "round": int(record["round"]),
                "slot": mismatch_index - generated_before,
                "candidate_length": int(record["candidate_length"]),
                "generated_before": generated_before,
            }
        generated_before += accepted
    raise RuntimeError(f"row {row}: mismatch index {mismatch_index} was not committed by any round")


def _cache_seq_len(cache):
    return 0 if cache is None else int(cache.get_seq_length())


def _snapshot_row_cache(cache, row, attention_mask):
    physical_length = _cache_seq_len(cache)
    snapshot = {"physical_length": physical_length, "valid_length": 0, "layers": []}
    if cache is None or not hasattr(cache, "layers") or physical_length == 0:
        return snapshot
    if attention_mask is None:
        valid = torch.ones(physical_length, dtype=torch.bool, device=cache.layers[0].keys.device)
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


def _cache_difference(left, right):
    if left["valid_length"] != right["valid_length"]:
        return {"comparable": False, "reason": "valid lengths differ", "left": left["valid_length"], "right": right["valid_length"]}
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
                return {"comparable": False, "reason": f"layer {layer_index} {state_name} shapes differ"}
            difference = (left_state - right_state).abs()
            if difference.numel():
                state_maximum = float(difference.max())
                layer_maximum = max(layer_maximum, state_maximum)
                maximum = max(maximum, state_maximum)
                total += float(difference.sum())
                count += difference.numel()
        worst.append((layer_index, layer_maximum))
    return {
        "comparable": True,
        "max_abs": maximum,
        "mean_abs": total / max(count, 1),
        "worst_layers": sorted(worst, key=lambda item: item[1], reverse=True)[:3],
    }


class _FocusedRoundCapture:
    def __init__(self, plans):
        self.plans_by_round = {}
        for plan in plans:
            self.plans_by_round.setdefault(plan["round"], []).append(plan)
        self.call_index = 0
        self.pending = []
        self.hits = {}

    def pre_hook(self, module, args, kwargs):
        round_index = self.call_index
        self.call_index += 1
        plans = self.plans_by_round.get(round_index, [])
        attention_mask = kwargs.get("attention_mask")
        entry = {"round": round_index, "plans": plans, "rows": {}}
        for plan in plans:
            row = plan["row"]
            entry["rows"][row] = {
                "input_ids": kwargs["input_ids"][row].detach().cpu().clone(),
                "attention_mask": None if attention_mask is None else attention_mask[row].detach().cpu().clone(),
                "position_ids": None if kwargs.get("position_ids") is None else kwargs["position_ids"][row].detach().cpu().clone(),
                "cache_position": None if kwargs.get("cache_position") is None else kwargs["cache_position"].detach().cpu().clone(),
                "pre_cache": _snapshot_row_cache(kwargs.get("past_key_values"), row, attention_mask),
            }
        self.pending.append(entry)

    def post_hook(self, module, args, kwargs, outputs):
        entry = self.pending.pop()
        if not entry["plans"]:
            return
        attention_mask = kwargs.get("attention_mask")
        for plan in entry["plans"]:
            row = plan["row"]
            relevant = outputs.logits[:, -plan["candidate_length"] - 1 :]
            if plan["slot"] >= relevant.shape[1]:
                raise RuntimeError(f"round {entry['round']} slot {plan['slot']} exceeds returned logits")
            row_entry = entry["rows"][row]
            row_entry.update(
                {
                    "round": entry["round"],
                    "slot": plan["slot"],
                    "candidate_length": plan["candidate_length"],
                    "logits": relevant[row, plan["slot"]].detach().float().cpu().clone(),
                    "post_cache": _snapshot_row_cache(outputs.past_key_values, row, attention_mask),
                }
            )
            self.hits[row] = row_entry


@torch.inference_mode()
def _capture_assisted(name, padded_inputs, decoder, plans, max_new_tokens):
    capture = _FocusedRoundCapture(plans)
    pre_handle = model.register_forward_pre_hook(capture.pre_hook, with_kwargs=True)
    post_handle = model.register_forward_hook(capture.post_hook, with_kwargs=True)
    arguments = {
        **{key: value.clone().to(DEVICE) for key, value in padded_inputs.items()},
        "generation_config": _config(max_new_tokens),
        "assistant_model": assistant_model,
    }
    _seed()
    try:
        with patched_decoder(decoder):
            output = model.generate(**arguments)
    finally:
        pre_handle.remove()
        post_handle.remove()
    generated = _extract_rows(output, padded_inputs)
    if set(capture.hits) != {plan["row"] for plan in plans}:
        raise RuntimeError(f"{name}: missing focused captures; found rows {sorted(capture.hits)}")
    return generated, capture.hits


class _ARCapture:
    def __init__(self, generated_indices):
        self.generated_indices = set(generated_indices)
        self.call_index = 0
        self.pending = []
        self.hits = {}

    def pre_hook(self, module, args, kwargs):
        index = self.call_index
        self.call_index += 1
        wanted = index in self.generated_indices
        attention_mask = kwargs.get("attention_mask")
        self.pending.append(
            {
                "index": index,
                "wanted": wanted,
                "input_ids": kwargs["input_ids"][0].detach().cpu().clone() if wanted else None,
                "attention_mask": None if not wanted or attention_mask is None else attention_mask[0].detach().cpu().clone(),
                "position_ids": None if not wanted or kwargs.get("position_ids") is None else kwargs["position_ids"][0].detach().cpu().clone(),
                "cache_position": None if not wanted or kwargs.get("cache_position") is None else kwargs["cache_position"].detach().cpu().clone(),
                "pre_cache": _snapshot_row_cache(kwargs.get("past_key_values"), 0, attention_mask) if wanted else None,
            }
        )

    def post_hook(self, module, args, kwargs, outputs):
        entry = self.pending.pop()
        if not entry["wanted"]:
            return
        entry["logits"] = outputs.logits[0, -1].detach().float().cpu().clone()
        entry["post_cache"] = _snapshot_row_cache(outputs.past_key_values, 0, kwargs.get("attention_mask"))
        self.hits[entry["index"]] = entry


@torch.inference_mode()
def _capture_ar(prompt, generated_indices):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    capture = _ARCapture(generated_indices)
    pre_handle = model.register_forward_pre_hook(capture.pre_hook, with_kwargs=True)
    post_handle = model.register_forward_hook(capture.post_hook, with_kwargs=True)
    _seed()
    try:
        output = model.generate(
            **inputs,
            generation_config=_config(max(generated_indices) + 1),
        )
    finally:
        pre_handle.remove()
        post_handle.remove()
    if set(capture.hits) != set(generated_indices):
        raise RuntimeError(f"AR capture missing indices: requested {generated_indices}, found {capture.hits.keys()}")
    return _extract_rows(output, inputs)[0], capture.hits


@torch.inference_mode()
def _fresh_prefix_state(token_ids):
    ids = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)
    mask = torch.ones_like(ids)
    positions = torch.arange(ids.shape[1], device=DEVICE)[None, :]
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
        "cache": _snapshot_row_cache(outputs.past_key_values, 0, mask),
    }


def _top_tokens(logits, count=5):
    values, indices = torch.topk(logits, count)
    return [
        {
            "id": int(token_id),
            "logit": float(value),
            "text": tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False),
        }
        for value, token_id in zip(values, indices)
    ]


print("==== TWO-PASS BS4 MISMATCH DIAGNOSTIC: CASES 12--15 ====")
padded_inputs = tokenizer(MISMATCH_PROMPTS, padding=True, return_tensors="pt").to(DEVICE)
prompt_ids = [
    padded_inputs["input_ids"][row][padded_inputs["attention_mask"][row].bool()].cpu().tolist()
    for row in range(4)
]

# Pass 1: discover exact mismatches and the speculative round/slot that committed each one.
ar_references = [_generate_ar(prompt) for prompt in MISMATCH_PROMPTS]
discovery_outputs = {}
discovery_records = {}
for method_name, decoder in (
    ("BATCH", _batch_assisted_decoding),
    ("PAD", _pad_assisted_decoding),
    ("SPLIT", _split_assisted_decoding),
):
    outputs, records = _discovery_assisted(method_name, padded_inputs, decoder)
    discovery_outputs[method_name] = outputs
    discovery_records[method_name] = records

plans = {method_name: [] for method_name in discovery_outputs}
print("\nPASS 1 — mismatch and committing-round discovery")
for row, case_number in enumerate(MISMATCH_CASE_NUMBERS):
    print(f"case={case_number} AR_len={len(ar_references[row])}")
    for method_name in ("BATCH", "PAD", "SPLIT"):
        actual = discovery_outputs[method_name][row]
        mismatch = _first_mismatch(ar_references[row], actual)
        print(f"  {method_name}: mismatch={mismatch} length={len(actual)}")
        if mismatch is not None:
            plan = _locate_round(discovery_records[method_name], row, mismatch)
            plan.update({"case": case_number, "mismatch": mismatch})
            plans[method_name].append(plan)
            print(
                f"    committing_round={plan['round']} slot={plan['slot']} "
                f"candidate_length={plan['candidate_length']} generated_before={plan['generated_before']}"
            )

# Pass 2: rerun only far enough to capture the disputed target forwards.
captures = {}
captured_outputs = {}
for method_name, decoder in (
    ("BATCH", _batch_assisted_decoding),
    ("PAD", _pad_assisted_decoding),
    ("SPLIT", _split_assisted_decoding),
):
    method_plans = plans[method_name]
    if not method_plans:
        continue
    # Preserve the discovery pass's output budget. PAD/SPLIT clip gamma by the
    # remaining budget, so stopping at mismatch + 1 could change the disputed
    # round's candidate shape and make pass 2 follow a different execution path.
    outputs, hits = _capture_assisted(
        method_name,
        padded_inputs,
        decoder,
        method_plans,
        MISMATCH_MAX_NEW_TOKENS,
    )
    captured_outputs[method_name] = outputs
    captures[method_name] = hits

ar_captures = {}
for row, case_number in enumerate(MISMATCH_CASE_NUMBERS):
    indices = sorted({plan["mismatch"] for method_plans in plans.values() for plan in method_plans if plan["row"] == row})
    if indices:
        _, ar_captures[row] = _capture_ar(MISMATCH_PROMPTS[row], indices)

summary_records = []
print("\nPASS 2 — disputed target-forward evidence")
for method_name in ("BATCH", "PAD", "SPLIT"):
    for plan in plans[method_name]:
        row = plan["row"]
        case_number = plan["case"]
        mismatch = plan["mismatch"]
        hit = captures[method_name][row]
        ar_hit = ar_captures[row][mismatch]
        method_logits = hit["logits"]
        ar_logits = ar_hit["logits"]
        difference = (method_logits - ar_logits).abs()
        method_top = _top_tokens(method_logits)
        ar_top = _top_tokens(ar_logits)
        expected_token = ar_references[row][mismatch]
        actual_token = discovery_outputs[method_name][row][mismatch]
        captured_token = int(method_logits.argmax())
        if captured_token != actual_token:
            raise RuntimeError(
                f"case {case_number} {method_name}: captured argmax {captured_token} "
                f"does not equal committed token {actual_token}"
            )
        prefix_equal = (
            discovery_outputs[method_name][row][:mismatch]
            == ar_references[row][:mismatch]
        )
        logical_history = prompt_ids[row] + ar_references[row][:mismatch]
        cache_length = hit["pre_cache"]["valid_length"]
        fresh_cache = (
            {"physical_length": 0, "valid_length": 0, "layers": []}
            if cache_length == 0
            else _fresh_prefix_state(logical_history[:cache_length])["cache"]
        )
        cache_vs_fresh = _cache_difference(hit["pre_cache"], fresh_cache)
        cache_vs_ar = _cache_difference(hit["pre_cache"], ar_hit["pre_cache"])
        record = {
            "case": case_number,
            "row": row,
            "method": method_name,
            "mismatch": mismatch,
            "round": plan["round"],
            "slot": plan["slot"],
            "prefix_equal": prefix_equal,
            "expected_token": expected_token,
            "actual_token": actual_token,
            "ar_top5": ar_top,
            "method_top5": method_top,
            "ar_margin": ar_top[0]["logit"] - ar_top[1]["logit"],
            "method_margin": method_top[0]["logit"] - method_top[1]["logit"],
            "logit_max_abs": float(difference.max()),
            "logit_mean_abs": float(difference.mean()),
            "cache_vs_fresh": cache_vs_fresh,
            "cache_vs_ar": cache_vs_ar,
            "pre_cache_valid_length": hit["pre_cache"]["valid_length"],
            "pre_cache_physical_length": hit["pre_cache"]["physical_length"],
            "target_input_ids": hit["input_ids"].tolist(),
            "attention_mask": None if hit["attention_mask"] is None else hit["attention_mask"].tolist(),
            "position_ids": None if hit["position_ids"] is None else hit["position_ids"].tolist(),
            "cache_position": None if hit["cache_position"] is None else hit["cache_position"].tolist(),
        }
        summary_records.append(record)
        print(f"\ncase={case_number} method={method_name} mismatch={mismatch} round={plan['round']} slot={plan['slot']}")
        print(f"  prefix_equal={prefix_equal} expected={expected_token} actual={actual_token}")
        print(f"  AR top5={ar_top} margin={record['ar_margin']}")
        print(f"  method top5={method_top} margin={record['method_margin']}")
        print(f"  logits_vs_AR max_abs={record['logit_max_abs']:.9g} mean_abs={record['logit_mean_abs']:.9g}")
        print(f"  target_input_ids={record['target_input_ids']}")
        print(f"  attention_mask={record['attention_mask']}")
        print(f"  position_ids={record['position_ids']} cache_position={record['cache_position']}")
        print(
            f"  incoming_cache physical={record['pre_cache_physical_length']} "
            f"valid={record['pre_cache_valid_length']}"
        )
        print(f"  cache_vs_fresh={cache_vs_fresh}")
        print(f"  cache_vs_cached_AR={cache_vs_ar}")

output_dir = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("kaggle-output")
output_dir.mkdir(parents=True, exist_ok=True)
json_path = output_dir / "bass_mismatch_diagnostic_cases12_15.json"
tensor_path = output_dir / "bass_mismatch_diagnostic_cases12_15.pt"
json_path.write_text(json.dumps(summary_records, indent=2))
torch.save(
    {
        "cases": MISMATCH_CASE_NUMBERS,
        "prompts": MISMATCH_PROMPTS,
        "ar_references": ar_references,
        "discovery_outputs": discovery_outputs,
        "plans": plans,
        "captures": captures,
        "ar_captures": ar_captures,
    },
    tensor_path,
)
print("\nTWO-PASS MISMATCH DIAGNOSTIC: PASS")
print("Summary JSON:", json_path)
print("Tensor evidence:", tensor_path)
