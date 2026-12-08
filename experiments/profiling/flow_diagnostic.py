import copy
import json

import torch

import bass.pad_assisted_decoding as pad_flow_module
import bass.split_assisted_decoding as split_flow_module


FLOW_TRACE_ROUNDS = 2
FLOW_TRACE_MAX_NEW_TOKENS = 8
FLOW_TRACE_PROMPTS = [
    "Explain why matrix multiplication benefits from a GPU.",
    "A box contains 17 red balls and 9 blue balls. How many balls are there?",
    "Describe the difference between latency and throughput.",
    "Continue the story: When the laboratory door opened, the robot",
]


def _trace_tensor(tensor, include_values=True):
    if tensor is None:
        return None
    tensor = tensor.detach()
    result = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
    }
    if include_values and tensor.numel() <= 256 and not tensor.is_floating_point():
        result["values"] = tensor.cpu().tolist()
    return result


def _trace_cache(cache):
    if cache is None:
        return None
    result = {"type": type(cache).__name__}
    if hasattr(cache, "get_seq_length"):
        result["seq_length"] = int(cache.get_seq_length())
    layers = getattr(cache, "layers", None)
    if layers:
        layer = layers[0]
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        result["layer0_key_shape"] = None if keys is None else list(keys.shape)
        result["layer0_value_shape"] = None if values is None else list(values.shape)
    return result


def _normalize_flow_event(method, event):
    normalized = {
        "method": method,
        "stage": event["stage"],
        "round": int(event["round"]),
    }
    cache_keys = {"target_cache", "assistant_cache"}
    shape_only_keys = {"cache_position"}
    for key, value in event.items():
        if key in {"stage", "round"}:
            continue
        if key in cache_keys:
            normalized[key] = _trace_cache(value)
        elif isinstance(value, torch.Tensor):
            normalized[key] = _trace_tensor(value, include_values=key not in shape_only_keys)
        elif isinstance(value, tuple):
            normalized[key] = list(value)
        else:
            normalized[key] = value
    return normalized


def _split_attention_summary(event, call_index):
    mask = event["attention_mask"]
    if mask is None:
        compact_lengths = [event["key"].shape[-2]] * event["query"].shape[0]
    else:
        if mask.dtype == torch.bool:
            allowed = mask
        else:
            threshold = torch.finfo(mask.dtype).min / 2
            allowed = torch.isfinite(mask) & (mask > threshold)
        compact_lengths = (
            allowed.any(dim=-2).squeeze(1).sum(dim=-1).detach().cpu().tolist()
        )
    return {
        "call": call_index,
        "model": "target" if event["hidden_size"] == model.config.hidden_size else "assistant",
        "layer": int(event["layer_idx"]),
        "execution": event["execution"],
        "q_shape": list(event["query"].shape),
        "rectangular_k_shape": list(event["key"].shape),
        "rectangular_v_shape": list(event["value"].shape),
        "mask_shape": None if mask is None else list(mask.shape),
        "per_row_compact_k_lengths": compact_lengths,
        "output_shape": list(event["output"].shape),
    }


def _flow_config():
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = FLOW_TRACE_MAX_NEW_TOKENS
    config.do_sample = False
    config.num_assistant_tokens = 4
    return config


@torch.inference_mode()
def _run_upstream_trace():
    records = []
    pending = {"target": [], "assistant": []}
    handles = []

    def install(model_to_trace, role):
        def before(_module, _args, kwargs):
            if len(records) >= 20:
                return
            record = {
                "method": "UPSTREAM",
                "role": role,
                "stage": "model_forward_input",
                "input_ids": _trace_tensor(kwargs.get("input_ids")),
                "attention_mask": _trace_tensor(kwargs.get("attention_mask")),
                "position_ids": _trace_tensor(kwargs.get("position_ids")),
                "cache_position": _trace_tensor(kwargs.get("cache_position"), include_values=False),
                "cache_before": _trace_cache(kwargs.get("past_key_values")),
            }
            records.append(record)
            pending[role].append(record)

        def after(_module, _args, _kwargs, output):
            if not pending[role]:
                return
            input_record = pending[role].pop(0)
            input_record["logits_shape"] = list(output.logits.shape)
            input_record["cache_after"] = _trace_cache(output.past_key_values)

        handles.append(model_to_trace.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(model_to_trace.register_forward_hook(after, with_kwargs=True))

    install(model, "target")
    install(assistant_model, "assistant")
    inputs = tokenizer(FLOW_TRACE_PROMPTS[0], return_tensors="pt").to(DEVICE)
    try:
        output = model.generate(
            **inputs,
            generation_config=_flow_config(),
            assistant_model=assistant_model,
        )
    finally:
        for handle in handles:
            handle.remove()

    print("\n===== UPSTREAM BS=1 FORWARD I/O =====")
    print(json.dumps(records, indent=2))
    print("UPSTREAM final output:", _trace_tensor(output))


@torch.inference_mode()
def _run_pad_or_split_trace(method, decoder):
    flow_records = []
    attention_records = []

    def flow_callback(event):
        if event["round"] < FLOW_TRACE_ROUNDS:
            flow_records.append(_normalize_flow_event(method, event))

    def attention_callback(event):
        if event["layer_idx"] == 0 and len(attention_records) < 16:
            attention_records.append(_split_attention_summary(event, len(attention_records)))

    old_flow = pad_flow_module.PAD_FLOW_TRACE
    old_attention = split_flow_module.SPLIT_ATTENTION_TRACE
    pad_flow_module.PAD_FLOW_TRACE = flow_callback
    split_flow_module.SPLIT_ATTENTION_TRACE = attention_callback if method == "SPLIT" else None

    inputs = tokenizer(FLOW_TRACE_PROMPTS, padding=True, return_tensors="pt").to(DEVICE)
    try:
        with patched_decoder(decoder):
            output = model.generate(
                **inputs,
                generation_config=_flow_config(),
                assistant_model=assistant_model,
            )
    finally:
        pad_flow_module.PAD_FLOW_TRACE = old_flow
        split_flow_module.SPLIT_ATTENTION_TRACE = old_attention

    print(f"\n===== {method} BS=4 FLOW: FIRST {FLOW_TRACE_ROUNDS} ROUNDS =====")
    print(json.dumps(flow_records, indent=2))
    if attention_records:
        print("\n===== SPLIT LAYER-0 ATTENTION I/O =====")
        print(json.dumps(attention_records, indent=2))
    print(f"{method} final output:", _trace_tensor(output))


torch.manual_seed(SEED)
_run_upstream_trace()
torch.manual_seed(SEED)
_run_pad_or_split_trace("PAD", _pad_assisted_decoding)
torch.manual_seed(SEED)
_run_pad_or_split_trace("SPLIT", _split_assisted_decoding)
print("\nPAD/SPLIT FLOW DIAGNOSTIC COMPLETE")
