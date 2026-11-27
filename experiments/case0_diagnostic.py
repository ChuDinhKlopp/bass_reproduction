import copy
import itertools

import torch


CASE0_PROMPT = (
    "Complete the sentence: The main advantage of a GPU over a CPU for matrix multiplication is"
)
DIAGNOSTIC_GENERATED_INDEX = 14
DIAGNOSTIC_MAX_NEW_TOKENS = 16


def _tensor_copy(value):
    if value is None:
        return None
    return value.detach().cpu().clone()


def _cache_seq_len(cache):
    return 0 if cache is None else int(cache.get_seq_length())


def _snapshot_cache(cache):
    snapshot = {"seq_len": _cache_seq_len(cache), "layers": []}
    if cache is None or not hasattr(cache, "layers"):
        return snapshot

    for layer_index, layer in enumerate(cache.layers):
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is None or values is None:
            continue
        snapshot["layers"].append(
            {
                "index": layer_index,
                "keys": keys.detach().float().cpu().clone(),
                "values": values.detach().float().cpu().clone(),
            }
        )
    return snapshot


def _cache_description(snapshot):
    layers = snapshot["layers"]
    if not layers:
        return f"seq_len={snapshot['seq_len']}, initialized_layers=0"
    first = layers[0]
    last = layers[-1]
    return (
        f"seq_len={snapshot['seq_len']}, initialized_layers={len(layers)}, "
        f"first_K={tuple(first['keys'].shape)}, first_V={tuple(first['values'].shape)}, "
        f"last_K={tuple(last['keys'].shape)}, last_V={tuple(last['values'].shape)}"
    )


def _cache_difference(left, right):
    if left["seq_len"] != right["seq_len"]:
        return {"comparable": False, "reason": "sequence lengths differ"}
    left_layers = {layer["index"]: layer for layer in left["layers"]}
    right_layers = {layer["index"]: layer for layer in right["layers"]}
    if left_layers.keys() != right_layers.keys():
        return {"comparable": False, "reason": "initialized layer sets differ"}

    maximum = 0.0
    absolute_sum = 0.0
    element_count = 0
    per_layer_max = []
    for layer_index in left_layers:
        layer_maximum = 0.0
        for state_name in ("keys", "values"):
            left_state = left_layers[layer_index][state_name]
            right_state = right_layers[layer_index][state_name]
            if left_state.shape != right_state.shape:
                return {
                    "comparable": False,
                    "reason": (
                        f"layer {layer_index} {state_name} shapes differ: "
                        f"{tuple(left_state.shape)} versus {tuple(right_state.shape)}"
                    ),
                }
            difference = (left_state - right_state).abs()
            if difference.numel():
                state_maximum = float(difference.max())
                maximum = max(maximum, state_maximum)
                layer_maximum = max(layer_maximum, state_maximum)
                absolute_sum += float(difference.sum())
                element_count += difference.numel()
        per_layer_max.append((layer_index, layer_maximum))

    worst_layers = sorted(per_layer_max, key=lambda item: item[1], reverse=True)[:3]
    return {
        "comparable": True,
        "max_abs": maximum,
        "mean_abs": absolute_sum / max(element_count, 1),
        "worst_layers": worst_layers,
    }


def _integer_value(value, default):
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        return int(value.reshape(-1)[0].item())
    return int(value)


class _TargetPredictionCapture:
    """Capture the target forward that predicts one absolute token position."""

    def __init__(self, target_absolute_position):
        self.target_absolute_position = target_absolute_position
        self.pending = []
        self.hits = []

    def pre_hook(self, module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None:
            raise RuntimeError("Diagnostic expects target input_ids")

        past = kwargs.get("past_key_values")
        pre_cache_len = _cache_seq_len(past)
        input_length = int(input_ids.shape[-1])
        full_length = pre_cache_len + input_length
        logits_to_keep = _integer_value(kwargs.get("logits_to_keep"), input_length)
        if logits_to_keep <= 0:
            logits_to_keep = input_length
        predicted_start = full_length - logits_to_keep + 1
        predicted_end = predicted_start + logits_to_keep
        predicted_hit = predicted_start <= self.target_absolute_position < predicted_end

        entry = {
            "input_ids": _tensor_copy(input_ids),
            "attention_mask": _tensor_copy(kwargs.get("attention_mask")),
            "position_ids": _tensor_copy(kwargs.get("position_ids")),
            "cache_position": _tensor_copy(kwargs.get("cache_position")),
            "pre_cache_len": pre_cache_len,
            "input_length": input_length,
            "full_length": full_length,
            "requested_logits": logits_to_keep,
            "predicted_hit": predicted_hit,
            "pre_cache": _snapshot_cache(past) if predicted_hit else None,
        }
        self.pending.append(entry)

    def post_hook(self, module, args, kwargs, outputs):
        entry = self.pending.pop()
        logits = outputs.logits
        returned_logits = int(logits.shape[-2])
        predicted_start = entry["full_length"] - returned_logits + 1
        predicted_end = predicted_start + returned_logits
        if predicted_start <= self.target_absolute_position < predicted_end:
            if entry["pre_cache"] is None:
                raise RuntimeError("Diagnostic failed to snapshot the relevant incoming cache")
            offset = self.target_absolute_position - predicted_start
            entry.update(
                {
                    "returned_logits": returned_logits,
                    "predicted_start": predicted_start,
                    "logit_offset": offset,
                    "logits": logits[0, offset].detach().float().cpu().clone(),
                    "post_cache": _snapshot_cache(outputs.past_key_values),
                }
            )
            self.hits.append(entry)


@torch.inference_mode()
def _run_diagnostic_method(name, inputs, assistant=None, decoder=None):
    prompt_length = int(inputs["input_ids"].shape[-1])
    capture = _TargetPredictionCapture(prompt_length + DIAGNOSTIC_GENERATED_INDEX)
    pre_handle = model.register_forward_pre_hook(capture.pre_hook, with_kwargs=True)
    post_handle = model.register_forward_hook(capture.post_hook, with_kwargs=True)

    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = DIAGNOSTIC_MAX_NEW_TOKENS
    config.do_sample = False
    config.temperature = None
    config.top_p = None
    config.top_k = None
    config.num_assistant_tokens = 4

    arguments = {
        **{key: value.clone().to(DEVICE) for key, value in inputs.items()},
        "generation_config": config,
    }
    if assistant is not None:
        arguments["assistant_model"] = assistant

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    try:
        if decoder is None:
            output = model.generate(**arguments)
        else:
            with patched_decoder(decoder):
                output = model.generate(**arguments)
    finally:
        pre_handle.remove()
        post_handle.remove()

    generated = output[0, prompt_length:].detach().cpu().tolist()
    token_history = inputs["input_ids"][0].detach().cpu().tolist() + generated
    target_absolute_position = prompt_length + DIAGNOSTIC_GENERATED_INDEX
    committing_hits = []
    for hit in capture.hits:
        cache_length = hit["pre_cache_len"]
        context_length_in_input = target_absolute_position - cache_length
        input_row = hit["input_ids"][0].tolist()
        context_is_addressable = 0 <= context_length_in_input <= len(input_row)
        hit["context_matches_generated_history"] = (
            context_is_addressable
            and input_row[:context_length_in_input]
            == token_history[cache_length:target_absolute_position]
        )
        hit["selected_token_id"] = int(hit["logits"].argmax())
        hit["matches_committed_token"] = (
            hit["selected_token_id"] == generated[DIAGNOSTIC_GENERATED_INDEX]
        )
        if hit["context_matches_generated_history"] and hit["matches_committed_token"]:
            committing_hits.append(hit)

    if len(committing_hits) != 1:
        raise RuntimeError(
            f"{name}: expected exactly one committing target forward for generated "
            f"index {DIAGNOSTIC_GENERATED_INDEX}; found {len(committing_hits)} among "
            f"{len(capture.hits)} covering forwards"
        )
    return {
        "name": name,
        "generated": generated,
        "hit": committing_hits[0],
        "covering_hits": capture.hits,
    }


def _first_mismatch(reference, actual):
    for index, (expected, observed) in enumerate(itertools.zip_longest(reference, actual)):
        if expected != observed:
            return index
    return None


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


def _print_tensor_state(label, tensor):
    if tensor is None:
        print(f"  {label}: None")
    else:
        print(f"  {label}: shape={tuple(tensor.shape)} values={tensor.tolist()}")


@torch.inference_mode()
def _fresh_prefix_state(token_ids):
    ids = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)
    positions = torch.arange(ids.shape[-1], dtype=torch.long, device=DEVICE)[None, :]
    outputs = model(
        input_ids=ids,
        position_ids=positions,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    return {
        "logits": outputs.logits[0, -1].detach().float().cpu().clone(),
        "cache": _snapshot_cache(outputs.past_key_values),
    }


@torch.inference_mode()
def _fresh_masked_prefix_state(token_ids):
    ids = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)
    positions = torch.arange(ids.shape[-1], dtype=torch.long, device=DEVICE)[None, :]
    mask = torch.ones_like(ids)
    outputs = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=positions,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    return outputs.logits[0, -1].detach().float().cpu().clone()


case0_inputs = tokenizer(CASE0_PROMPT, return_tensors="pt").to(DEVICE)
case0_prompt_ids = case0_inputs["input_ids"][0].detach().cpu().tolist()
case0_prompt_length = len(case0_prompt_ids)

print("\n==== Focused case-0 first-mismatch diagnostic ====")
print("Prompt:", CASE0_PROMPT)
print("Prompt token length:", case0_prompt_length)
print("Target dtype/device:", next(model.parameters()).dtype, next(model.parameters()).device)
print("Assistant dtype/device:", next(assistant_model.parameters()).dtype, next(assistant_model.parameters()).device)
print("Generated token under investigation:", DIAGNOSTIC_GENERATED_INDEX)

runs = [
    _run_diagnostic_method("AR", case0_inputs),
    _run_diagnostic_method("UPSTREAM ASSISTED", case0_inputs, assistant=assistant_model),
    _run_diagnostic_method(
        "BATCH", case0_inputs, assistant=assistant_model, decoder=_batch_assisted_decoding
    ),
    _run_diagnostic_method(
        "PAD FIX", case0_inputs, assistant=assistant_model, decoder=_pad_assisted_decoding
    ),
]
runs_by_name = {run["name"]: run for run in runs}
ar_generated = runs_by_name["AR"]["generated"]

print("\n---- Exact generated IDs and first mismatch against AR ----")
for run in runs:
    generated = run["generated"]
    mismatch = _first_mismatch(ar_generated, generated)
    print(f"{run['name']}: IDs={generated}")
    print(
        f"  first_mismatch={mismatch}; token[{DIAGNOSTIC_GENERATED_INDEX}]="
        f"{generated[DIAGNOSTIC_GENERATED_INDEX]} "
        f"{tokenizer.decode([generated[DIAGNOSTIC_GENERATED_INDEX]], clean_up_tokenization_spaces=False)!r}"
    )
    print(
        "  prefix_before_index_14_matches_AR=",
        generated[:DIAGNOSTIC_GENERATED_INDEX]
        == ar_generated[:DIAGNOSTIC_GENERATED_INDEX],
    )

common_prefix = case0_prompt_ids + ar_generated[:DIAGNOSTIC_GENERATED_INDEX]
fresh = _fresh_prefix_state(common_prefix)
fresh_masked_logits = _fresh_masked_prefix_state(common_prefix)

print("\n---- Target forward covering generated index 14 ----")
for run in runs:
    hit = run["hit"]
    print(f"\n{run['name']}:")
    print(
        f"  covering_forwards={len(run['covering_hits'])}; "
        f"discarded_noncommitting={len(run['covering_hits']) - 1}"
    )
    for covering_index, covering_hit in enumerate(run["covering_hits"]):
        print(
            f"  covering[{covering_index}]: pre_cache_len={covering_hit['pre_cache_len']}, "
            f"predicted_start={covering_hit['predicted_start']}, "
            f"offset={covering_hit['logit_offset']}, "
            f"argmax={covering_hit['selected_token_id']}, "
            f"context_matches={covering_hit['context_matches_generated_history']}, "
            f"matches_committed_token={covering_hit['matches_committed_token']}"
        )
    print(
        "  pre_cache_len={pre_cache_len}, input_length={input_length}, "
        "full_length={full_length}, returned_logits={returned_logits}, "
        "predicted_start_absolute={predicted_start}, logit_offset={logit_offset}".format(
            **hit
        )
    )
    print("  target_input_ids:", hit["input_ids"].tolist())
    _print_tensor_state("attention_mask", hit["attention_mask"])
    _print_tensor_state("position_ids", hit["position_ids"])
    _print_tensor_state("cache_position", hit["cache_position"])
    print("  incoming_cache:", _cache_description(hit["pre_cache"]))
    print("  forward_output_cache_before_crop:", _cache_description(hit["post_cache"]))
    top = _top_tokens(hit["logits"])
    print("  top5:", top)
    print("  top1_top2_margin:", top[0]["logit"] - top[1]["logit"])

print("\n---- Disputed-position target-logit differences ----")
reference_logits = runs_by_name["AR"]["hit"]["logits"]
for run in runs[1:]:
    difference = (run["hit"]["logits"] - reference_logits).abs()
    print(
        f"{run['name']} versus AR: max_abs={float(difference.max()):.9g}, "
        f"mean_abs={float(difference.mean()):.9g}, "
        f"same_argmax={int(run['hit']['logits'].argmax()) == int(reference_logits.argmax())}"
    )

for label, logits in (
    ("FRESH FULL PREFIX, NO MASK", fresh["logits"]),
    ("FRESH FULL PREFIX, ALL-ONES MASK", fresh_masked_logits),
):
    difference = (logits - reference_logits).abs()
    top = _top_tokens(logits)
    print(
        f"{label} versus AR: max_abs={float(difference.max()):.9g}, "
        f"mean_abs={float(difference.mean()):.9g}, same_argmax="
        f"{int(logits.argmax()) == int(reference_logits.argmax())}, "
        f"top5={top}, margin={top[0]['logit'] - top[1]['logit']}"
    )

print("\n---- Incoming target-cache comparisons ----")
fresh_cache_by_length = {}
reference_token_history = case0_prompt_ids + ar_generated[: DIAGNOSTIC_GENERATED_INDEX + 1]
for run in runs:
    length = run["hit"]["pre_cache"]["seq_len"]
    if length not in fresh_cache_by_length:
        if length == 0:
            fresh_cache_by_length[length] = {"seq_len": 0, "layers": []}
        else:
            fresh_cache_by_length[length] = _fresh_prefix_state(
                reference_token_history[:length]
            )["cache"]
    difference = _cache_difference(
        run["hit"]["pre_cache"], fresh_cache_by_length[length]
    )
    print(f"{run['name']} versus fresh prefix of {length} tokens: {difference}")

for left, right in itertools.combinations(runs, 2):
    difference = _cache_difference(left["hit"]["pre_cache"], right["hit"]["pre_cache"])
    print(f"{left['name']} versus {right['name']}: {difference}")

print("\nDiagnostic complete.")
