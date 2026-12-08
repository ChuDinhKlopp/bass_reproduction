"""Short greedy preflight for opt-in manual CUDA Graph AR and PAD forwards."""

import copy
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from bass.cuda_graph_forward import get_graph_adapter, reuse_graph_adapters
from bass.integration import patched_assisted_decoder, same_tokenizer_validation
from bass.pad_assisted_decoding import _pad_assisted_decoding


_prompts = [
    "List the first ten prime numbers, separated by commas.",
    "Explain in three sentences how a rainbow forms.",
    "Write a short Python function that computes a factorial.",
    "Describe the water cycle in a numbered list.",
    "Give an example of a palindrome and explain it.",
    "Summarize the benefits of unit tests in software.",
    "Write a short paragraph about the Moon.",
    "Explain the difference between a list and a tuple in Python.",
]
_report = []
_compile_forwards = os.environ.get("BASS_TIMING_COMPILE_FORWARDS", "0") == "1"
_compile_mode = os.environ.get("BASS_TIMING_COMPILE_MODE", "default")
if _compile_forwards and _compile_mode != "default":
    raise ValueError("The combined manual-graph preflight requires torch.compile mode='default'")
_compiled_target = (
    torch.compile(model.model.forward, backend="inductor", mode="default", dynamic=True, fullgraph=False)
    if _compile_forwards else None
)
_compiled_assistant = (
    torch.compile(assistant_model.model.forward, backend="inductor", mode="default", dynamic=True, fullgraph=False)
    if _compile_forwards else None
)
_batch_sizes = (8,) if _compile_forwards else (1, 4, 8)
_eos = target_cfg.eos_token_id
_eos_ids = set() if _eos is None else ({_eos} if isinstance(_eos, int) else set(_eos))


def _logical_rows(output, inputs):
    result = []
    for row in range(output.shape[0]):
        prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].tolist()
        sequence = output[row].tolist()
        while sequence and sequence[0] == tokenizer.pad_token_id:
            sequence.pop(0)
        assert sequence[:len(prompt)] == prompt, (row, "prompt prefix changed")
        generated = sequence[len(prompt):len(prompt) + 32]
        for index, token in enumerate(generated):
            if token in _eos_ids:
                generated = generated[:index + 1]
                break
        result.append(generated)
    return result


def _first_difference(left, right):
    for index in range(max(len(left), len(right))):
        if index >= len(left) or index >= len(right) or left[index] != right[index]:
            return index
    return None


for _batch_size in _batch_sizes:
    _inputs = tokenizer(_prompts[:_batch_size], padding=True, return_tensors="pt").to(DEVICE)
    _capacity = _inputs.input_ids.shape[1] + 32 + 4 + 2
    _allowed = _inputs.input_ids.shape[1] + 32 * 5 + 4 + 2

    for _method in ("ar", "pad"):
        _config = copy.deepcopy(target_cfg)
        _config.max_new_tokens = 32
        _config.do_sample = False
        _config.num_assistant_tokens = 4
        _observations = []

        def _run(graphed):
            _kwargs = dict(
                input_ids=_inputs.input_ids,
                attention_mask=_inputs.attention_mask,
                generation_config=_config,
            )
            if _method == "pad":
                _kwargs["assistant_model"] = assistant_model
            with ExitStack() as stack:
                if _compile_forwards:
                    stack.enter_context(patch.object(model.model, "forward", _compiled_target))
                    if _method == "pad":
                        stack.enter_context(patch.object(assistant_model.model, "forward", _compiled_assistant))
                if _method == "pad":
                    stack.enter_context(patched_assisted_decoder(model, _pad_assisted_decoding))
                    stack.enter_context(same_tokenizer_validation(
                        model, assistant_model, tokenizer, assistant_tokenizer,
                        encoding_equal_at_load=SAME_TOKENIZER_ENCODING_AT_LOAD,
                    ))
                if graphed:
                    stack.enter_context(reuse_graph_adapters({}))
                    _target = get_graph_adapter(
                        model, _batch_size, _capacity, _allowed, DEVICE, "target"
                    )
                    stack.enter_context(_target.patch_forward())
                    if _method == "pad":
                        _assistant = get_graph_adapter(
                            assistant_model, _batch_size, _capacity, _allowed,
                            DEVICE, "assistant"
                        )
                        stack.enter_context(_assistant.patch_forward())
                with torch.inference_mode():
                    _output = model.generate(**_kwargs)
                torch.cuda.synchronize(DEVICE)
            if graphed:
                _observations.append({
                    "target_replays": _target.verifier.replays,
                    "target_captures": _target.verifier.captures,
                    "assistant_replays": _assistant.verifier.replays if _method == "pad" else None,
                    "assistant_captures": _assistant.verifier.captures if _method == "pad" else None,
                })
            return _logical_rows(_output, _inputs)

        torch.manual_seed(SEED)
        _eager = _run(False)
        torch.manual_seed(SEED)
        _graphed = _run(True)
        _mismatches = [
            _first_difference(a, b) for a, b in zip(_eager, _graphed)
        ]
        _item = {
            "mode": "greedy",
            "torch_compile_mode": _compile_mode if _compile_forwards else None,
            "method": _method,
            "batch_size": _batch_size,
            "first_mismatches": _mismatches,
            "output_lengths_eager": [len(row) for row in _eager],
            "output_lengths_graphed": [len(row) for row in _graphed],
            **_observations[0],
        }
        _report.append(_item)
        print("MANUAL CUDA GRAPH CORRECTNESS", json.dumps(_item), flush=True)
        if _batch_size == 8:
            # The production timing setting is sampled. A seeded smoke run
            # catches graph lifetime errors; exact sample paths can differ
            # after small changes to target probabilities.
            _config.do_sample = True
            _config.temperature = 0.2
            _config.top_p = 0.95
            _config.top_k = 0
            torch.manual_seed(SEED)
            _sample_eager = _run(False)
            torch.manual_seed(SEED)
            _sample_graphed = _run(True)
            _sample_item = {
                "mode": "sample",
                "torch_compile_mode": _compile_mode if _compile_forwards else None,
                "method": _method,
                "batch_size": _batch_size,
                "first_mismatches": [
                    _first_difference(a, b)
                    for a, b in zip(_sample_eager, _sample_graphed)
                ],
                "output_lengths_eager": [len(row) for row in _sample_eager],
                "output_lengths_graphed": [len(row) for row in _sample_graphed],
                **_observations[-1],
            }
            _report.append(_sample_item)
            print("MANUAL CUDA GRAPH SAMPLING SMOKE", json.dumps(_sample_item), flush=True)

_path = Path("/kaggle/working/bass_manual_cuda_graph_correctness.json")
_path.write_text(json.dumps(_report, indent=2) + "\n")
assert all(item["target_replays"] > 0 for item in _report), "Target graph was not replayed"
assert all(item["assistant_replays"] > 0 for item in _report if item["method"] == "pad"), "Assistant graph was not replayed"
assert all(
    all(value is None for value in item["first_mismatches"])
    for item in _report if item["mode"] == "greedy"
), _report
