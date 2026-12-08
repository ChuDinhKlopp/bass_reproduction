"""Check PAD with physical target-cache holes against ordinary packed PAD."""

import copy
import json
from pathlib import Path

import torch

import bass.pad_assisted_decoding as pad_module
from bass.integration import patched_assisted_decoder, same_tokenizer_validation


PROMPTS = [
    "Explain why matrix multiplication benefits from a GPU.",
    "A box contains 17 red balls and 9 blue balls. How many balls are there?",
    "Describe the difference between latency and throughput.",
    "Continue the story: When the laboratory door opened, the robot",
]


def _first_mismatch(left, right):
    for row in range(left.shape[0]):
        for index in range(left.shape[1]):
            if int(left[row, index]) != int(right[row, index]):
                return {"row": row, "index": index,
                        "packed_pad_id": int(left[row, index]),
                        "cache_holes_id": int(right[row, index])}
    return None


@torch.inference_mode()
def _generate(
    model, assistant_model, tokenizer, assistant_tokenizer,
    encoding_equal_at_load, prompts, config, *, keep_holes,
):
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
    old_variant = pad_module.PAD_KEEP_TARGET_CACHE_HOLES
    old_flow = pad_module.PAD_FLOW_TRACE
    old_acceptance = pad_module.PAD_ASSISTED_DECODING_TRACE
    old_skip_zero = pad_module.PAD_SKIP_TARGET_CACHE_ZEROING
    rounds = []
    acceptance = []
    physical_holes = 0
    nonzero_holes = 0
    prior_target_mask = None

    def flow(event):
        nonlocal physical_holes, nonzero_holes, prior_target_mask
        if event["stage"] == "target_verification_input" and prior_target_mask is not None:
            observed = event["attention_mask"][:, :prior_target_mask.shape[-1]].bool()
            assert torch.equal(observed, prior_target_mask), "Next target forward lost its physical K/V mask"
        elif event["stage"] == "target_cache_pack_output" and keep_holes:
            valid = event["cached_valid_after_pack"].bool()
            holes = ~valid & valid.long().cummax(dim=-1).values.bool()
            physical_holes += int(holes.sum().item())
            if bool(holes.any().item()):
                layer = event["target_cache"].layers[0]
                nonzero_holes += int((layer.keys.masked_select(holes[:, None, :, None]) != 0).sum().item())
        elif event["stage"] == "generation_state_output":
            target_mask = event["attention_mask"].bool()
            committed_mask = event["committed_attention_mask"].bool()
            assert target_mask.shape == committed_mask.shape
            assert torch.equal(target_mask.sum(-1), committed_mask.sum(-1)), "Target mask lost committed tokens"
            prior_target_mask = target_mask.detach().clone()
            rounds.append({
                "round": int(event["round"]),
                "target_holes": int((~target_mask & target_mask.long().cummax(-1).values.bool()).sum().item()),
            })

    def accept(event):
        acceptance.append((event["raw_n_matches"].tolist(), event["accepted_lengths"].tolist()))

    try:
        pad_module.PAD_KEEP_TARGET_CACHE_HOLES = keep_holes
        pad_module.PAD_SKIP_TARGET_CACHE_ZEROING = False
        pad_module.PAD_FLOW_TRACE = flow
        pad_module.PAD_ASSISTED_DECODING_TRACE = accept
        with patched_assisted_decoder(model, pad_module._pad_assisted_decoding), same_tokenizer_validation(
            model, assistant_model, tokenizer, assistant_tokenizer,
            encoding_equal_at_load=encoding_equal_at_load,
        ):
            result = model.generate(
                **inputs,
                generation_config=copy.deepcopy(config),
                assistant_model=assistant_model,
            )
    finally:
        pad_module.PAD_KEEP_TARGET_CACHE_HOLES = old_variant
        pad_module.PAD_SKIP_TARGET_CACHE_ZEROING = old_skip_zero
        pad_module.PAD_FLOW_TRACE = old_flow
        pad_module.PAD_ASSISTED_DECODING_TRACE = old_acceptance

    output = result.sequences if config.return_dict_in_generate else result
    cache_length = (
        result.past_key_values.get_seq_length()
        if config.return_dict_in_generate and result.past_key_values is not None else None
    )
    if cache_length is not None:
        assert cache_length == output.shape[-1] - 1, "Returned cache width differs from token width"
    return output.detach().cpu(), acceptance, {
        "rounds": rounds,
        "physical_holes": physical_holes,
        "nonzero_hole_values": nonzero_holes,
        "returned_cache_length": cache_length,
    }


def run(model, assistant_model, tokenizer, assistant_tokenizer,
        encoding_equal_at_load, target_cfg, output_path):
    cases = [
        ("single", PROMPTS[:1], 24, False),
        ("mixed_batch", PROMPTS, 32, False),
        ("same_prompt_batch", [PROMPTS[0]] * 4, 32, True),
    ]
    output_path = Path(output_path)
    observations = []
    try:
        for label, prompts, max_new_tokens, return_dict in cases:
            config = copy.deepcopy(target_cfg)
            config.do_sample = False
            config.max_new_tokens = max_new_tokens
            config.num_assistant_tokens = 4
            config.return_dict_in_generate = return_dict
            torch.manual_seed(1234)
            baseline, baseline_acceptance, baseline_info = _generate(
                model, assistant_model, tokenizer, assistant_tokenizer,
                encoding_equal_at_load, prompts, config, keep_holes=False,
            )
            torch.manual_seed(1234)
            variant, variant_acceptance, variant_info = _generate(
                model, assistant_model, tokenizer, assistant_tokenizer,
                encoding_equal_at_load, prompts, config, keep_holes=True,
            )
            observation = {
                "case": label,
                "batch_size": len(prompts),
                "max_new_tokens": max_new_tokens,
                "output_equal": torch.equal(baseline, variant),
                "first_mismatch": _first_mismatch(baseline, variant)
                if baseline.shape == variant.shape else "different physical output shapes",
                "acceptance_equal": baseline_acceptance == variant_acceptance,
                "baseline_rounds": len(baseline_info["rounds"]),
                "variant_rounds": len(variant_info["rounds"]),
                **variant_info,
            }
            observations.append(observation)
            print("PAD TARGET CACHE HOLES", json.dumps(observation), flush=True)
            assert observation["output_equal"], f"{label}: output mismatch {observation['first_mismatch']}"
            assert observation["acceptance_equal"], f"{label}: acceptance decisions differ"
            assert observation["variant_rounds"] >= 2, f"{label}: cache reuse was not exercised"
        assert any(row["physical_holes"] > 0 for row in observations), "No internal target cache holes were exercised"
        assert any(row["nonzero_hole_values"] > 0 for row in observations), "Rejected K/V was not retained"
    except Exception as error:
        output_path.write_text(json.dumps({"status": "fail", "observations": observations,
                                           "error": f"{type(error).__name__}: {error}"}, indent=2) + "\n")
        raise
    result = {"status": "pass", "model": getattr(model.config, "_name_or_path", ""),
              "cases": observations}
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result
