"""One frozen BS8 batch: unprofiled first-round AR/PAD latency diagnostic.

Executed by the notebook experiment cell after model, tokenizer, and greedy
generation configuration have been initialized. CUDA events are read only
after each complete generate() call; no PyTorch Profiler is enabled.
"""

import copy
import json
import statistics
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList

import bass.pad_assisted_decoding as round_pad_module
from bass.integration import patched_assisted_decoder


ROUND_TIMING_PATH = Path("/kaggle/working/bass_unprofiled_first_round_timing.json")
ROUND_BATCH_SIZE = 8
ROUND_MAX_NEW_TOKENS = 32
ROUND_REPETITIONS = 3
ROUND_METHODS = ("ar", "pad_plain", "pad_probe")


class _FirstTokenEvent(StoppingCriteria):
    def __init__(self):
        self.event = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.event is None:
            self.event = torch.cuda.Event(enable_timing=True)
            self.event.record()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class _FirstRoundEvents:
    """Collect first-round host ranges and CUDA stream spans without synchronizing."""

    def __init__(self):
        self.seen_round = False
        self.active = False
        self.ranges = []
        self.item_wait_ns = []

    def start(self, name):
        if name == "bass.speculative_round":
            if self.seen_round:
                return None
            self.seen_round = True
            self.active = True
        elif not self.active:
            return None
        start_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        handle = {
            "name": name,
            "start_event": start_event,
            "cpu_start_ns": time.perf_counter_ns(),
        }
        self.ranges.append(handle)
        return handle

    def end(self, handle):
        if handle is None:
            return
        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        handle["end_event"] = end_event
        handle["cpu_end_ns"] = time.perf_counter_ns()
        if handle["name"] == "bass.speculative_round":
            self.active = False

    def observe_item(self, elapsed_ns):
        if self.active:
            self.item_wait_ns.append(elapsed_ns)

    def results(self):
        assert self.seen_round and len(self.item_wait_ns) == 1
        phases = {}
        for handle in self.ranges:
            assert "end_event" in handle, handle["name"]
            name = handle["name"]
            assert name not in phases, name
            phases[name] = {
                "host_ms": (handle["cpu_end_ns"] - handle["cpu_start_ns"]) / 1e6,
                "cuda_stream_span_ms": handle["start_event"].elapsed_time(handle["end_event"]),
            }
        assert all(
            name in phases
            for name in (
                "bass.speculative_round",
                "bass.round.assistant_drafting",
                "bass.round.target_verification",
                "bass.round.acceptance",
            )
        )
        return {"phases": phases, "acceptance_item_wait_ms": self.item_wait_ns[0] / 1e6}


frozen = json.loads(Path("experiments/inputs/frozen_timing_inputs.json").read_text())
assert frozen["tokenizer"] == "Qwen/Qwen2.5-1.5B-Instruct"
frozen_tokenizer = AutoTokenizer.from_pretrained(frozen["tokenizer"])
assert frozen_tokenizer.get_vocab() == tokenizer.get_vocab(), "Frozen token IDs differ from target"
assert frozen_tokenizer.chat_template == tokenizer.chat_template, "Frozen chat template differs"
assert frozen_tokenizer.pad_token_id == tokenizer.pad_token_id
del frozen_tokenizer

records = frozen["records"][frozen["dev_count"] :]
assert len(records) >= ROUND_BATCH_SIZE
selected = records[:ROUND_BATCH_SIZE]
round_inputs = tokenizer.pad(
    {"input_ids": [record["similar_ids"] for record in selected]},
    padding=True,
    return_attention_mask=True,
    return_tensors="pt",
).to(DEVICE)
assert round_inputs.attention_mask.sum(dim=-1).min().item() > 0
assert not round_pad_module.PAD_PROFILE_RANGES, "Disable torch.profiler ranges for this experiment"

round_config = copy.deepcopy(target_cfg)
round_config.max_new_tokens = ROUND_MAX_NEW_TOKENS
round_config.num_assistant_tokens = 4
round_config.do_sample = False


def _generated_sequences(output):
    eos = round_config.eos_token_id
    eos_ids = {int(eos)} if isinstance(eos, int) else set(map(int, eos or []))
    sequences = []
    for row in range(ROUND_BATCH_SIZE):
        prompt = round_inputs.input_ids[row][round_inputs.attention_mask[row].bool()].tolist()
        ids = output[row].tolist()
        while ids and ids[0] == tokenizer.pad_token_id:
            ids.pop(0)
        assert ids[: len(prompt)] == prompt, f"row {row}: prompt changed"
        generated = ids[len(prompt) : len(prompt) + ROUND_MAX_NEW_TOKENS]
        for index, token in enumerate(generated):
            if token in eos_ids:
                generated = generated[: index + 1]
                break
        sequences.append(generated)
    return sequences


@torch.inference_mode()
def _measure(method):
    torch.manual_seed(SEED)
    torch.cuda.synchronize(DEVICE)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    first_token = _FirstTokenEvent() if method == "ar" else None
    probe = _FirstRoundEvents() if method == "pad_probe" else None
    kwargs = {
        "input_ids": round_inputs.input_ids,
        "attention_mask": round_inputs.attention_mask,
        "generation_config": round_config,
    }
    if method == "ar":
        kwargs["stopping_criteria"] = StoppingCriteriaList([first_token])
    else:
        kwargs["assistant_model"] = assistant_model

    original_start = round_pad_module._pad_profile_start
    original_end = round_pad_module._pad_profile_end
    original_item_observer = round_pad_module.PAD_ACCEPTANCE_ITEM_OBSERVER
    if probe is not None:
        round_pad_module._pad_profile_start = probe.start
        round_pad_module._pad_profile_end = probe.end
        round_pad_module.PAD_ACCEPTANCE_ITEM_OBSERVER = probe.observe_item
    cpu_start_ns = time.perf_counter_ns()
    start_event.record()
    try:
        if method == "ar":
            output = model.generate(**kwargs)
        else:
            with patched_assisted_decoder(model, round_pad_module._pad_assisted_decoding):
                output = model.generate(**kwargs)
    finally:
        round_pad_module._pad_profile_start = original_start
        round_pad_module._pad_profile_end = original_end
        round_pad_module.PAD_ACCEPTANCE_ITEM_OBSERVER = original_item_observer
    end_event.record()
    torch.cuda.synchronize(DEVICE)
    result = {
        "method": method,
        "e2e_host_seconds": (time.perf_counter_ns() - cpu_start_ns) / 1e9,
        "e2e_cuda_stream_seconds": start_event.elapsed_time(end_event) / 1000,
    }
    if first_token is not None:
        assert first_token.event is not None
        result["first_ar_token_cuda_stream_seconds"] = start_event.elapsed_time(first_token.event) / 1000
    if probe is not None:
        result["first_pad_round"] = probe.results()
    result["generated_token_ids"] = _generated_sequences(output)
    return result


round_results = {
    "protocol": {
        "workload": "similar",
        "batch_size": ROUND_BATCH_SIZE,
        "max_new_tokens": ROUND_MAX_NEW_TOKENS,
        "gamma": 4,
        "warmups_per_method": 1,
        "repetitions": ROUND_REPETITIONS,
        "methods": list(ROUND_METHODS),
        "torch_profiler_enabled": False,
        "cuda_event_note": "CUDA event elapsed time spans a stream interval, including idle gaps; it is not summed kernel execution.",
        "first_round_note": "Only the first PAD speculative round has phase events; later rounds have no phase-event overhead.",
        "ar_comparison_note": "AR first-token latency includes target prefill; PAD first round may commit multiple tokens per request.",
    },
    "environment": {
        "gpu": torch.cuda.get_device_name(DEVICE),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target": TARGET_ID,
        "assistant": ASSISTANT_ID,
        "target_dtype": str(next(model.parameters()).dtype),
        "assistant_dtype": str(next(assistant_model.parameters()).dtype),
        "frozen_sha256": frozen["sha256"],
        "source_ids": [record["source_id"] for record in selected],
    },
    "runs": [],
    "output_checks": [],
}

for method in ROUND_METHODS:
    print(f"UNPROFILED WARMUP START method={method}", flush=True)
    _measure(method)
    print(f"UNPROFILED WARMUP COMPLETE method={method}", flush=True)

for repetition in range(ROUND_REPETITIONS):
    outputs = {}
    # Rotate order so one method is not always measured last.
    methods = ROUND_METHODS[repetition:] + ROUND_METHODS[:repetition]
    for method in methods:
        print(f"UNPROFILED START rep={repetition} method={method}", flush=True)
        measurement = _measure(method)
        outputs[method] = measurement["generated_token_ids"]
        measurement["repetition"] = repetition
        round_results["runs"].append(measurement)
        ROUND_TIMING_PATH.write_text(json.dumps(round_results, indent=2) + "\n")
        line = (
            f"UNPROFILED RESULT rep={repetition} method={method} "
            f"e2e_s={measurement['e2e_host_seconds']:.4f}"
        )
        if method == "ar":
            line += f" first_token_s={measurement['first_ar_token_cuda_stream_seconds']:.4f}"
        if method == "pad_probe":
            first = measurement["first_pad_round"]
            line += (
                f" first_round_host_s={first['phases']['bass.speculative_round']['host_ms'] / 1000:.4f}"
                f" drafting_stream_s={first['phases']['bass.round.assistant_drafting']['cuda_stream_span_ms'] / 1000:.4f}"
                f" verification_stream_s={first['phases']['bass.round.target_verification']['cuda_stream_span_ms'] / 1000:.4f}"
                f" acceptance_host_s={first['phases']['bass.round.acceptance']['host_ms'] / 1000:.4f}"
                f" acceptance_item_wait_s={first['acceptance_item_wait_ms'] / 1000:.4f}"
            )
        print(line, flush=True)
    output_check = {
        "repetition": repetition,
        "pad_plain_equals_pad_probe": outputs["pad_plain"] == outputs["pad_probe"],
        "pad_probe_equals_ar": outputs["pad_probe"] == outputs["ar"],
    }
    round_results["output_checks"].append(output_check)
    ROUND_TIMING_PATH.write_text(json.dumps(round_results, indent=2) + "\n")
    print(
        f"UNPROFILED OUTPUT CHECK rep={repetition} "
        f"pad_plain_equals_pad_probe={output_check['pad_plain_equals_pad_probe']} "
        f"pad_equals_ar={output_check['pad_probe_equals_ar']}",
        flush=True,
    )

round_results["summary"] = {}
for method in ROUND_METHODS:
    method_runs = [run for run in round_results["runs"] if run["method"] == method]
    round_results["summary"][method] = {
        "median_e2e_host_seconds": statistics.median(run["e2e_host_seconds"] for run in method_runs),
    }
    if method == "ar":
        round_results["summary"][method]["median_first_token_cuda_stream_seconds"] = statistics.median(
            run["first_ar_token_cuda_stream_seconds"] for run in method_runs
        )
    if method == "pad_probe":
        for key, phase, field in (
            ("median_first_round_host_seconds", "bass.speculative_round", "host_ms"),
            ("median_drafting_cuda_stream_seconds", "bass.round.assistant_drafting", "cuda_stream_span_ms"),
            ("median_verification_cuda_stream_seconds", "bass.round.target_verification", "cuda_stream_span_ms"),
            ("median_acceptance_host_seconds", "bass.round.acceptance", "host_ms"),
        ):
            round_results["summary"][method][key] = statistics.median(
                run["first_pad_round"]["phases"][phase][field] / 1000
                for run in method_runs
            )
        round_results["summary"][method]["median_acceptance_item_wait_seconds"] = statistics.median(
            run["first_pad_round"]["acceptance_item_wait_ms"] / 1000 for run in method_runs
        )

ROUND_TIMING_PATH.write_text(json.dumps(round_results, indent=2) + "\n")
print("UNPROFILED SUMMARY", json.dumps(round_results["summary"], sort_keys=True), flush=True)
print("UNPROFILED RESULTS", ROUND_TIMING_PATH, flush=True)
