import copy
import hashlib
import importlib.metadata
import json
import os
import shutil
import statistics
from contextlib import contextmanager, nullcontext
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers
from transformers import StoppingCriteria, StoppingCriteriaList

import bass.pad_assisted_decoding as timing_pad_module
import bass.split_assisted_decoding as timing_split_module
from bass.cuda_graph_forward import get_graph_adapter, reuse_graph_adapters
import legacy.batch_shortest_prefix_diagnostic as timing_batch_module


# `main` is the assignment protocol. `optimization` keeps all 18 configurations
# but times one batch once. `trace` profiles configured batch sizes for
# AR/PAD/SPLIT in both workloads. `diagnostic` also includes the legacy BATCH control while
# sampling only selected batch-scaling and padding-sensitive cases.
TIMING_PROFILE = os.environ.get("BASS_TIMING_PROFILE", "main").strip().lower()
if TIMING_PROFILE not in {"main", "optimization", "trace", "diagnostic"}:
    raise ValueError(f"Unknown BASS_TIMING_PROFILE={TIMING_PROFILE!r}")

TIMING_REPETITIONS = int(os.environ.get("BASS_TIMING_REPETITIONS", "3" if TIMING_PROFILE == "main" else "1"))
if TIMING_REPETITIONS < 1:
    raise ValueError("BASS_TIMING_REPETITIONS must be positive")
TIMING_MAX_NEW_TOKENS = (
    int(os.environ.get("BASS_TRACE_MAX_NEW_TOKENS", "16"))
    if TIMING_PROFILE == "trace"
    else int(os.environ.get("BASS_TIMING_MAX_NEW_TOKENS", "128"))
)
if TIMING_MAX_NEW_TOKENS < 1:
    raise ValueError("Timing output length must be positive")
TIMING_GAMMAS = tuple(
    int(value.strip())
    for value in os.environ.get("BASS_TIMING_GAMMAS", "4").split(",")
)
if not TIMING_GAMMAS or len(set(TIMING_GAMMAS)) != len(TIMING_GAMMAS) or min(TIMING_GAMMAS) < 1:
    raise ValueError("BASS_TIMING_GAMMAS must contain distinct positive integers")
TIMING_GAMMA = TIMING_GAMMAS[0]
TIMING_TRACE_BATCH_SIZES = tuple(
    int(value.strip()) for value in os.environ.get(
        "BASS_TRACE_BATCH_SIZES", os.environ.get("BASS_TRACE_BATCH_SIZE", "8")
    ).split(",")
)
if not TIMING_TRACE_BATCH_SIZES or len(set(TIMING_TRACE_BATCH_SIZES)) != len(TIMING_TRACE_BATCH_SIZES):
    raise ValueError("Trace batch sizes must be distinct")
if any(size not in {1, 4, 8, 16} for size in TIMING_TRACE_BATCH_SIZES):
    raise ValueError("Trace batch sizes must be selected from 1, 4, 8, and 16")
TIMING_BATCH_SIZES = (
    TIMING_TRACE_BATCH_SIZES
    if TIMING_PROFILE == "trace"
    else tuple(
        int(value.strip())
        for value in os.environ.get("BASS_TIMING_BATCH_SIZES", "1,4,8").split(",")
    )
)
if not TIMING_BATCH_SIZES or len(set(TIMING_BATCH_SIZES)) != len(TIMING_BATCH_SIZES):
    raise ValueError("Timing batch sizes must be nonempty and distinct")
if any(size not in {1, 2, 4, 8, 12, 16} for size in TIMING_BATCH_SIZES):
    raise ValueError("Timing batch sizes must be selected from 1, 2, 4, 8, 12, and 16")
TIMING_DEFAULT_METHODS = (
    ("ar", "pad", "split")
    if TIMING_PROFILE in {"main", "optimization", "trace"}
    else ("ar", "batch", "pad", "split")
)
TIMING_SPLIT_VARIANTS = {
    "split_fused_ragged": "fused_ragged",
    "split_full_mask_single_stream": "full_mask_single_stream",
    "split_adaptive": "fused_ragged",
}
TIMING_PAD_NO_ZERO = "pad_cache_no_zero_ablation"
TIMING_PAD_HOLES = "pad_target_cache_holes"
TIMING_PAD_PACKED = "pad_cache_packed"
TIMING_ADAPTIVE_METHODS = {"pad_adaptive", "split_adaptive"}
TIMING_METHODS = tuple(
    value.strip()
    for value in os.environ.get("BASS_TIMING_METHODS", ",".join(TIMING_DEFAULT_METHODS)).split(",")
)
if not TIMING_METHODS or len(set(TIMING_METHODS)) != len(TIMING_METHODS):
    raise ValueError("Timing methods must be nonempty and distinct")
if any(method not in (*TIMING_DEFAULT_METHODS, "batch", "pad_adaptive", TIMING_PAD_NO_ZERO, TIMING_PAD_HOLES, TIMING_PAD_PACKED, *TIMING_SPLIT_VARIANTS) for method in TIMING_METHODS):
    raise ValueError("Timing methods must use methods supported by the selected profile")
TIMING_COMPILE_FORWARDS = os.environ.get("BASS_TIMING_COMPILE_FORWARDS", "0") == "1"
TIMING_MANUAL_CUDA_GRAPH = os.environ.get("BASS_TIMING_MANUAL_CUDA_GRAPH", "0") == "1"
if TIMING_MANUAL_CUDA_GRAPH and any(method not in {"ar", "pad"} for method in TIMING_METHODS):
    raise ValueError("Manual CUDA Graph replay is supported for AR and PAD")
TIMING_COMPILE_MODE = os.environ.get("BASS_TIMING_COMPILE_MODE", "default").strip()
if TIMING_COMPILE_MODE not in {"default", "reduce-overhead"}:
    raise ValueError("BASS_TIMING_COMPILE_MODE must be default or reduce-overhead")
if TIMING_COMPILE_FORWARDS and TIMING_MANUAL_CUDA_GRAPH and TIMING_COMPILE_MODE != "default":
    raise ValueError("Manual CUDA Graph replay with torch.compile requires mode='default'")
TIMING_ACCEPTANCE_LOG = os.environ.get("BASS_TIMING_ACCEPTANCE_LOG", "0") == "1"
TIMING_ADAPTIVE_DRAFT_LENGTH = os.environ.get("BASS_TIMING_ADAPTIVE_DRAFT_LENGTH", "0") == "1"
if TIMING_ADAPTIVE_DRAFT_LENGTH and "pad" not in TIMING_METHODS:
    raise ValueError("Adaptive draft length requires PAD in BASS_TIMING_METHODS")
TIMING_TRACE_RECORD_SHAPES = os.environ.get("BASS_TRACE_RECORD_SHAPES", "1") == "1"
if TIMING_COMPILE_FORWARDS and any(method not in {"ar", "pad", TIMING_PAD_NO_ZERO, TIMING_PAD_HOLES, TIMING_PAD_PACKED, "pad_adaptive", "split", *TIMING_SPLIT_VARIANTS} for method in TIMING_METHODS):
    raise ValueError("BASS_TIMING_COMPILE_FORWARDS supports only AR, PAD, and SPLIT")
TIMING_SAMPLING = os.environ.get("BASS_TIMING_SAMPLING", "greedy").strip().lower()
if TIMING_SAMPLING not in {"greedy", "sample"}:
    raise ValueError("BASS_TIMING_SAMPLING must be greedy or sample")
TIMING_TEMPERATURE = float(os.environ.get("BASS_TIMING_TEMPERATURE", "0.2"))
TIMING_TOP_P = float(os.environ.get("BASS_TIMING_TOP_P", "0.95"))
if TIMING_SAMPLING == "sample" and (TIMING_TEMPERATURE <= 0 or not 0 < TIMING_TOP_P <= 1):
    raise ValueError("Sampling requires temperature > 0 and 0 < top_p <= 1")
if TIMING_SAMPLING == "sample" and any(method not in {"ar", "pad"} for method in TIMING_METHODS):
    raise ValueError("This sampled timing run supports AR and PAD only")
TIMING_WORKLOADS = (
    tuple(
        value.strip()
        for value in os.environ.get(
            "BASS_TIMING_WORKLOADS",
            os.environ.get("BASS_TRACE_WORKLOADS", "similar,mixed")
            if TIMING_PROFILE == "trace" else "similar,mixed",
        ).split(",")
    )
)
if not TIMING_WORKLOADS or len(set(TIMING_WORKLOADS)) != len(TIMING_WORKLOADS):
    raise ValueError("Trace workloads must be distinct")
if any(value not in {"similar", "mixed"} for value in TIMING_WORKLOADS):
    raise ValueError("Trace workloads must be selected from similar and mixed")
TIMING_ALL_HUMANEVAL = os.environ.get("BASS_TIMING_ALL_HUMANEVAL", "0") == "1"
if TIMING_ALL_HUMANEVAL and TIMING_PROFILE != "main":
    raise ValueError("BASS_TIMING_ALL_HUMANEVAL requires the main timing profile")
TIMING_HUMANEVAL_INPUT_COUNT = int(os.environ.get("BASS_TIMING_HUMANEVAL_INPUT_COUNT", "164"))
if TIMING_ALL_HUMANEVAL and not 1 <= TIMING_HUMANEVAL_INPUT_COUNT <= 164:
    raise ValueError("BASS_TIMING_HUMANEVAL_INPUT_COUNT must be between 1 and 164")
TIMING_FORCE_LIVE_HUMANEVAL = os.environ.get("BASS_TIMING_FORCE_LIVE_HUMANEVAL", "0") == "1"
if TIMING_FORCE_LIVE_HUMANEVAL and not TIMING_ALL_HUMANEVAL:
    raise ValueError("BASS_TIMING_FORCE_LIVE_HUMANEVAL requires the full HumanEval run")
TIMING_TRACE_INPUT_COUNT = int(os.environ.get("BASS_TRACE_INPUT_COUNT", "0"))
if TIMING_TRACE_INPUT_COUNT and (TIMING_PROFILE != "trace" or TIMING_TRACE_INPUT_COUNT < 1):
    raise ValueError("BASS_TRACE_INPUT_COUNT requires trace profile and a positive count")
TIMING_DEV_INPUTS = 0 if TIMING_ALL_HUMANEVAL or TIMING_TRACE_INPUT_COUNT else 16
TIMING_TEST_INPUTS = (
    TIMING_TRACE_INPUT_COUNT or (
        TIMING_HUMANEVAL_INPUT_COUNT if TIMING_ALL_HUMANEVAL
        else (64 if TIMING_PROFILE == "main" else 8)
    )
)
TIMING_BATCHES_PER_CONFIGURATION = (
    int(os.environ.get("BASS_TRACE_BATCHES_PER_CONFIGURATION", "1"))
    if TIMING_PROFILE == "trace" else
    1 if TIMING_PROFILE == "optimization" else None
)
if TIMING_BATCHES_PER_CONFIGURATION is not None and TIMING_BATCHES_PER_CONFIGURATION < 1:
    raise ValueError("BASS_TRACE_BATCHES_PER_CONFIGURATION must be positive")
TIMING_FROZEN_TEST_INPUTS = TIMING_TRACE_INPUT_COUNT or (164 if TIMING_ALL_HUMANEVAL else 64)
TIMING_TOTAL_INPUTS = TIMING_DEV_INPUTS + TIMING_FROZEN_TEST_INPUTS
TIMING_SIMILAR_LENGTH = 512
TIMING_MIXED_LENGTHS = (128, 256, 640, 1024)
TIMING_SELECTED_PAIRS = (
    {(workload, batch_size) for workload in TIMING_WORKLOADS for batch_size in TIMING_BATCH_SIZES}
    if TIMING_PROFILE in {"main", "optimization", "trace"}
    else {("mixed", 1), ("mixed", 4), ("mixed", 8), ("similar", 8)}
)
TIMING_INPUT_PATH = Path(os.environ.get(
    "BASS_TIMING_INPUT_PATH", "experiments/inputs/frozen_timing_inputs.json"
))
TIMING_DATASET_TAG = os.environ.get("BASS_TIMING_DATASET_TAG", "").strip()
if any(not (character.isalnum() or character == "_") for character in TIMING_DATASET_TAG):
    raise ValueError("BASS_TIMING_DATASET_TAG must contain only letters, digits, or underscores")
if TIMING_ALL_HUMANEVAL and TIMING_DATASET_TAG != "humaneval":
    raise ValueError("BASS_TIMING_ALL_HUMANEVAL requires BASS_TIMING_DATASET_TAG=humaneval")
TIMING_TAG_SUFFIX = f"_{TIMING_DATASET_TAG}" if TIMING_DATASET_TAG else ""
TIMING_COMPILE_SUFFIX = (
    "_compiled_manual_graph" if TIMING_COMPILE_FORWARDS and TIMING_MANUAL_CUDA_GRAPH
    else "_manual_graph" if TIMING_MANUAL_CUDA_GRAPH
    else "_compiled" if TIMING_COMPILE_FORWARDS else ""
)
TIMING_RESULT_SUFFIX = (
    f"_gamma_{'_'.join(map(str, TIMING_GAMMAS))}" if len(TIMING_GAMMAS) > 1 else ""
)
TIMING_RUN_LABEL = os.environ.get("BASS_TIMING_RUN_LABEL", "").strip()
if TIMING_RUN_LABEL and not TIMING_RUN_LABEL.replace("_", "").isalnum():
    raise ValueError("BASS_TIMING_RUN_LABEL must contain only letters, digits, or underscores")
TIMING_RUN_SUFFIX = f"_{TIMING_RUN_LABEL}" if TIMING_RUN_LABEL else ""
TIMING_RESULT_PATH = Path(
    f"/kaggle/working/bass_{TIMING_PROFILE}{TIMING_TAG_SUFFIX}{TIMING_COMPILE_SUFFIX}{TIMING_RESULT_SUFFIX}{TIMING_RUN_SUFFIX}_timing_results.json"
)
RAW_TIMING_PATH = TIMING_RESULT_PATH.with_suffix(".raw_batches.jsonl")
TIMING_TRACE_SUFFIX = "_".join(map(str, TIMING_TRACE_BATCH_SIZES))
TIMING_TRACE_DIR = Path(
    f"/kaggle/working/bass_torch_traces{TIMING_TAG_SUFFIX}_bs{TIMING_TRACE_SUFFIX}{TIMING_RUN_SUFFIX}"
)
TIMING_TRACE_ARCHIVE = TIMING_TRACE_DIR.with_suffix(".zip")

if DEVICE.type != "cuda":
    raise RuntimeError("The final timing experiment requires a CUDA GPU")

try:
    from datasets import load_dataset
except ImportError as error:
    raise RuntimeError("Install the Hugging Face `datasets` package before running timing_benchmark") from error


def _timing_chat_ids(article_ids, article_token_count):
    excerpt = tokenizer.decode(
        article_ids[:article_token_count],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    messages = [
        {
            "role": "user",
            "content": "Summarize the following news article clearly and concisely.\n\n" + excerpt,
        }
    ]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    # Transformers 5.20 returns BatchEncoding here; len(BatchEncoding) is the
    # number of fields, not the model-input token count.
    return encoded["input_ids"] if hasattr(encoded, "keys") else encoded


def _fit_timing_prompt(article_ids, target_length):
    low, high = 0, len(article_ids)
    best = None
    while low <= high:
        middle = (low + high) // 2
        candidate = _timing_chat_ids(article_ids, middle)
        if len(candidate) <= target_length:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    if best is None or len(best) < target_length - 8:
        return None
    return [int(token_id) for token_id in best]


def _timing_payload_hash(payload):
    without_hash = {key: value for key, value in payload.items() if key != "sha256"}
    encoded = json.dumps(without_hash, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _prepare_all_humaneval_inputs():
    from experiments.inputs.prepare_frozen_timing_inputs import _dataset_rows

    print("LIVE HUMANEVAL INPUTS: loading all 164 test tasks", flush=True)
    instruction = "Complete the following Python function. Return only the continuation of its code.\n\n"
    records = []
    while len(records) < TIMING_TOTAL_INPUTS:
        page = _dataset_rows(
            "openai/openai_humaneval", "openai_humaneval", "test",
            len(records), min(100, TIMING_TOTAL_INPUTS - len(records)),
        )
        if not page:
            raise RuntimeError(f"HumanEval ended after {len(records)} of 164 rows")
        for item in page:
            source = item["row"]
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction + source["prompt"]}],
                tokenize=True, add_generation_prompt=True,
            )
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            ids = [int(token_id) for token_id in ids]
            records.append({
                "source_id": str(source["task_id"]),
                "similar_ids": ids,
                "mixed_ids": ids,
                "similar_length": len(ids),
                "mixed_length": len(ids),
                "mixed_target": len(ids),
            })
        print(f"Prepared HumanEval inputs: {len(records)}/{TIMING_TOTAL_INPUTS}", flush=True)
    if len(records) != TIMING_TOTAL_INPUTS or len({r["source_id"] for r in records}) != TIMING_TOTAL_INPUTS:
        raise RuntimeError("HumanEval input rows must contain 164 distinct task IDs")

    previous_path = Path("experiments/inputs/frozen_humaneval_inputs.json")
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())["records"]
        for old, new in zip(previous, records):
            if old["source_id"] != new["source_id"] or old["similar_ids"] != new["similar_ids"]:
                raise RuntimeError(f"HumanEval prompt/token mismatch at {old['source_id']}")

    payload = {
        "dataset": "openai/openai_humaneval/openai_humaneval test streaming",
        "selection": "all 164 test rows in dataset order; complete function prompts",
        "tokenizer": TARGET_ID,
        "dev_count": 0,
        "test_count": TIMING_TOTAL_INPUTS,
        "records": records,
    }
    payload["sha256"] = _timing_payload_hash(payload)
    expected_hash = os.environ.get("BASS_TIMING_EXPECTED_INPUT_SHA256")
    if expected_hash and payload["sha256"] != expected_hash:
        raise RuntimeError("Live HumanEval inputs differ from the expected 164-task artifact")
    TIMING_INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TIMING_INPUT_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    print("Saved all HumanEval inputs:", TIMING_INPUT_PATH, flush=True)
    return payload


def _prepare_frozen_timing_inputs():
    if TIMING_FORCE_LIVE_HUMANEVAL:
        return _prepare_all_humaneval_inputs()
    if TIMING_DATASET_TAG and not TIMING_INPUT_PATH.exists() and not TIMING_ALL_HUMANEVAL:
        raise FileNotFoundError(f"Required frozen {TIMING_DATASET_TAG} inputs: {TIMING_INPUT_PATH}")
    if TIMING_INPUT_PATH.exists():
        payload = json.loads(TIMING_INPUT_PATH.read_text())
        if TIMING_DATASET_TAG and TIMING_DATASET_TAG not in payload.get("dataset", "").lower():
            raise RuntimeError(
                f"Frozen input dataset {payload.get('dataset')!r} does not match "
                f"{TIMING_DATASET_TAG!r}"
            )
        if payload.get("sha256") != _timing_payload_hash(payload):
            raise RuntimeError("Frozen timing-input hash mismatch")
        if payload.get("tokenizer") != TARGET_ID:
            from transformers import AutoTokenizer

            frozen_tokenizer = AutoTokenizer.from_pretrained(payload["tokenizer"])
            if (frozen_tokenizer.get_vocab() != tokenizer.get_vocab()
                    or frozen_tokenizer.chat_template != tokenizer.chat_template
                    or frozen_tokenizer.pad_token_id != tokenizer.pad_token_id):
                raise RuntimeError("Frozen timing-input tokenizer mismatch")
        if payload.get("dev_count") != TIMING_DEV_INPUTS:
            raise RuntimeError("Frozen timing-input development split mismatch")
        if payload.get("test_count") != TIMING_FROZEN_TEST_INPUTS:
            raise RuntimeError("Frozen timing-input test split mismatch")
        if len(payload.get("records", [])) != TIMING_TOTAL_INPUTS:
            raise RuntimeError("Frozen timing-input record count mismatch")
        print("Reusing frozen timing inputs:", TIMING_INPUT_PATH, flush=True)
        return payload

    if TIMING_ALL_HUMANEVAL:
        return _prepare_all_humaneval_inputs()

    stream = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train", streaming=True)
    records = []
    for source in stream:
        index = len(records)
        mixed_target = TIMING_MIXED_LENGTHS[index % len(TIMING_MIXED_LENGTHS)]
        article_ids = tokenizer.encode(source["article"], add_special_tokens=False)
        similar_ids = _fit_timing_prompt(article_ids, TIMING_SIMILAR_LENGTH)
        mixed_ids = _fit_timing_prompt(article_ids, mixed_target)
        if similar_ids is None or mixed_ids is None:
            continue
        records.append(
            {
                "source_id": str(source.get("id", index)),
                "similar_ids": similar_ids,
                "mixed_ids": mixed_ids,
                "similar_length": len(similar_ids),
                "mixed_length": len(mixed_ids),
                "mixed_target": mixed_target,
            }
        )
        if len(records) % 4 == 0 or len(records) == TIMING_TOTAL_INPUTS:
            print(
                f"Prepared timing inputs: {len(records)}/{TIMING_TOTAL_INPUTS}",
                flush=True,
            )
        if len(records) == TIMING_TOTAL_INPUTS:
            break
    if len(records) != TIMING_TOTAL_INPUTS:
        raise RuntimeError(f"Only prepared {len(records)} of {TIMING_TOTAL_INPUTS} required inputs")

    payload = {
        "dataset": "abisee/cnn_dailymail/3.0.0 train streaming",
        "selection": "first deterministic stream rows satisfying both requested token lengths",
        "tokenizer": TARGET_ID,
        "dev_count": TIMING_DEV_INPUTS,
        "test_count": TIMING_FROZEN_TEST_INPUTS,
        "records": records,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    TIMING_INPUT_PATH.write_text(json.dumps(payload, indent=2))
    return payload


timing_inputs = _prepare_frozen_timing_inputs()
timing_test_records = timing_inputs["records"][
    TIMING_DEV_INPUTS : TIMING_DEV_INPUTS + TIMING_TEST_INPUTS
]
assert len(timing_test_records) == TIMING_TEST_INPUTS
TIMING_GRAPH_PROMPT_MAX = max(
    len(record[f"{workload}_ids"])
    for record in timing_test_records
    for workload in TIMING_WORKLOADS
)
print("Frozen timing inputs:", TIMING_INPUT_PATH)
print("Input SHA256:", timing_inputs["sha256"])
print(
    "Similar input lengths:",
    min(record["similar_length"] for record in timing_test_records),
    max(record["similar_length"] for record in timing_test_records),
)
print("Mixed input lengths (first batch of four):", [r["mixed_length"] for r in timing_test_records[:4]])


def _timing_batches(workload, batch_size):
    key = f"{workload}_ids"
    ids = [record[key] for record in timing_test_records]
    if TIMING_ALL_HUMANEVAL and TIMING_TEST_INPUTS != 164 and len(ids) % batch_size:
        raise ValueError("Selected HumanEval task count must form complete timing batches")
    if not TIMING_ALL_HUMANEVAL:
        assert len(ids) % batch_size == 0
    batches = [ids[start : start + batch_size] for start in range(0, len(ids), batch_size)]
    if TIMING_BATCHES_PER_CONFIGURATION is not None:
        batches = batches[:TIMING_BATCHES_PER_CONFIGURATION]
    return batches


def _collate_timing_batch(rows):
    encoded = tokenizer.pad(
        {"input_ids": rows},
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    return encoded.to(DEVICE)


def _timing_eos_ids():
    value = target_cfg.eos_token_id
    if value is None:
        return set()
    return {int(value)} if isinstance(value, int) else {int(token_id) for token_id in value}


def _extract_timing_outputs(output, inputs):
    eos_ids = _timing_eos_ids()
    results = []
    for row in range(output.shape[0]):
        prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()].detach().cpu().tolist()
        tokens = output[row].detach().cpu().tolist()
        while tokens and tokens[0] == tokenizer.pad_token_id:
            tokens.pop(0)
        if tokens[: len(prompt)] != prompt:
            raise RuntimeError(f"Timing row {row}: returned prompt differs from input")
        generated = tokens[len(prompt) : len(prompt) + TIMING_MAX_NEW_TOKENS]
        for index, token_id in enumerate(generated):
            if token_id in eos_ids:
                generated = generated[: index + 1]
                break
        results.append(generated)
    return results


def _save_humaneval_completions(method, workload, batch_size, gamma, repetition, generated):
    """Persist one raw decoded continuation per task outside the timed batch calls."""
    if len(generated) != TIMING_TEST_INPUTS or len(timing_test_records) != TIMING_TEST_INPUTS:
        raise RuntimeError(f"HumanEval scoring requires {TIMING_TEST_INPUTS} generated task continuations")
    if len({row["source_id"] for row in timing_test_records}) != TIMING_TEST_INPUTS:
        raise RuntimeError("HumanEval task IDs must be unique")
    gamma_label = "none" if gamma is None else str(gamma)
    path = TIMING_RESULT_PATH.parent / (
        f"bass_humaneval_{method}_{workload}_bs{batch_size}_g{gamma_label}_rep{repetition}{TIMING_RUN_SUFFIX}.jsonl"
    )
    with path.open("w", encoding="utf-8") as handle:
        for record, token_ids in zip(timing_test_records, generated, strict=True):
            completion = tokenizer.decode(
                token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            handle.write(json.dumps({
                "task_id": record["source_id"],
                "completion": completion,
                "generated_token_ids": token_ids,
            }, ensure_ascii=False) + "\n")
    return str(path)


class _ARStepEvents(StoppingCriteria):
    """Record one asynchronous event per AR token without synchronizing."""

    def __init__(self):
        self.events = []

    def __call__(self, input_ids, scores, **kwargs):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append(event)
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class _AssistedCompletionEvents:
    """Record asynchronous completion state at each PAD/SPLIT round."""

    def __init__(self, collect_round_details=False):
        self.events = []
        self.unfinished = []
        self.first_round_counts = None
        self.collect_round_details = collect_round_details
        self.round_active = []
        self.accepted_lengths = []
        self.accepted_draft_tokens = []
        self.proposed_draft_tokens = []
        self.adaptive_updates = []

    def __call__(self, record):
        if record["stage"] == "adaptive_draft_update":
            self.adaptive_updates.append({
                "round": int(record["round"]),
                "gamma_before": int(record["gamma_before"]),
                "gamma_after": int(record["gamma_after"]),
                "state_before": int(record["state_before"]),
                "state_after": int(record["state_after"]),
                "accepted_draft_counts": record["accepted_draft_counts"].detach().clone(),
                "active_mask": record["active_mask"].detach().clone(),
            })
            return
        if self.collect_round_details and record["stage"] == "round_start":
            self.round_active.append(record["unfinished_sequences"].detach().bool().clone())
            return
        if self.collect_round_details and record["stage"] == "per_row_acceptance":
            accepted_lengths = record["accepted_lengths"].detach().clone()
            raw_n_matches = record["raw_n_matches"].detach().clone()
            active = accepted_lengths > 0
            self.accepted_lengths.append(accepted_lengths)
            self.accepted_draft_tokens.append(torch.minimum(raw_n_matches, accepted_lengths))
            self.proposed_draft_tokens.append(
                active.long() * int(record["candidate_length"])
            )
            return
        if record["stage"] != "stopping_output":
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append(event)
        self.unfinished.append(record["unfinished_sequences"].detach().clone())
        if self.first_round_counts is None:
            # generated_counts is replaced, not modified in-place, each round.
            # Read it only after the batch's final CUDA synchronization.
            self.first_round_counts = record["generated_counts"].detach()


def _batch_per_token_latency(completion_seconds, generated):
    """Per-request PTL; First/Last select by completion time, not by PTL."""
    counts = [len(tokens) for tokens in generated]
    if not counts or len(counts) != len(completion_seconds) or any(n < 1 for n in counts):
        raise ValueError("Per-token latency requires one nonempty output and timer per request")
    per_request = [1000.0 * seconds / n for seconds, n in zip(completion_seconds, counts, strict=True)]
    first = min(range(len(counts)), key=lambda row: (completion_seconds[row], row))
    last = max(range(len(counts)), key=lambda row: (completion_seconds[row], row))
    return {
        "completion_seconds": completion_seconds,
        "generated_tokens": counts,
        "per_request_ms_per_token": per_request,
        "first_finished_row": first,
        "last_finished_row": last,
        "first_finished_ms_per_token": per_request[first],
        "last_finished_ms_per_token": per_request[last],
        "all_sequences_ms_per_token": statistics.mean(per_request),
    }


def _acceptance_summary(rounds):
    """Summarize active request-rounds after the timed CUDA synchronization."""
    if not (len(rounds.round_active) == len(rounds.accepted_lengths)
            == len(rounds.accepted_draft_tokens) == len(rounds.proposed_draft_tokens)):
        raise RuntimeError("Incomplete PAD/SPLIT acceptance records")
    active = torch.stack(rounds.round_active).cpu().bool()
    accepted = torch.stack(rounds.accepted_draft_tokens).cpu()
    proposed = torch.stack(rounds.proposed_draft_tokens).cpu()
    committed = torch.stack(rounds.accepted_lengths).cpu()
    result = {}
    for name, indices in (("e2e", slice(None)), ("first", slice(0, 1)),
                          ("later", slice(1, None))):
        selected_active = active[indices]
        lengths = accepted[indices][selected_active].tolist()
        result[name] = {
            "rounds": int(selected_active.shape[0]),
            "request_rounds": len(lengths),
            "accepted_draft_tokens": sum(lengths),
            "proposed_draft_tokens": int(proposed[indices][selected_active].sum()),
            "committed_tokens": int(committed[indices][selected_active].sum()),
            "accepted_draft_length_histogram": {
                str(length): lengths.count(length) for length in sorted(set(lengths))
            },
        }
    return result


def _merge_acceptance_summaries(summaries):
    result = {}
    for phase in ("e2e", "first", "later"):
        totals = {key: sum(summary[phase][key] for summary in summaries)
                  for key in ("rounds", "request_rounds", "accepted_draft_tokens",
                              "proposed_draft_tokens", "committed_tokens")}
        histogram = {}
        for summary in summaries:
            for length, count in summary[phase]["accepted_draft_length_histogram"].items():
                histogram[length] = histogram.get(length, 0) + count
        totals["accepted_draft_length_histogram"] = dict(sorted(histogram.items(), key=lambda item: int(item[0])))
        count = totals["request_rounds"]
        proposed = totals["proposed_draft_tokens"]
        totals["mean_accepted_draft_length"] = totals["accepted_draft_tokens"] / count if count else None
        totals["draft_acceptance_rate"] = totals["accepted_draft_tokens"] / proposed if proposed else None
        totals["mean_committed_tokens_per_request_round"] = totals["committed_tokens"] / count if count else None
        result[phase] = totals
    for key in ("rounds", "request_rounds", "accepted_draft_tokens",
                "proposed_draft_tokens", "committed_tokens"):
        if result["e2e"][key] != result["first"][key] + result["later"][key]:
            raise RuntimeError(f"Acceptance phase totals disagree for {key}")
    return result


class _BatchAcceptanceEvents:
    """Trace-only per-row acceptance snapshots for shortest-prefix BATCH."""

    def __init__(self):
        self.records = []

    def __call__(self, record):
        if record["stage"] == "batch_round_acceptance":
            self.records.append(record)


def _timing_config():
    config = copy.deepcopy(target_cfg)
    config.max_new_tokens = TIMING_MAX_NEW_TOKENS
    config.do_sample = TIMING_SAMPLING == "sample"
    if config.do_sample:
        config.temperature = TIMING_TEMPERATURE
        config.top_p = TIMING_TOP_P
        config.top_k = 0
    config.num_assistant_tokens = TIMING_GAMMA
    return config


def _same_tokenizer_validation_context(method):
    """Keep HF's validation when Qwen embedding padding differs from its tokenizer.

    Transformers 5.20.2 uses model config vocab_size as a tokenizer identity
    check. Qwen2.5-7B and 0.5B have the same tokenizer but different padded
    embedding capacities. Give only the validator a config proxy; generation
    and both real model configs keep their original values.
    """
    if method == "ar":
        return nullcontext()
    target_size = model.config.get_text_config().vocab_size
    assistant_size = assistant_model.config.get_text_config().vocab_size
    if target_size == assistant_size:
        return nullcontext()
    vocab_equal = tokenizer.get_vocab() == assistant_tokenizer.get_vocab()
    specials_equal = tokenizer.special_tokens_map == assistant_tokenizer.special_tokens_map
    chat_equal = tokenizer.chat_template == assistant_tokenizer.chat_template
    if not (SAME_TOKENIZER_ENCODING_AT_LOAD and vocab_equal and specials_equal and chat_equal):
        raise ValueError(
            "PAD/SPLIT require identical target and assistant tokenizers: "
            f"initial_encoding={SAME_TOKENIZER_ENCODING_AT_LOAD}, vocabulary={vocab_equal}, "
            f"special_tokens={specials_equal}, chat_template={chat_equal}"
        )
    assistant_config_for_validation = copy.deepcopy(assistant_model.config)
    assistant_config_for_validation.get_text_config().vocab_size = target_size
    validation_assistant = SimpleNamespace(config=assistant_config_for_validation)
    original_validator = model._validate_generation_mode

    def validate(generation_mode, generation_config, generation_mode_kwargs):
        if generation_mode_kwargs.get("assistant_model") is assistant_model:
            generation_mode_kwargs = {
                **generation_mode_kwargs,
                "assistant_model": validation_assistant,
            }
        return original_validator(generation_mode, generation_config, generation_mode_kwargs)

    return patch.object(model, "_validate_generation_mode", validate)


_compiled_forwards = None
_manual_graph_pool = {}


@contextmanager
def _torch_compile_forwards():
    """Compile HF transformer bodies; keep generation control and DynamicCache eager."""
    global _compiled_forwards
    if _compiled_forwards is None:
        _compiled_forwards = (
            torch.compile(model.model.forward, backend="inductor", mode=TIMING_COMPILE_MODE, dynamic=True, fullgraph=False),
            torch.compile(assistant_model.model.forward, backend="inductor", mode=TIMING_COMPILE_MODE, dynamic=True, fullgraph=False),
        )
    with patch.object(model.model, "forward", _compiled_forwards[0]), patch.object(
        assistant_model.model, "forward", _compiled_forwards[1]
    ):
        yield


@contextmanager
def _manual_cuda_graph_forwards(method, inputs):
    """Replay short HF forwards, including compiled forwards when enabled."""
    from contextlib import ExitStack

    batch_size = inputs.input_ids.shape[0]
    initial_capacity = TIMING_GRAPH_PROMPT_MAX + TIMING_MAX_NEW_TOKENS + max(TIMING_GAMMAS) + 2
    max_allowed = (
        TIMING_GRAPH_PROMPT_MAX + TIMING_MAX_NEW_TOKENS * (max(TIMING_GAMMAS) + 1)
        + max(TIMING_GAMMAS) + 2
    )
    with reuse_graph_adapters(_manual_graph_pool), ExitStack() as stack:
        target = get_graph_adapter(
            model, batch_size, initial_capacity, max_allowed, DEVICE, "target"
        )
        stack.enter_context(target.patch_forward())
        if method == "pad":
            assistant = get_graph_adapter(
                assistant_model, batch_size, initial_capacity, max_allowed, DEVICE, "assistant"
            )
            stack.enter_context(assistant.patch_forward())
        yield


_AR_TRACE_ORIGINAL_FORWARD = model.forward
_AR_TRACE_FORWARD_COUNT = 0


def _traced_ar_forward(*args, **kwargs):
    global _AR_TRACE_FORWARD_COUNT
    phase = (
        "bass.ar.prefill_and_first_token"
        if _AR_TRACE_FORWARD_COUNT == 0
        else "bass.ar.decode_forward"
    )
    _AR_TRACE_FORWARD_COUNT += 1
    with torch.profiler.record_function(phase):
        return _AR_TRACE_ORIGINAL_FORWARD(*args, **kwargs)


@torch.inference_mode()
def _time_one_batch(method, row_ids, profile_ar_forwards=False):
    inputs = _collate_timing_batch(row_ids)
    config = _timing_config()
    config.bass_adaptive_draft_length = (
        method in TIMING_ADAPTIVE_METHODS
        or method == "pad" and TIMING_ADAPTIVE_DRAFT_LENGTH
    )
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ar_steps = _ARStepEvents() if method == "ar" else None
    assisted_steps = (
        _AssistedCompletionEvents(collect_round_details=TIMING_PROFILE == "trace" or TIMING_ACCEPTANCE_LOG)
        if method in {"pad", TIMING_PAD_NO_ZERO, TIMING_PAD_HOLES, TIMING_PAD_PACKED, "pad_adaptive", "split", *TIMING_SPLIT_VARIANTS}
        else None
    )
    batch_steps = _BatchAcceptanceEvents() if TIMING_PROFILE == "trace" and method == "batch" else None
    old_flow = timing_pad_module.PAD_FLOW_TRACE
    old_skip_target_cache_zeroing = timing_pad_module.PAD_SKIP_TARGET_CACHE_ZEROING
    old_keep_target_cache_holes = timing_pad_module.PAD_KEEP_TARGET_CACHE_HOLES
    old_pad_profile_ranges = timing_pad_module.PAD_PROFILE_RANGES
    old_split_profile_ranges = timing_split_module.SPLIT_PROFILE_RANGES
    old_batch_trace = timing_batch_module.BATCH_ASSISTED_DECODING_TRACE
    old_batch_profile_ranges = timing_batch_module.BATCH_PROFILE_RANGES
    old_assistant_gamma = assistant_model.generation_config.num_assistant_tokens

    generation_kwargs = {
        "input_ids": inputs.input_ids,
        "attention_mask": inputs.attention_mask,
        "generation_config": config,
    }
    if method == "ar":
        generation_kwargs["stopping_criteria"] = StoppingCriteriaList([ar_steps])
        context = None
    elif method in {"batch", "pad", TIMING_PAD_NO_ZERO, TIMING_PAD_HOLES, TIMING_PAD_PACKED, "pad_adaptive", "split", *TIMING_SPLIT_VARIANTS}:
        assistant_model.generation_config.num_assistant_tokens = TIMING_GAMMA
        timing_pad_module.PAD_SKIP_TARGET_CACHE_ZEROING = method == TIMING_PAD_NO_ZERO
        # Ordinary PAD, its explicit holes alias, and SPLIT share the physical
        # target-cache mask. Packed variants remain available for comparisons.
        timing_pad_module.PAD_KEEP_TARGET_CACHE_HOLES = method not in {
            TIMING_PAD_PACKED, TIMING_PAD_NO_ZERO,
        }
        generation_kwargs["assistant_model"] = assistant_model
        decoder = {
            "batch": _batch_assisted_decoding,
            "pad": _pad_assisted_decoding,
            TIMING_PAD_NO_ZERO: _pad_assisted_decoding,
            TIMING_PAD_HOLES: _pad_assisted_decoding,
            TIMING_PAD_PACKED: _pad_assisted_decoding,
            "pad_adaptive": _pad_assisted_decoding,
            "split": _split_assisted_decoding,
            **{name: _split_assisted_decoding for name in TIMING_SPLIT_VARIANTS},
        }[method]
        context = patched_decoder(decoder)
        if method == "batch" and batch_steps is not None:
            timing_batch_module.BATCH_ASSISTED_DECODING_TRACE = batch_steps
            timing_batch_module.BATCH_PROFILE_RANGES = True
        if assisted_steps is not None:
            timing_pad_module.PAD_FLOW_TRACE = assisted_steps
            timing_pad_module.PAD_PROFILE_RANGES = TIMING_PROFILE == "trace"
            timing_split_module.SPLIT_PROFILE_RANGES = (
                TIMING_PROFILE == "trace" and method in {"split", *TIMING_SPLIT_VARIANTS}
            )
    else:
        raise ValueError(f"Unknown timing method {method!r}")

    forward_context = nullcontext()
    compile_context = (
        _torch_compile_forwards()
        if TIMING_COMPILE_FORWARDS and method in {"ar", "pad", TIMING_PAD_NO_ZERO, TIMING_PAD_HOLES, TIMING_PAD_PACKED, "pad_adaptive", "split", *TIMING_SPLIT_VARIANTS}
        else nullcontext()
    )
    graph_context = (
        _manual_cuda_graph_forwards(method, inputs)
        if TIMING_MANUAL_CUDA_GRAPH else nullcontext()
    )
    validation_context = _same_tokenizer_validation_context(method)
    variant_context = (
        timing_split_module.split_attention_ablation(TIMING_SPLIT_VARIANTS[method])
        if method in TIMING_SPLIT_VARIANTS else nullcontext()
    )
    if profile_ar_forwards:
        if method != "ar" or TIMING_PROFILE != "trace":
            raise ValueError("AR forward ranges require an AR trace run")
        global _AR_TRACE_FORWARD_COUNT
        _AR_TRACE_FORWARD_COUNT = 0
        forward_context = patch.object(model, "forward", _traced_ar_forward)

    torch.cuda.synchronize()
    graph_replays_before = sum(adapter.verifier.replays for adapter in _manual_graph_pool.values())
    graph_captures_before = sum(adapter.verifier.captures for adapter in _manual_graph_pool.values())
    start.record()
    try:
        with forward_context, validation_context, compile_context, graph_context, variant_context:
            if context is None:
                output = model.generate(**generation_kwargs)
            else:
                with context:
                    output = model.generate(**generation_kwargs)
    finally:
        assistant_model.generation_config.num_assistant_tokens = old_assistant_gamma
        timing_pad_module.PAD_FLOW_TRACE = old_flow
        timing_pad_module.PAD_SKIP_TARGET_CACHE_ZEROING = old_skip_target_cache_zeroing
        timing_pad_module.PAD_KEEP_TARGET_CACHE_HOLES = old_keep_target_cache_holes
        timing_pad_module.PAD_PROFILE_RANGES = old_pad_profile_ranges
        timing_split_module.SPLIT_PROFILE_RANGES = old_split_profile_ranges
        timing_batch_module.BATCH_ASSISTED_DECODING_TRACE = old_batch_trace
        timing_batch_module.BATCH_PROFILE_RANGES = old_batch_profile_ranges
    end.record()
    torch.cuda.synchronize()
    adaptive_updates = (
        [{**event,
          "accepted_draft_counts": event["accepted_draft_counts"].cpu().tolist(),
          "active_mask": event["active_mask"].cpu().tolist()}
         for event in assisted_steps.adaptive_updates]
        if assisted_steps is not None else []
    )
    manual_graph_replays = (
        sum(adapter.verifier.replays for adapter in _manual_graph_pool.values()) - graph_replays_before
        if TIMING_MANUAL_CUDA_GRAPH else None
    )
    manual_graph_captures = (
        sum(adapter.verifier.captures for adapter in _manual_graph_pool.values()) - graph_captures_before
        if TIMING_MANUAL_CUDA_GRAPH else None
    )
    if TIMING_MANUAL_CUDA_GRAPH and manual_graph_replays == 0:
        raise RuntimeError(f"Manual CUDA Graph did not replay for {method}")

    elapsed_seconds = start.elapsed_time(end) / 1000.0
    generated = _extract_timing_outputs(output, inputs)
    prompt_tokens = int(inputs.attention_mask.sum().item())
    if method == "ar":
        first_output_event = ar_steps.events[0]
        first_step_output_tokens = len(generated)
    elif method in {"pad", TIMING_PAD_NO_ZERO, TIMING_PAD_HOLES, TIMING_PAD_PACKED, "pad_adaptive", "split", *TIMING_SPLIT_VARIANTS}:
        first_output_event = assisted_steps.events[0]
        first_counts = assisted_steps.first_round_counts.cpu().tolist()
        assert len(first_counts) == len(generated)
        assert all(1 <= count <= len(tokens) for count, tokens in zip(first_counts, generated))
        first_step_output_tokens = sum(first_counts)
    else:
        # The legacy BATCH diagnostic does not record its first commit event.
        first_output_event = None
        first_step_output_tokens = None
    initial_phase_seconds = (
        start.elapsed_time(first_output_event) / 1000.0
        if first_output_event is not None else None
    )
    decode_phase_seconds = (
        first_output_event.elapsed_time(end) / 1000.0
        if first_output_event is not None else None
    )
    decode_tokens = (
        sum(len(tokens) for tokens in generated) - first_step_output_tokens
        if first_step_output_tokens is not None else None
    )
    completion_seconds = []
    ar_step_gap = None
    if method == "ar":
        for tokens in generated:
            assert tokens and len(tokens) <= len(ar_steps.events)
            completion_seconds.append(start.elapsed_time(ar_steps.events[len(tokens) - 1]) / 1000.0)
        if elapsed_seconds > 30.0:
            # The events already exist. Inspect them only after synchronization,
            # so diagnosing an outlier adds no work inside its timed interval.
            event_seconds = [0.0] + [
                start.elapsed_time(event) / 1000.0 for event in ar_steps.events
            ] + [elapsed_seconds]
            gaps = [right - left for left, right in zip(event_seconds, event_seconds[1:])]
            largest_gap_after_step = max(range(len(gaps)), key=gaps.__getitem__)
            ar_step_gap = {
                "largest_gap_seconds": gaps[largest_gap_after_step],
                "after_step": largest_gap_after_step,
                "recorded_steps": len(ar_steps.events),
            }
    elif method == "batch":
        # BATCH advances the whole batch together, so its request completion
        # time is the synchronized batch completion time.
        completion_seconds = [elapsed_seconds] * len(generated)
    else:
        unfinished = torch.stack(assisted_steps.unfinished).cpu()
        for row in range(len(generated)):
            finished_rounds = (~unfinished[:, row].bool()).nonzero().flatten()
            assert finished_rounds.numel() > 0
            finish_round = int(finished_rounds[0])
            completion_seconds.append(start.elapsed_time(assisted_steps.events[finish_round]) / 1000.0)

    request_step_metrics = []
    target_forward_calls = None
    if TIMING_PROFILE == "trace" and method == "ar":
        target_forward_calls = len(ar_steps.events)
        request_step_metrics = [
            {
                "request": row,
                "generated_tokens": len(tokens),
                "logical_target_steps": len(tokens),
                "tokens_per_target_step": 1.0,
                "target_step_reduction_vs_ar": 0.0,
                "accepted_draft_tokens": None,
                "proposed_draft_tokens": None,
                "draft_acceptance_rate": None,
                "advancement_per_step": [1] * len(tokens),
            }
            for row, tokens in enumerate(generated)
        ]
    elif TIMING_PROFILE == "trace" and method in {"batch", "pad", TIMING_PAD_NO_ZERO, TIMING_PAD_HOLES, TIMING_PAD_PACKED, "pad_adaptive", "split", *TIMING_SPLIT_VARIANTS}:
        if method == "batch":
            if not batch_steps.records:
                raise RuntimeError("Missing BATCH acceptance records in trace profile")
            active = torch.stack([record["active"] for record in batch_steps.records]).cpu()
            accepted = torch.stack([record["accepted_lengths"] for record in batch_steps.records]).cpu()
            accepted_drafts = torch.stack([record["accepted_draft_tokens"] for record in batch_steps.records]).cpu()
            proposed_drafts = torch.stack([record["proposed_draft_tokens"] for record in batch_steps.records]).cpu()
        else:
            if not (
                len(assisted_steps.round_active)
                == len(assisted_steps.accepted_lengths)
                == len(assisted_steps.accepted_draft_tokens)
                == len(assisted_steps.proposed_draft_tokens)
            ):
                raise RuntimeError("Incomplete PAD/SPLIT round accounting in trace profile")
            active = torch.stack(assisted_steps.round_active).cpu()
            accepted = torch.stack(assisted_steps.accepted_lengths).cpu()
            accepted_drafts = torch.stack(assisted_steps.accepted_draft_tokens).cpu()
            proposed_drafts = torch.stack(assisted_steps.proposed_draft_tokens).cpu()
        target_forward_calls = active.shape[0]
        for row, tokens in enumerate(generated):
            row_active = active[:, row]
            advancement = accepted[:, row][row_active].tolist()
            accepted_draft_lengths = accepted_drafts[:, row][row_active].tolist()
            logical_steps = int(row_active.sum())
            accepted_draft_count = int(accepted_drafts[:, row][row_active].sum())
            proposed_draft_count = int(proposed_drafts[:, row][row_active].sum())
            if sum(advancement) != len(tokens):
                raise RuntimeError(
                    f"Request {row}: round advancement {sum(advancement)} != generated tokens {len(tokens)}"
                )
            request_step_metrics.append(
                {
                    "request": row,
                    "generated_tokens": len(tokens),
                    "logical_target_steps": logical_steps,
                    "tokens_per_target_step": len(tokens) / logical_steps,
                    "target_step_reduction_vs_ar": 1.0 - logical_steps / len(tokens),
                    "accepted_draft_tokens": accepted_draft_count,
                    "accepted_draft_length_per_step": accepted_draft_lengths,
                    "mean_accepted_draft_length": accepted_draft_count / logical_steps,
                    "proposed_draft_tokens": proposed_draft_count,
                    "draft_acceptance_rate": (
                        accepted_draft_count / proposed_draft_count
                        if proposed_draft_count
                        else 0.0
                    ),
                    "advancement_per_step": advancement,
                }
            )

    acceptance_summary = (
        _acceptance_summary(assisted_steps)
        if TIMING_ACCEPTANCE_LOG and assisted_steps is not None else None
    )
    if (acceptance_summary is not None
            and acceptance_summary["e2e"]["committed_tokens"] != sum(len(tokens) for tokens in generated)):
        raise RuntimeError("Acceptance round totals differ from generated-token count")

    return {
        "generated": generated,
        "elapsed_seconds": elapsed_seconds,
        "completion_seconds": completion_seconds,
        "ar_step_gap": ar_step_gap,
        "per_token_latency": _batch_per_token_latency(completion_seconds, generated),
        "output_tokens": sum(len(tokens) for tokens in generated),
        "prompt_tokens": prompt_tokens,
        "initial_phase_seconds": initial_phase_seconds,
        "first_step_output_tokens": first_step_output_tokens,
        "decode_phase_seconds": decode_phase_seconds,
        "decode_tokens": decode_tokens,
        "target_forward_calls": target_forward_calls,
        "request_step_metrics": request_step_metrics,
        "acceptance_summary": acceptance_summary,
        "adaptive_updates": adaptive_updates,
        "manual_graph_replays": manual_graph_replays,
        "manual_graph_captures": manual_graph_captures,
    }


def _padding_fraction(batches):
    valid = 0
    allocated = 0
    for rows in batches:
        lengths = [len(row) for row in rows]
        valid += sum(lengths)
        allocated += len(lengths) * max(lengths)
    return 1.0 - valid / allocated


timing_results = {
    "protocol": {
        "profile": TIMING_PROFILE,
        "methods": list(TIMING_METHODS),
        "adaptive_methods": [method for method in TIMING_METHODS if method in TIMING_ADAPTIVE_METHODS],
        "adaptive_initial_draft_length": (
            timing_pad_module.BASS_ADAPTIVE_INITIAL_DRAFT_LENGTH
            if any(method in TIMING_ADAPTIVE_METHODS for method in TIMING_METHODS) else None
        ),
        "split_attention_variants": {
            method: TIMING_SPLIT_VARIANTS[method]
            for method in TIMING_METHODS if method in TIMING_SPLIT_VARIANTS
        },
        "torch_compile_forwards": {
            "enabled": TIMING_COMPILE_FORWARDS,
            "methods": [method for method in TIMING_METHODS if method in {"ar", "pad", TIMING_PAD_NO_ZERO, TIMING_PAD_HOLES, TIMING_PAD_PACKED, "pad_adaptive", "split", *TIMING_SPLIT_VARIANTS}]
            if TIMING_COMPILE_FORWARDS else [],
            "scope": "target transformer-body forward; assistant transformer-body forward for PAD and SPLIT",
            "backend": "inductor" if TIMING_COMPILE_FORWARDS else None,
            "mode": TIMING_COMPILE_MODE if TIMING_COMPILE_FORWARDS else None,
            "dynamic": True if TIMING_COMPILE_FORWARDS else None,
            "fullgraph": False if TIMING_COMPILE_FORWARDS else None,
        },
        "manual_cuda_graph": {
            "enabled": TIMING_MANUAL_CUDA_GRAPH,
            "methods": list(TIMING_METHODS) if TIMING_MANUAL_CUDA_GRAPH else [],
            "scope": "Qwen transformer-body short forwards; prompt prefill outside manual graph; private fixed K/V copied to DynamicCache",
            "capture_compiled_forwards": TIMING_COMPILE_FORWARDS if TIMING_MANUAL_CUDA_GRAPH else None,
            "graph_capture_in_warmup": TIMING_MANUAL_CUDA_GRAPH,
            "timed_capture_policy": "Restore CPU/CUDA RNG and retry a batch after any new capture; record only capture-free attempts" if TIMING_MANUAL_CUDA_GRAPH else None,
        },
        "sampling": TIMING_SAMPLING,
        "adaptive_draft_length": TIMING_ADAPTIVE_DRAFT_LENGTH or any(
            method in TIMING_ADAPTIVE_METHODS for method in TIMING_METHODS
        ),
        "acceptance_logging": TIMING_ACCEPTANCE_LOG,
        "trace_record_shapes": TIMING_TRACE_RECORD_SHAPES if TIMING_PROFILE == "trace" else None,
        "trace_input_count": TIMING_TRACE_INPUT_COUNT or None,
        "trace_source_ids": (
            [row["source_id"] for row in timing_test_records]
            if TIMING_PROFILE == "trace" else None
        ),
        "trace_prompt_lengths": (
            [len(row["similar_ids"]) for row in timing_test_records]
            if TIMING_PROFILE == "trace" else None
        ),
        "run_label": TIMING_RUN_LABEL or None,
        "temperature": TIMING_TEMPERATURE if TIMING_SAMPLING == "sample" else None,
        "top_p": TIMING_TOP_P if TIMING_SAMPLING == "sample" else None,
        "top_k": 0 if TIMING_SAMPLING == "sample" else None,
        "batch_sizes": list(TIMING_BATCH_SIZES),
        "workloads": list(TIMING_WORKLOADS),
        "input_length_ranges": {
            workload: [
                min(record[f"{workload}_length"] for record in timing_test_records),
                max(record[f"{workload}_length"] for record in timing_test_records),
            ]
            for workload in TIMING_WORKLOADS
        },
        "selected_workload_batch_pairs": sorted([list(pair) for pair in TIMING_SELECTED_PAIRS]),
        "gamma": TIMING_GAMMA if len(TIMING_GAMMAS) == 1 else None,
        "gammas": list(TIMING_GAMMAS),
        "max_new_tokens": TIMING_MAX_NEW_TOKENS,
        "warmups_per_shape": 1,
        "warmup_batch_scope": (
            "all input batches" if TIMING_MANUAL_CUDA_GRAPH
            else "first input batch and distinct final partial batch" if TIMING_COMPILE_FORWARDS
            else "first input batch"
        ),
        "repetitions": TIMING_REPETITIONS,
        "available_test_inputs_per_workload": TIMING_TEST_INPUTS,
        "all_humaneval_rows": TIMING_ALL_HUMANEVAL,
        "humaneval_task_count": TIMING_TEST_INPUTS if TIMING_ALL_HUMANEVAL else None,
        "humaneval_task_selection": (
            f"first {TIMING_TEST_INPUTS} tasks in frozen dataset order"
            if TIMING_ALL_HUMANEVAL else None
        ),
        "live_humaneval_fetch": TIMING_FORCE_LIVE_HUMANEVAL,
        "final_batch_size_by_batch_size": {
            str(batch_size): TIMING_TEST_INPUTS % batch_size or batch_size
            for batch_size in TIMING_BATCH_SIZES
        },
        "timed_batches_per_configuration": TIMING_BATCHES_PER_CONFIGURATION,
        "timed_inputs_by_batch_size": {
            str(batch_size): sum(len(batch) for batch in _timing_batches("similar", batch_size))
            for batch_size in TIMING_BATCH_SIZES
        },
        "timing_boundary": "fresh caches immediately before target prefill through synchronized batch completion",
        "throughput_phases": {
            "prefill": "Valid prompt tokens divided by time from batch start to first committed output; PAD/SPLIT include drafting, verification, and commit of the first speculative round.",
            "first_round_output": "Output tokens committed in the first AR step or PAD round divided by time from batch start to that first commit.",
            "decode": "Generated tokens after the first committed output/round divided by time from that event to synchronized batch completion.",
            "end_to_end": "All generated tokens divided by total batch time, including prefill.",
            "legacy_batch": "First-commit event unavailable; prefill and decode rates are null for the optional BATCH diagnostic.",
        },
        "per_token_latency_definition": (
            "Milliseconds from batch start through each request's completion, divided by that "
            "request's generated-token count. First and Last select the earliest and latest "
            "completed request in each input batch before averaging batches; All averages "
            "all requests. Configuration values average repetition means. Partial batches "
            "contribute one First and Last observation each."
        ),
    },
    "environment": {
        "gpu": torch.cuda.get_device_name(DEVICE),
        "gpu_memory_bytes": torch.cuda.get_device_properties(DEVICE).total_memory,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target": TARGET_ID,
        "assistant": ASSISTANT_ID,
        "target_dtype": str(next(model.parameters()).dtype),
        "assistant_dtype": str(next(assistant_model.parameters()).dtype),
        "attention_backend": model.config._attn_implementation,
        "assistant_attention_backend": assistant_model.config._attn_implementation,
        "flash_attn_version": (
            importlib.metadata.version("flash-attn")
            if model.config._attn_implementation == "flash_attention_2"
            else None
        ),
        "seed": SEED,
        "dataset": timing_inputs["dataset"],
        "input_sha256": timing_inputs["sha256"],
    },
    "configurations": [],
}


def _resume_completed_configurations(source_directory):
    """Recover complete one-repetition configurations from a preempted run.

    A batch's raw record is written only after its timed CUDA work completes.
    Completion JSONL is written after the whole configuration finishes. Both
    must exist and agree before a configuration can be reused.
    """
    if TIMING_PROFILE != "main" or TIMING_REPETITIONS != 1 or not TIMING_ALL_HUMANEVAL:
        raise ValueError("Timing resume requires the one-repetition main HumanEval run")
    matches = list(source_directory.glob("*_timing_results.raw_batches.jsonl"))
    if len(matches) != 1:
        raise ValueError(f"Expected one raw timing file in {source_directory}, found {len(matches)}")
    source_raw = matches[0]
    if source_raw.resolve() == RAW_TIMING_PATH.resolve():
        raise ValueError("Resume source and new raw timing file must differ")
    with source_raw.open(encoding="utf-8") as handle:
        source_lines = [line for line in handle if line.strip()]
    source_records = []
    for index, line in enumerate(source_lines):
        try:
            source_records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(source_lines) - 1 or line.endswith("\n"):
                raise
            print("RESUME IGNORE INCOMPLETE FINAL RAW LINE", flush=True)
    if not source_records or source_records[0].get("kind") != "metadata":
        raise ValueError("Resume source has no raw timing metadata")
    old = source_records[0]
    if old.get("schema_version") != 1:
        raise ValueError("Unsupported raw timing resume schema")
    for field in (
        "profile", "methods", "adaptive_methods", "split_attention_variants",
        "sampling", "batch_sizes", "workloads", "gammas", "max_new_tokens",
        "repetitions", "available_test_inputs_per_workload", "acceptance_logging",
        "run_label", "torch_compile_forwards", "manual_cuda_graph",
    ):
        if old["protocol"].get(field) != timing_results["protocol"].get(field):
            raise ValueError(f"Resume protocol differs in {field}")
    for field in (
        "target", "assistant", "target_dtype", "assistant_dtype",
        "attention_backend", "assistant_attention_backend", "input_sha256",
        "seed", "torch", "transformers", "gpu",
    ):
        if old["environment"].get(field) != timing_results["environment"].get(field):
            raise ValueError(f"Resume environment differs in {field}")
    if (old["environment"].get("gpu_memory_bytes") is not None
            and old["environment"]["gpu_memory_bytes"] != timing_results["environment"]["gpu_memory_bytes"]):
        raise ValueError("Resume environment differs in gpu_memory_bytes")

    grouped = {}
    for record in source_records[1:]:
        if record.get("kind") == "complete":
            continue
        if record.get("kind") != "batch":
            raise ValueError(f"Unexpected raw timing record kind: {record.get('kind')}")
        key = (record["workload"], record["batch_size"], record["method"], record["gamma"])
        if record["repetition"] != 0:
            raise ValueError("Resume source has an unexpected repetition")
        grouped.setdefault(key, []).append(record)

    recovered = {}
    recovered_gpus = set()
    for workload in TIMING_WORKLOADS:
        for batch_size in TIMING_BATCH_SIZES:
            if (workload, batch_size) not in TIMING_SELECTED_PAIRS:
                continue
            batches = _timing_batches(workload, batch_size)
            for method in TIMING_METHODS:
                gammas = (
                    (None,) if method == "ar"
                    else (timing_pad_module.BASS_ADAPTIVE_INITIAL_DRAFT_LENGTH,)
                    if method in TIMING_ADAPTIVE_METHODS else TIMING_GAMMAS
                )
                for gamma in gammas:
                    key = (workload, batch_size, method, gamma)
                    rows = grouped.pop(key, [])
                    if not rows:
                        continue
                    rows.sort(key=lambda row: row["input_batch"])
                    if [row["input_batch"] for row in rows] != list(range(1, len(batches) + 1)):
                        print(f"RESUME RESTART PARTIAL method={method} gamma={gamma} BS={batch_size} "
                              f"batches={len(rows)}/{len(batches)}", flush=True)
                        continue
                    row_gpus = {row.get("gpu", old["environment"]["gpu"]) for row in rows}
                    if len(row_gpus) != 1:
                        raise ValueError(f"Resume configuration spans different GPUs: {key}")
                    source_gpu = row_gpus.pop()
                    if source_gpu != timing_results["environment"]["gpu"]:
                        raise ValueError(f"Resume configuration GPU differs from current GPU: {key}")
                    expected_ids = [record["source_id"] for record in timing_test_records]
                    actual_ids = [source_id for row in rows for source_id in row["source_ids"]]
                    if actual_ids != expected_ids:
                        raise ValueError(f"Resume source task order differs for {key}")
                    for row, batch in zip(rows, batches, strict=True):
                        if (row["prompt_token_counts"] != [len(ids) for ids in batch]
                                or len(row["generated_token_counts"]) != len(batch)
                                or len(row["completion_seconds"]) != len(batch)):
                            raise ValueError(f"Resume batch shape differs for {key}")
                    gamma_label = "none" if gamma is None else str(gamma)
                    completion_name = (
                        f"bass_humaneval_{method}_{workload}_bs{batch_size}_g{gamma_label}"
                        f"_rep0{TIMING_RUN_SUFFIX}.jsonl"
                    )
                    source_completion = source_directory / completion_name
                    if not source_completion.is_file():
                        print(f"RESUME RESTART MISSING COMPLETION method={method} gamma={gamma} BS={batch_size}", flush=True)
                        continue
                    samples = [json.loads(line) for line in source_completion.read_text().splitlines() if line.strip()]
                    expected_counts = [count for row in rows for count in row["generated_token_counts"]]
                    if ([sample["task_id"] for sample in samples] != expected_ids
                            or [len(sample["generated_token_ids"]) for sample in samples] != expected_counts):
                        raise ValueError(f"Resume completion IDs or lengths differ for {key}")
                    generated = [sample["generated_token_ids"] for sample in samples]
                    destination = TIMING_RESULT_PATH.parent / completion_name
                    if source_completion.resolve() != destination.resolve():
                        shutil.copy2(source_completion, destination)

                    elapsed = sum(row["batch_elapsed_seconds"] for row in rows)
                    output_tokens = sum(expected_counts)
                    prompt_tokens = sum(sum(row["prompt_token_counts"]) for row in rows)
                    first_seconds = [row["first_round_seconds"] for row in rows]
                    later_seconds = [row["later_seconds"] for row in rows]
                    phases_available = all(value is not None for value in first_seconds + later_seconds)
                    first_total = sum(first_seconds) if phases_available else None
                    later_total = sum(later_seconds) if phases_available else None
                    first_tokens = sum(row["first_round_generated_tokens"] for row in rows) if phases_available else None
                    later_tokens = sum(row["later_generated_tokens"] for row in rows) if phases_available else None
                    latency_batches = []
                    for row in rows:
                        latency_batches.append({
                            "input_batch": row["input_batch"],
                            **_batch_per_token_latency(
                                row["completion_seconds"],
                                [[None] * count for count in row["generated_token_counts"]],
                            ),
                        })
                    ptl = {
                        "first": statistics.mean(batch["first_finished_ms_per_token"] for batch in latency_batches),
                        "last": statistics.mean(batch["last_finished_ms_per_token"] for batch in latency_batches),
                        "all": statistics.mean(value for batch in latency_batches
                                               for value in batch["per_request_ms_per_token"]),
                    }
                    acceptance_batches = [row["acceptance_summary"] for row in rows
                                          if row["acceptance_summary"] is not None]
                    acceptance = _merge_acceptance_summaries(acceptance_batches) if acceptance_batches else None
                    completion_times = [seconds for row in rows for seconds in row["completion_seconds"]]
                    repetition = {
                        "repetition": 0,
                        "elapsed_seconds": elapsed,
                        "output_tokens": output_tokens,
                        "output_tokens_per_second": output_tokens / elapsed,
                        "prompt_tokens": prompt_tokens,
                        "prefill_phase_seconds": first_total,
                        "prefill_prompt_tokens_per_second": prompt_tokens / first_total if first_total else None,
                        "first_step_output_tokens": first_tokens,
                        "first_round_output_tokens_per_second": first_tokens / first_total if first_total and first_tokens else None,
                        "decode_phase_seconds": later_total,
                        "decode_tokens": later_tokens,
                        "decode_output_tokens_per_second": later_tokens / later_total if later_total and later_tokens else None,
                        "mean_request_completion_seconds": statistics.mean(completion_times),
                        "per_token_latency_batches": latency_batches,
                        "mean_per_token_latency_ms": ptl,
                        "peak_memory_bytes": None,
                        "target_forward_calls": None,
                        "request_step_metrics": [],
                        "acceptance_summary": acceptance,
                        "adaptive_batches": [],
                        "manual_graph_replays": None,
                        "manual_graph_captures": None,
                        "manual_graph_capture_retries": None,
                        "recovered_from_raw": str(source_raw),
                    }
                    baseline = reference_outputs.get((workload, batch_size))
                    if method == "ar":
                        reference_outputs[(workload, batch_size)] = generated
                        exact_reference = True
                    else:
                        exact_reference = (
                            None if baseline is None or TIMING_SAMPLING == "sample"
                            else generated == baseline
                        )
                    configuration = {
                        "method": method, "gamma": gamma,
                        "adaptive_draft_length": method in TIMING_ADAPTIVE_METHODS,
                        "batch_size": batch_size, "workload": workload,
                        "input_padding_fraction": _padding_fraction(batches),
                        "exact_same_batch_ar": exact_reference,
                        "completion_files": [str(destination)],
                        "repetitions": [repetition],
                        "mean_per_token_latency_ms": ptl,
                        "acceptance_summary": acceptance,
                        "median_output_tokens_per_second": output_tokens / elapsed,
                        "range_output_tokens_per_second": [output_tokens / elapsed] * 2,
                        "median_prefill_prompt_tokens_per_second": repetition["prefill_prompt_tokens_per_second"],
                        "median_decode_output_tokens_per_second": repetition["decode_output_tokens_per_second"],
                        "gpu": source_gpu,
                        "recovered_from_raw": str(source_raw),
                    }
                    recovered[key] = configuration
                    with RAW_TIMING_PATH.open("a", encoding="utf-8") as raw_file:
                        for row in rows:
                            row.setdefault("gpu", source_gpu)
                            raw_file.write(json.dumps(row, separators=(",", ":")) + "\n")
                    recovered_gpus.add(source_gpu)
                    print(f"RESUME REUSE method={method} gamma={gamma} BS={batch_size} "
                          f"workload={workload} batches={len(rows)} GPU={source_gpu}", flush=True)
    if grouped:
        raise ValueError(f"Resume source contains unexpected configurations: {sorted(map(str, grouped))}")
    return recovered, sum(len(_timing_batches(key[0], key[1])) for key in recovered), recovered_gpus


timing_results["protocol"]["raw_timing_batches_file"] = str(RAW_TIMING_PATH)
resume_source = os.environ.get("BASS_TIMING_RESUME_PATH")
if resume_source and Path(resume_source).resolve() == RAW_TIMING_PATH.parent.resolve():
    raise ValueError("Resume source must be a different artifact directory")
if resume_source:
    timing_results["protocol"]["resume_from"] = resume_source
RAW_TIMING_PATH.write_text(json.dumps({
    "kind": "metadata",
    "schema_version": 1,
    "protocol": timing_results["protocol"],
    "environment": timing_results["environment"],
}, separators=(",", ":")) + "\n")
raw_timing_batch_count = 0
reference_outputs = {}
recovered_configurations = {}
resume_gpus = set()
if resume_source:
    recovered_configurations, recovered_batch_count, resume_gpus = _resume_completed_configurations(Path(resume_source))
    raw_timing_batch_count += recovered_batch_count
    timing_results["protocol"]["reused_configurations"] = len(recovered_configurations)
    timing_results["protocol"]["mixed_gpu_hardware"] = False
trace_members = []
if TIMING_PROFILE == "trace":
    if TIMING_TRACE_DIR.exists():
        shutil.rmtree(TIMING_TRACE_DIR)
    TIMING_TRACE_DIR.mkdir(parents=True)

print(
    "TIMING PROFILE:",
    TIMING_PROFILE,
    "dataset=",
    timing_inputs["dataset"],
    "selected pairs=",
    sorted(TIMING_SELECTED_PAIRS),
    "test inputs=",
    TIMING_TEST_INPUTS,
    "timed batches/configuration=",
    TIMING_BATCHES_PER_CONFIGURATION,
    "repetitions=",
    TIMING_REPETITIONS,
    "gammas=",
    TIMING_GAMMAS,
    "compile_mode=",
    TIMING_COMPILE_MODE if TIMING_COMPILE_FORWARDS else None,
    flush=True,
)
if "ar" not in TIMING_METHODS:
    print("AR baseline omitted: exact_same_batch_ar and speedup_over_same_batch_ar will be unavailable.", flush=True)


for workload in TIMING_WORKLOADS:
    for batch_size in TIMING_BATCH_SIZES:
        if (workload, batch_size) not in TIMING_SELECTED_PAIRS:
            continue
        batches = _timing_batches(workload, batch_size)
        for method, gamma in (
            (method, gamma)
            for method in TIMING_METHODS
            for gamma in (
                (None,) if method == "ar"
                else (timing_pad_module.BASS_ADAPTIVE_INITIAL_DRAFT_LENGTH,)
                if method in TIMING_ADAPTIVE_METHODS else TIMING_GAMMAS
            )
        ):
            key = (workload, batch_size, method, gamma)
            if key in recovered_configurations:
                timing_results["configurations"].append(recovered_configurations[key])
                print(f"RESUME SKIP COMPLETE method={method} gamma={gamma} BS={batch_size} "
                      f"workload={workload}", flush=True)
                continue
            TIMING_GAMMA = TIMING_GAMMAS[0] if gamma is None else gamma
            print(
                f"WARMUP START method={method} gamma={gamma} batch={batch_size} workload={workload}",
                flush=True,
            )
            torch.manual_seed(SEED)
            warmup_batches = batches if TIMING_MANUAL_CUDA_GRAPH else batches[:1]
            if (
                TIMING_COMPILE_FORWARDS
                and not TIMING_MANUAL_CUDA_GRAPH
                and len(batches[-1]) != len(batches[0])
            ):
                # The last partial batch has a different compiled shape. Warm it
                # before timing so its first compilation is excluded from E2E.
                warmup_batches = [*warmup_batches, batches[-1]]
                print(
                    f"WARMUP PARTIAL BATCH method={method} gamma={gamma} "
                    f"batch={len(batches[-1])} workload={workload}",
                    flush=True,
                )
            for warmup_index, warmup_rows in enumerate(warmup_batches, 1):
                warmup_measurement = _time_one_batch(
                    method, warmup_rows,
                    profile_ar_forwards=TIMING_PROFILE == "trace" and method == "ar",
                )
                if len(warmup_rows) != batch_size:
                    print(
                        f"WARMUP PARTIAL COMPLETE method={method} gamma={gamma} "
                        f"batch={len(warmup_rows)} workload={workload} "
                        f"elapsed_s={warmup_measurement['elapsed_seconds']:.3f} "
                        f"ar_step_gap={warmup_measurement['ar_step_gap']}",
                        flush=True,
                    )
                if TIMING_MANUAL_CUDA_GRAPH and (
                    warmup_index % 4 == 0 or warmup_index == len(warmup_batches)
                ):
                    print(
                        f"WARMUP PROGRESS method={method} gamma={gamma} batch={batch_size} "
                        f"workload={workload} batches={warmup_index}/{len(warmup_batches)}",
                        flush=True,
                    )
            print(
                f"WARMUP COMPLETE method={method} gamma={gamma} batch={batch_size} workload={workload}",
                flush=True,
            )

            repetitions = []
            repetition_output_sets = []
            completion_files = []
            for repetition in range(TIMING_REPETITIONS):
                torch.manual_seed(SEED)
                torch.cuda.reset_peak_memory_stats(DEVICE)
                elapsed_total = 0.0
                output_tokens = 0
                prompt_tokens = 0
                initial_phase_seconds = 0.0
                first_step_output_tokens = 0
                decode_phase_seconds = 0.0
                decode_tokens = 0
                phases_available = True
                completion_times = []
                per_token_latency_batches = []
                repetition_outputs = []
                target_forward_calls = 0
                request_step_metrics = []
                acceptance_batches = []
                adaptive_batches = []
                manual_graph_replays = 0
                manual_graph_captures = 0
                manual_graph_capture_retries = 0
                for batch_index, rows in enumerate(batches):
                    if TIMING_PROFILE == "trace":
                        gamma_suffix = f"_g{gamma}" if gamma is not None and len(TIMING_GAMMAS) > 1 else ""
                        batch_suffix = (
                            f"_batch{batch_index + 1:02d}"
                            if TIMING_BATCHES_PER_CONFIGURATION > 1 else ""
                        )
                        trace_name = f"{workload}_{method}_bs{batch_size}{gamma_suffix}{batch_suffix}.json"
                        trace_path = TIMING_TRACE_DIR / trace_name
                        print(
                            f"TORCH TRACE CAPTURE START method={method} batch={batch_size} "
                            f"workload={workload} input_batch={batch_index + 1}/{len(batches)}",
                            flush=True,
                        )
                        with torch.profiler.profile(
                            activities=[
                                torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA,
                            ],
                            record_shapes=TIMING_TRACE_RECORD_SHAPES,
                            profile_memory=False,
                            with_stack=False,
                        ) as profiler:
                            measurement = _time_one_batch(
                                method, rows, profile_ar_forwards=method == "ar"
                            )
                        print(
                            f"TORCH TRACE CAPTURE COMPLETE method={method} batch={batch_size} workload={workload}",
                            flush=True,
                        )
                        print(
                            f"TORCH TRACE EXPORT START method={method} batch={batch_size} workload={workload}",
                            flush=True,
                        )
                        profiler.export_chrome_trace(str(trace_path))
                        print(
                            f"TORCH TRACE EXPORT COMPLETE method={method} batch={batch_size} workload={workload}",
                            flush=True,
                        )
                        trace_members.append(trace_name)
                        print(f"TORCH TRACE method={method} batch={batch_size} workload={workload} path={trace_path}")
                        del profiler
                    else:
                        if TIMING_MANUAL_CUDA_GRAPH:
                            cpu_rng_state = torch.get_rng_state()
                            cuda_rng_state = torch.cuda.get_rng_state(DEVICE)
                            for attempt in range(3):
                                measurement = _time_one_batch(method, rows)
                                if measurement["manual_graph_captures"] == 0:
                                    break
                                manual_graph_capture_retries += 1
                                print(
                                    f"GRAPH CAPTURE RETRY method={method} batch={batch_size} "
                                    f"workload={workload} batch_index={batch_index} "
                                    f"attempt={attempt + 1} captures={measurement['manual_graph_captures']}",
                                    flush=True,
                                )
                                torch.set_rng_state(cpu_rng_state)
                                torch.cuda.set_rng_state(cuda_rng_state, DEVICE)
                            else:
                                raise RuntimeError(
                                    f"Could not obtain a capture-free timed {method} batch "
                                    f"after three attempts at batch_index={batch_index}"
                                )
                        else:
                            measurement = _time_one_batch(method, rows)
                    batch_source_ids = [
                        record["source_id"]
                        for record in timing_test_records[
                            batch_index * batch_size : batch_index * batch_size + len(rows)
                        ]
                    ]
                    assert len(batch_source_ids) == len(rows)
                    raw_batch = {
                        "kind": "batch",
                        "gpu": timing_results["environment"]["gpu"],
                        "method": method,
                        "gamma": gamma,
                        "workload": workload,
                        "batch_size": batch_size,
                        "repetition": repetition,
                        "input_batch": batch_index + 1,
                        "source_ids": batch_source_ids,
                        "prompt_token_counts": [len(row) for row in rows],
                        "generated_token_counts": measurement["per_token_latency"]["generated_tokens"],
                        "completion_seconds": measurement["completion_seconds"],
                        "batch_elapsed_seconds": measurement["elapsed_seconds"],
                        "first_round_seconds": measurement["initial_phase_seconds"],
                        "first_round_generated_tokens": measurement["first_step_output_tokens"],
                        "later_seconds": measurement["decode_phase_seconds"],
                        "later_generated_tokens": measurement["decode_tokens"],
                        "acceptance_summary": measurement["acceptance_summary"],
                        "target_forward_calls": measurement["target_forward_calls"],
                        "ar_step_gap": measurement["ar_step_gap"],
                    }
                    if measurement["ar_step_gap"] is not None:
                        print(
                            f"AR STEP GAP workload={workload} batch={batch_size} "
                            f"input_batch={batch_index + 1} {measurement['ar_step_gap']}",
                            flush=True,
                        )
                    # This append happens after the synchronized timed call, so
                    # JSON serialization and disk I/O are outside batch latency.
                    with RAW_TIMING_PATH.open("a", encoding="utf-8") as raw_file:
                        raw_file.write(json.dumps(raw_batch, separators=(",", ":")) + "\n")
                    raw_timing_batch_count += 1
                    elapsed_total += measurement["elapsed_seconds"]
                    output_tokens += measurement["output_tokens"]
                    prompt_tokens += measurement["prompt_tokens"]
                    if measurement["initial_phase_seconds"] is None:
                        phases_available = False
                    else:
                        initial_phase_seconds += measurement["initial_phase_seconds"]
                        first_step_output_tokens += measurement["first_step_output_tokens"]
                        decode_phase_seconds += measurement["decode_phase_seconds"]
                        decode_tokens += measurement["decode_tokens"]
                    completion_times.extend(measurement["completion_seconds"])
                    per_token_latency_batches.append({
                        "input_batch": batch_index + 1,
                        **measurement["per_token_latency"],
                    })
                    repetition_outputs.extend(measurement["generated"])
                    if measurement["target_forward_calls"] is not None:
                        target_forward_calls += measurement["target_forward_calls"]
                    request_step_metrics.extend(measurement["request_step_metrics"])
                    if measurement["acceptance_summary"] is not None:
                        acceptance_batches.append(measurement["acceptance_summary"])
                    if measurement["adaptive_updates"]:
                        adaptive_batches.append({
                            "input_batch": batch_index + 1,
                            "updates": measurement["adaptive_updates"],
                        })
                    if TIMING_MANUAL_CUDA_GRAPH:
                        if measurement["manual_graph_captures"]:
                            raise RuntimeError("A timed manual CUDA Graph attempt still includes capture cost")
                        manual_graph_replays += measurement["manual_graph_replays"]
                        manual_graph_captures += measurement["manual_graph_captures"]
                peak_memory = int(torch.cuda.max_memory_allocated(DEVICE))
                throughput = output_tokens / elapsed_total
                acceptance_summary = (
                    _merge_acceptance_summaries(acceptance_batches)
                    if acceptance_batches else None
                )
                per_token_latency_ms = {
                    "first": statistics.mean(
                        batch["first_finished_ms_per_token"] for batch in per_token_latency_batches
                    ),
                    "last": statistics.mean(
                        batch["last_finished_ms_per_token"] for batch in per_token_latency_batches
                    ),
                    "all": statistics.mean(
                        value for batch in per_token_latency_batches
                        for value in batch["per_request_ms_per_token"]
                    ),
                }
                repetitions.append(
                    {
                        "repetition": repetition,
                        "elapsed_seconds": elapsed_total,
                        "output_tokens": output_tokens,
                        "output_tokens_per_second": throughput,
                        "prompt_tokens": prompt_tokens,
                        "prefill_phase_seconds": initial_phase_seconds if phases_available else None,
                        "prefill_prompt_tokens_per_second": (
                            prompt_tokens / initial_phase_seconds
                            if phases_available and initial_phase_seconds > 0 else None
                        ),
                        "first_step_output_tokens": first_step_output_tokens if phases_available else None,
                        "first_round_output_tokens_per_second": (
                            first_step_output_tokens / initial_phase_seconds
                            if phases_available and first_step_output_tokens > 0 and initial_phase_seconds > 0
                            else None
                        ),
                        "decode_phase_seconds": decode_phase_seconds if phases_available else None,
                        "decode_tokens": decode_tokens if phases_available else None,
                        "decode_output_tokens_per_second": (
                            decode_tokens / decode_phase_seconds
                            if phases_available and decode_tokens > 0 and decode_phase_seconds > 0 else None
                        ),
                        "mean_request_completion_seconds": statistics.mean(completion_times),
                        "per_token_latency_batches": per_token_latency_batches,
                        "mean_per_token_latency_ms": per_token_latency_ms,
                        "peak_memory_bytes": peak_memory,
                        "target_forward_calls": (
                            target_forward_calls if TIMING_PROFILE == "trace" else None
                        ),
                        "request_step_metrics": request_step_metrics,
                        "acceptance_summary": acceptance_summary,
                        "adaptive_batches": adaptive_batches,
                        "manual_graph_replays": manual_graph_replays if TIMING_MANUAL_CUDA_GRAPH else None,
                        "manual_graph_captures": manual_graph_captures if TIMING_MANUAL_CUDA_GRAPH else None,
                        "manual_graph_capture_retries": manual_graph_capture_retries if TIMING_MANUAL_CUDA_GRAPH else None,
                    }
                )
                repetition_output_sets.append(repetition_outputs)
                if TIMING_ALL_HUMANEVAL:
                    completion_file = _save_humaneval_completions(
                        method, workload, batch_size, gamma, repetition, repetition_outputs
                    )
                    completion_files.append(completion_file)
                    print("HUMANEVAL COMPLETIONS:", completion_file, flush=True)
                print(
                    f"TIMING method={method} gamma={gamma} batch={batch_size} workload={workload} "
                    f"rep={repetition} e2e_tok/s={throughput:.4f} "
                    f"prefill_tok/s={repetitions[-1]['prefill_prompt_tokens_per_second']} "
                    f"decode_tok/s={repetitions[-1]['decode_output_tokens_per_second']} "
                    f"manual_graph_replays={repetitions[-1]['manual_graph_replays']} "
                    f"manual_graph_captures={repetitions[-1]['manual_graph_captures']} "
                    f"manual_graph_capture_retries={repetitions[-1]['manual_graph_capture_retries']} "
                    f"exact_pending peak={peak_memory}"
                )
                if acceptance_summary is not None:
                    for phase, summary in acceptance_summary.items():
                        print(
                            "ACCEPTANCE SUMMARY"
                            f" mode={TIMING_SAMPLING} method={method} gamma={gamma}"
                            f" batch={batch_size} workload={workload} rep={repetition}"
                            f" phase={phase} request_rounds={summary['request_rounds']}"
                            f" rounds={summary['rounds']}"
                            f" mean_accepted_draft_length={summary['mean_accepted_draft_length']}"
                            f" accepted_drafts={summary['accepted_draft_tokens']}"
                            f" proposed_drafts={summary['proposed_draft_tokens']}"
                            f" acceptance_rate={summary['draft_acceptance_rate']}"
                            f" mean_committed_tokens={summary['mean_committed_tokens_per_request_round']}"
                            f" histogram={summary['accepted_draft_length_histogram']}",
                            flush=True,
                        )
                for adaptive_batch in adaptive_batches:
                    updates = adaptive_batch["updates"]
                    gamma_histogram = {
                        gamma: sum(event["gamma_after"] == gamma for event in updates)
                        for gamma in sorted({event["gamma_after"] for event in updates})
                    }
                    print(
                        "ADAPTIVE GAMMA"
                        f" method={method} batch={batch_size} workload={workload}"
                        f" input_batch={adaptive_batch['input_batch']}"
                        f" first={updates[0]['gamma_before']}->{updates[0]['gamma_after']}"
                        f" rounds={len(updates)}"
                        f" gamma_after_histogram={gamma_histogram}",
                        flush=True,
                    )
                if TIMING_PROFILE == "trace":
                    for metric in request_step_metrics:
                        print(
                            "DECODING STEPS"
                            f" method={method} batch={batch_size} workload={workload}"
                            f" request={metric['request']}"
                            f" generated={metric['generated_tokens']}"
                            f" target_steps={metric['logical_target_steps']}"
                            f" tokens/step={metric['tokens_per_target_step']:.4f}"
                            f" reduction={metric['target_step_reduction_vs_ar']:.4f}"
                            f" accepted_drafts={metric['accepted_draft_tokens']}"
                            f" mean_accepted_draft_length={metric.get('mean_accepted_draft_length')}"
                            f" accepted_draft_lengths={metric.get('accepted_draft_length_per_step')}"
                            f" proposed_drafts={metric['proposed_draft_tokens']}"
                            f" acceptance={metric['draft_acceptance_rate']}"
                            f" advancement={metric['advancement_per_step']}",
                            flush=True,
                        )

            reference_key = (workload, batch_size)
            if method == "ar":
                reference_outputs[reference_key] = repetition_output_sets[0]
                exact_reference = all(
                    outputs == repetition_output_sets[0] for outputs in repetition_output_sets
                )
            else:
                reference = reference_outputs.get(reference_key)
                exact_reference = (
                    None if reference is None or TIMING_SAMPLING == "sample"
                    else all(outputs == reference for outputs in repetition_output_sets)
                )

            throughputs = [record["output_tokens_per_second"] for record in repetitions]
            prefill_rates = [record["prefill_prompt_tokens_per_second"] for record in repetitions]
            decode_rates = [record["decode_output_tokens_per_second"] for record in repetitions]
            configuration = {
                "method": method,
                "gamma": gamma,
                "gpu": timing_results["environment"]["gpu"],
                "target_cache_layout": (
                    "none" if method == "ar" else
                    "packed_no_zero" if method == TIMING_PAD_NO_ZERO else
                    "packed_zeroed" if method == TIMING_PAD_PACKED else
                    "physical_holes" if method in {
                        "pad", TIMING_PAD_HOLES, "pad_adaptive", "split", *TIMING_SPLIT_VARIANTS,
                    } else "legacy"
                ),
                "adaptive_draft_length": (
                    method in TIMING_ADAPTIVE_METHODS
                    or method == "pad" and TIMING_ADAPTIVE_DRAFT_LENGTH
                ),
                "batch_size": batch_size,
                "workload": workload,
                "input_padding_fraction": _padding_fraction(batches),
                "exact_same_batch_ar": exact_reference,
                "completion_files": completion_files,
                "repetitions": repetitions,
                "mean_per_token_latency_ms": {
                    phase: statistics.mean(
                        repetition["mean_per_token_latency_ms"][phase] for repetition in repetitions
                    )
                    for phase in ("first", "last", "all")
                },
                "acceptance_summary": (
                    _merge_acceptance_summaries([
                        repetition["acceptance_summary"] for repetition in repetitions
                    ]) if all(repetition["acceptance_summary"] is not None for repetition in repetitions)
                    else None
                ),
                "median_output_tokens_per_second": statistics.median(throughputs),
                "range_output_tokens_per_second": [min(throughputs), max(throughputs)],
                "median_prefill_prompt_tokens_per_second": (
                    statistics.median(prefill_rates)
                    if all(rate is not None for rate in prefill_rates) else None
                ),
                "median_decode_output_tokens_per_second": (
                    statistics.median(decode_rates)
                    if all(rate is not None for rate in decode_rates) else None
                ),
            }
            if TIMING_PROFILE == "trace":
                metrics = repetitions[0]["request_step_metrics"]
                total_generated = sum(metric["generated_tokens"] for metric in metrics)
                total_steps = sum(metric["logical_target_steps"] for metric in metrics)
                configuration["decoding_step_summary"] = {
                    "physical_batched_target_forward_calls": repetitions[0]["target_forward_calls"],
                    "logical_per_request_target_steps": total_steps,
                    "generated_tokens": total_generated,
                    "tokens_per_logical_target_step": total_generated / total_steps,
                    "logical_target_step_reduction_vs_ar": 1.0 - total_steps / total_generated,
                    "accepted_draft_tokens": (
                        None
                        if method == "ar"
                        else sum(metric["accepted_draft_tokens"] for metric in metrics)
                    ),
                    "proposed_draft_tokens": (
                        None
                        if method == "ar"
                        else sum(metric["proposed_draft_tokens"] for metric in metrics)
                    ),
                }
                accepted_total = configuration["decoding_step_summary"]["accepted_draft_tokens"]
                proposed_total = configuration["decoding_step_summary"]["proposed_draft_tokens"]
                configuration["decoding_step_summary"]["draft_acceptance_rate"] = (
                    None if method == "ar" else accepted_total / proposed_total
                )
                if method != "ar":
                    lengths = [length for metric in metrics for length in metric["accepted_draft_length_per_step"]]
                    configuration["decoding_step_summary"]["mean_accepted_draft_length"] = sum(lengths) / len(lengths)
                    configuration["decoding_step_summary"]["accepted_draft_length_histogram"] = {
                        str(length): lengths.count(length) for length in sorted(set(lengths))
                    }
                summary = configuration["decoding_step_summary"]
                print(
                    "DECODING STEP SUMMARY"
                    f" method={method} batch={batch_size} workload={workload}"
                    f" physical_target_forwards={summary['physical_batched_target_forward_calls']}"
                    f" logical_request_steps={summary['logical_per_request_target_steps']}"
                    f" generated={summary['generated_tokens']}"
                    f" tokens/step={summary['tokens_per_logical_target_step']:.4f}"
                    f" reduction={summary['logical_target_step_reduction_vs_ar']:.4f}"
                    f" accepted_drafts={summary['accepted_draft_tokens']}"
                    f" proposed_drafts={summary['proposed_draft_tokens']}"
                    f" acceptance={summary['draft_acceptance_rate']}",
                    f" mean_accepted_draft_length={summary.get('mean_accepted_draft_length')}"
                    f" accepted_draft_length_histogram={summary.get('accepted_draft_length_histogram')}",
                    flush=True,
                )
            timing_results["configurations"].append(configuration)


expected_configuration_keys = {
    (workload, batch_size, method, gamma)
    for workload, batch_size in TIMING_SELECTED_PAIRS
    for method in TIMING_METHODS
    for gamma in (
        (None,) if method == "ar"
        else (timing_pad_module.BASS_ADAPTIVE_INITIAL_DRAFT_LENGTH,)
        if method in TIMING_ADAPTIVE_METHODS else TIMING_GAMMAS
    )
}
actual_configuration_keys = [
    (record["workload"], record["batch_size"], record["method"], record["gamma"])
    for record in timing_results["configurations"]
]
if (len(actual_configuration_keys) != len(expected_configuration_keys)
        or set(actual_configuration_keys) != expected_configuration_keys):
    raise RuntimeError("Timing result has missing or duplicate configurations")

ar_medians = {
    (record["workload"], record["batch_size"]): record["median_output_tokens_per_second"]
    for record in timing_results["configurations"]
    if record["method"] == "ar"
}
for record in timing_results["configurations"]:
    baseline = ar_medians.get((record["workload"], record["batch_size"]))
    record["speedup_over_same_batch_ar"] = (
        None if baseline is None else record["median_output_tokens_per_second"] / baseline
    )

if TIMING_PROFILE == "trace":
    archive_path = shutil.make_archive(
        str(TIMING_TRACE_ARCHIVE.with_suffix("")),
        "zip",
        root_dir=TIMING_TRACE_DIR,
    )
    timing_results["torch_trace"] = {
        "archive": archive_path,
        "format": "Chrome Trace Event JSON",
        "members": trace_members,
        "activities": ["CPU", "CUDA"],
        "record_shapes": TIMING_TRACE_RECORD_SHAPES,
        "profile_memory": False,
        "with_stack": False,
        "semantic_ranges": [
            "bass.ar.prefill_and_first_token",
            "bass.ar.decode_forward",
            "bass.speculative_round.first",
            "bass.speculative_round.later",
            "bass.round.draft_budget",
            "bass.round.assistant_drafting",
            "bass.round.target_input_prep",
            "bass.round.target_verification",
            "bass.round.verification_logits",
            "bass.round.acceptance",
            "bass.round.token_pack",
            "bass.round.target_cache_pack",
            "bass.round.candidate_strategy",
            "bass.round.generation_update",
            "bass.round.assistant_cache_sync",
            "bass.round.stopping",
            "bass.batch.assistant_drafting",
            "bass.batch.target_verification",
            "bass.batch.acceptance",
            "bass.split.row_compaction",
            "bass.split.gqa_expand",
            "bass.split.sdpa",
            "bass.split.stream_submit",
            "bass.split.stream_join",
            "bass.split.output_concat",
        ],
    }
    shutil.rmtree(TIMING_TRACE_DIR)
    print("TORCH TRACE ARCHIVE:", archive_path)

TIMING_RESULT_PATH.write_text(json.dumps(timing_results, indent=2))
print("Timing results:", TIMING_RESULT_PATH)
with RAW_TIMING_PATH.open("a", encoding="utf-8") as raw_file:
    raw_file.write(json.dumps({
        "kind": "complete",
        "batch_records": raw_timing_batch_count,
        "configurations": len(timing_results["configurations"]),
    }, separators=(",", ":")) + "\n")
print("Raw timing batches:", RAW_TIMING_PATH)
for record in timing_results["configurations"]:
    prefill_rate = record["median_prefill_prompt_tokens_per_second"]
    decode_rate = record["median_decode_output_tokens_per_second"]
    print(
        "TIMING SUMMARY",
        record["method"],
        f"gamma={record['gamma']}",
        f"BS={record['batch_size']}",
        record["workload"],
        f"median={record['median_output_tokens_per_second']:.4f} tok/s",
        f"prefill={prefill_rate:.4f} prompt_tok/s" if prefill_rate is not None else "prefill=n/a",
        f"decode={decode_rate:.4f} output_tok/s" if decode_rate is not None else "decode=n/a",
        f"range={record['range_output_tokens_per_second']}",
        f"speedup={record['speedup_over_same_batch_ar']:.4f}"
        if record["speedup_over_same_batch_ar"] is not None else "speedup=n/a",
        f"exact_AR={record['exact_same_batch_ar']}",
    )

failed_qualification = [
    (record["method"], record["batch_size"], record["workload"])
    for record in timing_results["configurations"]
    if record["method"] != "ar" and TIMING_SAMPLING == "greedy"
    and record["exact_same_batch_ar"] is not True
]
if TIMING_SAMPLING == "sample":
    print("Stochastic timing: exact token equality is inapplicable; validate PAD with a distribution oracle.")
elif "ar" not in TIMING_METHODS:
    print("Greedy AR comparison unavailable: no AR baseline selected for this acceptance run.")
elif failed_qualification:
    print("TIMING RESULTS ARE NOT CORRECTNESS-QUALIFIED:", failed_qualification)
else:
    print("FINAL CORRECTNESS-QUALIFIED TIMING EXPERIMENT: PASS")
