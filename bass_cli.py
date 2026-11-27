#!/usr/bin/env python3
"""Small command-line interface for the BASS PAD/SPLIT reproduction.

Examples:

    uv run python bass_cli.py generate --method pad --prompt "Explain KV caches."
    uv run python bass_cli.py smoke --batch-size 4 --max-new-tokens 32
    uv run python bass_cli.py benchmark \
        --input inputs-similar.json --workload similar \
        --methods ar,pad,split --batch-sizes 1,4,8 --repetitions 3 \
        --output results-similar.json
    uv run python bass_cli.py adaptive \
        --dev-input inputs-similar-dev.json \
        --test-input inputs-similar-test.json \
        --workload similar --output adaptive-similar.json

Input files may be a JSON list of strings, a JSON object with a ``prompts``
list, JSON records containing ``prompt``/``text`` fields, or a text file with
one non-empty prompt per line.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_RUNTIME_IMPORT_ERROR = None
try:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bass import (
        _pad_assisted_decoding,
        _split_assisted_decoding,
        patched_assisted_decoder,
    )
except ModuleNotFoundError as error:
    # Keep ``--help`` usable in lightweight submission environments. Commands
    # that load or run models still fail immediately with an actionable error.
    torch = None
    transformers = None
    AutoModelForCausalLM = None
    AutoTokenizer = None
    _pad_assisted_decoding = None
    _split_assisted_decoding = None
    patched_assisted_decoder = None
    _RUNTIME_IMPORT_ERROR = error


TARGET_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ASSISTANT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_SEED = 1234
DEFAULT_GAMMA = 4

DEFAULT_SMOKE_PROMPTS = [
    "Explain in one sentence why GPUs are useful for matrix multiplication.",
    "A basket has twelve apples and four are removed. How many remain?",
    "Briefly explain the difference between latency and throughput.",
    "What is the role of a KV cache in autoregressive generation?",
]


@dataclass
class ModelStack:
    tokenizer: Any
    target: Any
    assistant: Any
    device: torch.device


def _require_runtime() -> None:
    if _RUNTIME_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Install the project runtime dependencies (torch and transformers) "
            f"before running a model command: {_RUNTIME_IMPORT_ERROR}"
        ) from _RUNTIME_IMPORT_ERROR


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _int_csv(value: str) -> list[int]:
    return [int(item) for item in _csv(value)]


def _load_prompts(path: str | Path) -> list[str]:
    source = Path(path)
    text = source.read_text()
    if source.suffix.lower() in {".json", ".jsonl"}:
        if source.suffix.lower() == ".jsonl":
            payload: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            payload = json.loads(text)
        if isinstance(payload, dict):
            payload = payload.get("prompts", payload.get("records", payload))
        if not isinstance(payload, list):
            raise ValueError(f"{source}: expected a JSON list or prompts/records object")
        prompts = []
        for item in payload:
            if isinstance(item, str):
                prompts.append(item)
                continue
            if isinstance(item, dict):
                for key in ("prompt", "text", "input_text", "article"):
                    if isinstance(item.get(key), str):
                        prompts.append(item[key])
                        break
                else:
                    raise ValueError(f"{source}: record has no prompt/text field: {item!r}")
                continue
            raise ValueError(f"{source}: unsupported prompt record: {item!r}")
    else:
        prompts = [line.strip() for line in text.splitlines() if line.strip()]
    if not prompts:
        raise ValueError(f"{source}: no prompts found")
    return prompts


def _resolve_prompts(args: argparse.Namespace) -> list[str]:
    prompts: list[str] = []
    if getattr(args, "input", None):
        prompts.extend(_load_prompts(args.input))
    if getattr(args, "prompt", None):
        prompts.extend(args.prompt)
    if not prompts:
        prompts = list(DEFAULT_SMOKE_PROMPTS)
    return prompts


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return device


def _load_stack(args: argparse.Namespace, need_assistant: bool = True) -> ModelStack:
    _require_runtime()
    device = _device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    load_kwargs = {"dtype": args.dtype, "attn_implementation": args.attention_backend}
    target = AutoModelForCausalLM.from_pretrained(args.target_model, **load_kwargs)
    target = target.to(device).eval()
    assistant = None
    if need_assistant:
        assistant = AutoModelForCausalLM.from_pretrained(args.assistant_model, **load_kwargs)
        assistant = assistant.to(device).eval()
        if type(target) is not type(assistant):
            raise TypeError("Target and assistant must use the same Transformers model class")
        assistant.generation_config.do_sample = False
        assistant.generation_config.num_beams = 1
        assistant.generation_config.temperature = None
        assistant.generation_config.top_p = None
        assistant.generation_config.top_k = None
        assistant.generation_config.num_assistant_tokens = DEFAULT_GAMMA
        assistant.generation_config.num_assistant_tokens_schedule = "constant"
        assistant.generation_config.assistant_confidence_threshold = 0.0
    return ModelStack(tokenizer, target, assistant, device)


def _encode(stack: ModelStack, prompts: list[str], raw_text: bool) -> Any:
    if raw_text:
        encoded = stack.tokenizer(prompts, padding=True, return_tensors="pt")
    else:
        conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
        encoded = stack.tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        )
        if isinstance(encoded, torch.Tensor):
            input_ids = encoded
            attention_mask = input_ids.ne(stack.tokenizer.pad_token_id).long()
            encoded = {"input_ids": input_ids, "attention_mask": attention_mask}
    return encoded.to(stack.device) if hasattr(encoded, "to") else {
        key: value.to(stack.device) for key, value in encoded.items()
    }


def _generation_config(
    stack: ModelStack,
    *,
    max_new_tokens: int,
    gamma: int,
    adaptive: bool,
) -> Any:
    config = copy.deepcopy(stack.target.generation_config)
    config.max_new_tokens = int(max_new_tokens)
    config.do_sample = False
    config.num_beams = 1
    config.num_return_sequences = 1
    config.temperature = None
    config.top_p = None
    config.top_k = None
    config.repetition_penalty = 1.0
    config.num_assistant_tokens = int(gamma)
    config.min_new_tokens = 0
    config.use_cache = True
    config.pad_token_id = stack.tokenizer.pad_token_id
    config.eos_token_id = stack.target.generation_config.eos_token_id
    config.assistant_ensemble_weight = None
    config.return_dict_in_generate = False
    config.bass_adaptive_draft_length = bool(adaptive)
    if stack.assistant is not None:
        stack.assistant.generation_config.num_assistant_tokens = int(gamma)
    return config


def _eos_ids(stack: ModelStack) -> set[int]:
    value = stack.target.generation_config.eos_token_id
    if value is None:
        return set()
    return {int(value)} if isinstance(value, int) else {int(item) for item in value}


def _extract_generated(
    stack: ModelStack,
    output_ids: torch.Tensor,
    encoded: Any,
    max_new_tokens: int,
) -> list[list[int]]:
    eos_ids = _eos_ids(stack)
    results: list[list[int]] = []
    for row in range(output_ids.shape[0]):
        prompt = encoded["input_ids"][row][encoded["attention_mask"][row].bool()].tolist()
        tokens = output_ids[row].tolist()
        start = 0
        while start < len(tokens) and tokens[start] == stack.tokenizer.pad_token_id:
            start += 1
        if tokens[start : start + len(prompt)] != prompt:
            raise RuntimeError(f"row {row}: returned prompt prefix differs from the input")
        generated = tokens[start + len(prompt) : start + len(prompt) + max_new_tokens]
        for index, token_id in enumerate(generated):
            if token_id in eos_ids:
                generated = generated[: index + 1]
                break
        results.append(generated)
    return results


def _run_batch(
    stack: ModelStack,
    prompts: list[str],
    *,
    method: str,
    max_new_tokens: int,
    gamma: int,
    adaptive: bool,
    raw_text: bool,
) -> tuple[list[list[int]], float]:
    if adaptive and method != "pad":
        raise ValueError("the assignment adaptive experiment uses PAD only")
    encoded = _encode(stack, prompts, raw_text)
    config = _generation_config(
        stack,
        max_new_tokens=max_new_tokens,
        gamma=gamma,
        adaptive=adaptive,
    )
    decoder = {"pad": _pad_assisted_decoding, "split": _split_assisted_decoding}.get(method)

    if stack.device.type == "cuda":
        torch.cuda.synchronize(stack.device)
    start = time.perf_counter()
    with torch.inference_mode():
        if method == "ar":
            output = stack.target.generate(**encoded, generation_config=config)
        else:
            if stack.assistant is None:
                raise RuntimeError(f"{method} requires the assistant model")
            with patched_assisted_decoder(stack.target, decoder):
                output = stack.target.generate(
                    **encoded,
                    generation_config=config,
                    assistant_model=stack.assistant,
                )
    if stack.device.type == "cuda":
        torch.cuda.synchronize(stack.device)
    elapsed = time.perf_counter() - start
    return _extract_generated(stack, output, encoded, max_new_tokens), elapsed


def _batches(prompts: list[str], batch_size: int) -> Iterable[list[str]]:
    for start in range(0, len(prompts), batch_size):
        yield prompts[start : start + batch_size]


def _measure(
    stack: ModelStack,
    prompts: list[str],
    *,
    method: str,
    batch_size: int,
    max_new_tokens: int,
    gamma: int,
    adaptive: bool,
    raw_text: bool,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    prompt_batches = list(_batches(prompts, batch_size))
    _seed_everything(seed)
    _run_batch(
        stack,
        prompt_batches[0],
        method=method,
        max_new_tokens=min(max_new_tokens, 8),
        gamma=gamma,
        adaptive=adaptive,
        raw_text=raw_text,
    )

    runs = []
    first_outputs: list[list[int]] | None = None
    for repetition in range(repetitions):
        _seed_everything(seed)
        elapsed = 0.0
        outputs: list[list[int]] = []
        for batch in prompt_batches:
            batch_outputs, batch_elapsed = _run_batch(
                stack,
                batch,
                method=method,
                max_new_tokens=max_new_tokens,
                gamma=gamma,
                adaptive=adaptive,
                raw_text=raw_text,
            )
            elapsed += batch_elapsed
            outputs.extend(batch_outputs)
        output_tokens = sum(len(row) for row in outputs)
        runs.append(
            {
                "repetition": repetition,
                "elapsed_seconds": elapsed,
                "output_tokens": output_tokens,
                "output_tokens_per_second": output_tokens / elapsed,
            }
        )
        if first_outputs is None:
            first_outputs = outputs
    throughputs = [run["output_tokens_per_second"] for run in runs]
    return {
        "method": method,
        "batch_size": batch_size,
        "gamma": "adaptive-initial-4" if adaptive else gamma,
        "runs": runs,
        "median_output_tokens_per_second": statistics.median(throughputs),
        "range_output_tokens_per_second": [min(throughputs), max(throughputs)],
        "first_repetition_token_ids": first_outputs,
    }


def _environment(stack: ModelStack, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": str(stack.device),
        "gpu": torch.cuda.get_device_name(stack.device) if stack.device.type == "cuda" else None,
        "target_model": args.target_model,
        "assistant_model": args.assistant_model,
        "target_dtype": str(next(stack.target.parameters()).dtype),
        "assistant_dtype": (
            str(next(stack.assistant.parameters()).dtype) if stack.assistant is not None else None
        ),
        "attention_backend": args.attention_backend,
        "seed": args.seed,
    }


def _write_result(payload: dict[str, Any], output: str | None) -> None:
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if output:
        Path(output).write_text(rendered + "\n")
        print(f"Wrote {output}")
    else:
        print(rendered)


def command_generate(args: argparse.Namespace) -> int:
    prompts = _resolve_prompts(args)
    stack = _load_stack(args, need_assistant=args.method != "ar")
    outputs, elapsed = _run_batch(
        stack,
        prompts,
        method=args.method,
        max_new_tokens=args.max_new_tokens,
        gamma=args.gamma,
        adaptive=args.adaptive,
        raw_text=args.raw_text,
    )
    rows = []
    for prompt, token_ids in zip(prompts, outputs):
        rows.append(
            {
                "prompt": prompt,
                "generated_token_ids": token_ids,
                "generated_text": stack.tokenizer.decode(token_ids, skip_special_tokens=True),
            }
        )
    _write_result(
        {"environment": _environment(stack, args), "method": args.method, "elapsed": elapsed, "rows": rows},
        args.output,
    )
    return 0


def command_smoke(args: argparse.Namespace) -> int:
    prompts = _resolve_prompts(args)
    if len(prompts) < args.batch_size:
        raise ValueError("smoke requires at least batch-size prompts")
    prompts = prompts[: args.batch_size]
    stack = _load_stack(args, need_assistant=True)
    outputs = {}
    for method in ("ar", "pad", "split"):
        _seed_everything(args.seed)
        outputs[method], _ = _run_batch(
            stack,
            prompts,
            method=method,
            max_new_tokens=args.max_new_tokens,
            gamma=args.gamma,
            adaptive=False,
            raw_text=args.raw_text,
        )
    failures = []
    for method in ("pad", "split"):
        for row, (expected, actual) in enumerate(zip(outputs["ar"], outputs[method])):
            if expected != actual:
                first = next(
                    (index for index, pair in enumerate(zip(expected, actual)) if pair[0] != pair[1]),
                    min(len(expected), len(actual)),
                )
                failures.append({"method": method, "row": row, "first_mismatch": first})
    _write_result(
        {
            "environment": _environment(stack, args),
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "gamma": args.gamma,
            "failures": failures,
            "passed": not failures,
        },
        args.output,
    )
    return 0 if not failures else 1


def command_benchmark(args: argparse.Namespace) -> int:
    prompts = _load_prompts(args.input)
    methods = _csv(args.methods)
    invalid = set(methods) - {"ar", "pad", "split"}
    if invalid:
        raise ValueError(f"unknown methods: {sorted(invalid)}")
    stack = _load_stack(args, need_assistant=any(method != "ar" for method in methods))
    records = []
    for batch_size in _int_csv(args.batch_sizes):
        for method in methods:
            print(f"RUN method={method} batch={batch_size} workload={args.workload}", flush=True)
            records.append(
                _measure(
                    stack,
                    prompts,
                    method=method,
                    batch_size=batch_size,
                    max_new_tokens=args.max_new_tokens,
                    gamma=args.gamma,
                    adaptive=False,
                    raw_text=args.raw_text,
                    repetitions=args.repetitions,
                    seed=args.seed,
                )
            )
    ar_by_batch = {
        record["batch_size"]: record["median_output_tokens_per_second"]
        for record in records
        if record["method"] == "ar"
    }
    for record in records:
        baseline = ar_by_batch.get(record["batch_size"])
        record["speedup_over_same_batch_ar"] = (
            record["median_output_tokens_per_second"] / baseline if baseline else None
        )
    _write_result(
        {
            "environment": _environment(stack, args),
            "workload": args.workload,
            "input_count": len(prompts),
            "max_new_tokens": args.max_new_tokens,
            "records": records,
        },
        args.output,
    )
    return 0


def command_adaptive(args: argparse.Namespace) -> int:
    development = _load_prompts(args.dev_input)
    test = _load_prompts(args.test_input)
    stack = _load_stack(args, need_assistant=True)
    sweep = []
    for gamma in range(1, 9):
        print(f"DEV gamma={gamma} workload={args.workload}", flush=True)
        sweep.append(
            _measure(
                stack,
                development,
                method="pad",
                batch_size=8,
                max_new_tokens=args.max_new_tokens,
                gamma=gamma,
                adaptive=False,
                raw_text=args.raw_text,
                repetitions=args.development_repetitions,
                seed=args.seed,
            )
        )
    selected = max(sweep, key=lambda row: row["median_output_tokens_per_second"])["gamma"]
    comparisons = []
    for label, gamma, adaptive in (
        ("selected_fixed", int(selected), False),
        ("adaptive_algorithm_1", 4, True),
    ):
        print(f"TEST policy={label} workload={args.workload}", flush=True)
        result = _measure(
            stack,
            test,
            method="pad",
            batch_size=8,
            max_new_tokens=args.max_new_tokens,
            gamma=gamma,
            adaptive=adaptive,
            raw_text=args.raw_text,
            repetitions=args.repetitions,
            seed=args.seed,
        )
        result["policy"] = label
        comparisons.append(result)
    _write_result(
        {
            "environment": _environment(stack, args),
            "workload": args.workload,
            "development_input_count": len(development),
            "test_input_count": len(test),
            "development_sweep": sweep,
            "selected_fixed_gamma": selected,
            "test_comparison": comparisons,
        },
        args.output,
    )
    return 0


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-model", default=TARGET_MODEL_ID)
    parser.add_argument("--assistant-model", default=ASSISTANT_MODEL_ID)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--dtype", default="auto", help="Transformers dtype argument")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--raw-text", action="store_true", help="skip the tokenizer chat template")
    parser.add_argument("--output", help="write JSON to this path instead of stdout")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="run AR, PAD, or SPLIT on prompts")
    _common(generate)
    generate.add_argument("--method", choices=("ar", "pad", "split"), required=True)
    generate.add_argument("--prompt", action="append")
    generate.add_argument("--input")
    generate.add_argument("--gamma", type=int, default=DEFAULT_GAMMA)
    generate.add_argument("--adaptive", action="store_true")
    generate.set_defaults(handler=command_generate)

    smoke = subparsers.add_parser("smoke", help="exact-token AR/PAD/SPLIT correctness smoke test")
    _common(smoke)
    smoke.add_argument("--prompt", action="append")
    smoke.add_argument("--input")
    smoke.add_argument("--batch-size", type=int, choices=(1, 4, 8), default=4)
    smoke.add_argument("--gamma", type=int, default=DEFAULT_GAMMA)
    smoke.set_defaults(handler=command_smoke)

    benchmark = subparsers.add_parser("benchmark", help="fixed-gamma end-to-end benchmark")
    _common(benchmark)
    benchmark.add_argument("--input", required=True)
    benchmark.add_argument("--workload", choices=("similar", "mixed"), required=True)
    benchmark.add_argument("--methods", default="ar,pad,split")
    benchmark.add_argument("--batch-sizes", default="1,4,8")
    benchmark.add_argument("--gamma", type=int, default=DEFAULT_GAMMA)
    benchmark.add_argument("--repetitions", type=int, default=3)
    benchmark.set_defaults(handler=command_benchmark)

    adaptive = subparsers.add_parser("adaptive", help="PAD BS8 development sweep and test comparison")
    _common(adaptive)
    adaptive.add_argument("--dev-input", required=True)
    adaptive.add_argument("--test-input", required=True)
    adaptive.add_argument("--workload", choices=("similar", "mixed"), required=True)
    adaptive.add_argument("--development-repetitions", type=int, default=1)
    adaptive.add_argument("--repetitions", type=int, default=3)
    adaptive.set_defaults(handler=command_adaptive)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        raise
