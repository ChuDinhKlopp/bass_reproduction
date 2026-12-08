#!/usr/bin/env python3
"""Run the BASS HumanEval timing protocol without a notebook or cloud runner.

    python bass_benchmark.py --config configs/humaneval_portable.json --plan
    python bass_benchmark.py --config configs/humaneval_portable.json \
      --output-dir results/generated/humaneval-local

The program records raw request times, token completions, acceptance, scores,
and a result table in the output directory. It never launches a cloud job.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path


ROOT = Path(__file__).resolve().parent
METHODS = ("ar", "pad", "split_fused_ragged")


def _csv(text: str, cast=str) -> list:
    values = [cast(value.strip()) for value in text.split(",") if value.strip()]
    if not values or len(set(values)) != len(values):
        raise ValueError(f"Expected distinct comma-separated values: {text!r}")
    return values


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve()


def _input_hash(payload: dict) -> str:
    source = {key: value for key, value in payload.items() if key != "sha256"}
    encoded = json.dumps(source, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _load_inputs(path: Path, limit: int, workload: str) -> tuple[dict, list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("sha256") != _input_hash(payload):
        raise ValueError(f"Frozen input SHA256 mismatch: {path}")
    records = payload.get("records")
    if not isinstance(records, list) or len(records) < limit:
        raise ValueError(f"Need {limit} frozen input records in {path}")
    selected = records[:limit]
    if len({record["source_id"] for record in selected}) != limit:
        raise ValueError("Frozen input source IDs must be unique")
    for record in selected:
        ids = record.get(f"{workload}_ids")
        if not isinstance(ids, list) or not ids or not all(type(value) is int for value in ids):
            raise ValueError(f"Missing token IDs for {record['source_id']}")
    return payload, selected


def _args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON configuration file")
    parser.add_argument("--output-dir", help="Fresh local output directory")
    parser.add_argument("--input", help="Frozen token IDs JSON file")
    parser.add_argument("--target-model")
    parser.add_argument("--target-revision", help="HF commit or local revision")
    parser.add_argument("--assistant-model")
    parser.add_argument("--assistant-revision")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--attention-backend")
    parser.add_argument("--methods", help="Comma-separated ar,pad,split_fused_ragged")
    parser.add_argument("--batch-sizes", help="Comma-separated positive sizes")
    parser.add_argument("--gammas", help="Comma-separated positive draft lengths")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--input-count", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workload", choices=("similar", "mixed"))
    parser.add_argument("--score", dest="score", action="store_true")
    parser.add_argument("--no-score", dest="score", action="store_false")
    parser.set_defaults(score=None)
    parser.add_argument("--plan", action="store_true", help="Validate config and inputs without models or GPU")
    options = parser.parse_args(argv)
    config_path = _path(options.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    allowed = {
        "input", "output_dir", "target_model", "target_revision", "assistant_model",
        "assistant_revision", "device", "dtype", "attention_backend", "methods",
        "batch_sizes", "gammas", "max_new_tokens", "input_count", "repetitions",
        "seed", "workload", "score",
    }
    if set(config) - allowed:
        raise ValueError(f"Unknown configuration keys: {sorted(set(config) - allowed)}")
    for key in allowed:
        current = getattr(options, key)
        if current is None:
            setattr(options, key, config.get(key))
    missing = [key for key in allowed - {"score"} if getattr(options, key) is None]
    if missing:
        raise ValueError(f"Missing required settings: {sorted(missing)}")
    options.config_path = config_path
    input_path = Path(options.input).expanduser()
    if not input_path.is_absolute():
        candidates = [Path.cwd() / input_path, config_path.parent / input_path,
                      config_path.parent.parent / input_path, ROOT / input_path]
        input_path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    options.input = input_path.resolve()
    options.output_dir = _path(options.output_dir)
    options.methods = _csv(options.methods)
    options.batch_sizes = _csv(options.batch_sizes, int)
    options.gammas = _csv(options.gammas, int)
    if any(method not in METHODS for method in options.methods):
        raise ValueError(f"Methods must be selected from {METHODS}")
    if any(size < 1 for size in options.batch_sizes) or any(gamma < 1 for gamma in options.gammas):
        raise ValueError("Batch sizes and draft lengths must be positive")
    if options.max_new_tokens < 1 or options.input_count < 1 or options.repetitions < 1:
        raise ValueError("Token cap, input count, and repetitions must be positive")
    if options.workload not in {"similar", "mixed"}:
        raise ValueError("Workload must be similar or mixed")
    if options.dtype not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported dtype")
    if options.score and "humaneval" not in options.input.name.lower():
        raise ValueError("HumanEval scoring requires a frozen HumanEval input file")
    return options


def _preflight(options) -> tuple[dict, list[dict]]:
    payload, records = _load_inputs(options.input, options.input_count, options.workload)
    if options.score and [r["source_id"] for r in records] != [
        f"HumanEval/{index}" for index in range(len(records))
    ]:
        raise ValueError("HumanEval scoring requires the first tasks in official order")
    if options.score and importlib.util.find_spec("human_eval") is None and not options.plan:
        raise RuntimeError("Install the benchmark extra: uv sync --frozen --extra benchmark")
    if options.output_dir.exists() and any(options.output_dir.iterdir()) and not options.plan:
        raise FileExistsError(f"Output directory is not empty: {options.output_dir}")
    return payload, records


def _summary(options, payload, records) -> dict:
    return {
        "config": str(options.config_path), "input": str(options.input),
        "input_sha256": payload["sha256"], "input_count": len(records),
        "first_source_id": records[0]["source_id"],
        "last_source_id": records[-1]["source_id"],
        "target_model": options.target_model, "target_revision": options.target_revision,
        "assistant_model": options.assistant_model, "assistant_revision": options.assistant_revision,
        "device": options.device, "dtype": options.dtype,
        "attention_backend": options.attention_backend,
        "methods": options.methods, "batch_sizes": options.batch_sizes,
        "gammas": options.gammas, "max_new_tokens": options.max_new_tokens,
        "repetitions": options.repetitions, "workload": options.workload,
        "score": bool(options.score), "output_dir": str(options.output_dir),
        "configurations": len(options.batch_sizes) * sum(
            1 if method == "ar" else len(options.gammas) for method in options.methods
        ),
    }


def _runtime(options, payload):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bass.integration import same_tokenizer_validation

    if options.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(options.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but it is not available")
    dtype = getattr(torch, options.dtype)
    tokenizer = AutoTokenizer.from_pretrained(options.target_model, revision=options.target_revision)
    assistant_tokenizer = AutoTokenizer.from_pretrained(
        options.assistant_model, revision=options.assistant_revision
    ) if any(method != "ar" for method in options.methods) else None
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    if assistant_tokenizer is not None and assistant_tokenizer.pad_token_id is None:
        assistant_tokenizer.pad_token_id = assistant_tokenizer.eos_token_id
    if payload["tokenizer"] != options.target_model:
        frozen_tokenizer = AutoTokenizer.from_pretrained(payload["tokenizer"])
        if (frozen_tokenizer.get_vocab() != tokenizer.get_vocab()
                or frozen_tokenizer.chat_template != tokenizer.chat_template
                or frozen_tokenizer.eos_token_id != tokenizer.eos_token_id):
            raise ValueError("Frozen input tokenizer differs from the target tokenizer")
    same_encoding = assistant_tokenizer is not None and (
        tokenizer.get_vocab() == assistant_tokenizer.get_vocab()
        and tokenizer.special_tokens_map == assistant_tokenizer.special_tokens_map
        and tokenizer.chat_template == assistant_tokenizer.chat_template
    )
    if assistant_tokenizer is not None and not same_encoding:
        raise ValueError("Target and assistant tokenizers differ")
    load = {"dtype": dtype, "attn_implementation": options.attention_backend}
    target = AutoModelForCausalLM.from_pretrained(
        options.target_model, revision=options.target_revision, **load
    ).to(device).eval()
    assistant = None
    if assistant_tokenizer is not None:
        assistant = AutoModelForCausalLM.from_pretrained(
            options.assistant_model, revision=options.assistant_revision, **load
        ).to(device).eval()
        assistant.generation_config.do_sample = False
        assistant.generation_config.num_beams = 1
        assistant.generation_config.temperature = None
        assistant.generation_config.top_p = None
        assistant.generation_config.top_k = None
        assistant.generation_config.num_assistant_tokens_schedule = "constant"
        assistant.generation_config.assistant_confidence_threshold = 0.0
    return dict(
        torch=torch, transformers=transformers, tokenizer=tokenizer,
        assistant_tokenizer=assistant_tokenizer, target=target, assistant=assistant,
        same_tokenizer_validation=same_tokenizer_validation,
        same_encoding=same_encoding, device=device,
    )


class _RoundEvents:
    def __init__(self, torch, device, record_acceptance: bool):
        self.torch = torch
        self.device = device
        self.record_acceptance = record_acceptance
        self.events = []
        self.unfinished = []
        self.first_counts = None
        self.active = []
        self.accepted = []
        self.proposed = []
        self.committed = []

    def _event(self):
        if self.device.type == "cuda":
            event = self.torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def __call__(self, record):
        stage = record["stage"]
        if stage == "round_start" and self.record_acceptance:
            self.active.append(record["unfinished_sequences"].detach().bool().clone())
        elif stage == "per_row_acceptance" and self.record_acceptance:
            lengths = record["accepted_lengths"].detach().clone()
            drafts = record["raw_n_matches"].detach().clone()
            active = lengths > 0
            self.accepted.append(self.torch.minimum(drafts, lengths))
            self.proposed.append(active.long() * int(record["candidate_length"]))
            self.committed.append(lengths)
        elif stage == "stopping_output":
            self.events.append(self._event())
            self.unfinished.append(record["unfinished_sequences"].detach().clone())
            if self.first_counts is None:
                self.first_counts = record["generated_counts"].detach().clone()

    def acceptance(self):
        if not self.record_acceptance:
            return None
        if not (len(self.active) == len(self.accepted) == len(self.proposed) == len(self.committed)):
            raise RuntimeError("Round acceptance event counts differ")
        active = self.torch.stack(self.active).cpu().bool()
        accepted = self.torch.stack(self.accepted).cpu()
        proposed = self.torch.stack(self.proposed).cpu()
        committed = self.torch.stack(self.committed).cpu()
        result = {}
        for phase, selected in (("e2e", slice(None)), ("first", slice(0, 1)), ("later", slice(1, None))):
            mask = active[selected]
            lengths = accepted[selected][mask].tolist()
            result[phase] = {
                "rounds": int(mask.shape[0]),
                "request_rounds": len(lengths),
                "accepted_draft_tokens": sum(lengths),
                "proposed_draft_tokens": int(proposed[selected][mask].sum()),
                "committed_tokens": int(committed[selected][mask].sum()),
                "accepted_draft_length_histogram": {
                    str(length): lengths.count(length) for length in sorted(set(lengths))
                },
            }
        return result


def _measure_batch(runtime, rows, options, method: str, gamma: int | None):
    from transformers import StoppingCriteria, StoppingCriteriaList

    from bass import _pad_assisted_decoding, _split_assisted_decoding, patched_assisted_decoder
    import bass.pad_assisted_decoding as pad_module
    from bass.split_assisted_decoding import split_attention_ablation
    from bass_cli import ModelStack, _encode, _extract_generated, _generation_config

    torch, device = runtime["torch"], runtime["device"]
    stack = ModelStack(runtime["tokenizer"], runtime["target"], runtime["assistant"], device)
    token_ids = [row[f"{options.workload}_ids"] for row in rows]
    encoded = _encode(stack, token_ids, raw_text=False)
    config = _generation_config(
        stack, max_new_tokens=options.max_new_tokens,
        gamma=gamma or options.gammas[0], adaptive=False,
    )
    config.num_assistant_tokens = gamma or options.gammas[0]
    config.return_dict_in_generate = False
    config.bass_adaptive_draft_length = False
    rounds = _RoundEvents(torch, device, method != "ar")

    class ARSteps(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            rounds.events.append(rounds._event())
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    old_flow = pad_module.PAD_FLOW_TRACE
    old_holes = pad_module.PAD_KEEP_TARGET_CACHE_HOLES
    old_gamma = runtime["assistant"].generation_config.num_assistant_tokens if runtime["assistant"] else None
    generation = dict(encoded)
    generation["generation_config"] = config
    if method == "ar":
        generation["stopping_criteria"] = StoppingCriteriaList([ARSteps()])
    else:
        generation["assistant_model"] = runtime["assistant"]
        runtime["assistant"].generation_config.num_assistant_tokens = gamma
        pad_module.PAD_FLOW_TRACE = rounds
        pad_module.PAD_KEEP_TARGET_CACHE_HOLES = True

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = rounds._event()
    try:
        with ExitStack() as contexts, torch.inference_mode():
            if method != "ar":
                decoder = _pad_assisted_decoding if method == "pad" else _split_assisted_decoding
                contexts.enter_context(patched_assisted_decoder(runtime["target"], decoder))
                contexts.enter_context(runtime["same_tokenizer_validation"](
                    runtime["target"], runtime["assistant"], runtime["tokenizer"],
                    runtime["assistant_tokenizer"], encoding_equal_at_load=runtime["same_encoding"]
                ))
                if method == "split_fused_ragged":
                    contexts.enter_context(split_attention_ablation("fused_ragged"))
            output = runtime["target"].generate(**generation)
    finally:
        pad_module.PAD_FLOW_TRACE = old_flow
        pad_module.PAD_KEEP_TARGET_CACHE_HOLES = old_holes
        if runtime["assistant"] is not None:
            runtime["assistant"].generation_config.num_assistant_tokens = old_gamma
    end = rounds._event()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    def seconds(event):
        return start.elapsed_time(event) / 1000.0 if device.type == "cuda" else event - start

    elapsed = seconds(end)
    generated = _extract_generated(stack, output, encoded, options.max_new_tokens)
    if not rounds.events:
        raise RuntimeError("No generation-step or speculative-round events were recorded")
    first_seconds = seconds(rounds.events[0])
    later_seconds = elapsed - first_seconds
    if method == "ar":
        first_tokens = len(generated)
        completions = [seconds(rounds.events[len(tokens) - 1]) for tokens in generated]
        acceptance = None
    else:
        first_tokens = sum(rounds.first_counts.cpu().tolist())
        unfinished = torch.stack(rounds.unfinished).cpu().bool()
        completions = []
        for row in range(len(generated)):
            indices = (~unfinished[:, row]).nonzero().flatten()
            if len(indices) == 0:
                raise RuntimeError(f"Request {row} has no finishing-round event")
            completions.append(seconds(rounds.events[int(indices[0])]))
        acceptance = rounds.acceptance()
        if acceptance["e2e"]["committed_tokens"] != sum(map(len, generated)):
            raise RuntimeError("Accepted/committed token count differs from outputs")
    return dict(
        generated=generated,
        source_ids=[row["source_id"] for row in rows],
        prompt_token_counts=[len(ids) for ids in token_ids],
        generated_token_counts=[len(tokens) for tokens in generated],
        completion_seconds=completions, batch_elapsed_seconds=elapsed,
        first_round_seconds=first_seconds, first_round_generated_tokens=first_tokens,
        later_seconds=later_seconds,
        later_generated_tokens=sum(map(len, generated)) - first_tokens,
        acceptance_summary=acceptance,
    )


def _score(completion_paths: dict, task_count: int, output_dir: Path) -> Path:
    from human_eval.data import read_problems, stream_jsonl
    from human_eval.evaluation import evaluate_functional_correctness
    from experiments.timing.humaneval_score import _completion_for_humaneval

    problems = read_problems()
    task_ids = [f"HumanEval/{i}" for i in range(task_count)]
    if not set(task_ids).issubset(problems):
        raise ValueError("Official HumanEval tasks do not match frozen input IDs")
    problem_file = None
    if task_count != len(problems):
        problem_file = output_dir / "selected_humaneval_problems.jsonl"
        with problem_file.open("w", encoding="utf-8") as handle:
            for task_id in task_ids:
                handle.write(json.dumps(problems[task_id], ensure_ascii=False) + "\n")
    scores = []
    for (workload, batch, method, gamma, repetition), path in completion_paths.items():
        samples = list(stream_jsonl(str(path)))
        if [sample["task_id"] for sample in samples] != task_ids:
            raise ValueError(f"Completion order/count differs from official HumanEval: {path}")
        normalized = path.with_suffix(".normalized.jsonl")
        with normalized.open("w", encoding="utf-8") as handle:
            for sample in samples:
                code = _completion_for_humaneval(
                    sample["completion"], problems[sample["task_id"]]["entry_point"]
                )
                handle.write(json.dumps({"task_id": sample["task_id"], "completion": code}) + "\n")
        kwargs = {"problem_file": str(problem_file)} if problem_file else {}
        estimate = evaluate_functional_correctness(
            str(normalized), k=[1], n_workers=4, timeout=3.0, **kwargs
        )
        scores.append(dict(
            workload=workload, batch_size=batch, method=method, gamma=gamma,
            repetition=repetition, pass_at_1=float(estimate["pass@1"]),
            samples=str(path), evaluated_samples=str(normalized),
        ))
        print(f"SCORE method={method} gamma={gamma} BS={batch} pass@1={estimate['pass@1']:.4f}", flush=True)
    path = output_dir / "scores.json"
    path.write_text(json.dumps({"task_count": task_count, "scores": scores}, indent=2) + "\n")
    return path


def _write_table(output_dir: Path, raw_path: Path, score_path: Path | None) -> None:
    import csv
    from experiments.timing.aggregate_raw_timing import aggregate

    rows = aggregate(raw_path, score_path)
    if not rows:
        raise RuntimeError("No timing configurations were aggregated")
    with (output_dir / "table_by_method.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    columns = [
        "methods", "draft length", "batch size", "e2e throughput", "e2e speedup vs ar",
        "first round throughput", "first round speedup vs ar",
        "after first round throughput", "after first round speedup vs ar",
        "acceptance length", "pass@1",
        "mean PTL first (ms/token)", "mean PTL first speedup vs ar",
        "mean PTL last (ms/token)", "mean PTL last speedup vs ar",
        "mean PTL all (ms/token)", "mean PTL all speedup vs ar",
    ]
    with (output_dir / "table_extended.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            method, gamma = row["methods"], row["gamma"]
            label = f"{method} (gamma={gamma})" if method != "ar" else "ar"
            writer.writerow({
                key: (label if key == "methods" else gamma if key == "draft length"
                      else row[key]) for key in columns
            })
    print(f"Saved {len(rows)} configurations to {output_dir / 'table_extended.csv'}", flush=True)


def _run(options, payload, records) -> None:
    runtime = _runtime(options, payload)
    torch = runtime["torch"]
    output = options.output_dir
    output.mkdir(parents=True, exist_ok=True)
    completions_dir = output / "completions"
    completions_dir.mkdir()
    gpu = torch.cuda.get_device_name(runtime["device"]) if runtime["device"].type == "cuda" else "CPU"
    git = (subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=False)
           if shutil.which("git") else None)
    environment = dict(
        gpu=gpu, torch=torch.__version__, transformers=runtime["transformers"].__version__,
        git_commit=git.stdout.strip() if git is not None and git.returncode == 0 else None,
        target=options.target_model, target_revision=options.target_revision,
        assistant=options.assistant_model, assistant_revision=options.assistant_revision,
        dtype=options.dtype, attention_backend=options.attention_backend,
        input_sha256=payload["sha256"], input_count=len(records), seed=options.seed,
    )
    protocol = dict(
        methods=options.methods, adaptive_methods=[], adaptive_initial_draft_length=None,
        gammas=options.gammas, repetitions=options.repetitions,
        selected_workload_batch_pairs=[[options.workload, size] for size in options.batch_sizes],
        timed_inputs_by_batch_size={str(size): len(records) for size in options.batch_sizes},
        max_new_tokens=options.max_new_tokens, sampling="greedy",
        all_humaneval_rows=bool(options.score),
        available_test_inputs_per_workload=len(records),
        target_cache_layout="physical_holes",
        timing_boundary="fresh caches through synchronized batch completion",
    )
    raw_path = output / "raw_batches.jsonl"
    completion_paths = {}
    batch_count = 0
    with raw_path.open("w", encoding="utf-8", buffering=1) as raw:
        raw.write(json.dumps(dict(kind="metadata", schema_version=1,
                                  protocol=protocol, environment=environment)) + "\n")
        for batch_size in options.batch_sizes:
            batches = [records[index:index + batch_size]
                       for index in range(0, len(records), batch_size)]
            for method in options.methods:
                for gamma in ([None] if method == "ar" else options.gammas):
                    print(f"WARMUP method={method} gamma={gamma} BS={batch_size}", flush=True)
                    torch.manual_seed(options.seed)
                    if runtime["device"].type == "cuda":
                        torch.cuda.manual_seed_all(options.seed)
                    _measure_batch(runtime, batches[0], options, method, gamma)
                    for repetition in range(options.repetitions):
                        torch.manual_seed(options.seed)
                        if runtime["device"].type == "cuda":
                            torch.cuda.manual_seed_all(options.seed)
                        path = completions_dir / f"{method}_bs{batch_size}_g{gamma or 'none'}_rep{repetition}.jsonl"
                        with path.open("w", encoding="utf-8") as samples:
                            for batch_index, batch in enumerate(batches, 1):
                                measurement = _measure_batch(runtime, batch, options, method, gamma)
                                for source_id, token_ids in zip(
                                    measurement["source_ids"], measurement.pop("generated"), strict=True
                                ):
                                    samples.write(json.dumps(dict(
                                        task_id=source_id,
                                        completion=runtime["tokenizer"].decode(
                                            token_ids, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False,
                                        ),
                                        generated_token_ids=token_ids,
                                    ), ensure_ascii=False) + "\n")
                                raw.write(json.dumps(dict(
                                    kind="batch", gpu=gpu, method=method, gamma=gamma,
                                    workload=options.workload, batch_size=batch_size,
                                    repetition=repetition, input_batch=batch_index,
                                    **measurement,
                                ), separators=(",", ":")) + "\n")
                                batch_count += 1
                                if batch_index == len(batches) or batch_index % 10 == 0:
                                    print(f"TIMING method={method} gamma={gamma} BS={batch_size} "
                                          f"rep={repetition} batches={batch_index}/{len(batches)}", flush=True)
                        completion_paths[options.workload, batch_size, method, gamma, repetition] = path
        raw.write(json.dumps(dict(kind="complete", batch_records=batch_count)) + "\n")
    score_path = _score(completion_paths, len(records), output) if options.score else None
    _write_table(output, raw_path, score_path)
    (output / "run.json").write_text(json.dumps(dict(
        environment=environment, protocol=protocol,
        config_file=str(options.config_path), input_file=str(options.input),
        raw_batches=str(raw_path),
        scores=str(score_path) if score_path else None,
        table=str(output / "table_extended.csv"),
    ), indent=2) + "\n")
    print(f"COMPLETE: {output}", flush=True)


def main(argv: list[str] | None = None) -> int:
    options = _args(sys.argv[1:] if argv is None else argv)
    payload, records = _preflight(options)
    plan = _summary(options, payload, records)
    if options.plan:
        print(json.dumps(plan, indent=2))
        return 0
    print(json.dumps(plan, indent=2), flush=True)
    _run(options, payload, records)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
