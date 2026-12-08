"""Freeze the official HumanEval function prompts with the OPT tokenizer."""

import hashlib
import json
from pathlib import Path


def build_payload(problems, tokenizer, tokenizer_id):
    if len(problems) != 164:
        raise ValueError(f"Expected 164 HumanEval problems, found {len(problems)}")
    records = []
    for task_id in sorted(problems, key=lambda value: int(value.rsplit("/", 1)[-1])):
        ids = [int(value) for value in tokenizer.encode(
            problems[task_id]["prompt"], add_special_tokens=True
        )]
        records.append({
            "source_id": task_id,
            "similar_ids": ids,
            "mixed_ids": ids,
            "similar_length": len(ids),
            "mixed_length": len(ids),
            "mixed_target": len(ids),
        })
    payload = {
        "dataset": "openai/openai_humaneval/openai_humaneval test; official human_eval 1.0.3 prompts",
        "selection": "all 164 test tasks in numeric task order; raw function prompts for OPT code completion",
        "tokenizer": tokenizer_id,
        "dev_count": 0,
        "test_count": 164,
        "records": records,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def write_frozen_opt_humaneval(path: Path, tokenizer_id: str = "facebook/opt-13b"):
    from human_eval.data import read_problems
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    if tokenizer.chat_template is not None:
        raise ValueError("OPT benchmark expects raw HumanEval function prompts")
    payload = build_payload(read_problems(), tokenizer, tokenizer_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    return payload


def write_trace_subset(source_path: Path, destination_path: Path, count: int):
    """Freeze the first `count` rows from the full OPT HumanEval artifact."""
    source = json.loads(source_path.read_text())
    canonical_source = json.dumps(
        {key: value for key, value in source.items() if key != "sha256"},
        sort_keys=True, separators=(",", ":"),
    )
    if hashlib.sha256(canonical_source.encode()).hexdigest() != source.get("sha256"):
        raise ValueError("Full OPT HumanEval input hash mismatch")
    if source.get("test_count") != 164 or len(source.get("records", [])) != 164:
        raise ValueError("Source must contain all 164 HumanEval tasks")
    if count < 1 or count > 164:
        raise ValueError("Trace input count must be between 1 and 164")
    subset = {
        **{key: value for key, value in source.items() if key != "sha256"},
        "selection": f"first {count} official HumanEval function prompts from the full OPT artifact",
        "test_count": count,
        "records": source["records"][:count],
        "source_input_sha256": source["sha256"],
    }
    canonical_subset = json.dumps(subset, sort_keys=True, separators=(",", ":"))
    subset["sha256"] = hashlib.sha256(canonical_subset.encode()).hexdigest()
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_text(json.dumps(subset, separators=(",", ":")) + "\n")
    return subset
