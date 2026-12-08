"""Create reusable 80-record CNN/DailyMail, XSum, or HumanEval input artifacts.

Run with an environment containing Transformers 5.20.2 and Jinja2. The output
contains token IDs, source IDs, lengths, split counts, and a content hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer


DATASETS = {
    "cnn_dailymail": ("abisee/cnn_dailymail", "3.0.0", "train", "article", "id"),
    "xsum": ("EdinburghNLP/xsum", "default", "train", "document", "id"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test", "prompt", "task_id"),
}
TOKENIZER_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEV_INPUTS = 16
TEST_INPUTS = 64
TOTAL_INPUTS = DEV_INPUTS + TEST_INPUTS
SIMILAR_LENGTH = 512
MIXED_LENGTHS = (128, 256, 640, 1024)
OUTPUT_PATH = Path(__file__).with_name("frozen_timing_inputs.json")


def _chat_ids(tokenizer, article_ids, article_token_count, instruction):
    excerpt = tokenizer.decode(
        article_ids[:article_token_count],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    encoded = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": instruction + excerpt,
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
    )
    return encoded["input_ids"] if hasattr(encoded, "keys") else encoded


def _fit_prompt(tokenizer, article_ids, target_length, instruction):
    low, high = 0, len(article_ids)
    best = None
    while low <= high:
        middle = (low + high) // 2
        candidate = _chat_ids(tokenizer, article_ids, middle, instruction)
        if len(candidate) <= target_length:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    if best is None or len(best) < target_length - 8:
        return None
    return [int(token_id) for token_id in best]


def _dataset_rows(dataset, config, split, offset, length=100):
    query = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        }
    )
    with urllib.request.urlopen(
        "https://datasets-server.huggingface.co/rows?" + query, timeout=30
    ) as response:
        return json.load(response)["rows"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="cnn_dailymail")
    parser.add_argument("--tokenizer", default=TOKENIZER_ID)
    parser.add_argument("--dev-count", type=int, default=DEV_INPUTS)
    parser.add_argument("--test-count", type=int, default=TEST_INPUTS)
    parser.add_argument("--max-scanned", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    if min(args.dev_count, args.test_count, args.max_scanned) < 1:
        parser.error("counts and --max-scanned must be positive")
    if args.dataset != "cnn_dailymail" and args.output == OUTPUT_PATH:
        parser.error("pass --output so the existing CNN/DailyMail artifact is preserved")

    dataset, config, split, text_field, id_field = DATASETS[args.dataset]
    total = args.dev_count + args.test_count
    instruction = (
        "Complete the following Python function. Return only the continuation of its code.\n\n"
        if args.dataset == "humaneval"
        else "Summarize the following news article clearly and concisely.\n\n"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    records = []
    offset = 0
    while len(records) < total and offset < args.max_scanned:
        page = _dataset_rows(dataset, config, split, offset, min(100, args.max_scanned - offset))
        if not page:
            break
        for item in page:
            offset += 1
            source = item["row"]
            if args.dataset == "humaneval":
                # Truncation changes the programming task; retain the full prompt.
                encoded = tokenizer.apply_chat_template(
                    [{"role": "user", "content": instruction + source[text_field]}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
                similar_ids = mixed_ids = [int(token_id) for token_id in ids]
                mixed_target = len(mixed_ids)
            else:
                article_ids = tokenizer.encode(source[text_field], add_special_tokens=False)
                mixed_target = MIXED_LENGTHS[len(records) % len(MIXED_LENGTHS)]
                similar_ids = _fit_prompt(tokenizer, article_ids, SIMILAR_LENGTH, instruction)
                mixed_ids = _fit_prompt(tokenizer, article_ids, mixed_target, instruction)
                if similar_ids is None or mixed_ids is None:
                    continue
            records.append(
                {
                    "source_id": str(source[id_field]),
                    "similar_ids": similar_ids,
                    "mixed_ids": mixed_ids,
                    "similar_length": len(similar_ids),
                    "mixed_length": len(mixed_ids),
                    "mixed_target": mixed_target,
                }
            )
            if len(records) % 4 == 0 or len(records) == total:
                print(f"Accepted {len(records)}/{total}; scanned {offset}", flush=True)
            if len(records) == total:
                break

    if len(records) != total:
        raise RuntimeError(f"Only accepted {len(records)}/{total} after scanning {offset} rows")

    payload = {
        "dataset": f"{dataset}/{config} {split} streaming",
        "selection": (
            "first deterministic rows; complete function prompts with naturally variable lengths; "
            "similar_ids and mixed_ids identical for schema compatibility"
            if args.dataset == "humaneval"
            else "first deterministic stream rows satisfying both requested token lengths"
        ),
        "tokenizer": args.tokenizer,
        "dev_count": args.dev_count,
        "test_count": args.test_count,
        "records": records,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print("Wrote:", args.output)
    print("Accepted:", len(records), "Scanned:", offset)
    print("SHA256:", payload["sha256"])


if __name__ == "__main__":
    main()
