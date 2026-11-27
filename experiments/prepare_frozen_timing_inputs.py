"""Create the assignment's reusable 80-record CNN/DailyMail input artifact.

Run with an environment containing Transformers 5.20.2 and Jinja2. The output
contains token IDs, source IDs, lengths, split counts, and a content hash.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer


DATASET = "abisee/cnn_dailymail"
DATASET_CONFIG = "3.0.0"
DATASET_SPLIT = "train"
TOKENIZER_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEV_INPUTS = 16
TEST_INPUTS = 64
TOTAL_INPUTS = DEV_INPUTS + TEST_INPUTS
SIMILAR_LENGTH = 512
MIXED_LENGTHS = (128, 256, 640, 1024)
OUTPUT_PATH = Path(__file__).with_name("frozen_timing_inputs.json")


def _chat_ids(tokenizer, article_ids, article_token_count):
    excerpt = tokenizer.decode(
        article_ids[:article_token_count],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    encoded = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Summarize the following news article clearly and concisely.\n\n"
                + excerpt,
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
    )
    return encoded["input_ids"] if hasattr(encoded, "keys") else encoded


def _fit_prompt(tokenizer, article_ids, target_length):
    low, high = 0, len(article_ids)
    best = None
    while low <= high:
        middle = (low + high) // 2
        candidate = _chat_ids(tokenizer, article_ids, middle)
        if len(candidate) <= target_length:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    if best is None or len(best) < target_length - 8:
        return None
    return [int(token_id) for token_id in best]


def _dataset_rows(offset, length=100):
    query = urllib.parse.urlencode(
        {
            "dataset": DATASET,
            "config": DATASET_CONFIG,
            "split": DATASET_SPLIT,
            "offset": offset,
            "length": length,
        }
    )
    with urllib.request.urlopen(
        "https://datasets-server.huggingface.co/rows?" + query
    ) as response:
        return json.load(response)["rows"]


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    records = []
    offset = 0
    while len(records) < TOTAL_INPUTS:
        page = _dataset_rows(offset)
        if not page:
            raise RuntimeError(f"Dataset ended after {offset} scanned rows")
        for item in page:
            offset += 1
            source = item["row"]
            article_ids = tokenizer.encode(source["article"], add_special_tokens=False)
            mixed_target = MIXED_LENGTHS[len(records) % len(MIXED_LENGTHS)]
            similar_ids = _fit_prompt(tokenizer, article_ids, SIMILAR_LENGTH)
            mixed_ids = _fit_prompt(tokenizer, article_ids, mixed_target)
            if similar_ids is None or mixed_ids is None:
                continue
            records.append(
                {
                    "source_id": str(source["id"]),
                    "similar_ids": similar_ids,
                    "mixed_ids": mixed_ids,
                    "similar_length": len(similar_ids),
                    "mixed_length": len(mixed_ids),
                    "mixed_target": mixed_target,
                }
            )
            if len(records) == TOTAL_INPUTS:
                break

    payload = {
        "dataset": "abisee/cnn_dailymail/3.0.0 train streaming",
        "selection": "first deterministic stream rows satisfying both requested token lengths",
        "tokenizer": TOKENIZER_ID,
        "dev_count": DEV_INPUTS,
        "test_count": TEST_INPUTS,
        "records": records,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    OUTPUT_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    print("Wrote:", OUTPUT_PATH)
    print("Accepted:", len(records), "Scanned:", offset)
    print("SHA256:", payload["sha256"])


if __name__ == "__main__":
    main()
