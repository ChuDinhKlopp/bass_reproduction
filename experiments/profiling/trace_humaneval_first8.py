"""Recreate the exact first eight prompts from the 164-task Kaggle HumanEval run."""

import base64
import hashlib
import json
import zlib
from pathlib import Path

SOURCE_INPUT_SHA256 = "f16e45ae60a463ff30003749e9bf12eca1a8690ac220e1ceb43fa7967a192bbe"
_PAYLOAD_B64 = (
    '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'
    'TdyGvPr8N8ZT2zA='
)


def write_input(path: Path):
    payload = json.loads(zlib.decompress(base64.b64decode(_PAYLOAD_B64)))
    without_hash = {key: value for key, value in payload.items() if key != "sha256"}
    canonical = json.dumps(without_hash, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode()).hexdigest() != payload["sha256"]:
        raise RuntimeError("Embedded HumanEval trace input hash mismatch")
    if payload["source_input_sha256"] != SOURCE_INPUT_SHA256:
        raise RuntimeError("HumanEval trace input provenance mismatch")
    if [row["source_id"] for row in payload["records"]] != [f"HumanEval/{i}" for i in range(8)]:
        raise RuntimeError("Expected the first eight HumanEval tasks")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    print("TRACE HUMAN EVAL INPUTS", path, "source_sha256", SOURCE_INPUT_SHA256,
          "prompt_lengths", [len(row["similar_ids"]) for row in payload["records"]], flush=True)
    return payload
