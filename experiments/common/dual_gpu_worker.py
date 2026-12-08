"""GPU-1 worker for the SPLIT correctness and invariant suite."""

from __future__ import annotations

import copy
import json
import os
import sys
import traceback
from difflib import SequenceMatcher
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from bass.integration import patched_assisted_decoder
from bass.pad_assisted_decoding import _pad_assisted_decoding
from bass.split_assisted_decoding import _split_assisted_decoding
from experiments.common.dual_gpu import SPLIT_DUAL_SUITE


EXPECTED_TRANSFORMERS_VERSION = "5.20.2"
TARGET_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ASSISTANT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 1234
RESULT_PATH = Path(
    os.environ.get("BASS_SPLIT_RESULT_PATH", ROOT / "kaggle-output/bass-split-gpu1-result.json")
)


def _run_source(path: Path, namespace: dict) -> None:
    source = path.read_text()
    exec(compile(source, str(path), "exec"), namespace, namespace)


def main() -> int:
    os.chdir(ROOT)
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"Expected transformers {EXPECTED_TRANSFORMERS_VERSION}, got {transformers.__version__}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "The SPLIT worker must see exactly one GPU through CUDA_VISIBLE_DEVICES; "
            f"found {torch.cuda.device_count()}"
        )

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    print("SPLIT WORKER CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("SPLIT WORKER local device:", torch.cuda.get_device_name(0))
    print("transformers:", transformers.__version__)
    print("torch:", torch.__version__)

    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    assistant_tokenizer = AutoTokenizer.from_pretrained(ASSISTANT_ID)
    same_tokenizer_encoding_at_load = (
        tokenizer.backend_tokenizer.to_str() == assistant_tokenizer.backend_tokenizer.to_str()
    )
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        TARGET_ID, dtype="auto", attn_implementation="sdpa"
    ).to(device).eval()
    assistant_model = AutoModelForCausalLM.from_pretrained(
        ASSISTANT_ID, dtype="auto", attn_implementation="sdpa"
    ).to(device).eval()

    target_cfg = copy.deepcopy(model.generation_config)
    target_cfg.do_sample = False
    target_cfg.num_beams = 1
    target_cfg.num_return_sequences = 1
    target_cfg.temperature = None
    target_cfg.top_p = None
    target_cfg.top_k = None
    target_cfg.repetition_penalty = 1.0
    target_cfg.num_assistant_tokens = 4
    target_cfg.min_new_tokens = 0
    target_cfg.use_cache = True
    target_cfg.pad_token_id = tokenizer.pad_token_id
    target_cfg.eos_token_id = model.generation_config.eos_token_id
    target_cfg.assistant_ensemble_weight = None
    target_cfg.return_dict_in_generate = False

    assistant_cfg = assistant_model.generation_config
    assistant_cfg.do_sample = False
    assistant_cfg.num_beams = 1
    assistant_cfg.temperature = None
    assistant_cfg.top_p = None
    assistant_cfg.top_k = None
    assistant_cfg.num_assistant_tokens = 4
    assistant_cfg.num_assistant_tokens_schedule = "constant"
    assistant_cfg.assistant_confidence_threshold = 0.0

    assert tokenizer.pad_token_id is not None
    assert type(assistant_model) is type(model)

    def patched_decoder(decoding_fn):
        return patched_assisted_decoder(model, decoding_fn)

    def _decode_all(token_ids):
        return tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    namespace = globals().copy()
    namespace.update(
        {
            "DEVICE": device,
            "SEED": SEED,
            "tokenizer": tokenizer,
            "assistant_tokenizer": assistant_tokenizer,
            "SAME_TOKENIZER_ENCODING_AT_LOAD": same_tokenizer_encoding_at_load,
            "model": model,
            "assistant_model": assistant_model,
            "target_cfg": target_cfg,
            "patched_decoder": patched_decoder,
            "_decode_all": _decode_all,
            "SequenceMatcher": SequenceMatcher,
            "escape": escape,
        }
    )
    _run_source(ROOT / "experiments/common/correctness_common.py", namespace)

    failures = []
    completed = []
    for selector in SPLIT_DUAL_SUITE:
        source_name = {
            "split_controlled_semantics": "split_controlled_semantics.py",
            "split_assistant_cache_validation": "split_assistant_cache_validation.py",
            "split_isolation_invariants": "split_isolation_invariants.py",
            "causal_offset_oracle": "causal_offset_oracle.py",
            "split_correctness_32": "split_correctness_32.py",
        }[selector]
        print(f"\nRUN GPU1 EXPERIMENT: {selector}", flush=True)
        try:
            _run_source(ROOT / "experiments" / source_name, namespace)
        except Exception as error:
            traceback.print_exc()
            failures.append(
                {
                    "selector": selector,
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )
            print(f"FAIL GPU1 EXPERIMENT: {selector}", flush=True)
        else:
            completed.append(selector)
            print(f"PASS GPU1 EXPERIMENT: {selector}", flush=True)

    result = {
        "gpu": torch.cuda.get_device_name(0),
        "completed": completed,
        "failures": failures,
        "selectors": list(SPLIT_DUAL_SUITE),
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2))
    print("\nSPLIT WORKER RESULT:", "PASS" if not failures else "FAIL")
    print("SPLIT WORKER RESULT FILE:", RESULT_PATH)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
