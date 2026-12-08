"""Run the existing timing/trace experiment once per frozen dataset.

Each execution gets its own namespace and dataset-tagged artifacts. Models stay
loaded on the same GPU across both datasets; no decoding code is duplicated.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


DATASETS = ("xsum", "humaneval")
TIMING_SOURCE = Path("experiments/timing/timing_benchmark.py")
MANIFEST = Path("/kaggle/working/bass_xsum_humaneval_trace_manifest.json")
TRACE_ENV = {
    "BASS_TIMING_PROFILE": "trace",
    "BASS_TIMING_METHODS": "pad,batch",
    "BASS_TIMING_COMPILE_FORWARDS": "0",
    "BASS_TIMING_BATCH_SIZES": "4,8",
    "BASS_TRACE_BATCH_SIZES": "4,8",
    "BASS_TRACE_MAX_NEW_TOKENS": "128",
    "BASS_TIMING_WORKLOADS": "similar",
    "BASS_TIMING_GAMMAS": "2,4,6",
    "BASS_TIMING_REPETITIONS": "1",
}


def run(notebook_globals: dict) -> None:
    source = TIMING_SOURCE.read_text()
    original_env = {
        key: os.environ.get(key)
        for key in (*TRACE_ENV, "BASS_TIMING_INPUT_PATH", "BASS_TIMING_DATASET_TAG")
    }
    records = []
    try:
        os.environ.update(TRACE_ENV)
        for dataset in DATASETS:
            input_path = Path("experiments/inputs") / f"frozen_{dataset}_inputs.json"
            if not input_path.is_file():
                raise FileNotFoundError(f"Required Modal input: {input_path}")
            os.environ["BASS_TIMING_INPUT_PATH"] = str(input_path)
            os.environ["BASS_TIMING_DATASET_TAG"] = dataset
            print(f"DATASET TRACE START: {dataset} input={input_path}", flush=True)
            namespace = notebook_globals.copy()
            namespace["__file__"] = str(TIMING_SOURCE)
            exec(compile(source, str(TIMING_SOURCE), "exec"), namespace, namespace)
            result = namespace["timing_results"]
            if result["environment"]["dataset"].lower().find(dataset) < 0:
                raise RuntimeError(f"Trace result dataset mismatch for {dataset}")
            if len(result["configurations"]) != 12:
                raise RuntimeError(
                    f"Expected 12 {dataset} configurations, got {len(result['configurations'])}"
                )
            item = {
                "dataset": result["environment"]["dataset"],
                "input": str(input_path),
                "input_sha256": result["environment"]["input_sha256"],
                "similar_input_length_range": result["protocol"]["input_length_ranges"]["similar"],
                "results": str(namespace["TIMING_RESULT_PATH"]),
                "trace_archive": result["torch_trace"]["archive"],
                "configurations": len(result["configurations"]),
            }
            records.append(item)
            MANIFEST.write_text(json.dumps({"runs": records}, indent=2) + "\n")
            print(f"DATASET TRACE COMPLETE: {dataset} {item}", flush=True)
    finally:
        for key, original in original_env.items():
            if original is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original

    print("TWO DATASET TRACE MANIFEST:", MANIFEST, flush=True)
