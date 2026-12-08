"""Dual-GPU orchestration for the Kaggle correctness notebook."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


PAD_DUAL_SUITE = (
    "acceptance_semantics",
    "assistant_cache_validation",
    "controlled_rejection_eos",
    "pad_remaining_invariants",
    "pad_stopping",
    "correctness_bs1",
    "correctness_bs4",
    "correctness_bs8",
    "case0_diagnostic",
    "adaptive_draft_length",
    "adaptive_fixed_regression",
)

SPLIT_DUAL_SUITE = (
    "split_controlled_semantics",
    "split_assistant_cache_validation",
    "split_isolation_invariants",
    "causal_offset_oracle",
    "split_correctness_32",
)


def _dual_mode_requested(cuda_device_count: int) -> bool:
    mode = os.environ.get("BASS_DUAL_GPU", "auto").strip().lower()
    if mode in {"0", "false", "no", "off"}:
        return False
    if mode in {"1", "true", "yes", "on"}:
        if cuda_device_count < 2:
            raise RuntimeError(
                f"BASS_DUAL_GPU={mode!r} requires two visible GPUs; found {cuda_device_count}"
            )
        return True
    if mode != "auto":
        raise ValueError("BASS_DUAL_GPU must be auto, 0/false, or 1/true")
    return cuda_device_count >= 2


def _worker_visible_device() -> str:
    """Resolve parent-visible GPU 1 for the worker's CUDA_VISIBLE_DEVICES."""

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return "1"
    devices = [item.strip() for item in visible.split(",") if item.strip()]
    if len(devices) < 2:
        raise RuntimeError(
            "Two GPUs are visible to torch, but CUDA_VISIBLE_DEVICES does not contain two entries"
        )
    return devices[1]


def _output_directory() -> Path:
    configured = os.environ.get("BASS_DUAL_OUTPUT_DIR")
    if configured:
        result = Path(configured)
    elif Path("/kaggle/working").is_dir():
        result = Path("/kaggle/working")
    else:
        result = Path("kaggle-output")
    result.mkdir(parents=True, exist_ok=True)
    return result


def launch_split_worker(cuda_device_count: int):
    """Launch SPLIT on physical GPU 1 and select PAD tests in the parent."""

    if not _dual_mode_requested(cuda_device_count):
        return {
            "active": False,
            "process": None,
            "log_handle": None,
            "log_path": None,
            "result_path": None,
        }

    output_dir = _output_directory()
    log_path = output_dir / "bass-split-gpu1.log"
    result_path = output_dir / "bass-split-gpu1-result.json"
    log_handle = log_path.open("w", buffering=1)

    worker_environment = os.environ.copy()
    worker_environment["CUDA_VISIBLE_DEVICES"] = _worker_visible_device()
    worker_environment["PYTHONUNBUFFERED"] = "1"
    worker_environment["BASS_SPLIT_RESULT_PATH"] = str(result_path.resolve())

    process = subprocess.Popen(
        [sys.executable, "-u", "experiments/common/dual_gpu_worker.py"],
        cwd=str(Path.cwd()),
        env=worker_environment,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )

    # The notebook process remains on its default cuda:0. The experiment
    # control cell reads these values after the models have loaded.
    os.environ["BASS_EXPERIMENTS"] = ",".join(PAD_DUAL_SUITE)
    os.environ["BASS_CONTINUE_ON_ERROR"] = "1"

    print("DUAL GPU MODE: active")
    print("GPU 0 parent suite:", ", ".join(PAD_DUAL_SUITE))
    print("GPU 1 worker suite:", ", ".join(SPLIT_DUAL_SUITE))
    print("GPU 1 worker PID:", process.pid)
    print("GPU 1 live log:", log_path)
    return {
        "active": True,
        "process": process,
        "log_handle": log_handle,
        "log_path": log_path,
        "result_path": result_path,
    }


def finish_split_worker(state, parent_failures, poll_seconds: int = 30):
    """Wait for GPU 1, print its log, and persist the combined status."""

    if not state["active"]:
        return {
            "dual_gpu": False,
            "parent_failures": list(parent_failures),
            "split_returncode": None,
            "split_result": None,
        }

    process = state["process"]
    while process.poll() is None:
        print(f"Waiting for GPU 1 SPLIT worker (PID {process.pid}) ...", flush=True)
        time.sleep(poll_seconds)

    state["log_handle"].close()
    split_result = None
    if state["result_path"].exists():
        split_result = json.loads(state["result_path"].read_text())

    print("\n===== GPU 1 SPLIT WORKER LOG =====")
    print(state["log_path"].read_text(), end="")
    print("===== END GPU 1 SPLIT WORKER LOG =====\n")

    combined = {
        "dual_gpu": True,
        "parent_failures": list(parent_failures),
        "split_returncode": process.returncode,
        "split_result": split_result,
        "pad_selectors": list(PAD_DUAL_SUITE),
        "split_selectors": list(SPLIT_DUAL_SUITE),
    }
    combined_path = _output_directory() / "bass-dual-gpu-result.json"
    combined_path.write_text(json.dumps(combined, indent=2))

    print("DUAL GPU RESULT:", "PASS" if not parent_failures and process.returncode == 0 else "FAIL")
    print("GPU 0 PAD failures:", list(parent_failures))
    print("GPU 1 SPLIT return code:", process.returncode)
    print("Combined result:", combined_path)
    return combined
