"""Keep failed Modal attempts while allowing a preempted run ID to retry."""

from __future__ import annotations

import json
from pathlib import Path


def prepare_run_artifacts(artifacts: Path) -> int | None:
    """Return the attempt number, or None if the run already completed.

    Modal retries a preempted function with the same input, including run_id.
    The results Volume survives the preemption, so the directory may exist.
    """
    if not artifacts.exists():
        artifacts.mkdir(parents=True)
        return 1
    if not artifacts.is_dir():
        raise NotADirectoryError(artifacts)

    status_path = artifacts / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("status") == "complete":
            return None

    previous = [entry for entry in artifacts.iterdir() if entry.name != "attempts"]
    attempts_dir = artifacts / "attempts"
    if not previous:
        return len(list(attempts_dir.iterdir())) + 1 if attempts_dir.exists() else 1

    attempts_dir.mkdir(exist_ok=True)
    attempt_number = 1
    while (attempts_dir / f"attempt-{attempt_number}").exists():
        attempt_number += 1
    archived = attempts_dir / f"attempt-{attempt_number}"
    archived.mkdir()
    for entry in previous:
        entry.rename(archived / entry.name)
    return attempt_number + 1


def choose_resume_directory(artifacts: Path, attempt_number: int, resume_run_id: str) -> Path | None:
    """Prefer the latest retry checkpoint, then the explicitly requested run."""
    archived = artifacts / "attempts" / f"attempt-{attempt_number - 1}"
    if attempt_number > 1 and list(archived.glob("*_timing_results.raw_batches.jsonl")):
        return archived
    if resume_run_id:
        source = artifacts.parent / resume_run_id
        if source == artifacts or not source.is_dir():
            raise FileNotFoundError(f"Resume run artifacts not found: {source}")
        return source
    return None


def require_matching_resume_gpu(
    artifacts: Path, resume_run_id: str, gpu_name: str, gpu_memory_bytes: int
) -> None:
    """Reject a resume on different hardware before changing any run artifacts."""
    checkpoints = []
    if resume_run_id:
        checkpoints.append(artifacts.parent / resume_run_id / "status.json")
    if (artifacts / "status.json").is_file():
        checkpoints.append(artifacts / "status.json")
    for status_path in checkpoints:
        if not status_path.is_file():
            raise FileNotFoundError(f"Resume hardware metadata not found: {status_path}")
        status = json.loads(status_path.read_text())
        expected_name = status.get("gpu")
        expected_memory = status.get("gpu_memory_bytes")
        if not expected_name or not expected_memory:
            raise ValueError(f"Resume hardware metadata is incomplete: {status_path}")
        if gpu_name != expected_name or gpu_memory_bytes != expected_memory:
            raise RuntimeError(
                "Resume GPU differs from completed configurations: "
                f"expected {expected_name} ({expected_memory} bytes) from {status_path}, "
                f"got {gpu_name} ({gpu_memory_bytes} bytes). "
                "No benchmark work or result reuse has started."
            )
