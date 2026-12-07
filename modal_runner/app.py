"""Submit the BASS notebook to a Modal A100 80GB and keep artifacts.

Run from the repository root with ``./modal_runner/run.sh EXPERIMENT_SELECTOR``.
"""

import ast
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_NAME = "hf_transformers_pad_batch_1_4_8_twice_all_diffs.ipynb"
RESULTS_VOLUME_NAME = "bass-modal-notebook-results"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync(uv_project_dir=".", extras=["notebook"])
    .run_commands(
        "uv pip install --python /.uv/.venv/bin/python "
        "--index https://wheels.astral.sh/simple/cu130/ "
        "'flash-attn==2.8.3+cu.13.0.torch.2.11'"
    )
    .env({
        "HF_HOME": "/hf-cache",
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": "60",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_file(str(ROOT / NOTEBOOK_NAME), f"/bundle/{NOTEBOOK_NAME}")
    .add_local_dir(str(ROOT / "bass"), "/bundle/bass", ignore=["**/__pycache__/**", "*.pyc"])
    .add_local_dir(str(ROOT / "experiments"), "/bundle/experiments", ignore=["**/__pycache__/**", "*.pyc"])
    .add_local_dir(str(ROOT / "legacy"), "/bundle/legacy", ignore=["**/__pycache__/**", "*.pyc"])
    .add_local_dir(str(ROOT / "modal_runner"), "/bundle/modal_runner", ignore=["**/__pycache__/**", "output/**", "*.pyc"])
    .add_local_file(str(ROOT / "bass_cli.py"), "/bundle/bass_cli.py")
    .add_local_file(str(ROOT / "plot_results.py"), "/bundle/plot_results.py")
)

app = modal.App("bass-notebook-a100")
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True, version=2)
hf_cache_volume = modal.Volume.from_name("bass-modal-hf-cache", create_if_missing=True, version=2)


def _notebook_model_ids(notebook: dict) -> tuple[str, str]:
    """Read the actual model choices rather than maintaining a second model list."""
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if not source.startswith("from transformers import AutoModelForCausalLM, AutoTokenizer\n"):
            continue
        values = {}
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = statement.targets[0]
                if isinstance(target, ast.Name) and target.id in {"TARGET_ID", "ASSISTANT_ID"}:
                    values[target.id] = ast.literal_eval(statement.value)
        if set(values) == {"TARGET_ID", "ASSISTANT_ID"}:
            return values["TARGET_ID"], values["ASSISTANT_ID"]
    raise ValueError("Could not find target and assistant model IDs in the notebook")


def _resume_model_revisions(resume_run_id: str, model_ids: tuple[str, str]) -> dict[str, str]:
    """Pin the exact Hub commits prefetched for the interrupted run."""
    log_path = ROOT / "modal_runner" / "output" / resume_run_id / "submit.log"
    if not log_path.is_file():
        raise FileNotFoundError(f"Original model revision log not found: {log_path}")
    revisions = dict(re.findall(r"^PREFETCH MODEL (\S+) revision=([0-9a-f]{40})\b", log_path.read_text(), re.MULTILINE))
    missing = set(model_ids) - revisions.keys()
    if missing:
        raise ValueError(f"Original model revisions not found for: {sorted(missing)}")
    return {model_id: revisions[model_id] for model_id in model_ids}


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=12 * 60 * 60,
    volumes={"/hf-cache": hf_cache_volume},
)
def prefetch_models(model_ids: tuple[str, str]) -> dict:
    """Populate the shared Hub cache before any GPU container is started."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    revisions = {}
    for repo_id in dict.fromkeys(model_ids):
        info = api.model_info(repo_id)
        files = sorted(
            sibling.rfilename
            for sibling in info.siblings
            if sibling.rfilename.endswith((".json", ".jinja", ".model", ".safetensors", ".txt"))
            or (sibling.rfilename.startswith("pytorch_model") and sibling.rfilename.endswith(".bin"))
        )
        if not files or not any(
            name.endswith(".safetensors") or (name.startswith("pytorch_model") and name.endswith(".bin"))
            for name in files
        ):
            raise RuntimeError(f"No model weights found for {repo_id}")
        print(f"PREFETCH MODEL {repo_id} revision={info.sha} files={len(files)}", flush=True)
        for index, filename in enumerate(files, 1):
            print(f"PREFETCH START {repo_id} {index}/{len(files)} {filename}", flush=True)
            try:
                path = hf_hub_download(repo_id, filename, revision="main", cache_dir="/hf-cache/hub")
            except Exception as error:
                raise RuntimeError(f"CPU prefetch failed for {repo_id}/{filename}") from error
            hf_cache_volume.commit()
            print(f"PREFETCH DONE {filename} bytes={Path(path).stat().st_size}", flush=True)
        revisions[repo_id] = info.sha
    print("CPU PREFETCH COMPLETE", flush=True)
    return revisions


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=12 * 60 * 60,
    volumes={"/modal-results": results_volume, "/hf-cache": hf_cache_volume},
)
def execute_notebook(
    run_id: str, experiments: str, mode: str, resume_run_id: str = "",
    model_revisions: dict[str, str] | None = None,
) -> dict:
    import os
    import shutil
    import traceback

    import nbformat
    import torch
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    sys.path.insert(0, "/bundle")
    from modal_runner.artifact_attempts import (
        choose_resume_directory, prepare_run_artifacts, require_matching_resume_gpu,
    )
    from modal_runner.prepare import prepare_notebook

    artifacts = Path("/modal-results/runs") / run_id
    if (artifacts / "status.json").is_file():
        previous_status = json.loads((artifacts / "status.json").read_text())
        if previous_status.get("status") == "complete":
            return previous_status
    if resume_run_id or (artifacts / "status.json").is_file():
        assigned_gpu = torch.cuda.get_device_properties(0)
        require_matching_resume_gpu(
            artifacts, resume_run_id, assigned_gpu.name, assigned_gpu.total_memory
        )
    if model_revisions:
        model_ids = _notebook_model_ids(json.loads((Path("/bundle") / NOTEBOOK_NAME).read_text()))
        if set(model_revisions) != set(model_ids):
            raise ValueError("Resume model revisions do not match notebook model IDs")
        os.environ["BASS_TARGET_REVISION"] = model_revisions[model_ids[0]]
        os.environ["BASS_ASSISTANT_REVISION"] = model_revisions[model_ids[1]]
    else:
        os.environ.pop("BASS_TARGET_REVISION", None)
        os.environ.pop("BASS_ASSISTANT_REVISION", None)

    work = Path("/work") / run_id / "bass"
    work.mkdir(parents=True, exist_ok=True)
    for directory in ("bass", "experiments", "legacy"):
        shutil.copytree(Path("/bundle") / directory, work / directory, dirs_exist_ok=True)
    for filename in ("bass_cli.py", "plot_results.py"):
        shutil.copy2(Path("/bundle") / filename, work / filename)

    attempt_number = prepare_run_artifacts(artifacts)
    if attempt_number is None:
        return json.loads((artifacts / "status.json").read_text())
    resume_directory = choose_resume_directory(artifacts, attempt_number, resume_run_id)
    if resume_directory is not None:
        if not resume_directory.is_dir():
            raise FileNotFoundError(f"Resume run artifacts not found: {resume_directory}")
        os.environ["BASS_TIMING_RESUME_PATH"] = str(resume_directory)
    else:
        os.environ.pop("BASS_TIMING_RESUME_PATH", None)
    kaggle_dir = Path("/kaggle")
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    kaggle_working = kaggle_dir / "working"
    if kaggle_working.is_symlink():
        kaggle_working.unlink()
    elif kaggle_working.exists():
        raise RuntimeError(f"Expected a runner-owned symlink at {kaggle_working}")
    kaggle_working.symlink_to(artifacts, target_is_directory=True)

    selected = prepare_notebook(
        Path("/bundle") / NOTEBOOK_NAME,
        work / NOTEBOOK_NAME,
        experiments,
        mode,
    )
    notebook = nbformat.read(work / NOTEBOOK_NAME, as_version=4)
    kernel_spec_dir = work / "kernel-spec"
    kernel_spec_dir.mkdir()
    (kernel_spec_dir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "BASS Modal Python",
        "language": "python",
    }))
    KernelSpecManager().install_kernel_spec(str(kernel_spec_dir), kernel_name="bass-modal", user=True)

    class StreamingClient(NotebookClient):
        def process_message(self, msg, cell, cell_index):
            message_type = msg.get("msg_type")
            if message_type == "stream":
                emit(msg["content"].get("text", ""))
            elif message_type == "error":
                emit("\n".join(msg["content"].get("traceback", [])) + "\n")
            return super().process_message(msg, cell, cell_index)

    log_path = artifacts / "execution.log"
    status = {
        "run_id": run_id,
        "attempt": attempt_number,
        "resume_from": str(resume_directory) if resume_directory is not None else None,
        "experiments": selected,
        "mode": mode,
        "requested_gpu": "A100-80GB",
        "gpu": None,
        "gpu_memory_bytes": None,
        "status": "running",
    }
    failure = None
    with log_path.open("w", buffering=1) as log:
        def emit(message):
            print(message, end="" if message.endswith("\n") else "\n", flush=True)
            log.write(message)
            if not message.endswith("\n"):
                log.write("\n")

        emit(f"MODAL RUN {run_id}: attempt={attempt_number} resume_from={resume_directory} "
             f"selectors={','.join(selected)} mode={mode}\n")
        try:
            gpu = torch.cuda.get_device_properties(0)
            status["gpu"] = gpu.name
            status["gpu_memory_bytes"] = gpu.total_memory
            emit(f"GPU: {gpu.name}, memory={gpu.total_memory / 2**30:.1f} GiB\n")
            if "A100" not in gpu.name or gpu.total_memory < 72 * 2**30:
                raise RuntimeError(
                    f"Expected an A100 80GB, got {gpu.name} with {gpu.total_memory} bytes"
                )
            client = StreamingClient(
                notebook,
                kernel_name="bass-modal",
                timeout=None,
                resources={"metadata": {"path": str(work)}},
                on_cell_start=lambda cell, cell_index: emit(
                    f"CELL {cell_index + 1}/{len(notebook.cells)}: "
                    f"{str(cell.get('source', '')).splitlines()[0][:100] if cell.get('source') else '(empty)'}\n"
                ),
            )
            client.execute()
            status["status"] = "complete"
            emit("NOTEBOOK COMPLETE\n")
        except BaseException as exc:
            status["status"] = "failed"
            status["error"] = f"{type(exc).__name__}: {exc}"
            failure = exc
            emit(traceback.format_exc())
        finally:
            nbformat.write(notebook, artifacts / "executed.ipynb")
            (artifacts / "status.json").write_text(json.dumps(status, indent=2) + "\n")

    results_volume.commit()
    hf_cache_volume.commit()
    if failure is not None:
        raise RuntimeError(f"Notebook failed; inspect runs/{run_id}/execution.log") from failure
    return status


@app.local_entrypoint()
def main(
    experiments: str = "timing_benchmark,humaneval_pass1",
    run_id: str = "",
    prefetch_only: bool = False,
    skip_prefetch: bool = False,
    mode: str = "eager",
    resume_run_id: str = "",
):
    sys.path.insert(0, str(ROOT))
    from modal_runner.prepare import available_experiments

    notebook = json.loads((ROOT / NOTEBOOK_NAME).read_text())
    valid = available_experiments(notebook)
    selected = [part.strip() for part in experiments.split(",") if part.strip()]
    if not selected or (set(selected) - valid - {"all"}):
        raise ValueError(f"Unknown or empty selector; available: {sorted(valid)}")
    if mode not in {"compiled", "eager"}:
        raise ValueError("mode must be 'compiled' or 'eager'")
    if prefetch_only and skip_prefetch:
        raise ValueError("--prefetch-only and --skip-prefetch are mutually exclusive")
    if resume_run_id and not all(character.isalnum() or character in "-_" for character in resume_run_id):
        raise ValueError("resume_run_id may contain only letters, digits, hyphens, and underscores")
    if resume_run_id and (prefetch_only or "timing_benchmark" not in selected):
        raise ValueError("Resume requires the timing_benchmark experiment")
    model_ids = _notebook_model_ids(notebook)
    model_revisions = _resume_model_revisions(resume_run_id, model_ids) if resume_run_id else {}
    if model_revisions:
        print(f"Pinning resume model revisions: {model_revisions}", flush=True)
    if not skip_prefetch:
        print(f"CPU model prefetch: {model_ids}", flush=True)
        revisions = prefetch_models.remote(model_ids)
        print(f"Model cache ready: {revisions}", flush=True)
    else:
        print(f"Skipping model prefetch; expecting cached models: {model_ids}", flush=True)
    if prefetch_only:
        return
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    if not all(character.isalnum() or character in "-_" for character in run_id):
        raise ValueError("run_id may contain only letters, digits, hyphens, and underscores")
    print(f"Modal A100 run ID: {run_id}, mode: {mode}", flush=True)
    try:
        result = execute_notebook.remote(run_id, experiments, mode, resume_run_id, model_revisions)
    except Exception:
        print(f"Artifacts: modal volume get {RESULTS_VOLUME_NAME} runs/{run_id} modal_runner/output/{run_id}", flush=True)
        raise
    print(json.dumps(result, indent=2), flush=True)
    print(f"Artifacts: modal volume get {RESULTS_VOLUME_NAME} runs/{run_id} modal_runner/output/{run_id}", flush=True)
