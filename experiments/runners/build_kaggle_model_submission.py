"""Build a self-contained Kaggle submission for the selected Qwen2.5 target."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = "hf_transformers_pad_batch_1_4_8_twice_all_diffs.ipynb"
SELECTED_EXPERIMENTS = {"timing_benchmark", "humaneval_pass1"}
KAGGLE_SOURCE_LIMIT_BYTES = 1_000_000


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"Expected one occurrence of {old!r}, found {count}")
    return source.replace(old, new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["qwen2.5-3b"])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    notebook = json.loads((ROOT / NOTEBOOK).read_text())
    setup_cells = [
        cell for cell in notebook["cells"]
        if "Qwen2.5-14B benchmark requires Modal A100" in "".join(cell["source"])
    ]
    model_cells = [
        cell for cell in notebook["cells"]
        if "TARGET_ID = 'Qwen/Qwen2.5-14B-Instruct'" in "".join(cell["source"])
    ]
    if len(setup_cells) != 1 or len(model_cells) != 1:
        raise ValueError("Could not identify the unique setup and model cells")

    setup = "".join(setup_cells[0]["source"])
    setup = replace_once(
        setup,
        "# Main HumanEval timing: first 160 tasks, Qwen2.5-14B fixed and adaptive PAD/fused SPLIT plus AR.",
        "# Main HumanEval timing: first 160 tasks, Qwen2.5-3B fixed and adaptive PAD/fused SPLIT plus AR.",
    )
    setup = replace_once(
        setup,
        'if BASS_IS_KAGGLE:\n    raise RuntimeError("Qwen2.5-14B benchmark requires Modal A100; use ./modal_runner/run.sh")',
        'if not BASS_IS_KAGGLE:\n    raise RuntimeError("This Qwen2.5-3B FP16 variant is for Kaggle T4")',
    )
    setup = replace_once(
        setup, 'os.environ["BASS_MODEL_DTYPE"] = "bfloat16"',
        'os.environ["BASS_MODEL_DTYPE"] = "float16"',
    )
    setup = replace_once(
        setup,
        'os.environ["BASS_TIMING_INPUT_PATH"] = "experiments/inputs/frozen_humaneval_all164_7b.json"',
        'os.environ["BASS_TIMING_INPUT_PATH"] = "experiments/inputs/all_humaneval_164_inputs.json"',
    )
    setup = replace_once(
        setup, 'first160_qwen14b_bf16_compiled_',
        'first160_qwen3b_fp16_kaggle_compiled_',
    )
    setup = replace_once(
        setup, '"Modal A100 80GB Qwen2.5-14B/0.5B",',
        '"Kaggle T4 Qwen2.5-3B/0.5B",',
    )
    setup = replace_once(
        setup, '"BF16; AR/PAD/fused SPLIT greedy,',
        '"FP16; AR/PAD/fused SPLIT greedy,',
    )
    setup_cells[0]["source"] = setup.splitlines(keepends=True)

    model = "".join(model_cells[0]["source"])
    model = replace_once(
        model, "TARGET_ID = 'Qwen/Qwen2.5-14B-Instruct'",
        "TARGET_ID = 'Qwen/Qwen2.5-3B-Instruct'",
    )
    model_cells[0]["source"] = model.splitlines(keepends=True)

    input_cells = [
        cell for cell in notebook["cells"]
        if "Required frozen Qwen HumanEval inputs" in "".join(cell["source"])
    ]
    if len(input_cells) != 1:
        raise ValueError("Could not identify the frozen input setup cell")
    input_cells[0]["source"] = (
        "from pathlib import Path\n"
        "from experiments.inputs.all_humaneval_164_inputs import write_input\n"
        "write_input(Path(os.environ['BASS_TIMING_INPUT_PATH']))\n"
    ).splitlines(keepends=True)

    for cell in notebook["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        source = "".join(cell["source"])
        if "The Modal run requests an A100 80GB" in source:
            cell["source"] = (
                "## Load Qwen2.5 models\n\n"
                "This Kaggle submission uses Qwen2.5-3B-Instruct as target and "
                "Qwen2.5-0.5B-Instruct as assistant, both in FP16 with SDPA on a T4. "
                "Timing uses the first 160 HumanEval tasks.\n"
            ).splitlines(keepends=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not any("%%writefile experiments/inputs/all_humaneval_164_inputs.py" in source
               for source in ("".join(cell["source"]) for cell in notebook["cells"])):
        raise ValueError("The notebook must embed the frozen 3B HumanEval inputs")
    notebook["cells"] = [
        cell for cell in notebook["cells"]
        if not ("".join(cell["source"]).startswith("%%experiment ")
                and "".join(cell["source"]).splitlines()[0].split(maxsplit=1)[1]
                not in SELECTED_EXPERIMENTS)
    ]
    found_experiments = {
        "".join(cell["source"]).splitlines()[0].split(maxsplit=1)[1]
        for cell in notebook["cells"]
        if "".join(cell["source"]).startswith("%%experiment ")
    }
    if found_experiments != SELECTED_EXPERIMENTS:
        raise ValueError(f"Expected only {SELECTED_EXPERIMENTS}, found {found_experiments}")
    # kaggle-api joins source arrays and clears outputs before SaveKernel.
    api_notebook = json.loads(json.dumps(notebook))
    for cell in api_notebook["cells"]:
        if cell["cell_type"] == "code" and "outputs" in cell:
            cell["outputs"] = []
        if isinstance(cell.get("source"), list):
            cell["source"] = "".join(cell["source"])
    payload_bytes = len(json.dumps(api_notebook).encode())
    if payload_bytes >= KAGGLE_SOURCE_LIMIT_BYTES:
        raise ValueError(
            f"Kaggle notebook source is {payload_bytes:,} bytes; "
            f"must be below {KAGGLE_SOURCE_LIMIT_BYTES:,}"
        )
    (args.output_dir / NOTEBOOK).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    metadata = json.loads((ROOT / "kernel-metadata.json").read_text())
    (args.output_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Built Kaggle {args.model} FP16 submission: {args.output_dir} "
          f"({payload_bytes:,} API bytes)")


if __name__ == "__main__":
    main()
