"""Build a CPU-only Kaggle notebook that freezes XSum and HumanEval inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _cell(source: str, cell_id: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generator = (ROOT / "experiments/inputs/prepare_frozen_timing_inputs.py").read_text()
    setup = (
        "import subprocess, sys\n"
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', "
        "'transformers==5.20.2', 'jinja2'])\n"
    )
    generate = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"_source = {generator!r}\n"
        "_scope = {'__name__': 'frozen_input_generator', "
        "'__file__': '/kaggle/working/prepare_frozen_timing_inputs.py'}\n"
        "exec(compile(_source, _scope['__file__'], 'exec'), _scope)\n"
        "for _dataset in ('xsum', 'humaneval'):\n"
        "    _output = Path('/kaggle/working') / f'frozen_{_dataset}_inputs.json'\n"
        "    sys.argv = ['prepare_frozen_timing_inputs.py', '--dataset', _dataset, "
        "'--output', str(_output)]\n"
        "    print(f'FREEZE START: {_dataset}', flush=True)\n"
        "    _scope['main']()\n"
        "    _payload = json.loads(_output.read_text())\n"
        "    assert len(_payload['records']) == 80\n"
        "    print(f'FREEZE COMPLETE: {_dataset} {_output} "
        "sha256={_payload[\"sha256\"]}', flush=True)\n"
    )
    notebook = {
        "cells": [_cell(setup, "install-tokenizer"), _cell(generate, "freeze-dataset-inputs")],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (args.output_dir / "freeze_inputs.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    )

    metadata = json.loads((ROOT / "kernel-metadata.json").read_text())
    metadata.update({"code_file": "freeze_inputs.ipynb", "enable_gpu": "false"})
    (args.output_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print("Built CPU-only Kaggle submission:", args.output_dir)


if __name__ == "__main__":
    main()
