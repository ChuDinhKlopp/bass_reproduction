"""Synchronize benchmark modules and the frozen-input asset into the notebook."""

from __future__ import annotations

import base64
import argparse
import json
import textwrap
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "hf_transformers_pad_batch_1_4_8_twice_all_diffs.ipynb"
FROZEN_INPUTS = ROOT / "experiments/inputs/frozen_timing_inputs.json"


def _source_lines(source):
    return source.splitlines(keepends=True)


def _replace_experiment_cell(cells, selector, module_path):
    prefix = f"%%experiment {selector}\n"
    source = prefix + (ROOT / module_path).read_text()
    matches = [cell for cell in cells if "".join(cell.get("source", [])).startswith(prefix)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {selector} cell, found {len(matches)}")
    matches[0]["source"] = _source_lines(source)


def _asset_cells(input_path):
    payload = json.loads(input_path.read_text())
    compressed = zlib.compress(input_path.read_bytes(), level=9)
    encoded = base64.b64encode(compressed).decode()
    chunks = textwrap.wrap(encoded, width=100)
    code = (
        "from pathlib import Path\n"
        "import base64\n"
        "import zlib\n\n"
        "_FROZEN_TIMING_INPUTS_B64 = (\n"
        + "".join(f'    "{chunk}"\n' for chunk in chunks)
        + ")\n"
        "_frozen_timing_path = Path(\"experiments/inputs/frozen_timing_inputs.json\")\n"
        "_frozen_timing_path.write_bytes(\n"
        "    zlib.decompress(base64.b64decode(_FROZEN_TIMING_INPUTS_B64))\n"
        ")\n"
        "print(\"Restored frozen timing inputs:\", _frozen_timing_path)\n"
    )
    markdown_cell = {
        "cell_type": "markdown",
        "id": "frozen-timing-inputs-heading",
        "metadata": {"tags": ["frozen-timing-inputs-generated"]},
        "source": [
            f"## Frozen {payload['dataset']} benchmark inputs\n",
            "\n",
            "This embedded, hashed artifact contains the selected 16 development and 64 test records.\n",
        ],
    }
    code_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "frozen-timing-inputs-asset",
        "metadata": {"tags": ["frozen-timing-inputs-generated"]},
        "outputs": [],
        "source": _source_lines(code),
    }
    return [markdown_cell, code_cell]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=FROZEN_INPUTS)
    args = parser.parse_args()
    input_path = args.input.resolve()
    if not input_path.is_file():
        parser.error(f"Frozen input file does not exist: {input_path}")
    notebook = json.loads(NOTEBOOK.read_text())
    cells = notebook["cells"]
    cells[:] = [
        cell
        for cell in cells
        if "frozen-timing-inputs-generated" not in cell.get("metadata", {}).get("tags", [])
    ]
    cells[2:2] = _asset_cells(input_path)
    _replace_experiment_cell(cells, "timing_benchmark", "experiments/timing/timing_benchmark.py")
    _replace_experiment_cell(cells, "adaptive_bs8_benchmark", "experiments/adaptive/adaptive_bs8_benchmark.py")
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print("Updated:", NOTEBOOK, "with", input_path)


if __name__ == "__main__":
    main()
