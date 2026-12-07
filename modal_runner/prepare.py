"""Make an isolated execution copy of the existing notebook for Modal."""

import ast
import json
import re
from pathlib import Path


SELECTOR_ASSIGNMENT = re.compile(r'^os\.environ\["BASS_EXPERIMENTS"\] = ".*"$', re.MULTILINE)
COMPILE_ASSIGNMENT = re.compile(
    r'^os\.environ\["BASS_TIMING_COMPILE_FORWARDS"\] = "[01]"$', re.MULTILINE
)
RUN_LABEL_ASSIGNMENT = re.compile(
    r'^os\.environ\["BASS_TIMING_RUN_LABEL"\] = "[^"]*"$', re.MULTILINE
)


def available_experiments(notebook: dict) -> set[str]:
    valid = None
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if "AVAILABLE_EXPERIMENTS = {" not in source:
            continue
        module = ast.parse(source)
        for statement in module.body:
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == "AVAILABLE_EXPERIMENTS"
            ):
                valid = set(ast.literal_eval(statement.value))
                break
        if valid is not None:
            break
    if valid is None:
        raise ValueError("Notebook experiment-control cell was not found")
    declared_cells = set()
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        first_line = source.splitlines()[0] if source else ""
        if first_line.startswith("%%experiment "):
            declared_cells.add(first_line.split(None, 1)[1].strip())
    missing = declared_cells - valid
    if missing:
        raise ValueError(f"Notebook experiment cells missing from registry: {sorted(missing)}")
    return valid


def prepare_notebook(
    source_path: Path, destination_path: Path, experiments: str, mode: str = "compiled"
) -> list[str]:
    """Validate selectors and write a private copy for compiled or eager timing."""
    if mode not in {"compiled", "eager"}:
        raise ValueError("mode must be 'compiled' or 'eager'")
    notebook = json.loads(source_path.read_text())
    selected = [name.strip() for name in experiments.split(",") if name.strip()]
    if not selected:
        raise ValueError("Select at least one experiment")
    valid = available_experiments(notebook)
    unknown = set(selected) - valid - {"all"}
    if unknown:
        raise ValueError(f"Unknown experiments: {sorted(unknown)}; available: {sorted(valid)}")
    if "all" in selected and len(selected) != 1:
        raise ValueError("Use 'all' by itself")

    changed = 0
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if SELECTOR_ASSIGNMENT.search(source) is None:
            continue
        replacement = f'os.environ["BASS_EXPERIMENTS"] = {json.dumps(",".join(selected))}'
        source, count = SELECTOR_ASSIGNMENT.subn(replacement, source)
        if count != 1:
            raise ValueError("Expected one hard-coded selector in notebook setup cell")
        if "timing_benchmark" in selected or "humaneval_pass1" in selected:
            source, compile_count = COMPILE_ASSIGNMENT.subn(
                f'os.environ["BASS_TIMING_COMPILE_FORWARDS"] = "{int(mode == "compiled")}"',
                source,
            )
            if compile_count != 1:
                raise ValueError("Expected one compile setting in notebook setup cell")
            label_match = RUN_LABEL_ASSIGNMENT.search(source)
            if label_match is None:
                raise ValueError("Expected a timing run label in notebook setup cell")
            old_label = json.loads(label_match.group().split(" = ", 1)[1])
            if "_compiled_" not in old_label and "_eager_" not in old_label:
                raise ValueError(f"Timing run label has no mode marker: {old_label}")
            new_label = old_label.replace("_compiled_", f"_{mode}_").replace(
                "_eager_", f"_{mode}_"
            )
            source, label_count = RUN_LABEL_ASSIGNMENT.subn(
                f'os.environ["BASS_TIMING_RUN_LABEL"] = {json.dumps(new_label)}', source
            )
            if label_count != 1:
                raise ValueError("Expected one timing run label in notebook setup cell")
        cell["source"] = source.splitlines(keepends=True)
        changed += 1
    if changed != 1:
        raise ValueError(f"Expected one setup cell, found {changed}")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    return selected
