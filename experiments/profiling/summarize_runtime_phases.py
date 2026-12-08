"""Summarize BASS BS8 record_function phases from a zipped PyTorch trace.

The focused profiler records each user annotation twice with nearly identical,
overlapping intervals. This utility collapses those duplicates before summing
top-level speculative-round phases. Durations are host-scope attribution: an
operation that synchronizes CUDA can inherit work enqueued by an earlier scope.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

try:
    from experiments.profiling.compact_torch_trace import _iter_events
except ModuleNotFoundError:  # Direct execution from the experiments directory.
    from compact_torch_trace import _iter_events


MEMBER = re.compile(r"^(similar|mixed)_(pad|split)_bs8\.json$")
ROUND = "bass.speculative_round"
PHASES = {
    "draft_budget": "bass.round.draft_budget",
    "assistant_drafting": "bass.round.assistant_drafting",
    "target_input_prep": "bass.round.target_input_prep",
    "target_verification": "bass.round.target_verification",
    "verification_logits": "bass.round.verification_logits",
    "acceptance": "bass.round.acceptance",
    "token_pack": "bass.round.token_pack",
    "target_cache_pack": "bass.round.target_cache_pack",
    "candidate_strategy": "bass.round.candidate_strategy",
    "generation_update": "bass.round.generation_update",
    "assistant_cache_sync": "bass.round.assistant_cache_sync",
    "stopping": "bass.round.stopping",
}


def _overlap_fraction(left: dict, right: dict) -> float:
    left_end = left["ts"] + left["dur"]
    right_end = right["ts"] + right["dur"]
    overlap = max(0.0, min(left_end, right_end) - max(left["ts"], right["ts"]))
    return overlap / min(left["dur"], right["dur"])


def _deduplicate(events: list[dict]) -> list[dict]:
    """Collapse near-identical overlapping copies emitted by this profiler."""
    by_name: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        by_name[event["name"]].append(event)

    deduplicated = []
    for name_events in by_name.values():
        kept = []
        for event in sorted(name_events, key=lambda item: item["ts"]):
            if kept and event["ts"] - kept[-1]["ts"] <= 500:
                if _overlap_fraction(kept[-1], event) > 0.98:
                    continue
            kept.append(event)
        deduplicated.extend(kept)
    return sorted(deduplicated, key=lambda item: item["ts"])


def _percent(value: float, total: float) -> float:
    return 100.0 * value / total


def summarize_member(archive: zipfile.ZipFile, member: str) -> dict:
    match = MEMBER.match(member)
    if match is None:
        raise ValueError(f"Unexpected trace member: {member}")
    workload, method = match.groups()
    selected_names = {ROUND, *PHASES.values()}
    events = []
    with archive.open(member) as stream:
        for event in _iter_events(stream):
            if event["cat"] == "user_annotation" and event["name"] in selected_names:
                events.append(event)

    values: dict[str, list[float]] = defaultdict(list)
    for event in _deduplicate(events):
        values[event["name"]].append(event["dur"] / 1000.0)

    assistant = values[PHASES["assistant_drafting"]]
    target = values[PHASES["target_verification"]]
    if not assistant or not target:
        raise ValueError(f"Missing drafting or verification phases in {member}")

    total = sum(values[ROUND])
    first_round_prefill_inclusive = assistant[0] + target[0]
    later_drafting = sum(assistant[1:])
    later_target_verification = sum(target[1:])
    acceptance = sum(values[PHASES["acceptance"]])
    cache_updates = sum(
        sum(values[PHASES[name]])
        for name in ("token_pack", "target_cache_pack", "assistant_cache_sync")
    )
    control = sum(
        sum(values[PHASES[name]])
        for name in (
            "draft_budget",
            "target_input_prep",
            "verification_logits",
            "candidate_strategy",
            "generation_update",
            "stopping",
        )
    )
    attributed = (
        first_round_prefill_inclusive
        + later_drafting
        + later_target_verification
        + acceptance
        + cache_updates
        + control
    )
    components = {
        "first_round_prefill_inclusive_ms": first_round_prefill_inclusive,
        "later_assistant_drafting_ms": later_drafting,
        "later_target_verification_ms": later_target_verification,
        "acceptance_and_synchronization_ms": acceptance,
        "cache_updates_ms": cache_updates,
        "control_logic_ms": control,
    }
    return {
        "method": method,
        "workload": workload,
        "batch_size": 8,
        "speculative_rounds": len(values[ROUND]),
        "total_speculative_round_scope_ms": total,
        **components,
        "closure_error_ms": total - attributed,
        "percent_of_round_scope": {
            key.removesuffix("_ms"): _percent(value, total)
            for key, value in components.items()
        },
    }


def markdown(summary: dict) -> str:
    lines = [
        "# BS8 PAD/SPLIT runtime-phase breakdown",
        "",
        "Durations are host-side `record_function` scope attribution from the focused",
        "PyTorch profiler run. The first assistant and target forwards are combined as",
        "**prefill-inclusive** because they include both prompt prefill and the first",
        "draft/verification. CUDA is asynchronous: a synchronizing acceptance operation",
        "can inherit GPU work enqueued by target verification, so columns must not be",
        "interpreted as independent kernel totals.",
        "",
        "| Method | Workload | Rounds | Total (s) | First round, prefill-inclusive | Later drafting | Later verification | Acceptance / synchronization | Cache updates | Control |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["configurations"]:
        percentages = row["percent_of_round_scope"]
        lines.append(
            "| {method} | {workload} | {speculative_rounds} | {total:.2f} | "
            "{prefill:.1f}% | {draft:.1f}% | {verify:.1f}% | {accept:.1f}% | "
            "{cache:.1f}% | {control:.1f}% |".format(
                **row,
                total=row["total_speculative_round_scope_ms"] / 1000.0,
                prefill=percentages["first_round_prefill_inclusive"],
                draft=percentages["later_assistant_drafting"],
                verify=percentages["later_target_verification"],
                accept=percentages["acceptance_and_synchronization"],
                cache=percentages["cache_updates"],
                control=percentages["control_logic"],
            )
        )
    lines += [
        "",
        "The table confirms that cache packing and Python control are small in these",
        "traces. SPLIT's additional time is concentrated in assistant drafting and target",
        "verification, where per-row compaction, stream dispatch and multiple SDPA calls",
        "replace PAD's single batched attention call. The separate attention microbenchmark",
        "isolates that launch cost without synchronization-attribution ambiguity.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    args = parser.parse_args()

    with zipfile.ZipFile(args.archive) as archive:
        members = [name for name in archive.namelist() if MEMBER.match(name)]
        configurations = [summarize_member(archive, name) for name in sorted(members)]

    summary = {
        "schema_version": 1,
        "source_archive": str(args.archive),
        "timing_interpretation": (
            "Host record_function attribution; first round is prefill-inclusive and "
            "CUDA synchronization may shift queued GPU work into a later scope."
        ),
        "configurations": configurations,
    }
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(summary, indent=2) + "\n")
    args.markdown_output.write_text(markdown(summary))


if __name__ == "__main__":
    main()
