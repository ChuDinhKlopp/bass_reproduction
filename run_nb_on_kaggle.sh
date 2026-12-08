#!/usr/bin/env bash
set -euo pipefail

# Keep a running submission on an immutable copy if the checked-out script is
# edited while Kaggle is still executing the notebook.
if [[ "${BASS_RUNNER_SNAPSHOT:-0}" != 1 ]]; then
    ORIGINAL_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    RUNNER_COPY="$(mktemp)"
    trap 'rm -f -- "$RUNNER_COPY"' EXIT
    cp -- "${BASH_SOURCE[0]}" "$RUNNER_COPY"
    BASS_RUNNER_SNAPSHOT=1 BASS_RUNNER_SOURCE_DIR="$ORIGINAL_SCRIPT_DIR" \
        bash "$RUNNER_COPY" "$@"
    exit
fi

SCRIPT_DIR="${BASS_RUNNER_SOURCE_DIR:?missing original script directory}"
cd "$SCRIPT_DIR"

KAGGLE="$SCRIPT_DIR/.venv/bin/kaggle"
KERNEL="$(jq -r '.id' "$SCRIPT_DIR/kernel-metadata.json")"
OUTPUT_DIR="$SCRIPT_DIR/kaggle-output"
RUN_ID="$(date '+%Y%m%d-%H%M%S')"
POLL_SECONDS=30
LIVE_LOG_PID=""
STAGING_DIR=""
INPUTS_ONLY=false
DOWNLOAD_ONLY=false
MODEL=""

stop_live_log() {
    if [[ -n "$LIVE_LOG_PID" ]] && kill -0 "$LIVE_LOG_PID" 2>/dev/null; then
        kill "$LIVE_LOG_PID" 2>/dev/null || true
        wait "$LIVE_LOG_PID" 2>/dev/null || true
    fi
}
cleanup() {
    stop_live_log
    if [[ -n "$STAGING_DIR" ]]; then
        rm -rf -- "$STAGING_DIR"
    fi
}
trap cleanup EXIT INT TERM

if [[ "${1:-}" == "--freeze-inputs" && "$#" -eq 1 ]]; then
    INPUTS_ONLY=true
elif [[ "${1:-}" == "--model" && "$#" -eq 2 && "$2" == "qwen2.5-3b" ]]; then
    MODEL="$2"
elif [[ "${1:-}" == "--download-only" && "$#" -eq 2 ]]; then
    DOWNLOAD_ONLY=true
    RUN_ID="$2"
    if [[ ! "$RUN_ID" =~ ^[0-9]{8}-[0-9]{6}$ ]]; then
        echo "Expected a run ID in YYYYMMDD-HHMMSS format" >&2
        exit 2
    fi
else
    echo "Usage: $0 --model qwen2.5-3b | --freeze-inputs | --download-only RUN_ID" >&2
    exit 2
fi

RAW_LOG="$OUTPUT_DIR/${RUN_ID}.log"
TEXT_LOG="$OUTPUT_DIR/${RUN_ID}.txt"
LIVE_LOG="$OUTPUT_DIR/${RUN_ID}.live.log"
ARTIFACT_DIR="$OUTPUT_DIR/${RUN_ID}-artifacts"

download_results() {
    echo "Downloading execution log..."
    "$KAGGLE" kernels logs "$KERNEL" \
        | tee "$RAW_LOG" \
        | jq -r '.[].data // empty' \
        | tee "$TEXT_LOG"

    echo "Downloading Kaggle output artifacts..."
    mkdir -p "$ARTIFACT_DIR"
    "$KAGGLE" kernels output "$KERNEL" -p "$ARTIFACT_DIR" --force
}

print_paths() {
    echo
    echo "Run completed."
    echo "Raw log:  $RAW_LOG"
    echo "Text log: $TEXT_LOG"
    echo "Live log: $LIVE_LOG"
    echo "Artifacts: $ARTIFACT_DIR"
    echo "URL: https://www.kaggle.com/code/$KERNEL"
}

mkdir -p "$OUTPUT_DIR"

if [[ "$DOWNLOAD_ONLY" == true ]]; then
    download_results
    print_paths
    exit 0
fi

if [[ "$INPUTS_ONLY" == true ]]; then
    STAGING_DIR="$(mktemp -d)"
    python3 "$SCRIPT_DIR/experiments/runners/build_frozen_inputs_submission.py" \
        --output-dir "$STAGING_DIR"
    echo "Submitting CPU-only frozen-input notebook..."
    "$KAGGLE" kernels push -p "$STAGING_DIR"
else
    STAGING_DIR="$(mktemp -d)"
    python3 "$SCRIPT_DIR/experiments/runners/build_kaggle_model_submission.py" \
        --model "$MODEL" --output-dir "$STAGING_DIR"
    echo "Submitting $MODEL notebook on Kaggle T4..."
    "$KAGGLE" kernels push \
        -p "$STAGING_DIR" \
        --accelerator NvidiaTeslaT4
fi

echo "Monitoring $KERNEL..."
RUN_SUCCEEDED=false

while true; do
    STATUS_OUTPUT="$("$KAGGLE" kernels status "$KERNEL")"
    printf '[%s] %s\n' "$(date '+%F %T')" "$STATUS_OUTPUT"

    if [[ -z "$LIVE_LOG_PID" ]] && grep -q 'KernelWorkerStatus.RUNNING' <<<"$STATUS_OUTPUT"; then
        echo "Streaming live experiment phases..."
        (
            "$KAGGLE" kernels logs -f "$KERNEL" \
                | tee "$LIVE_LOG" \
                | grep --line-buffered -E \
                    'FREEZE START|FREEZE COMPLETE|Accepted [0-9]|SHA256|Restored frozen|Reusing frozen|TRACE HUMAN EVAL INPUTS|ALL HUMANEVAL INPUTS|LIVE HUMANEVAL INPUTS|Prepared HumanEval inputs|RUN EXPERIMENT|PASS EXPERIMENT|FAIL EXPERIMENT|UNPROFILED|3B START|3B TIMING|3B focused results|FINISHED-ROW|right-padding was detected|EVIDENCE PROGRESS|MISMATCH EVIDENCE|ADAPTIVE PROGRESS|ADAPTIVE DEVELOPMENT SWEEP|ADAPTIVE SELECTED FIXED GAMMA|ADAPTIVE TEST RESULT|PAD BS8 ADAPTIVE|TIMING PROFILE|WARMUP|TORCH TRACE|GPU PHASE|GPU KERNEL TOTAL|FIRST/LATER PROFILE|FIRST/LATER STAGE|DECODING STEP SUMMARY|ACCEPTANCE RUN|ACCEPTANCE SUMMARY|TIMING method=|TIMING SUMMARY|HUMANEVAL COMPLETIONS|HUMANEVAL SCORE|HUMANEVAL REPORT|TABLE [12]|Main throughput figure|Attention microbenchmark figure|Traceback|Error|Exception'
        ) &
        LIVE_LOG_PID=$!
    fi

    if grep -q 'KernelWorkerStatus.COMPLETE' <<<"$STATUS_OUTPUT"; then
        RUN_SUCCEEDED=true
        break
    fi

    if grep -Eq \
        'KernelWorkerStatus\.(ERROR|CANCELLED|CANCELED|FAILED)' \
        <<<"$STATUS_OUTPUT"; then
        echo "Kaggle run failed; downloading its log."
        break
    fi

    sleep "$POLL_SECONDS"
done

stop_live_log
LIVE_LOG_PID=""

download_results

if [[ "$INPUTS_ONLY" == true && "$RUN_SUCCEEDED" == true ]]; then
    python3 - "$ARTIFACT_DIR" "$SCRIPT_DIR/experiments/inputs" <<'PY'
import hashlib
import json
import shutil
import sys
from pathlib import Path

artifacts, destination = map(Path, sys.argv[1:])
for dataset in ("xsum", "humaneval"):
    filename = f"frozen_{dataset}_inputs.json"
    matches = list(artifacts.rglob(filename))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {filename} in {artifacts}, found {len(matches)}")
    source = matches[0]
    payload = json.loads(source.read_text())
    encoded = json.dumps(
        {key: value for key, value in payload.items() if key != "sha256"},
        sort_keys=True, separators=(",", ":"),
    )
    if hashlib.sha256(encoded.encode()).hexdigest() != payload.get("sha256"):
        raise RuntimeError(f"Frozen input hash mismatch: {source}")
    if (payload.get("dev_count"), payload.get("test_count"),
            len(payload.get("records", []))) != (16, 64, 80):
        raise RuntimeError(f"Frozen input count mismatch: {source}")
    target = destination / filename
    shutil.copy2(source, target)
    print(f"Saved reusable frozen inputs: {target}")
PY
fi

print_paths

if [[ "$RUN_SUCCEEDED" != true ]]; then
    exit 1
fi
