#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

KAGGLE="$SCRIPT_DIR/.venv/bin/kaggle"
KERNEL="$(jq -r '.id' "$SCRIPT_DIR/kernel-metadata.json")"
OUTPUT_DIR="$SCRIPT_DIR/kaggle-output"
RUN_ID="$(date '+%Y%m%d-%H%M%S')"
RAW_LOG="$OUTPUT_DIR/${RUN_ID}.log"
TEXT_LOG="$OUTPUT_DIR/${RUN_ID}.txt"
LIVE_LOG="$OUTPUT_DIR/${RUN_ID}.live.log"
ARTIFACT_DIR="$OUTPUT_DIR/${RUN_ID}-artifacts"
POLL_SECONDS=30
LIVE_LOG_PID=""

mkdir -p "$OUTPUT_DIR"

echo "Submitting notebook..."
"$KAGGLE" kernels push \
    -p "$SCRIPT_DIR" \
    --accelerator NvidiaTeslaT4

echo "Monitoring $KERNEL..."
RUN_SUCCEEDED=false

stop_live_log() {
    if [[ -n "$LIVE_LOG_PID" ]] && kill -0 "$LIVE_LOG_PID" 2>/dev/null; then
        kill "$LIVE_LOG_PID" 2>/dev/null || true
        wait "$LIVE_LOG_PID" 2>/dev/null || true
    fi
}
trap stop_live_log EXIT INT TERM

while true; do
    STATUS_OUTPUT="$("$KAGGLE" kernels status "$KERNEL")"
    printf '[%s] %s\n' "$(date '+%F %T')" "$STATUS_OUTPUT"

    if [[ -z "$LIVE_LOG_PID" ]] && grep -q 'KernelWorkerStatus.RUNNING' <<<"$STATUS_OUTPUT"; then
        echo "Streaming live experiment phases..."
        (
            "$KAGGLE" kernels logs -f "$KERNEL" \
                | tee "$LIVE_LOG" \
                | grep --line-buffered -E \
                    'Restored frozen|Reusing frozen|RUN EXPERIMENT|PASS EXPERIMENT|FAIL EXPERIMENT|FINISHED-ROW|right-padding was detected|EVIDENCE PROGRESS|MISMATCH EVIDENCE|ADAPTIVE PROGRESS|ADAPTIVE DEVELOPMENT SWEEP|ADAPTIVE SELECTED FIXED GAMMA|ADAPTIVE TEST RESULT|PAD BS8 ADAPTIVE|TIMING PROFILE|WARMUP|TORCH TRACE|TIMING method=|TIMING SUMMARY|TABLE [12]|Main throughput figure|Attention microbenchmark figure|Traceback|Error|Exception'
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

echo "Downloading execution log..."

"$KAGGLE" kernels logs "$KERNEL" \
    | tee "$RAW_LOG" \
    | jq -r '.[].data // empty' \
    | tee "$TEXT_LOG"

echo "Downloading Kaggle output artifacts..."
mkdir -p "$ARTIFACT_DIR"
"$KAGGLE" kernels output "$KERNEL" -p "$ARTIFACT_DIR" --force

echo
echo "Run completed."
echo "Raw log:  $RAW_LOG"
echo "Text log: $TEXT_LOG"
echo "Live log: $LIVE_LOG"
echo "Artifacts: $ARTIFACT_DIR"
echo "URL: https://www.kaggle.com/code/$KERNEL"

if [[ "$RUN_SUCCEEDED" != true ]]; then
    exit 1
fi
