#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

EXPERIMENTS="timing_benchmark,humaneval_pass1"
MODE="compiled"
SKIP_PREFETCH=0
RESUME_RUN_ID=""
POSITIONAL_SEEN=0
while (($#)); do
    case "$1" in
        --experiment|--experiments)
            if (($# < 2)); then echo "$1 needs a selector" >&2; exit 2; fi
            EXPERIMENTS="$2"
            shift 2
            ;;
        --mode)
            if (($# < 2)); then echo "--mode needs compiled or eager" >&2; exit 2; fi
            MODE="$2"
            shift 2
            ;;
        --skip-prefetch)
            SKIP_PREFETCH=1
            shift
            ;;
        --resume-run)
            if (($# < 2)); then echo "--resume-run needs a run ID" >&2; exit 2; fi
            RESUME_RUN_ID="$2"
            shift 2
            ;;
        -h|--help)
            cat <<'HELP'
Usage: ./modal_runner/run.sh [experiment-selector] [--mode compiled|eager] [--skip-prefetch] [--resume-run RUN_ID]
       ./modal_runner/run.sh --experiment timing_benchmark,humaneval_pass1 --mode eager --skip-prefetch
Each invocation allocates its own Modal A100 and writes to a unique run directory.
The default mode is compiled; pass --mode eager to disable torch.compile.
HELP
            exit 0
            ;;
        --*)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
        *)
            if ((POSITIONAL_SEEN)); then echo "Unexpected argument: $1" >&2; exit 2; fi
            EXPERIMENTS="$1"
            POSITIONAL_SEEN=1
            shift
            ;;
    esac
done
case "$MODE" in
    compile|compiled) MODE="compiled" ;;
    eager) ;;
    *) echo "--mode must be compiled or eager" >&2; exit 2 ;;
esac
RUN_ID="$(date -u '+%Y%m%dT%H%M%SZ')-${MODE}-$$"
OUTPUT_DIR="$REPO_ROOT/modal_runner/output/$RUN_ID"
MODAL=(uvx --from modal==1.7.0 modal)
MODAL_ARGS=(--experiments "$EXPERIMENTS" --run-id "$RUN_ID" --mode "$MODE")
if [[ -n "$RESUME_RUN_ID" ]]; then
    MODAL_ARGS+=(--resume-run-id "$RESUME_RUN_ID")
fi
if ((SKIP_PREFETCH)); then
    MODAL_ARGS+=(--skip-prefetch)
fi

mkdir -p "$OUTPUT_DIR"
echo "Submitting $EXPERIMENTS mode=$MODE to Modal A100 80GB (run $RUN_ID)..."
set +e
"${MODAL[@]}" run modal_runner/app.py "${MODAL_ARGS[@]}" \
    2>&1 | tee "$OUTPUT_DIR/submit.log"
RUN_STATUS=${PIPESTATUS[0]}
set -e

echo "Downloading artifacts from Modal Volume..."
if ! "${MODAL[@]}" volume get --force bass-modal-notebook-results \
    "runs/$RUN_ID" "$OUTPUT_DIR"; then
    echo "Artifact download failed; retry with:"
    echo "  ${MODAL[*]} volume get --force bass-modal-notebook-results runs/$RUN_ID $OUTPUT_DIR"
    if [[ "$RUN_STATUS" -eq 0 ]]; then
        RUN_STATUS=1
    fi
fi

echo "Local output: $OUTPUT_DIR"
exit "$RUN_STATUS"
