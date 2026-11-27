#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

KAGGLE="$SCRIPT_DIR/.venv/bin/kaggle"
KERNEL="${1:-$(jq -r '.id' kernel-metadata.json)}"
RUN_ID="${2:-$(date '+%Y%m%d-%H%M%S')}"
OUTPUT_DIR="$SCRIPT_DIR/kaggle-output"

mkdir -p "$OUTPUT_DIR/${RUN_ID}-artifacts"

"$KAGGLE" kernels logs "$KERNEL" \
  | tee "$OUTPUT_DIR/${RUN_ID}.log" \
  | jq -r '.[].data // empty' \
  | tee "$OUTPUT_DIR/${RUN_ID}.txt"

"$KAGGLE" kernels output "$KERNEL" \
  -p "$OUTPUT_DIR/${RUN_ID}-artifacts" \
  --force
