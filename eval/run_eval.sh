#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

RES_DIR="${RES_DIR:-$REPO_ROOT/infer/generllm_infer/output/gpt/zip}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PY_SCRIPT="$SCRIPT_DIR/calc_score.py"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
SCORE_FILE="${SCORE_FILE:-$SCRIPT_DIR/score/res_score.txt}"

mkdir -p "$LOG_DIR"
mkdir -p "$(dirname "$SCORE_FILE")"

all_files=$(find "$RES_DIR" -maxdepth 2 -name "*.jsonl" | sort)

for file in $all_files; do
    "$PYTHON_BIN" "$PY_SCRIPT" -i "$file" --log_dir "$LOG_DIR" --score_file "$SCORE_FILE"
done

echo "All evaluations finished."
