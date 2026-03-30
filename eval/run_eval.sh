#!/bin/bash

RES_DIR="/path/to/res/"
PY_SCRIPT="python3 calc_score.py"
LOG_DIR="/path/to/eval/logs/"
SCORE_FILE="/path/to/eval/score/res_score.txt"

mkdir -p "$LOG_DIR"
mkdir -p "$(dirname "$SCORE_FILE")"

all_files=$(find "$RES_DIR" -maxdepth 1 -name "*.jsonl" | sort)

for file in $all_files; do
    $PY_SCRIPT -i "$file" --log_dir "$LOG_DIR" --score_file "$SCORE_FILE"
done

echo "All evaluations finished."