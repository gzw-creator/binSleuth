#!/bin/bash

RES_DIR="/mnt/data/care/binsleuth/train/infer/res/cl7B/nospaces"
PY_SCRIPT="python3 calc_score.py"
LOG_DIR="/mnt/data/care/binSleuth/eval/logs/cl7b/noctx_zip/nospaces"
SCORE_FILE="/mnt/data/care/binSleuth/eval/score/res_score_cl7b.txt"

mkdir -p "$LOG_DIR"
mkdir -p "$(dirname "$SCORE_FILE")"

all_files=$(find "$RES_DIR" -maxdepth 1 -name "*.jsonl" | sort)

for file in $all_files; do
    $PY_SCRIPT -i "$file" --log_dir "$LOG_DIR" --score_file "$SCORE_FILE"
done

echo "All evaluations finished."