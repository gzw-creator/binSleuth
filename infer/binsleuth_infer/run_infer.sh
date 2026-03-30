#!/bin/bash

BASE_MODEL="/path/to/model/base/Qwen2.5-Coder-7B-Instruct"
LORA_PATH="/path/to/model/lora/normalctx_zip"
INPUT_DIR="/path/to/test/normalctx/zip/xxx.jsonl"

OUTPUT_DIR="/path/to/res/"
LOG_DIR="/path/to/logs/"

DONE_DIR="/path/to/done/"

GPU_IDS=(0 1 2 3)
MIN_FREE_MEM=5000 
CHECK_INTERVAL=40     

mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$DONE_DIR"

FILES=()
for INPUT_FILE in "$INPUT_DIR"/*.jsonl; do
  fname=$(basename "$INPUT_FILE")

  if [[ "$fname" == *aa.jsonl ]] || [[ "$fname" == *aa.jsonl ]]; then
    continue
  fi

  if [[ "$fname" != *no_spaces.jsonl ]]; then
    continue
  fi

  OUTPUT_FILE="$OUTPUT_DIR/${fname%.*}_pre.jsonl"
  DONE_FILE="$DONE_DIR/${fname}.done"

  if [ -f "$DONE_FILE" ]; then
    echo "[SKIP] Completed: $fname"
    continue
  fi

  FILES+=("$INPUT_FILE")
done

TOTAL=${#FILES[@]}
IDX=0

echo "[INFO] Total tasks: $TOTAL"

while [ $IDX -lt $TOTAL ]; do
  ALL_OK=true
  for GPU_ID in "${GPU_IDS[@]}"; do
    FREE_MEM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n "$((GPU_ID+1))p")
    echo "[INFO] GPU $GPU_ID free memory: ${FREE_MEM} MB"
    if [ "$FREE_MEM" -lt "$MIN_FREE_MEM" ]; then
      ALL_OK=false
      break
    fi
  done

  if [ "$ALL_OK" = true ]; then
    INPUT_FILE="${FILES[$IDX]}"
    fname=$(basename "$INPUT_FILE")

    OUTPUT_FILE="$OUTPUT_DIR/${fname%.*}_pre.jsonl"
    LOG_PATH="$LOG_DIR/${fname}.log"
    DONE_FILE="$DONE_DIR/${fname}.done"

    if [ -f "$DONE_FILE" ]; then
      echo "[SKIP] Completed (double check): $fname"
      IDX=$((IDX+1))
      continue
    fi

    echo "[RUN] All GPUs are free, starting task: $fname"

    CUDA_VISIBLE_DEVICES=0,1,2,3 nohup bash -c "
    python3 infer.py \
      --base_model \"$BASE_MODEL\" \
      --lora_path \"$LORA_PATH\" \
      --input_file \"$INPUT_FILE\" \
      --output_file \"$OUTPUT_FILE\" \
      --template_type llama2 \
      --merge_lora

    if [ \$? -eq 0 ]; then
        touch \"$DONE_FILE\"
        echo \"[DONE] $fname\" >> \"$LOG_PATH\"
    else
        echo \"[FAIL] $fname\" >> \"$LOG_PATH\"
    fi
    " >> "$LOG_PATH" 2>&1 &

    IDX=$((IDX+1))
    sleep 70

    if [ $IDX -ge $TOTAL ]; then
      break
    fi
  else
    echo "[INFO] Some GPUs have insufficient free memory, retrying in $CHECK_INTERVAL seconds"
    sleep $CHECK_INTERVAL
  fi

  echo "[INFO] Progress: $IDX / $TOTAL"
done

echo "[INFO] All tasks have been dispatched"