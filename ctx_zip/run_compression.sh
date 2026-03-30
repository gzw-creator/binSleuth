#!/bin/bash

INPUT_DIR="./datas"
OUTPUT_ROOT="./outputs"
LOG_ROOT="./logs"
PY_SCRIPT="ctx_zip.py"

# token budgets
BUDGETS=(1024)

MODELS=(
  "/path/to/model/base/CodeLlama-7b-hf"
)

GPU_NUM=4
GPU_MEM_THRESHOLD=30000

get_free_mem_mb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk "NR==$1{print \$1}"
}

find_available_gpu() {
  for ((i=0; i<$GPU_NUM; i++)); do
    free_mem=$(get_free_mem_mb $((i+1)))
    if [ "$free_mem" -ge "$GPU_MEM_THRESHOLD" ]; then
      echo $i
      return
    fi
  done
  echo -1
}

mkdir -p "$OUTPUT_ROOT"
mkdir -p "$LOG_ROOT"

echo "[INFO] Start batch jobs..."
echo "[INFO] GPU memory threshold: $GPU_MEM_THRESHOLD MB"

for INPUT_FILE in "$INPUT_DIR"/*.jsonl; do
  fname=$(basename "$INPUT_FILE")
  name="${fname%.*}"

  echo "[INFO] Current data file: $fname"

  for MODEL in "${MODELS[@]}"; do
    model_name=$(basename "$MODEL")

    for BUDGET in "${BUDGETS[@]}"; do

      while true; do
        gpu_id=$(find_available_gpu)
        if [ "$gpu_id" -ge 0 ]; then
          break
        fi
        echo "[WAIT] All GPUs memory < 40GB, waiting..."
        sleep 10
      done

      echo "[RUN] model=$model_name | budget=$BUDGET | file=$fname | gpu=$gpu_id"

      OUT_DIR="$OUTPUT_ROOT/$model_name/b${BUDGET}"
      LOG_DIR="$LOG_ROOT/$model_name/b${BUDGET}"

      mkdir -p "$OUT_DIR"
      mkdir -p "$LOG_DIR"

      LOG_FILE="$LOG_DIR/${name}.log"

      CUDA_VISIBLE_DEVICES=$gpu_id nohup python "$PY_SCRIPT" \
        --model_name "$MODEL" \
        --input_path "$INPUT_FILE" \
        --output_path "$OUT_DIR" \
        --log_path "$LOG_DIR" \
        --budget "$BUDGET" \
        >> "$LOG_FILE" 2>&1 &

      sleep 80

    done
  done
done

echo "[INFO] All jobs submitted, waiting for finish..."
wait

echo "[INFO] All jobs finished"