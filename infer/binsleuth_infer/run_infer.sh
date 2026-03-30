#!/bin/bash

BASE_MODEL="/mnt/data/care/code/model/base/CodeLlama-7b-hf"
LORA_PATH="/mnt/data/care/binsleuth/model/lora/cl7b/noctx_zip/nospaces"
INPUT_DIR="/mnt/data/care/binsleuth/data/RQ1"

OUTPUT_DIR="/mnt/data/care/binsleuth/train/infer/res/cl7B/nospaces"
LOG_DIR="/mnt/data/care/binsleuth/train/infer/logs/cl7B/nospaces"

DONE_DIR="/mnt/data/care/binsleuth/train/infer/done/cl7B/RQ1-3"

GPU_IDS=(0 1 2 3)
MIN_FREE_MEM=5000 # 单位MB
CHECK_INTERVAL=40      # 调度循环间隔

mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$DONE_DIR"

# ===== 收集任务 =====
FILES=()
for INPUT_FILE in "$INPUT_DIR"/*.jsonl; do
  fname=$(basename "$INPUT_FILE")

  # 跳过不需要的文件
  if [[ "$fname" == *aa.jsonl ]] || [[ "$fname" == *aa.jsonl ]]; then
    continue
  fi

  if [[ "$fname" != *no_spaces.jsonl ]]; then
    continue
  fi

  OUTPUT_FILE="$OUTPUT_DIR/${fname%.*}_pre.jsonl"
  DONE_FILE="$DONE_DIR/${fname}.done"

  # ✅ 已完成任务直接跳过（核心）
  if [ -f "$DONE_FILE" ]; then
    echo "[SKIP] 已完成: $fname"
    continue
  fi

  FILES+=("$INPUT_FILE")
done

TOTAL=${#FILES[@]}
IDX=0

echo "[INFO] 总任务数: $TOTAL"

# ===== 主调度循环 =====
while [ $IDX -lt $TOTAL ]; do
  # 查询所有GPU空闲显存
  ALL_OK=true
  for GPU_ID in "${GPU_IDS[@]}"; do
    FREE_MEM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n "$((GPU_ID+1))p")
    echo "[INFO] GPU $GPU_ID 空闲显存: ${FREE_MEM} MB"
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

    # 再次检查（防止并发问题）
    if [ -f "$DONE_FILE" ]; then
      echo "[SKIP] 已完成(二次检查): $fname"
      IDX=$((IDX+1))
      continue
    fi

    echo "[RUN] 所有GPU空闲，启动任务: $fname"

    # ===== 核心执行（多卡）=====
    CUDA_VISIBLE_DEVICES=0,1,2,3 nohup bash -c "
    python3 infer.py \
      --base_model \"$BASE_MODEL\" \
      --lora_path \"$LORA_PATH\" \
      --input_file \"$INPUT_FILE\" \
      --output_file \"$OUTPUT_FILE\" \
      --template_type llama2 \
      --merge_lora

    # 只有成功才标记完成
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
    echo "[INFO] 有GPU空闲显存不足，等待 $CHECK_INTERVAL 秒后重试"
    sleep $CHECK_INTERVAL
  fi

  echo "[INFO] 进度: $IDX / $TOTAL"
done

echo "[INFO] 所有任务已分发完成"