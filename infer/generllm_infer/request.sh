#!/bin/bash

MODEL="qwen3:235b"
BASE_URL="https://api.yunnet.top/v1/chat/completions"
API_KEY="6e46dca4b5e3f103e5731110fde9e2021154637c7e16de31bb344d63de828ef1"
INPUT_DIR="/mnt/data/care/binsleuth/data/test3"
OUTPUT_PATH="/mnt/data/care/binsleuth/train/infer/res/qw35"

for file in "$INPUT_DIR"/*_test.jsonl; do
  fname=$(basename "$file")
  if [[ "$fname" != *mips_32_O0_test.jsonl ]]; then
    continue
  fi
  python3 /mnt/data/care/binsleuth/train/infer/gener_llm/request_llm.py \
    --model "$MODEL" \
    --base_url "$BASE_URL" \
    --api_key "$API_KEY" \
    --input_path "$file" \
    --output_path "$OUTPUT_PATH"
done
