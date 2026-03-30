#!/bin/bash

MODEL=""
BASE_URL=""
API_KEY=""
INPUT_DIR="/path/to/dataset/test/normalctx/xxx.jsonl"
OUTPUT_PATH="/path/to/res/xxx.jsonl"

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
