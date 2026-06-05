#!/bin/bash
set -euo pipefail

BACKEND="${BACKEND:-openai}"  # openai or gemini
BASE_URL="${BASE_URL:-https://uni-api.cstcloud.cn/v1/chat/completions}"
API_KEY="${API_KEY:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

INPUT_DIR="${INPUT_DIR:-$REPO_ROOT/dataset/dataset/test/zip}"
OPENAI_OUTPUT_DIR="$SCRIPT_DIR/output/gpt/zip"
GEMINI_OUTPUT_DIR="$SCRIPT_DIR/output/gemini/zip"
OUTPUT_DIR="${OUTPUT_DIR:-}"

REQUEST_PY="$SCRIPT_DIR/request_llm.py"
GEMINI_PY="$SCRIPT_DIR/gemini.py"

case "$BACKEND" in
  openai)
    MODEL="${MODEL:-gpt-oss-120b}"
    OUTPUT_DIR="${OUTPUT_DIR:-$OPENAI_OUTPUT_DIR}"
    ;;
  gemini)
    MODEL="${MODEL:-gemini-3.5-flash}"
    OUTPUT_DIR="${OUTPUT_DIR:-$GEMINI_OUTPUT_DIR}"
    ;;
  *)
    echo "Unsupported BACKEND: $BACKEND (expected: openai or gemini)" >&2
    exit 1
    ;;
esac

mkdir -p "$OUTPUT_DIR"

for file in "$INPUT_DIR"/*.jsonl; do
  [[ -e "$file" ]] || {
    echo "No .jsonl files found in $INPUT_DIR"
    exit 0
  }

  fname=$(basename "$file")
  name="${fname%.*}"
  ext=".${fname##*.}"
  generated_path="$OUTPUT_DIR/${name}_pre${ext}"
  final_path="$OUTPUT_DIR/pre_${fname}"

  echo "Processing $fname -> $(basename "$final_path")"

  if [[ "$BACKEND" == "gemini" ]]; then
    python3 "$GEMINI_PY" \
      --model "$MODEL" \
      --api_key "$API_KEY" \
      --input_path "$file" \
      --output_path "$OUTPUT_DIR"
  else
    python3 "$REQUEST_PY" \
      --model "$MODEL" \
      --base_url "$BASE_URL" \
      --api_key "$API_KEY" \
      --input_path "$file" \
      --output_path "$OUTPUT_DIR"
  fi

  if [[ "$generated_path" != "$final_path" ]]; then
    mv -f "$generated_path" "$final_path"
  fi
done
