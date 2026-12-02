# RQ2: Context-compression ablations (Table 4)

## Prepare inputs

Use the **held-out, uncompressed NormalCtx** files produced by [data_gen/build_dataset.py](../../../data_gen/readme.md). Pass the build output directory containing `<arch>_<opt>_test.jsonl`; multiple architecture directories can be provided together. Intermediate `parts/` and source-index files are not read. Use the same held-out targets as the canonical project split.

Run from the repository root:

```console
conda activate binsleuth
python RQs/scripts/RQ2/prepare_data.py \
  --input /path/to/normalctx/arm_32 /path/to/normalctx/mips_32 /path/to/normalctx/x86_32 /path/to/normalctx/x86_64 \
  --model /path/to/Qwen2.5-Coder-7B-Instruct \
  --output-dir RQs/res/RQ2/table4/data --budget 2048 --seed 42
```

The scoring model is the frozen base checkpoint. The script reuses `data_gen/ctx_zip` and `common/prompt_format.py`; do not run ordinary CtxZip compression before this step. Subsets are fixed by the complete, untruncated NormalCtx prompt: `short` ≤ 2048 tokens and `long` > 2048 tokens.

Each subset contains paired `<variant>.jsonl` files:

| Variant | Preparation |
| --- | --- |
| `normalctx` | Original NormalCtx |
| `ctxzip_wo_sc` | Formatting removal only |
| `ctxzip_wo_fr` | Semantic selection only |
| `ctxzip` | Same selection as w/o FR, then formatting removal |
| `random_chunk_select` | Seeded random chunk ranking; long only |
| `string_lib_heuristic` | String/named-call-density ranking; long only |

Semantic and chunk variants share adaptive chunks, per-function budgets, and omission markers. Chunk baselines greedily skip chunks that do not fit and restore program order. Named calls are a lexical library-call proxy because flattened NormalCtx has no import-table metadata.

All files preserve the six source fields, labels, multiplicity, and sample order within each subset, adding compression timings and `user_tokens`. Source predictions and scores are dropped. Outputs must be written to an empty directory. Semantic variants fit the complete prompt budget; NormalCtx and formatting-only inputs retain full text and require head truncation during inference.

## Inference and Table 4

Download scored results from [Google Drive](https://drive.google.com/drive/folders/1k4lH2BTytur1PrcXvz_zgcW2Q7zOFkID?usp=drive_link), cloud folder `/res/RQ2/`, into local `RQs/res/RQ2/`, preserving the directory structure. The default result input is `RQs/res/RQ2/table4/`, resolved independently of the working directory.

Use [the shared inference script](../../../infer/binsleuth_infer/infer.py) with the fine-tuned Qwen recovery model, the same tokenizer/template, and `--max_input_len 2048`. Add `--truncate_input` for `normalctx` and `ctxzip_wo_sc`.

Preparation records `chunk_time_sec`, `selection_time_sec`, and `formatting_time_sec`; their sum is `compress_time_sec`. NormalCtx has zero compression time, and w/o SC times formatting removal only. CtxZip includes the measured semantic work from w/o FR plus its formatting removal. Timings include only compression work performed with the current caches, not model loading or warm-up. `user_tokens` stores the pre-truncation length for long NormalCtx and the processed length for the other rows.

Shared inference records `inference_time_sec` for generation (batch time divided by batch size), and `end_to_end_time_sec = compress_time_sec + inference_time_sec`. Use `--batch_size 1` for per-sample latency. Evaluation preserves all timing fields in the light file. Its result generator reads `<variant>_prediction_light.jsonl` under `RQs/res/RQ2/table4/short/` and `RQs/res/RQ2/table4/long/`; preparation outputs are not scored results.

```console
python RQs/scripts/RQ2/gen_table4.py
```

Example for one generated variant (repeat for each subset and variant):

```console
python infer/binsleuth_infer/infer.py \
  --base_model /path/to/Qwen2.5-Coder-7B-Instruct --lora_path /path/to/adapter \
  --input_file RQs/res/RQ2/table4/data/short/ctxzip.jsonl \
  --output_file /path/to/ctxzip_prediction.jsonl --batch_size 1
python eval/calc_score.py \
  --input /path/to/ctxzip_prediction.jsonl \
  --output RQs/res/RQ2/table4/short/ctxzip_prediction_light.jsonl
```
