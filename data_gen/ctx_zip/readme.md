# Context compression

## Input

NormalCtx JSONL from `data_gen/build_dataset.py`, containing `instruction`, `input`, `output`. `input` contains the masked target function followed by `\nRelated context functions:\n` and caller/callee code.

## Run

From the repository root:

```console
conda activate binsleuth
python data_gen/ctx_zip/ctx_zip.py \
  --model_name /path/to/checkpoint \
  --input_path /path/to/normalctx.jsonl \
  --output_path /path/to/compressed \
  --log_path /path/to/logs \
  --budget 2048 --prompt-template chatml

python data_gen/ctx_zip/gen_prompt.py \
  /path/to/compressed/normalctx_b2048.jsonl \
  --tokenizer /path/to/checkpoint \
  --budget 2048 --prompt-template chatml
```

Use the same checkpoint and prompt template for both commands. `--budget` limits the complete prompt, including instructions and template. Optional compression parameters: `--alpha 0.7`, `--threshold-k 2.5`, `--min-function-budget 32`, and `--device-map cuda` (or `cpu`/`auto`).

## Output

- `normalctx_b2048.jsonl`: intermediate compressed code.
- `normalctx_b2048_prompt.jsonl`: CtxZip inputs for training or inference, with `instruction`, `input`, `output`, `proj`, and available `arch`/`opt`.

Both retain `chunk_time_sec`, `selection_time_sec`, `formatting_time_sec`, and their sum `compress_time_sec`.

## Quick test

`data_gen/ctx_zip/init_test.jsonl` contains 10 NormalCtx examples. From the repository root, replace `/path/to/checkpoint` with the same model checkpoint in both commands. Replace `/path/to/binsleuth_ctx_zip_test` with your output directory; outputs and logs are saved under `/path/to/binsleuth_ctx_zip_test/`:

```console
conda activate binsleuth
python data_gen/ctx_zip/ctx_zip.py \
  --model_name /path/to/checkpoint \
  --input_path data_gen/ctx_zip/init_test.jsonl \
  --output_path /path/to/binsleuth_ctx_zip_test \
  --log_path /path/to/binsleuth_ctx_zip_test/logs \
  --budget 2048 --prompt-template chatml

python data_gen/ctx_zip/gen_prompt.py \
  /path/to/binsleuth_ctx_zip_test/init_test_b2048.jsonl \
  --tokenizer /path/to/checkpoint \
  --budget 2048 --prompt-template chatml
```

Successful execution produces `init_test_b2048.jsonl` and `init_test_b2048_prompt.jsonl` under `/path/to/binsleuth_ctx_zip_test/`, each with 10 records.
