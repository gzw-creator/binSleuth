# Dataset

Download: [Google Drive](https://drive.google.com/file/d/1n2uW3EULwrC24Rm5s2L_4dEN9Lcyll7j/view?usp=drive_link).

Run from the repository root after completing the [environment setup](../README.md#2-install-dependencies):

```console
conda activate binsleuth
```

## NoCtx

Place symbol-bearing binaries under `/path/to/bins/x86_64/O0/<project>/<binary>`.

```console
python data_gen/build_dataset.py \
  --bin-root /path/to/bins/x86_64 --arch x86_64 --opt O0 \
  --output /path/to/noctx --contexts 0
```

## NormalCtx

Reuse the NoCtx targets and pseudocode, then extract their caller/callee context:

```console
python data_gen/build_dataset.py \
  --bin-root /path/to/bins/x86_64 --arch x86_64 --opt O0 \
  --noctx-dir /path/to/noctx \
  --output /path/to/normalctx --contexts 1
```

## Compressed NormalCtx

For RQ2 / Table 4 ablations, pass the uncompressed NormalCtx output directly to [RQs/scripts/RQ2/prepare_data.py](../RQs/scripts/RQ2/readme.md), which builds all variants together.

Use the same checkpoint for both commands:

```console
python data_gen/ctx_zip/ctx_zip.py \
  --model_name /path/to/checkpoint \
  --input_path /path/to/normalctx/x86_64_O0_test.jsonl \
  --output_path /path/to/compressed --log_path /path/to/logs \
  --budget 2048

python data_gen/ctx_zip/gen_prompt.py \
  /path/to/compressed/x86_64_O0_test_b2048.jsonl \
  --tokenizer /path/to/checkpoint --budget 2048
```

## Project split and similarity filtering

Prepare all architectures and optimization levels together, using one context representation per run:

```console
python data_gen/prepare_dataset.py \
  --input /path/to/noctx --output-dir /path/to/dataset/noctx \
  --train-ratio 0.9 --seed 42 --threshold 0.95
```

Projects (including their versions) stay in one partition. After splitting, AST similarity filtering runs within each partition and then removes test functions matching training representatives. Similarity is computed on target code only, across project and function-name boundaries; scores greater than 0.95 are removed.

Outputs are `train/train.jsonl` and `test/<arch>_<opt>_test.jsonl`. Use the retained NoCtx targets to build NormalCtx, then compress NormalCtx. The same seed and project collection reproduce the same partition; no extra partition JSON is written. Output directories must be empty.

For RQ3, use the existing five-fold project lists instead of a new 9:1 split:

```console
python data_gen/prepare_dataset.py \
  --input /path/to/noctx --output-dir /path/to/datasets/k1 \
  --train-projects RQs/res/RQ3/folds/k1/train_projects.txt \
  --test-projects RQs/res/RQ3/folds/k1/test_projects.txt
```
