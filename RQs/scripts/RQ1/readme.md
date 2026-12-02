# RQ1: Tables 1 and 3

## Prepare formatting variants

Use the split and filtered **NoCtx** dataset from `data_gen/prepare_dataset.py`. Run from the repository root:

```console
conda activate binsleuth
python RQs/scripts/RQ1/prepare_data.py \
  --input /path/to/dataset/noctx \
  --output-dir /path/to/rq1_variants
```

The input can also be a single JSONL file. The output directory must be empty. Each variant preserves the input filenames, subdirectories, sample order, labels, and available `id`, `arch`, `opt`, and `proj` fields:

| Output directory | Transformation |
| --- | --- |
| `no_comments/` | Remove comments |
| `no_newlines/` | Remove comments, then collapse whitespace to single spaces |
| `no_spaces/` | Additionally remove optional spaces, keeping necessary token separators |

Quoted strings and character literals are preserved. Preprocessor directives retain required line boundaries. Existing predictions, scores, token counts, and timing fields are excluded. The original NoCtx files serve as the unchanged baseline.

For Table 1, train and evaluate each base model on original NoCtx and `no_comments`, respectively. For Table 3, evaluate the original CodeLlama-7B Format Model on all three test variants; train the three Unformat Models on the corresponding training variants and evaluate each on its matching test variant. Keep the same project split and target functions throughout.

Use `train/sft.yaml` for training and `infer/binsleuth_infer/infer.py` for inference, followed by `eval/calc_score.py`. Use the matching base model, adapter, and prompt template; add `--truncate_input` when inputs exceed the inference budget.

## Generate tables

Data: [Google Drive](https://drive.google.com/drive/folders/1k4lH2BTytur1PrcXvz_zgcW2Q7zOFkID?usp=drive_link), folder `/res/RQ1/`.

Download that folder into local `RQs/res/RQ1/`, preserving `table1/` and `table3/`. Run from the repository root:

```console
conda activate binsleuth
python RQs/scripts/RQ1/generate_table.py tb1
python RQs/scripts/RQ1/generate_table.py tb3
```

Default inputs are `RQs/res/RQ1/table1/` and `RQs/res/RQ1/table3/`, independent of the working directory. CSV outputs are `table1.csv` and `table3.csv` beside the script.

Override input and output paths:

```console
python RQs/scripts/RQ1/generate_table.py tb1 -i /path/to/table1 -o /path/to/table1.csv
python RQs/scripts/RQ1/generate_table.py tb3 -i /path/to/table3 -o /path/to/table3.csv
```

Input JSONL files use `tokens` for the input token count, matching the shared inference script. Table 1 reports mean tokens per sample and U changes relative to F. Table 3 compares each variant with the original; Total Delta Token is the sum of the three relative token changes. F1 is calculated from pooled TP/FP/FN.
