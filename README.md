# BinSleuth

**Binary Function Name Recovery with Context Compression**

BinSleuth predicts function names from decompiled binaries using compressed caller/callee context and a fine-tuned recovery model. This repository provides data construction, context compression, LoRA training configuration, inference, evaluation, and experiment reproduction scripts.

![General-model comparison (Fig. 3)](RQs/scripts/RQ4/general_llm_mult_arch.png)

[Download Fig. 3 (PDF)](RQs/scripts/RQ4/general_llm_mult_arch.pdf)

## Repository Structure

| Directory | Contents |
| --- | --- |
| `data_gen/` | Binary decompilation, project splitting, and AST similarity filtering |
| `data_gen/ctx_zip/` | Context compression and prompt generation |
| `common/` | Shared prompt formatting and compression-stage timing |
| `train/` | LLaMA-Factory SFT configuration and instructions |
| `infer/` | Shared local-model inference and general-model API inference |
| `eval/` | Function-name scoring and lightweight result export |
| `model/` | Model download helpers and adapter location |
| `RQs/scripts/` | Preliminary study and RQ1–RQ4 preparation/reporting scripts |
| `RQs/res/` | Experiment data downloaded separately from Google Drive |

## Quick Start

Run commands from the repository root.

### 1. Environment

```console
conda create -n binsleuth python=3.10
conda activate binsleuth
pip install -r requirements.txt
```

Binary decompilation additionally requires IDALib and licensed Hex-Rays decompilers for the target architectures. Local LoRA inference requires `peft`, which is also installed with LLaMA-Factory below.

### 2. Prepare Data

Follow [data construction](data_gen/readme.md) to generate **NoCtx**, then **NormalCtx**. Use a project-level train/test partition and apply AST similarity filtering before training. For RQ3, use the [five-fold project split](RQs/scripts/RQ3/readme.md) instead of the canonical 9:1 split.

Compress NormalCtx and serialize the final **CtxZip** inputs using [context compression](data_gen/ctx_zip/readme.md). Compression uses a frozen base checkpoint; use the same tokenizer and prompt template for downstream inference. The default budget is 2048 tokens for the complete serialized input.

### 3. Train the Recovery Model

Install [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory):

```console
pip install "llamafactory[torch,metrics]"
```

Edit [train/sft.yaml](train/sft.yaml): set `model_name_or_path`, `dataset_dir`, `dataset`, `template`, and `output_dir`; adjust batch size to GPU memory. Register the training JSONL in `dataset_info.json` as shown in [training instructions](train/readme.md). The supplied configuration uses Qwen, LoRA, and a 2048-token cutoff. Install FlashAttention 2 for `flash_attn: fa2`, or change it to `auto`.

```console
llamafactory-cli train train/sft.yaml
```

### 4. Local-model Inference

Use the trained LoRA adapter with its base model:

```console
python infer/binsleuth_infer/infer.py \
  --base_model /path/to/base_model --lora_path /path/to/adapter \
  --input_file /path/to/ctxzip.jsonl --output_file /path/to/test_pre.jsonl \
  --max_input_len 2048 --template_type chatml --batch_size 1
```

Add `--truncate_input` when evaluating oversized NormalCtx or formatting-only inputs, and `--resume` to continue an interrupted run. Predictions include `tokens` and `inference_time_sec`. Compression inputs retain stage timings and `compress_time_sec`; inference adds their sum as `end_to_end_time_sec`. Generation timing excludes model loading and prompt preparation. With larger batches, generation time is divided among samples.

### 5. General-model API Inference

Set the provider credential in the environment variable `API_KEY`:

```console
python infer/generllm_infer/request_llm.py \
  --model MODEL_NAME --base_url https://YOUR_PROVIDER/v1/chat/completions \
  --input_path /path/to/input.jsonl --output_path /path/to/predictions \
  --mode zero-shot --resume
```

Use an OpenAI-compatible Chat Completions endpoint. For few-shot inference, use `--mode few-shot --demo_path /path/to/training.jsonl`; `--demo_indices` selects the fixed training demonstrations. Keep demonstration identities consistent across models and context settings.

### 6. Evaluate Predictions

```console
python -m nltk.downloader averaged_perceptron_tagger_eng wordnet omw-1.4
python eval/calc_score.py \
  --input /path/to/test_pre.jsonl --output /path/to/test_light.jsonl
```

Light results exclude code and instructions, retaining TP/FP/FN, BLEU, ROUGE-L, VarCLR, and available token/timing fields. Micro-F1 is calculated from pooled TP/FP/FN. See [evaluation instructions](eval/readme.md) for VarCLR weights and device options.

## Reproduce Experiments

Experiment results are available on [Google Drive](https://drive.google.com/drive/folders/1k4lH2BTytur1PrcXvz_zgcW2Q7zOFkID?usp=drive_link). Download cloud `/res/` into local `RQs/res/`, preserving its subdirectories. See the experiment READMEs for the required files and reproduction commands.

| Experiment | Instructions | Default local result input |
| --- | --- | --- |
| Preliminary study, Table 2 | [README](RQs/scripts/preliminary_lab/readme.md) | `RQs/res/preliminary_lab/prediction_light.jsonl` |
| RQ1, Tables 1 and 3 | [README](RQs/scripts/RQ1/readme.md) | `RQs/res/RQ1/table1/`, `table3/` |
| RQ2, Table 4 | [README](RQs/scripts/RQ2/readme.md) | `RQs/res/RQ2/table4/` |
| RQ3, project-level five-fold evaluation | [README](RQs/scripts/RQ3/readme.md) | Project splits: `RQs/res/RQ3/folds/` |
| RQ4, Fig. 3 | [README](RQs/scripts/RQ4/readme.md) | `RQs/res/RQ4/` |

RQ3 documentation links to the public SymGen, HexT5, and BLens implementations. RQ2 preparation produces paired ablation inputs and compression timings; run inference and evaluation before generating Table 4.
