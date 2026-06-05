# BinSleuth

**Binary Function Name Recovery with Context Compression**

BinSleuth recovers meaningful function names from stripped binaries by combining task-specific modeling with compressed decompiled-code context. The repository contains the core context-compression pipeline, training and inference entry points, evaluation scripts, and the plotting scripts used for the main experimental figures.

## Results Overview

### General LLMs vs. BinSleuth

![General LLM comparison](eval/general_llm_mult_arch.png)

BinSleuth consistently outperforms general-purpose LLM baselines across ARM-32, MIPS-32, x86-32, and x86-64. The figure reports F1, BLEU, ROUGE-L, and VarCLR under different context settings. General-purpose LLMs are compared under `NoCtx` and `CtxZip`, while BinSleuth reports its compressed-context setting.

### Context Compression Trade-off

![Compression trade-off](eval/compression_tradeoff.png)

The compression trade-off figure compares `NoCtx`, `NormalCtx`, and `CtxZip`. It shows that compressed context preserves or improves function-name recovery performance while substantially reducing the token budget compared with full normal context.

## Repository Structure

- `ctx_zip/`: context extraction and compression utilities.
- `dataset/`: dataset documentation and expected dataset placement.
- `train/`: training configuration and instructions.
- `infer/`: inference scripts for BinSleuth and general LLM baselines.
- `eval/`: scoring scripts, plotting scripts, and paper-ready figures.
- `model/`: model download helpers.
- `preliminary_lab/`: auxiliary preliminary experiments.

## Quick Start

### 1. Create Conda Environment

```bash
conda create -n binsleuth python=3.10
conda activate binsleuth
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare Dataset

Place the dataset under:

```text
dataset/dataset/
```

Large dataset files are intentionally excluded from Git. See `dataset/readme.md` for dataset-specific notes.

### 4. Context Compression

```bash
cd ctx_zip
bash run_compression.sh
```

The context-compression module provides the compressed caller--callee context used by BinSleuth and the `CtxZip` general-LLM setting.

### 5. General LLM Inference

```bash
cd infer/generllm_infer

# OpenAI-compatible endpoint
BACKEND=openai \
MODEL=gpt-oss-120b \
BASE_URL=https://your-openai-compatible-endpoint/v1/chat/completions \
API_KEY=your_api_key \
bash request.sh

# Gemini endpoint
BACKEND=gemini \
MODEL=gemini-3.5-flash \
API_KEY=your_api_key \
bash request.sh
```

By default, `request.sh` processes all `.jsonl` files under `dataset/dataset/test/zip` and writes `pre_*.jsonl` outputs to the corresponding backend output directory.

### 6. Evaluation

```bash
cd eval
bash run_eval.sh
```

The evaluation script reports F1, BLEU, ROUGE-L, and VarCLR. If the SentencePiece segmentation model is not available, evaluation falls back to non-segmented function-name preprocessing.

### 7. Reproduce Figures

```bash
cd eval
python draw.py
python draw2.py
```

The scripts generate both PDF and PNG files:

- `eval/compression_tradeoff.pdf`
- `eval/compression_tradeoff.png`
- `eval/general_llm_mult_arch.pdf`
- `eval/general_llm_mult_arch.png`

## Git Tracking Policy

The repository tracks source code, lightweight score summaries, plotting scripts, and paper-ready figures. Large or machine-specific artifacts are excluded, including raw datasets, inference outputs, logs, caches, and model checkpoints.

Recommended files to commit for the current update:

- `README.md`
- `.gitignore`
- `infer/generllm_infer/request.sh`
- `infer/generllm_infer/gemini.py`
- `eval/calc_score.py`
- `eval/utils.py`
- `eval/run_eval.sh`
- `eval/draw.py`
- `eval/draw2.py`
- `eval/compression_tradeoff.pdf`
- `eval/compression_tradeoff.png`
- `eval/general_llm_mult_arch.pdf`
- `eval/general_llm_mult_arch.png`
- `eval/score/res_score.txt`
- `eval/score/res_score_dpv4.txt`
- `eval/score/res_score_qwen3.txt`
- `eval/segmentation_model/`

Do not commit `dataset/dataset/`, `infer/generllm_infer/output/`, `eval/logs/`, `eval/saved/`, `__pycache__/`, or editor-local files.
