# Model Training

Install [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory):

```console
conda activate binsleuth
pip install "llamafactory[torch,metrics]"
```

Edit `train/sft.yaml`: set `model_name_or_path`, `dataset_dir`, `dataset`, `template`, and `output_dir`. Adjust batch size to GPU memory. The supplied Qwen configuration uses LoRA and a 2048-token cutoff. If FlashAttention 2 is unavailable, change `flash_attn: fa2` to `flash_attn: auto`.

Place `normalctx_zip.jsonl` and the following `dataset_info.json` in `dataset_dir` (matching `dataset: normalctx_zip`):

```json
{
  "normalctx_zip": {
    "file_name": "normalctx_zip.jsonl",
    "formatting": "alpaca",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output"
    }
  }
}
```

Run from the repository root:

```console
llamafactory-cli train train/sft.yaml
```

Use the LoRA adapter saved in `output_dir` together with the same base model for [inference](../infer/binsleuth_infer/infer.py).
