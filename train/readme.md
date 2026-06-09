# Training Guide

Follow these steps to train your model with your chosen SFT framework:

## 1. Environment Setup

Set up the training environment required by your SFT framework.

## 2. Download Model

Download the desired model from [Huggingface](https://huggingface.co/) or [Modelscope](https://modelscope.cn/) and place it under:

```
/path/to/model/base/
```

## 3. Configure Training

Edit the `sft.yaml` file and set the following parameters:

- `model_name_or_path`
- `dataset_dir`
- `dataset`
- `template`
- `output_dir`

## 4. Start Training

Run the following command to start model training:

```bash
your-training-cli train sft.yaml
```
