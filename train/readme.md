# LLaMAFactory Training Guide

Follow these steps to train your model using LLaMAFactory:

## 1. Environment Setup

Refer to the [LLaMAFactory environment setup tutorial](https://github.com/hiyouga/LLaMAFactory) and set up the llamafactory environment.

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
llamafactory-cli train sft.yaml
```