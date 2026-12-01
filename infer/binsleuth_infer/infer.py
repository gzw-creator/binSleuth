"""Shared batched LoRA inference for BinSleuth experiments."""
import json
import time
import os
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import re
import argparse
import sys
from pathlib import Path

# Resolve the repository-local shared prompt formatter, independent of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.prompt_format import render_prompt

MAX_NEW_TOKENS = 128
MAX_INPUT_LEN = 2048


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--max_input_len", type=int, default=MAX_INPUT_LEN,
                        help="Maximum serialized input tokens; oversized inputs fail without truncation")
    parser.add_argument("--truncate_input", action="store_true",
                        help="Right-truncate oversized serialized prompts to the input token budget")

    parser.add_argument(
        "--template_type",
        type=str,
        default="chatml",
        choices=["chatml", "instruct", "role_tags"],
        help="Prompt template type"
    )

    parser.add_argument(
        "--merge_lora",
        action="store_true",
        help="Merge LoRA weights for faster inference"
    )

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="Validate existing output against the input prefix and append remaining predictions")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    return args


def build_prompt(instruction, input_text, tokenizer, template_type):
    """Use the same complete-input serialization as the compressor."""
    return render_prompt(tokenizer, input_text, instruction, template_type)


def resume_prefix(input_lines, output_file):
    """Validate all completed records before recovering an interrupted final line."""
    completed = 0
    if not os.path.exists(output_file):
        return completed
    truncate_at = None
    with open(output_file, "rb") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                truncate_at = start
                break
            record = json.loads(line)
            index = completed
            if index >= len(input_lines):
                raise ValueError("Existing output contains more records than the input")
            expected = json.loads(input_lines[index])
            original = {k: v for k, v in record.items()
                        if k not in {"prediction", "inference_stats", "tokens", "inference_time_sec", "end_to_end_time_sec"}}
            if original != expected or not isinstance(record.get("prediction"), str):
                raise ValueError(f"Resume input/output mismatch at sample {index + 1}")
            completed += 1
    if truncate_at is not None:
        with open(output_file, "rb+") as stream:
            stream.truncate(truncate_at)
    return completed


def generate_batch(model, tokenizer, features):
    """Generate predictions and per-sample shares of generation wall time.

    Padding/device transfer precede timing; decoding follows it. Converting
    generated token IDs to a CPU list waits for generation to complete.
    """
    inputs = tokenizer.pad(features, padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, pad_token_id=tokenizer.pad_token_id)
    generated = outputs[:, inputs["input_ids"].shape[1]:].tolist()
    elapsed = time.perf_counter()-started
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    trimmed = []
    for ids in generated:
        end = next((i + 1 for i, token in enumerate(ids) if token in eos), len(ids))
        trimmed.append(ids[:end])
    predictions = tokenizer.batch_decode(trimmed, skip_special_tokens=True)
    return predictions, [elapsed / len(features)] * len(features)


def generate_with_retry(model, tokenizer, features):
    """Release failed forward tensors before recursively splitting an OOM batch."""
    result = None
    try:
        result = generate_batch(model, tokenizer, features)
    except torch.cuda.OutOfMemoryError:
        if len(features) == 1:
            raise
    if result is not None:
        return result
    torch.cuda.empty_cache()
    middle = len(features) // 2
    print(f"CUDA OOM: splitting generation batch of {len(features)}", flush=True)
    left = generate_with_retry(model, tokenizer, features[:middle])
    right = generate_with_retry(model, tokenizer, features[middle:])
    return left[0] + right[0], left[1] + right[1]


def infer_file(args, tokenizer, model, input_file, output_file):
    if os.path.abspath(input_file) == os.path.abspath(output_file):
        raise ValueError("Input and output must be different files")
    with open(input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    resumed = resume_prefix(lines, output_file) if args.resume else 0
    print(f"Resuming from {resumed}/{len(lines)} records; batch_size={args.batch_size}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "a" if args.resume else "w", encoding="utf-8") as f_out:
        with tqdm(total=len(lines), initial=resumed) as progress:
            for offset in range(resumed, len(lines), args.batch_size):
                samples = [json.loads(line) for line in lines[offset:offset + args.batch_size]]
                features, lengths = [], []
                for i, sample in enumerate(samples):
                    prompt = build_prompt(sample["instruction"].strip(),
                                          sample.get("input", "").strip(), tokenizer,
                                          args.template_type)
                    encoded = tokenizer(prompt, add_special_tokens=False, truncation=False)
                    original = len(encoded["input_ids"])
                    if original > args.max_input_len and not args.truncate_input:
                        raise ValueError(f"Sample {offset+i+1}: serialized input has {original} tokens")
                    ids = encoded["input_ids"][:args.max_input_len]
                    features.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
                    lengths.append(len(ids))
                predictions, inference_times = generate_with_retry(model, tokenizer, features)
                for i, (sample, pred) in enumerate(zip(samples, predictions)):
                    match = re.search(r"<output>(.*?)</output>", pred, re.DOTALL | re.IGNORECASE)
                    sample["prediction"] = match.group(1).strip() if match else pred.strip()
                    sample.pop("inference_stats", None)
                    sample["tokens"] = lengths[i]
                    sample["inference_time_sec"] = inference_times[i]
                    if "compress_time_sec" in sample:
                        sample["end_to_end_time_sec"] = sample["compress_time_sec"] + inference_times[i]
                    f_out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                f_out.flush()
                progress.update(len(samples))

    print("Saved to", output_file)


def main():
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    model = PeftModel.from_pretrained(model, args.lora_path)

    if args.merge_lora:
        model = model.merge_and_unload()

    model.eval()
    context_limit = getattr(model.config, "max_position_embeddings", None)
    if args.max_input_len < 1 or (context_limit and args.max_input_len + MAX_NEW_TOKENS > context_limit):
        raise ValueError("Input budget plus generation budget must fit the model context window")

    input_path = os.path.abspath(args.input_file)
    if os.path.isfile(input_path):
        input_files = [input_path]
    elif os.path.isdir(input_path):
        input_files = sorted(
            os.path.join(input_path, name)
            for name in os.listdir(input_path)
            if name.endswith(".jsonl")
        )
        if not input_files:
            raise FileNotFoundError(f"No JSONL files found in {input_path}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    output_is_directory = os.path.isdir(args.input_file) or len(input_files) > 1
    if output_is_directory:
        os.makedirs(args.output_file, exist_ok=True)

    for input_file in input_files:
        input_stem = os.path.splitext(os.path.basename(input_file))[0]
        output_file = (os.path.join(args.output_file, f"{input_stem}_pre.jsonl")
                       if output_is_directory else args.output_file)
        infer_file(args, tokenizer, model, input_file, output_file)


if __name__ == "__main__":
    main()
