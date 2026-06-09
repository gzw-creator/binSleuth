import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import re
import argparse

MAX_NEW_TOKENS = 128
MAX_INPUT_LEN = 2048


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA inference script")
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)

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

    return parser.parse_args()


def get_code(pcode, tokenizer: AutoTokenizer):
    tokenized = tokenizer(
        pcode,
        return_tensors='pt',
        max_length=MAX_INPUT_LEN - 256,
        truncation=True
    ).input_ids

    if tokenized.shape[1] >= MAX_INPUT_LEN - 256:
        pcode = tokenizer.batch_decode(tokenized)[0] + "......"

    return pcode


def build_prompt(instruction, input_text, tokenizer, template_type):
    system_prompt = "You are a helpful assistant."

    user_content = f"{instruction}\n\n{input_text}"
    user_content = get_code(user_content, tokenizer)

    if template_type == "chatml":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]

        if getattr(tokenizer, "chat_template", None) is None:
            tokenizer.chat_template = (
                "{% for message in messages %}"
                "{{'<|'+message['role']+'|>\\n'+message['content']+'\\n'}}"
                "{% endfor %}"
                "{% if add_generation_prompt %}<|assistant|>\\n{% endif %}"
            )

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return prompt

    elif template_type == "instruct":
        prompt = f"""<s>[INST] <<SYS>>
{system_prompt}
<</SYS>>

{user_content} [/INST]"""
        return prompt

    elif template_type == "role_tags":
        prompt = f"""<|system|>
{system_prompt}
<|user|>
{user_content}
<|assistant|>"""
        return prompt

    else:
        raise ValueError(f"Unsupported template_type: {template_type}")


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

    with open(args.input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    with open(args.output_file, "w", encoding="utf-8") as f_out:
        for line in tqdm(lines):
            sample = json.loads(line)

            instruction = sample["instruction"].strip()
            input_text = sample.get("input", "").strip()

            prompt = build_prompt(
                instruction,
                input_text,
                tokenizer,
                args.template_type
            )

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_INPUT_LEN
            )

            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.2,
                    top_p=0.95,
                    do_sample=False
                )

            generated_ids = outputs[:, inputs["input_ids"].shape[1]:]
            pred = tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0].strip()

            match = re.search(
                r"<output>(.*?)</output>",
                pred,
                re.DOTALL | re.IGNORECASE
            )
            extracted = match.group(1).strip() if match else pred

            sample["prediction"] = extracted

            f_out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            f_out.flush()

    print("Saved to", args.output_file)


if __name__ == "__main__":
    main()
