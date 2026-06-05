import argparse
import json
import os

from google import genai
from google.genai import types
from tqdm import tqdm


SYSTEM_PROMPT = "You are an expert in software reverse engineering."
OUTPUT_INSTRUCTION = (
    "Please output ONLY the final inferred function name, and it MUST be "
    "wrapped with <output></output>."
)


def build_prompt(item):
    return item["instruction"] + "\n" + item["input"] + "\n" + OUTPUT_INSTRUCTION


def get_response_text(response):
    text = getattr(response, "text", None)
    if text:
        return text

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""

    parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
    return "".join(getattr(part, "text", "") or "" for part in parts).strip()


def main(model, api_key, input_path, output_path, temperature=0.2, max_tokens=256):
    client_kwargs = {}
    if api_key:
        client_kwargs["api_key"] = api_key
    client = genai.Client(**client_kwargs)

    os.makedirs(output_path, exist_ok=True)

    input_filename = os.path.basename(input_path)
    name, ext = os.path.splitext(input_filename)
    output_filename = f"{name}_pre{ext}"
    output_file = os.path.join(output_path, output_filename)

    with open(input_path, "r", encoding="utf-8") as f_in:
        lines = f_in.readlines()

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    with open(output_file, "w", encoding="utf-8") as f_out:
        for line in tqdm(lines, desc="Processing", unit="sample"):
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                err_obj = {"prediction": f"JSON decode error: {e}", "raw": line.rstrip("\n")}
                f_out.write(json.dumps(err_obj, ensure_ascii=False) + "\n")
                f_out.flush()
                continue

            prompt = build_prompt(item)

            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
                output_text = get_response_text(response)
                print("Prompt:", prompt)
                print("Response:", output_text)
                print("=" * 40)
                item["prediction"] = output_text
            except Exception as e:
                print(f"Request error: {e}")
                item["prediction"] = f"Request error: {e}"

            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
            f_out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Gemini model name")
    parser.add_argument("--api_key", default=None, help="Gemini API key")
    parser.add_argument("--input_path", required=True, help="Input jsonl file path")
    parser.add_argument("--output_path", required=True, help="Output directory path")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_tokens", type=int, default=256)
    args = parser.parse_args()

    main(
        model=args.model,
        api_key=args.api_key,
        input_path=args.input_path,
        output_path=args.output_path,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
