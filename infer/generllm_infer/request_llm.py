import os
import json
import argparse
import requests
from tqdm import tqdm

def main(
    model,
    base_url,
    api_key,
    input_path,
    output_path
):
    # 构造请求头
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    input_filename = os.path.basename(input_path)
    name, ext = os.path.splitext(input_filename)
    output_filename = f"{name}_pre{ext}"
    output_file = os.path.join(output_path, output_filename)

    # 先统计总行数以便 tqdm 显示进度
    with open(input_path, "r", encoding="utf-8") as f_in:
        lines = f_in.readlines()

    with open(output_file, "w", encoding="utf-8") as f_out:
        for line in tqdm(lines, desc="Processing", unit="sample"):
            item = json.loads(line)
            prompt = (
                item["instruction"] + "\n" +
                item["input"] +
                "\nPlease output ONLY the final inferred function name, and it MUST be wrapped with <output></output>."
            )
            data = {
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are an expert in software reverse engineering."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.2,
                "max_tokens": 256
            }
            try:
                response = requests.post(base_url, headers=headers, json=data, timeout=120)
            except Exception as e:
                print(f"Request error: {e}")
                item["prediction"] = f"Request error: {e}"
                f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                f_out.flush()
                continue

            if response.status_code == 200:
                result = response.json()
                output_text = result["choices"][0]["message"]["content"]
                print("Prompt:", prompt)
                print("Response:", output_text)
                print("="*40)
                item["prediction"] = output_text
            else:
                print(f"请求失败，状态码: {response.status_code}")
                print(response.text)
                item["prediction"] = f"Error {response.status_code}: {response.text}"
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
            f_out.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="OpenAI model name")
    parser.add_argument("--base_url", default=None, help="OpenAI API base url")
    parser.add_argument("--api_key", default=None, help="OpenAI API key")
    parser.add_argument("--input_path", required=True, help="Input jsonl file path")
    parser.add_argument("--output_path", required=True, help="Output directory path")
    args = parser.parse_args()
    main(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        input_path=args.input_path,
        output_path=args.output_path
    )