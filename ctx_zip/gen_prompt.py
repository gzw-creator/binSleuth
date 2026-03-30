import sys
import json
import re
import os

def normalize_code(code: str) -> str:
    return re.sub(r'(// \.\.\.\n){2,}', '// ...\n', code)

def process_jsonl(input_path):
    instruction = (
        "Suppose you are an expert in software reverse engineering. Here is a piece of decompiled code, "
        "you should infer code semantics and tell me the original function name from the contents of the function to replace [MASK]. "
        "Now the decompiled codes are as follows:"
    )
    output_path = os.path.splitext(input_path)[0] + "_prompt.jsonl"
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            obj = json.loads(line)
            zipcode = obj.get("zipcode", "")
            proj = obj.get("proj", "")
            func_name = obj.get("func_name", "")
            code = normalize_code(zipcode)
            out = {
                "instruction": instruction,
                "input": code,
                "output": f"The predicted function name is {func_name}",
                "proj": proj
            }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python gen_zip_prompt.py input.jsonl")
        sys.exit(1)
    process_jsonl(sys.argv[1])
