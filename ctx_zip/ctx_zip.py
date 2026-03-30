import torch
import math
import json
import numpy as np
import os
import argparse
from typing import List
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ppl_block import EntropyChunking

def parse_args():
    parser = argparse.ArgumentParser(description="Code Compressor")

    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--input_path", type=str, required=True)

    parser.add_argument("--output_path", type=str, required=True,
                        help="Output directory (NOT file)")

    parser.add_argument("--log_path", type=str, required=True,
                        help="Log directory (NOT file)")

    parser.add_argument("--budget", type=int, default=2048)

    return parser.parse_args()


class CodeCompressor:
    def __init__(self, model_name, device_map="cuda"):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.chunker = EntropyChunking(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.model.device
        )

        self.cache = {"ppl": {}, "len": {}}
        self.current_log = None

    def get_token_length(self, text):
        if text in self.cache["len"]:
            return self.cache["len"][text]

        l = len(self.tokenizer.encode(text, add_special_tokens=True))
        self.cache["len"][text] = l
        return l

    def get_ppl(self, text):
        if text in self.cache["ppl"]:
            return self.cache["ppl"][text]

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits[0, :-1]
        labels = inputs.input_ids[0, 1:]
        if logits.size(0) == 0:
            return float("inf")

        loss = torch.nn.CrossEntropyLoss()(logits, labels)
        ppl = math.exp(loss.item())
        self.cache["ppl"][text] = ppl

        return ppl

    def get_condition_ppl(self, context, query):
        ppl_q = self.get_ppl(query)
        combined = context + "\n\n" + query
        prefix_len = self.get_token_length(context + "\n\n")

        inputs = self.tokenizer(combined, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits[0, prefix_len - 1:-1]
        labels = inputs.input_ids[0, prefix_len:]
        if logits.size(0) == 0:
            return 0.0

        loss = torch.nn.CrossEntropyLoss()(logits, labels)
        ppl_cq = math.exp(loss.item())
        return ppl_q - ppl_cq

    def build_query(self, main_code):
        return (
            "Task: Recover the original function name for [MASK].\n"
            f"{main_code}\n\n"
            "Answer:"
        )

    def allocate_token_budget(self, sample, total_budget=2048, alpha=0.7):
        main_code = sample["strip_code"]
        query = self.build_query(main_code)

        funcs = [{"name": "[TARGET]", "type": "target", "code": main_code}]
        for f in sample.get("strip_normal_context", []):
            funcs.append({
                "name": f.get("func_name", "unknown"),
                "type": f.get("relation", "context"),
                "code": f["code"]
            })

        scores, lengths = [], []
        for f in funcs:
            score = max(self.get_condition_ppl(f["code"], query), 1e-6)
            length = self.get_token_length(f["code"])
            scores.append(score)
            lengths.append(length)

        def norm(x):
            s = sum(x)
            return [i / s for i in x] if s > 0 else [1 / len(x)] * len(x)

        ns, nl = norm(scores), norm(lengths)
        weights = norm([alpha * s + (1 - alpha) * l for s, l in zip(ns, nl)])
        budgets = [max(int(total_budget * w), 32) for w in weights]

        return list(zip(funcs, budgets))

    def compress_function(self, code, query, budget, func_meta=None):
        chunks = self.chunker.chunk_text_adaptive(code)

        if len(chunks) == 1:
            return code

        items = []
        for i, c in enumerate(chunks):
            score = max(self.get_condition_ppl(c, query), 1e-6)
            length = max(self.get_token_length(c), 1)
            items.append((i, score, length))

        n = len(items)
        W = budget
        dp = np.zeros((n + 1, W + 1))
        keep = np.zeros((n + 1, W + 1), dtype=bool)

        for i in range(1, n + 1):
            idx, value, weight = items[i - 1]
            for w in range(W + 1):
                if weight <= w and dp[i - 1][w - weight] + value > dp[i - 1][w]:
                    dp[i][w] = dp[i - 1][w - weight] + value
                    keep[i][w] = True
                else:
                    dp[i][w] = dp[i - 1][w]

        selected = set()
        w = W
        for i in range(n, 0, -1):
            if keep[i][w]:
                idx, _, weight = items[i - 1]
                selected.add(idx)
                w -= weight

        result = []
        for i, c in enumerate(chunks):
            result.append(c if i in selected else "// ...")

        return "\n".join(result)

    def compress_sample(self, sample, total_budget=1024):
        main_code = sample["strip_code"]
        query = self.build_query(main_code)
        allocs = self.allocate_token_budget(sample, total_budget)

        output = ""
        for func, budget in allocs:
            code = func["code"]
            compressed = self.compress_function(code, query, budget, func_meta=func)

            if func["type"] == "target":
                output += compressed + "\n"
            else:
                output += f"\n// {func['type']} : {func['name']}\n"
                output += compressed + "\n"

        return output


if __name__ == "__main__":
    args = parse_args()

    
    input_path = args.input_path
    output_dir = args.output_path
    log_dir = args.log_path
    budget = args.budget

    
    if output_dir.endswith(".jsonl"):
        output_dir = os.path.dirname(output_dir)
    if log_dir.endswith(".jsonl"):
        log_dir = os.path.dirname(log_dir)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    input_filename = os.path.basename(input_path)
    name, ext = os.path.splitext(input_filename)

    
    output_path = os.path.join(output_dir, f"{name}_b{budget}{ext}")
    log_path = os.path.join(log_dir, f"{name}_b{budget}.log.jsonl")

    print(f"[INFO] input: {input_path}")
    print(f"[INFO] output: {output_path}")
    print(f"[INFO] log: {log_path}")
    print(f"[INFO] budget: {budget}")

    compressor = CodeCompressor(args.model_name)

    with open(input_path, "r", encoding="utf-8") as fcount:
        total_lines = sum(1 for _ in fcount)

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout, \
         open(log_path, "w", encoding="utf-8") as flog:

        for line_no, line in enumerate(tqdm(fin, total=total_lines), 1):
            try:
                obj = json.loads(line)
                entry = obj.get("entry", {})

                strip_code = entry.get("strip_code", "")
                strip_name = entry.get("strip_name", "")
                strip_ctx = entry.get("strip_normal_context", [])
                func_name = entry.get("func_name", "")
                proj = obj.get("proj", "")

                if strip_name:
                    strip_code = strip_code.replace(strip_name, "[MASK]")

                sample = {
                    "strip_code": strip_code,
                    "strip_normal_context": strip_ctx
                }

                zipcode = compressor.compress_sample(sample, total_budget=budget)

                out_obj = {
                    "func_name": func_name,
                    "zipcode": zipcode,
                    "proj": proj
                }
                fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
                flog.write(json.dumps({"line": line_no}, ensure_ascii=False) + "\n")

            except Exception as e:
                print(f"[ERROR] line {line_no}: {e}")

    print("[DONE]")