"""Compress decompiled caller/callee context under a token budget.

Input uses the flattened ``instruction/input/output/proj`` JSONL schema.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ppl_block import EntropyChunking
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.prompt_format import normalize_code, prompt_ids
from common.compression_timing import start_timing, format_code


CONTEXT_MARKER = "\nRelated context functions:\n"
OUTPUT_PREFIX = "The predicted function name is "


def parse_args():
    parser = argparse.ArgumentParser(description="Code Compressor")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Output directory (or a .jsonl path whose parent is used)",
    )
    parser.add_argument(
        "--log_path", type=str, required=True,
        help="Log directory (or a .jsonl path whose parent is used)",
    )
    parser.add_argument("--budget", type=int, default=2048,
                        help="Maximum complete serialized input tokens, including the prompt template")
    parser.add_argument("--prompt-template", default="chatml",
                        choices=["chatml", "instruct", "role_tags", "plain"])
    parser.add_argument(
        "--alpha", type=float, default=0.7,
        help="Weight of query-conditioned relevance versus size prior.",
    )
    parser.add_argument(
        "--threshold-k", type=float, default=2.5,
        help="MAD multiplier for adaptive block boundary detection.",
    )
    parser.add_argument(
        "--min-function-budget", type=int, default=32,
        help="Minimum per-function budget when the total budget permits it.",
    )
    parser.add_argument(
        "--device-map", default="cuda",
        help="Transformers device map; use cpu or auto when appropriate.",
    )
    return parser.parse_args()


class CodeCompressor:
    def __init__(
        self,
        model_name,
        device_map="cuda",
        alpha=0.7,
        threshold_k=2.5,
        min_function_budget=32,
        prompt_template="chatml",
    ):
        load_kwargs = {"torch_dtype": torch.bfloat16, "trust_remote_code": True}
        if device_map == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; pass --device-map cpu")
            # ``device_map='cuda'`` is not a valid Accelerate map on all
            # transformers versions. A one-device map is stable here.
            load_kwargs["device_map"] = {"": torch.cuda.current_device()}
        elif device_map in {"cpu", "none"}:
            load_kwargs["torch_dtype"] = torch.float32
        else:
            load_kwargs["device_map"] = device_map

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        if device_map in {"cpu", "none"}:
            self.model.to("cpu")
        self.model.eval()
        self.model.requires_grad_(False)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.prompt_template = prompt_template
        self.device = next(self.model.parameters()).device
        self.alpha = alpha
        self.threshold_k = threshold_k
        self.min_function_budget = min_function_budget
        self.chunker = EntropyChunking(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            threshold_k=threshold_k,
        )
        self.cache = {"log_ppl": {}, "len": {}, "conditioned": {}}

    def _ids(self, text, add_special_tokens=True):
        return self.tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            return_attention_mask=False,
        ).input_ids

    def get_token_length(self, text):
        if text not in self.cache["len"]:
            self.cache["len"][text] = len(self._ids(text, False))
        return self.cache["len"][text]

    def _start_ids(self):
        start_id = self.tokenizer.bos_token_id
        if start_id is None:
            start_id = self.tokenizer.eos_token_id
        if start_id is None:
            raise ValueError("Scoring requires a BOS or EOS token")
        return [start_id]

    def _mean_nll(self, input_ids, prefix_ids=None):
        """Score exactly input_ids, using an unscored causal start/prefix."""
        if not input_ids:
            return float("inf")
        prefix = self._start_ids() if prefix_ids is None else prefix_ids
        inputs = torch.tensor([prefix + input_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            outputs = self.model(input_ids=inputs)
        logits = outputs.logits[0, len(prefix)-1:-1].float()
        labels = inputs[0, len(prefix):]
        return float(torch.nn.functional.cross_entropy(logits, labels).item())

    def get_log_ppl(self, text):
        if text not in self.cache["log_ppl"]:
            self.cache["log_ppl"][text] = self._mean_nll(self._ids(text, False))
        return self.cache["log_ppl"][text]

    def get_ppl(self, text):
        """Compatibility helper; ranking uses log-PPL differences."""
        value = self.get_log_ppl(text)
        return math.exp(value) if math.isfinite(value) else float("inf")

    def get_condition_ppl(self, context, query):
        """Return query-conditioned log-PPL reduction in nats/token.

        This is a query-conditioned relevance proxy, not information gain:
        ``logPPL(query) - logPPL(query | context)``. Negative scores mean
        that the candidate made the query less predictable and are assigned
        zero relevance during allocation.
        """
        key = (context, query)
        if key in self.cache["conditioned"]:
            return self.cache["conditioned"][key]

        query_ids = self._ids(query, False)
        base_log_ppl = self.get_log_ppl(query)
        prefix_ids = self._start_ids() + self._ids(context + "\n\n", False)
        conditioned_log_ppl = self._mean_nll(query_ids, prefix_ids)
        if not math.isfinite(base_log_ppl) or not math.isfinite(conditioned_log_ppl):
            return 0.0
        score = base_log_ppl - conditioned_log_ppl
        self.cache["conditioned"][key] = score
        return score

    def build_query(self, main_code):
        return (
            "Task: Recover the original function name for [MASK].\n"
            f"{main_code}\n\n"
            "Answer:"
        )

    @staticmethod
    def _normalize(values):
        total = float(sum(values))
        if total <= 0:
            return [1.0 / len(values)] * len(values)
        return [float(value) / total for value in values]

    @staticmethod
    def _allocate_integer_budget(weights, total_budget, minimum):
        count = len(weights)
        total_budget = max(int(total_budget), 0)
        minimum = max(int(minimum), 0)
        if count == 0:
            return []
        if total_budget < minimum * count:
            minimum = 0
        weights = CodeCompressor._normalize(weights)

        budgets = [minimum] * count
        remaining = total_budget - sum(budgets)
        raw = [remaining * weight for weight in weights]
        floors = [int(value) for value in raw]
        budgets = [base + floor for base, floor in zip(budgets, floors)]
        leftover = total_budget - sum(budgets)
        order = sorted(
            range(count),
            key=lambda index: (raw[index] - floors[index], weights[index], -index),
            reverse=True,
        )
        for index in order[:leftover]:
            budgets[index] += 1
        return budgets

    def allocate_token_budget(self, sample, total_budget=2048, alpha=None):
        main_code = sample["strip_code"]
        query = self.build_query(main_code)
        alpha = self.alpha if alpha is None else float(alpha)
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        funcs = [{"name": "[TARGET]", "type": "target", "code": main_code}]
        for context in sample.get("strip_normal_context", []):
            if context.get("code", "").strip():
                funcs.append(
                    {
                        "name": context.get("func_name", "context"),
                        "type": context.get("relation", "context"),
                        "code": context["code"],
                    }
                )

        scores, lengths = [], []
        for index, func in enumerate(funcs):
            # The target is already in the query; scoring it as a candidate
            # would reward duplicating the target rather than useful context.
            raw_score = (
                0.0
                if index == 0
                else self.get_condition_ppl(func["code"], query)
            )
            scores.append(raw_score if math.isfinite(raw_score) and raw_score > 0 else 0.0)
            lengths.append(max(self.get_token_length(func["code"]), 1))

        relevance = self._normalize(scores)
        size_prior = self._normalize(lengths)
        weights = self._normalize(
            [
                alpha * score + (1 - alpha) * length
                for score, length in zip(relevance, size_prior)
            ]
        )
        budgets = self._allocate_integer_budget(
            weights, total_budget, self.min_function_budget
        )
        return list(zip(funcs, budgets))

    def compress_function(self, code, query, budget):
        budget = max(int(budget), 0)
        chunks = self.chunker.chunk_text_adaptive(
            code, threshold_k=self.threshold_k
        )
        items = []
        for index, chunk in enumerate(chunks):
            score = max(self.get_condition_ppl(chunk, query), 0.0)
            length = max(len(self._ids(chunk, False)), 1)
            items.append((index, score, length))

        count = len(items)
        dp = np.zeros((count + 1, budget + 1), dtype=np.float64)
        keep = np.zeros((count + 1, budget + 1), dtype=bool)
        for row in range(1, count + 1):
            index, value, weight = items[row - 1]
            dp[row] = dp[row - 1]
            if weight <= budget:
                candidates = dp[row - 1, :budget + 1 - weight] + value
                improved = candidates > dp[row - 1, weight:]
                keep[row, weight:] = improved
                dp[row, weight:] = np.where(
                    improved, candidates, dp[row - 1, weight:]
                )

        selected = set()
        capacity = budget
        for row in range(count, 0, -1):
            if keep[row, capacity]:
                index, _, weight = items[row - 1]
                selected.add(index)
                capacity -= weight

        parts = []
        for index, chunk in enumerate(chunks):
            if index in selected:
                parts.append(chunk)
            elif not parts or parts[-1] != "// ...":
                parts.append("// ...")
        return "\n".join(parts)

    def serialized_input_length(self, code):
        return len(prompt_ids(self.tokenizer, code, template=self.prompt_template))

    def compress_sample(self, sample, total_budget=2048):
        """Allocate net capacity; rerun selection if serialization exceeds Bmax.

        Never cut selected blocks or inject unselected target declarations.
        Omission markers and function separators are reserved before allocation.
        """
        start_timing(self)
        self.cache = {"log_ppl": {}, "len": {}, "conditioned": {}}
        self.chunker.cache.clear()
        query = self.build_query(sample["strip_code"])
        functions = [sample["strip_code"]] + [
            c["code"] for c in sample.get("strip_normal_context", [])
            if c.get("code", "").strip()
        ]
        chunk_counts = [len(self.chunker.chunk_text_adaptive(code, self.threshold_k))
                        for code in functions]
        # Reserve the maximal omission-marker layout plus all join separators.
        marker_overhead = "\n\n".join(
            "\n".join(["// ..."] * count) for count in chunk_counts
        )
        overhead = self.serialized_input_length(marker_overhead)
        code_budget = max(total_budget - overhead, 0)
        while True:
            allocation = self.allocate_token_budget(sample, code_budget)
            parts = [self.compress_function(func["code"], query, budget)
                     for func, budget in allocation]
            compressed = format_code(self, "\n\n".join(parts), normalize_code)
            measured = self.serialized_input_length(compressed)
            if measured <= total_budget:
                self.last_stats = {"serialized_input_tokens": measured,
                                   "net_code_budget": code_budget,
                                   "reserved_overhead_tokens": overhead,
                                   **self.compression_timing.result()}
                return compressed
            if code_budget == 0:
                raise ValueError("Serialized prompt exceeds input budget even with no selected chunks")
            # BPE boundary effects are measured rather than assumed additive.
            code_budget = max(0, code_budget - max(measured - total_budget, 1))


def parse_sample(obj):
    """Normalize a flattened nozip row for compression."""
    input_text = obj["input"]
    main_code, marker, context_code = input_text.partition(CONTEXT_MARKER)
    contexts = []
    if marker and context_code.strip():
        # build_nozip_dataset joins each context function with a blank line.
        # The flattened schema no longer records caller versus callee, but the
        # serialization boundary itself can be recovered without parsing C.
        context_units = [
            unit for unit in context_code.split("\n\n") if unit.strip()
        ]
        contexts = [
            {
                "func_name": f"context_{index}",
                "relation": "context",
                "code": unit,
            }
            for index, unit in enumerate(context_units, 1)
        ]
    output = obj.get("output", "")
    func_name = (
        output[len(OUTPUT_PREFIX) :].strip()
        if output.startswith(OUTPUT_PREFIX)
        else output.strip()
    )
    return {
        "strip_code": main_code,
        "strip_normal_context": contexts,
        "func_name": func_name,
        "proj": obj.get("proj", ""),
    }


def main():
    args = parse_args()
    if args.budget <= 0:
        raise SystemExit("--budget must be positive")
    if not 0 <= args.alpha <= 1:
        raise SystemExit("--alpha must be between 0 and 1")
    if args.threshold_k < 0:
        raise SystemExit("--threshold-k must be non-negative")

    output_dir = (
        os.path.dirname(args.output_path)
        if args.output_path.endswith(".jsonl")
        else args.output_path
    )
    log_dir = (
        os.path.dirname(args.log_path)
        if args.log_path.endswith(".jsonl")
        else args.log_path
    )
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    input_name = os.path.basename(args.input_path)
    name, extension = os.path.splitext(input_name)
    output_path = os.path.join(output_dir, f"{name}_b{args.budget}{extension}")
    log_path = os.path.join(log_dir, f"{name}_b{args.budget}.log.jsonl")
    print(f"[INFO] input: {args.input_path}")
    print(f"[INFO] output: {output_path}")
    print(f"[INFO] log: {log_path}")
    print(f"[INFO] budget: {args.budget}")

    compressor = CodeCompressor(
        args.model_name,
        device_map=args.device_map,
        alpha=args.alpha,
        threshold_k=args.threshold_k,
        min_function_budget=args.min_function_budget,
        prompt_template=args.prompt_template,
    )
    with open(args.input_path, "r", encoding="utf-8") as handle:
        total_lines = sum(1 for _ in handle)

    errors = 0
    with open(args.input_path, "r", encoding="utf-8") as source, open(
        output_path, "w", encoding="utf-8"
    ) as output, open(log_path, "w", encoding="utf-8") as log:
        for line_no, line in enumerate(tqdm(source, total=total_lines), 1):
            try:
                obj = json.loads(line)
                sample = parse_sample(obj)
                if not sample["strip_code"].strip():
                    raise ValueError("empty target code after schema parsing")
                zipcode = compressor.compress_sample(sample, total_budget=args.budget)
                output.write(
                    json.dumps(
                        {
                            "func_name": sample["func_name"],
                            "zipcode": zipcode,
                            "proj": sample["proj"],
                            **{k: obj[k] for k in ("arch", "opt") if k in obj},
                            **compressor.compression_timing.result(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                log.write(
                    json.dumps(
                        {
                            "line": line_no,
                            "input_chars": len(obj.get("input", "")),
                            "output_chars": len(zipcode),
                            "output_tokens": len(compressor._ids(zipcode, False)),
                            "compression_seconds": compressor.last_stats["compress_time_sec"],
                            "scoring_model": args.model_name,
                            "prompt_template": args.prompt_template,
                            **compressor.last_stats,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            except Exception as error:
                errors += 1
                print(f"[ERROR] line {line_no}: {error}")

    print(f"[DONE] errors={errors} output={output_path}")
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
