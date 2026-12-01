#!/usr/bin/env python3
"""Generate Table 2 from prediction_light.jsonl using precomputed token and scoring counts."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[1] / "res" / "preliminary_lab" / "prediction_light.jsonl"
ARCHITECTURES = ("arm_32", "mips_32", "x86_32", "x86_64")
BUCKETS = ("Short", "Medium", "Long")


INFERENCE_USER_BUDGET = 1792


def length_bucket(tokens):
    return 'Short' if tokens <= 1024 else 'Medium' if tokens <= 2048 else 'Long'


def empty_stats():
    return dict(samples=0, truncated=0, tp=0, fp=0, fn=0)


def update(stats, truncated, counts):
    stats['samples'] += 1
    stats['truncated'] += int(truncated)
    for key, value in zip(('tp', 'fp', 'fn'), counts):
        stats[key] += value


def f1(stats):
    denominator = 2*stats['tp'] + stats['fp'] + stats['fn']
    return 2*stats['tp']/denominator if denominator else 0.0


def print_console_table(rows):
    """Print an aligned terminal table without extra output files or packages."""
    headers = ("Arch", "Length", "Samples", "Share", "Truncated", "Trunc. rate", "F1")
    cells = [(r['arch'], r['length_bucket'], f"{r['samples']:,}",
              f"{100*r['sample_ratio']:.2f}%", f"{r['truncated']:,}",
              f"{100*r['truncation_ratio']:.2f}%", f"{r['f1']:.4f}") for r in rows]
    widths = [max(len(row[i]) for row in [headers, *cells]) for i in range(len(headers))]
    def border(left, middle, right):
        return left + middle.join('─'*(width+2) for width in widths) + right
    def line(values):
        return '│ ' + ' │ '.join(value.ljust(width) if i < 2 else value.rjust(width)
                                  for i, (value, width) in enumerate(zip(values, widths))) + ' │'
    print(border('┌', '┬', '┐'))
    print(line(headers))
    print(border('├', '┼', '┤'))
    previous = None
    for row in cells:
        if previous is not None and previous != row[0]:
            print(border('├', '┼', '┤'))
        print(line(row))
        previous = row[0]
    print(border('└', '┴', '┘'), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", nargs="?", type=Path, help="Input JSONL (default: RQs/res/preliminary_lab/prediction_light.jsonl)")
    parser.add_argument("--input", type=Path, help="Input JSONL; use this or the positional path")
    parser.add_argument("--output-csv", type=Path, default=HERE / "table2.csv")
    args = parser.parse_args()
    if args.input_path is not None and args.input is not None:
        parser.error("Specify the input either positionally or with --input, not both")
    args.input = args.input_path or args.input or DEFAULT_INPUT
    if args.output_csv.resolve() == args.input.resolve():
        parser.error("Output must not overwrite input")
    grouped = defaultdict(empty_stats)
    total = 0
    with args.input.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if record["arch"] not in ARCHITECTURES:
                    raise ValueError(f"Unknown arch: {record['arch']}")
                if record["opt"] not in ("O0", "O1", "O2", "O3"):
                    raise ValueError(f"Unknown opt: {record['opt']}")
                for key in ("code_tokens", "user_tokens", "tp", "fp", "fn"):
                    if type(record[key]) is not int or record[key] < 0:
                        raise ValueError(f"{key} must be a nonnegative integer")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{args.input}:{line_no}: {exc}") from exc
            bucket = length_bucket(record["code_tokens"])
            truncated = record["user_tokens"] >= INFERENCE_USER_BUDGET
            counts = tuple(record[key] for key in ("tp", "fp", "fn"))
            update(grouped[record["arch"], bucket], truncated, counts)
            update(grouped["Overall", bucket], truncated, counts)
            total += 1
    if not total:
        raise ValueError(f"No records in {args.input}")
    rows = []
    for arch in (*ARCHITECTURES, "Overall"):
        denominator = sum(grouped[arch, b]["samples"] for b in BUCKETS)
        for bucket in BUCKETS:
            stats = grouped[arch, bucket]
            n = stats["samples"]
            rows.append(dict(arch=arch, length_bucket=bucket, samples=n,
                             sample_ratio=n / denominator if denominator else 0.0,
                             truncated=stats["truncated"],
                             truncation_ratio=stats["truncated"] / n if n else 0.0,
                             f1=f1(stats), tp=stats["tp"], fp=stats["fp"], fn=stats["fn"]))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Processed {total:,} records. Saved CSV: {args.output_csv.resolve()}")
    print("\nTable 2: Length buckets and naming F1", flush=True)
    print_console_table(rows)


if __name__ == "__main__":
    main()
