"""Generate RQ1 Table 1 or Table 3 from prediction JSONL.

Run: python generate_table.py tb1
     python generate_table.py tb3 --input-dir ./table3
Defaults resolve relative to this script, independently of the working directory.
"""
import argparse
import csv
import json
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, getcontext
from pathlib import Path

getcontext().prec = 50
HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[1] / "res" / "RQ1"
MODELS = (("codellama", "CodeLlama-7B"), ("qwen", "Qwen2.5-Coder-7B"),
          ("deepseek", "DeepSeek-Coder-6.7B"))
TB1_HEADER = ("Arch", "Metric", *(label for _, label in MODELS))
VARIANTS = ("comments", "newlines", "spaces")
TB3_HEADER = ["Model", "Arch", "w/o Comments Delta F1", "w/o Comments Delta Token",
              "w/o Newlines Delta F1", "w/o Newlines Delta Token",
              "w/o Spaces Delta F1", "w/o Spaces Delta Token", "Total Delta Token"]


def format_number(value, places):
    return format(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP), f".{places}f")


def change(value, baseline):
    if baseline == 0:
        raise ValueError("Cannot calculate relative change against a zero baseline.")
    return 100 * (value - baseline) / baseline


def percentage(value):
    rounded = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{rounded:+.2f}%"


def load(path):
    totals = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                arch = row["arch"]
                if not isinstance(arch, str) or not arch:
                    raise ValueError("arch must be a nonempty string")
                tp, fp, fn = row["tp"], row["fp"], row["fn"]
                tok_val = row["tokens"]
                values = [Decimal(str(v)) for v in (tp, fp, fn, tok_val)]
                if any(not value.is_finite() or value < 0 for value in values) or any(value != value.to_integral_value() for value in values[:3]):
                    raise ValueError("Counts must be finite nonnegative integers; tokens must be finite and nonnegative")
            except (KeyError, ValueError, TypeError, InvalidOperation) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            sums = totals.setdefault(arch, [Decimal(0), Decimal(0), Decimal(0), Decimal(0), 0])
            for i, value in enumerate(values):
                sums[i] += value
            sums[4] += 1
    if not totals:
        raise ValueError(f"No records in {path}")
    result = {}
    for arch, (tp, fp, fn, tokens, count) in totals.items():
        denominator = 2 * tp + fp + fn
        result[arch] = {"f1": 2 * tp / denominator if denominator else Decimal(0),
                        "tokens": tokens / count, "token_total": tokens, "count": count}
    return result


def build_tb1_rows(directory):
    results = {}
    for model, _ in MODELS:
        for prefix, suffix in (("F", "w_comments"), ("U", "wo_comments")):
            results[model, prefix] = load(directory / f"{prefix}_{model}_{suffix}_light.jsonl")
    architectures = set(next(iter(results.values())))
    if any(set(data) != architectures for data in results.values()):
        raise ValueError("Architecture sets differ between input files")
    rows = []
    for arch in sorted(architectures):
        for model, _ in MODELS:
            if results[model, "F"][arch]["count"] != results[model, "U"][arch]["count"]:
                raise ValueError(f"F/U record counts differ for {model}/{arch}")
        for metric, places in (("f1", 4), ("tokens", 2)):
            label = "F1" if metric == "f1" else "Token"
            for prefix in ("F", "U"):
                row = [arch, f"{label} ({prefix})"]
                for model, _ in MODELS:
                    value = results[model, prefix][arch][metric]
                    cell = format_number(value, places)
                    if prefix == "U":
                        delta = change(value, results[model, "F"][arch][metric])
                        cell += f" ({percentage(delta)})"
                    row.append(cell)
                rows.append(row)
    return rows


def print_tb1(rows):
    widths = [max(len(TB1_HEADER[i]), *(len(row[i]) for row in rows)) for i in range(len(TB1_HEADER))]
    def line(values):
        return " | ".join(value.ljust(width) for value, width in zip(values, widths))
    separator = "-+-".join("-" * width for width in widths)
    print(line(TB1_HEADER))
    previous = None
    for row in rows:
        if row[0] != previous:
            print(separator)
            previous = row[0]
        print(line(row))


def build_tb3_rows(directory):
    rows = []
    for prefix, label in (("F", "Format Model"), ("U", "Unformat Model")):
        filename = "F_original_light.jsonl" if prefix == "F" else "U_original.jsonl"
        original = load(directory / filename)
        variants = [load(directory / f"{prefix}_wo_{v}_light.jsonl") for v in VARIANTS]
        if any(set(data) != set(original) for data in variants):
            raise ValueError(f"Architecture sets differ for {prefix}")
        for arch, baseline in sorted(original.items()):
            row = [label, arch]
            deltas = []
            for data in variants:
                variant = data[arch]
                if variant["count"] != baseline["count"]:
                    raise ValueError(f"Record counts differ for {prefix}/{arch}")
                delta = change(variant["token_total"], baseline["token_total"])
                row.extend((percentage(change(variant["f1"], baseline["f1"])), percentage(delta)))
                deltas.append(delta)
            row.append(percentage(sum(deltas)))
            rows.append(row)
    return rows


def print_tb3(rows):
    titles = ["Arch", "Comments dF1", "dToken", "Newlines dF1", "dToken", "Spaces dF1", "dToken", "Total dToken"]
    widths = [max(len(title), *(len(row[i+1]) for row in rows)) for i, title in enumerate(titles)]
    def format_row(values):
        return " | ".join(value.ljust(width) for value, width in zip(values, widths))
    line = "-+-".join("-" * width for width in widths)
    print(format_row(titles))
    previous = None
    for row in rows:
        if row[0] != previous:
            print(line)
            print(row[0])
            print(line)
            previous = row[0]
        print(format_row(row[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", choices=("tb1", "tb3"), help="Select the comparison table or formatting ablation table")
    parser.add_argument("-i", "--input-dir", type=Path, help="Default: RQs/res/RQ1/table1 or table3")
    parser.add_argument("-o", "--output", type=Path, help="Default: table1.csv or table3.csv beside script")
    args = parser.parse_args()
    table_dir = DATA_ROOT / ("table1" if args.table == "tb1" else "table3")
    directory = args.input_dir if args.input_dir is not None else table_dir
    output = args.output if args.output is not None else HERE / (table_dir.name + ".csv")
    try:
        if args.table == "tb1":
            rows = build_tb1_rows(directory)
            header, printer = TB1_HEADER, print_tb1
        else:
            rows = build_tb3_rows(directory)
            header, printer = TB3_HEADER, print_tb3
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Input: {directory.resolve()}")
    print("Token field: tokens; F1: pooled TP/FP/FN; Decimal ROUND_HALF_UP.")
    if args.table == "tb1":
        print("Token: mean per record. Changes: U relative to F.")
    else:
        print("Delta F1 and Token: relative changes against original.")
        print("Total Delta Token: sum of the three token changes.")
    printer(rows)
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
