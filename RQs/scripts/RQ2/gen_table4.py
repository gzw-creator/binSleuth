#!/usr/bin/env python3
"""Generate table4.csv beside this script from RQs/res/RQ2/table4/short and long.

Usage: python gen_table4.py [./table4]
Default input resolves relative to this script.
"""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[1] / "res" / "RQ2" / "table4"

COLUMNS = ('Tokens', 'F1', 'Comp. Time (s)', 'Infer. Time (s)', 'Total Time (s)')
VARIANT_ORDER = ('normalctx', 'random_chunk_select', 'string_lib_heuristic',
                 'ctxzip_wo_sc', 'ctxzip_wo_fr', 'ctxzip')
VARIANT_LABELS = {
    'normalctx': 'NormalCtx',
    'random_chunk_select': 'Random Chunk Selection',
    'string_lib_heuristic': 'String/Library-Call Priority Heuristic',
    'ctxzip_wo_sc': 'CtxZip w/o SC',
    'ctxzip_wo_fr': 'CtxZip w/o FR',
    'ctxzip': 'CtxZip',
}


def summarize(path, token_field):
    keys = (token_field, 'tp', 'fp', 'fn', 'compress_time_sec', 'inference_time_sec', 'end_to_end_time_sec')
    sums = dict.fromkeys(keys, 0.)
    count = 0
    with path.open() as source:
        for number, line in enumerate(source, 1):
            row = json.loads(line)
            for key in sums:
                value = row[key]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'{path}:{number}: invalid {key}')
                sums[key] += value
            count += 1
    if not count:
        raise ValueError(f'Empty file: {path}')
    denominator = 2*sums['tp'] + sums['fp'] + sums['fn']
    values = (sums[token_field]/count, 2*sums['tp']/denominator if denominator else 0.,
              sums['compress_time_sec']/count, sums['inference_time_sec']/count, sums['end_to_end_time_sec']/count)
    return count, values


def formatted(values):
    return [f'{v:.{3 if i == 1 else 2}f}' for i, v in enumerate(values)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', nargs='?', type=Path, default=DEFAULT_INPUT,
                        help='Directory containing short/ and long/ (default: RQs/res/RQ2/table4)')
    parser.add_argument('--token-field', choices=['user_tokens', 'code_tokens'], default='user_tokens')
    args = parser.parse_args()
    print(f'Token field: {args.token_field}; F1: pooled micro-F1; times: sample means (seconds).')
    rows = []
    for group in ('short', 'long'):
        directory = args.input_dir / group
        files = sorted(directory.glob('*_prediction_light.jsonl'))
        if not files:
            parser.error(f'No *_prediction_light.jsonl files found in {directory}')
        ranks = {name: index for index, name in enumerate(VARIANT_ORDER)}
        files.sort(key=lambda path: (ranks.get(path.name.removesuffix('_prediction_light.jsonl'), len(ranks)), path.name))
        print(f'\n{directory.name}\nVariant | ' + ' | '.join(COLUMNS))
        for path in files:
            variant = path.name.removesuffix('_prediction_light.jsonl')
            label = VARIANT_LABELS.get(variant, variant)
            if directory.name == 'long' and variant == 'normalctx':
                label = 'NormalCtx (Head Truncation)'
            _, values = summarize(path, args.token_field)
            cells = formatted(values)
            rows.append([group, label, *cells])
            print(f'{label} | ' + ' | '.join(cells))
    output = HERE / 'table4.csv'
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('Length', 'Variant', *COLUMNS))
        writer.writerows(rows)
    print(f'\nSaved {output}')


if __name__ == '__main__':
    main()
