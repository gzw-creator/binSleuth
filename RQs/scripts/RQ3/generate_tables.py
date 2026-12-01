#!/usr/bin/env python3
"""Generate manuscript Tables 5 and 8 from five-fold lightweight predictions.

Run from the repository root: python RQs/scripts/RQ3/generate_tables.py
F1 is pooled within each fold/optimization; Table 5 uses the unweighted
mean and sample standard deviation (ddof=1) of the five unrounded F1 scores.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[1] / 'res' / 'RQ3'
METHODS = (('HexT5', 'hext5'), ('SymGen-O', 'symgen-O'),
           ('SymGen-R', 'symgen-R'), ('BLens', 'BLens'), ('BinSleuth', 'Binsleuth'))
OPTS = ('O0', 'O1', 'O2', 'O3')
FOLDS = range(1, 6)


def load(path):
    totals = {opt: [0, 0, 0, 0] for opt in OPTS}
    identities = {}
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row['arch'] != 'x86_64' or row['opt'] not in OPTS:
                    raise ValueError('Expected x86_64 and optimization O0–O3')
                identity = row['id']
                if not isinstance(identity, str) or not identity or identity in identities:
                    raise ValueError('Missing or duplicate sample ID')
                identities[identity] = (row['opt'], row['ground-truth'])
                counts = [row[key] for key in ('tp', 'fp', 'fn')]
                if any(type(value) is not int or value < 0 for value in counts):
                    raise ValueError('TP/FP/FN must be nonnegative integers')
                aggregate = totals[row['opt']]
                for i, value in enumerate(counts):
                    aggregate[i] += value
                aggregate[3] += 1
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{path}:{number}: {exc}') from exc
    if any(not values[3] for values in totals.values()):
        raise ValueError(f'{path}: missing optimization samples')
    scores = {}
    for opt, (tp, fp, fn, _) in totals.items():
        denominator = 2 * tp + fp + fn
        scores[opt] = 2 * tp / denominator if denominator else 0.0
    return scores, {opt: values[3] for opt, values in totals.items()}, identities


def print_table(headers, rows):
    cells = [[str(value) for value in row] for row in [headers, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for index, row in enumerate(cells):
        print(' | '.join(value.ljust(width) for value, width in zip(row, widths)))
        if index == 0:
            print('-+-'.join('-' * width for width in widths))


def write_csv(path, headers, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerows(headers)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT,
                        help='Directory containing the five method directories (default: RQs/res/RQ3)')
    args = parser.parse_args()
    scores, reference, test_counts = {}, {}, {}
    for method, directory in METHODS:
        scores[method] = {}
        for fold in FOLDS:
            path = args.input_dir / directory / f'k{fold}_prediction_light.jsonl'
            values, counts, identities = load(path)
            if fold not in reference:
                reference[fold], test_counts[fold] = identities, counts
            elif identities != reference[fold]:
                raise ValueError(f'{path}: sample IDs, optimization levels or labels differ between methods')
            scores[method][fold] = values
            print(f'Loaded {method:10s} k{fold}: {sum(counts.values()):,} test records', flush=True)

    print('\nFive-fold test counts (identical across all five methods)')
    count_rows = [[f'#{fold}', *[test_counts[fold][opt] for opt in OPTS],
                   sum(test_counts[fold].values())] for fold in FOLDS]
    print_table(['Fold', *OPTS, 'Total'], count_rows)

    table5 = [[method, *[f'{mean(scores[method][fold][opt] for fold in FOLDS):.3f} ± '
                          f'{stdev(scores[method][fold][opt] for fold in FOLDS):.3f}'
                          for opt in OPTS]] for method, _ in METHODS]
    table8 = [[method, *[f'{scores[method][fold][opt]:.3f}'
                         for opt in OPTS for fold in FOLDS]] for method, _ in METHODS]
    print('\nTable 5: F1 mean ± sample standard deviation across five folds')
    print_table(['Method', *OPTS], table5)
    print('\nTable 8: Per-fold F1')
    print_table(['Method', *[f'{opt}/#{fold}' for opt in OPTS for fold in FOLDS]], table8)
    # Table 8 follows the manuscript's two-level optimization/fold header.
    write_csv(HERE / 'table5.csv', [['Method', *OPTS]], table5)
    write_csv(HERE / 'table8.csv',
              [['Method', *[value for opt in OPTS for value in (opt, '', '', '', '')]],
               ['', *[f'#{fold}' for opt in OPTS for fold in FOLDS]]], table8)
    print(f'\nSaved {HERE / "table5.csv"}\nSaved {HERE / "table8.csv"}', flush=True)


if __name__ == '__main__':
    main()
