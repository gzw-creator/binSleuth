"""Split binary project directories into five reproducible project-level folds."""
import argparse
import json
from pathlib import Path
import random
import re

HERE = Path(__file__).resolve().parent


def project_name(name):
    # Same version grouping as data_gen/prepare_dataset.py, without AST imports.
    name = re.sub(r'[-_]v?\d.*$', '', name.strip())
    parts = name.split('-')
    if len(parts) == 2 and parts[0] == parts[1]:
        name = parts[0]
    if not name:
        raise ValueError('Empty project name')
    return name


def project_folds(roots, seed=42):
    aliases = {}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f'Not a directory: {root}')
        for path in sorted(root.iterdir()):
            if path.is_dir():
                aliases.setdefault(project_name(path.name), set()).add(path.name)
    projects = sorted(aliases)
    if len(projects) < 5:
        raise ValueError(f'Five-fold splitting requires at least five projects; found {len(projects)}')
    random.Random(seed).shuffle(projects)
    folds = []
    start = 0
    for index in range(5):
        size = len(projects)//5 + (index < len(projects)%5)
        test = sorted(projects[start:start+size])
        folds.append(dict(fold=f'k{index+1}', train=sorted(set(projects)-set(test)), test=test))
        start += size
    return dict(seed=seed, project_count=len(projects),
                binary_roots=[str(p.resolve()) for p in roots],
                project_directories={key: sorted(value) for key, value in sorted(aliases.items())},
                folds=folds)


def write_results(plan, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    (output/'project_folds.json').write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
    for fold in plan['folds']:
        directory = output/fold['fold']
        directory.mkdir()
        split = {key: fold[key] for key in ('train', 'test')}
        for role in ('train', 'test'):
            (directory/f'{role}_projects.txt').write_text('\n'.join(split[role])+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary-root', type=Path, nargs='+', required=True,
                        help='Directories whose immediate children are projects, e.g. bins/x86_64/O0 through O3')
    parser.add_argument('--output-dir', type=Path,
                        default=HERE.parents[1]/'res'/'RQ3'/'folds')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    try:
        for root in args.binary_root:
            if args.output_dir.resolve().is_relative_to(root.resolve()):
                raise ValueError('Output must be outside the input project directories')
        plan = project_folds(args.binary_root, args.seed)
        write_results(plan, args.output_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Projects: {plan['project_count']}")
    for fold in plan['folds']:
        print(f"{fold['fold']}: train={len(fold['train'])}, test={len(fold['test'])}")
    print(f'Saved {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
