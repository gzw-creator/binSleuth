"""Split projects 9:1, filter AST clones, and write train/test JSONL datasets."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import random
import re

from filter_codebleu_ast import CodeBleuAstScorer


def project_name(name):
    """Keep versions of a project in one partition (e.g. openssl-openssl-3.0)."""
    name = re.sub(r'[-_]v?\d.*$', '', name.strip())
    parts = name.split('-')
    if len(parts) == 2 and parts[0] == parts[1]:
        name = parts[0]
    if not name:
        raise ValueError('Empty project name')
    return name


def records(paths):
    for path in paths:
        with path.open(encoding='utf-8') as source:
            for line_no, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in ('instruction', 'input', 'output', 'arch', 'opt', 'proj'):
                    if not isinstance(row.get(key), str) or not row[key].strip():
                        raise ValueError(f'{path}:{line_no}: missing/non-string {key}')
                yield row


def target_code(row):
    return row['input'].split('\nRelated context functions:', 1)[0]


class Representatives:
    """Exact inverted subtree lookup; no approximate candidate sampling."""
    def __init__(self, threshold):
        self.threshold = threshold
        self.parts = []
        self.postings = defaultdict(list)

    def contains(self, parts):
        # A duplicate must exceed the threshold in BOTH directions. First
        # count query subtree multiplicities present in each representative.
        overlap = defaultdict(int)
        for subtree, count in Counter(parts.subtrees).items():
            for index in self.postings.get(subtree, ()):
                overlap[index] += count
        minimum = self.threshold * len(parts.subtrees)
        for index, count in overlap.items():
            if count > minimum and CodeBleuAstScorer.symmetric_score(parts, self.parts[index]) > self.threshold:
                return True
        return False

    def add(self, parts):
        index = len(self.parts)
        self.parts.append(parts)
        for subtree in parts.subtree_set:
            self.postings[subtree].append(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+', required=True,
                        help='JSONL files or directories of top-level JSONL files; use one context representation per run')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-ratio', type=float, default=0.9)
    parser.add_argument('--threshold', type=float, default=0.95)
    parser.add_argument('--train-projects', type=Path, help='Training project list, one name per line')
    parser.add_argument('--test-projects', type=Path, help='Test project list, one name per line')
    args = parser.parse_args()
    if not 0 < args.train_ratio < 1 or not 0 <= args.threshold <= 1:
        parser.error('train-ratio must be in (0,1); threshold must be in [0,1]')
    paths = sorted({p.resolve() for source in args.input
                    for p in (sorted(source.glob('*.jsonl')) if source.is_dir() else [source])})
    if not paths:
        parser.error('No input JSONL files')
    projects = sorted({project_name(row['proj']) for row in records(paths)})
    if len(projects) < 2:
        parser.error('At least two projects are required')
    if bool(args.train_projects) != bool(args.test_projects):
        parser.error('--train-projects and --test-projects must be supplied together')
    if args.train_projects:
        split = {role: [project_name(line) for line in path.read_text().splitlines() if line.strip()]
                 for role, path in [('train', args.train_projects), ('test', args.test_projects)]}
        if not split['train'] or not split['test']:
            parser.error('Training and test project lists must both be nonempty')
    else:
        shuffled = projects.copy()
        random.Random(args.seed).shuffle(shuffled)
        n = max(1, min(len(projects)-1, int(len(projects)*args.train_ratio)))
        split = dict(train=sorted(shuffled[:n]), test=sorted(shuffled[n:]))
    train, test = set(split['train']), set(split['test'])
    if train & test or set(projects) != train | test:
        parser.error('Project split must cover all input projects with disjoint train/test lists')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if list(args.output_dir.iterdir()):
        parser.error('Use an empty output directory')
    scorer = CodeBleuAstScorer()
    training = Representatives(args.threshold)
    testing = Representatives(args.threshold)
    counts = Counter()
    # Train first, then deduplicate test independently before cross-set filtering.
    with ExitStack() as stack:
        writers = {}
        for partition, selected, index in [('train', train, training), ('test', test, testing)]:
            for row in records(paths):
                if project_name(row['proj']) not in selected:
                    continue
                counts[partition+'_input'] += 1
                parts = scorer.parse(target_code(row))
                counts[partition+'_parse_errors'] += int(parts.parse_error)
                if index.contains(parts):
                    counts[partition+'_within_removed'] += 1
                    continue
                index.add(parts)
                if partition == 'test' and training.contains(parts):
                    counts['test_cross_removed'] += 1
                    continue
                # Training is merged; test remains grouped by architecture/opt.
                name = 'train.jsonl' if partition == 'train' else f"{row['arch']}_{row['opt']}_test.jsonl"
                if Path(name).name != name:
                    raise ValueError('Invalid architecture/optimization filename')
                path = args.output_dir/partition/name
                if path not in writers:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    writers[path] = stack.enter_context(path.open('w', encoding='utf-8'))
                writers[path].write(json.dumps(row, ensure_ascii=False)+'\n')
                counts[partition+'_retained'] += 1
                if counts[partition+'_input'] % 10000 == 0:
                    print(dict(counts), flush=True)
    print(json.dumps(dict(counts), indent=2))


if __name__ == '__main__':
    main()
