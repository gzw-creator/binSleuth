"""Build Table 4 paired inputs from data_gen/build_dataset.py NormalCtx output."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'data_gen'/'ctx_zip'))
from common.prompt_format import normalize_code, prompt_ids
from common.compression_timing import STAGES, start_timing, format_code

FIELDS = ('instruction', 'input', 'output', 'proj', 'arch', 'opt')
VARIANTS = {
    'short': ('normalctx', 'ctxzip_wo_sc', 'ctxzip_wo_fr', 'ctxzip'),
    'long': ('normalctx', 'random_chunk_select', 'string_lib_heuristic',
             'ctxzip_wo_sc', 'ctxzip_wo_fr', 'ctxzip'),
}


def input_files(sources):
    """Read merged data_gen outputs, never recursively ingest parts/index files."""
    paths = set()
    for source in sources:
        if source.is_dir():
            candidates = sorted(source.glob('*_test.jsonl'))
            if not candidates:
                candidates = sorted(source.glob('*.jsonl'))
            paths.update(p.resolve() for p in candidates if p.name != 'source_index.jsonl')
        else:
            paths.add(source.resolve())
    if not paths:
        raise ValueError('No NormalCtx JSONL files found')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return sorted(paths)


def build(paths, output, compressor, budget, seed):
    """Partition once by original serialized NormalCtx; preserve paired order."""
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    counts = Counter()
    with ExitStack() as stack:
        writers = {}
        for subset, variants in VARIANTS.items():
            directory = output/subset
            directory.mkdir()
            for variant in variants:
                writers[subset, variant] = stack.enter_context(
                    (directory/f'{variant}.jsonl').open('w', encoding='utf-8'))
        source_index = 0
        for path in paths:
            with path.open(encoding='utf-8') as source:
                for line_no, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    original = json.loads(line)
                    try:
                        row = {key: original[key] for key in FIELDS}
                        if not all(isinstance(value, str) for value in row.values()):
                            raise ValueError('Required dataset fields must be strings')
                        if row['arch'] not in ('arm_32', 'mips_32', 'x86_32', 'x86_64') or row['opt'] not in ('O0', 'O1', 'O2', 'O3'):
                            raise ValueError('Unsupported architecture/optimization')
                        if '[MASK]' not in row['input'].split('\nRelated context functions:', 1)[0]:
                            raise ValueError('Expected a [MASK] target from data_gen/build_dataset.py')
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f'{path}:{line_no}: {exc}') from exc
                    length = len(prompt_ids(compressor.tokenizer, row['input'].strip(),
                                            instruction=row['instruction'].strip(),
                                            template=compressor.prompt_template))
                    subset = 'short' if length <= budget else 'long'
                    variants = compressor.build_variants(row, subset, budget, seed+source_index)
                    variants['normalctx'] = dict(row, **dict.fromkeys((*STAGES, 'compress_time_sec'), 0.))
                    start_timing(compressor)
                    formatted = format_code(compressor, row['input'], normalize_code)
                    variants['ctxzip_wo_sc'] = dict(row, input=formatted, **compressor.compression_timing.result())
                    for name in VARIANTS[subset]:
                        value = variants[name]
                        if name not in ('normalctx', 'ctxzip_wo_sc'):
                            actual = len(prompt_ids(compressor.tokenizer, value['input'].strip(),
                                                    instruction=row['instruction'].strip(),
                                                    template=compressor.prompt_template))
                            if actual > budget:
                                raise ValueError(f'{path}:{line_no}: {name} exceeds budget')
                        processed = len(prompt_ids(compressor.tokenizer, value['input'].strip(),
                                                   instruction=row['instruction'].strip(),
                                                   template=compressor.prompt_template))
                        value['user_tokens'] = length if name == 'normalctx' and subset == 'long' else min(processed, budget)
                        writers[subset, name].write(json.dumps(value, ensure_ascii=False)+'\n')
                    source_index += 1
                    counts[subset] += 1
                    if source_index % 100 == 0:
                        print(f'Prepared {source_index}: {dict(counts)}', flush=True)
        if not source_index:
            raise ValueError('No source records')
    print(json.dumps(dict(counts), indent=2))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+', required=True,
                        help='NormalCtx merged JSONL files or build_dataset.py output directories')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'RQs'/'res'/'RQ2'/'table4'/'data')
    parser.add_argument('--model', required=True, help='Frozen Qwen2.5-Coder-7B-Instruct checkpoint')
    parser.add_argument('--budget', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device-map', default='cuda', help='cuda, cpu, or auto')
    parser.add_argument('--prompt-template', choices=('chatml', 'instruct', 'role_tags', 'plain'), default='chatml')
    args = parser.parse_args()
    if args.budget < 1:
        parser.error('--budget must be positive')
    try:
        paths = input_files(args.input)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Use an empty output directory')
    from semantic_variants import VariantCompressor
    compressor = VariantCompressor(args.model, device_map=args.device_map,
                                   prompt_template=args.prompt_template)
    build(paths, args.output_dir, compressor, args.budget, args.seed)


if __name__ == '__main__':
    main()
