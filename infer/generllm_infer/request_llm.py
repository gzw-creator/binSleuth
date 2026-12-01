"""Shared OpenAI-compatible API inference for zero-/few-shot RQ4 experiments."""
import argparse
import json
import os
from pathlib import Path
import re
import time

import requests
from tqdm import tqdm

SYSTEM = 'You are an expert in software reverse engineering.'
OUTPUT_INSTRUCTION = ('Please output ONLY the final inferred function name, '
                      'and it MUST be wrapped with <output></output>.')
DEFAULT_DEMO_INDICES = (3440, 5899)


def normalize_demo_output(output):
    match = re.search(r'<output>(.*?)</output>', output, re.DOTALL | re.IGNORECASE)
    if match:
        name = match.group(1).strip()
    else:
        name = re.sub(r'^The predicted function name is\s+', '', output.strip()).rstrip('.')
    return f'<output>{name}</output>'


def load_demonstrations(path, indices):
    if not indices or any(index < 0 for index in indices):
        raise ValueError('Demonstration indices must be nonnegative and nonempty')
    wanted = set(indices)
    examples = {}
    with path.open(encoding='utf-8') as source:
        for index, line in enumerate(source):
            if index in wanted:
                examples[index] = json.loads(line)
            if len(examples) == len(wanted):
                break
    if wanted - examples.keys():
        raise ValueError(f'Demonstration indices not found: {sorted(wanted - examples.keys())}')
    return [examples[index] for index in indices]


def build_messages(item, demonstrations=()):
    messages = [{'role': 'system', 'content': SYSTEM}]
    for example in demonstrations:
        messages.extend([
            {'role': 'user', 'content': example['instruction'] + '\n' + example['input']},
            {'role': 'assistant', 'content': normalize_demo_output(example['output'])},
        ])
    messages.append({'role': 'user', 'content': item['instruction'] + '\n' + item['input'] + '\n' + OUTPUT_INSTRUCTION})
    return messages


def records(path):
    with path.open(encoding='utf-8') as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def resume_count(input_path, output_path):
    """Validate existing predictions and remove an interrupted final line."""
    if not output_path.exists():
        return 0
    source = iter(records(input_path))
    count = 0
    truncate_at = None
    with output_path.open('rb') as output:
        while True:
            start = output.tell()
            line = output.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                truncate_at = start
                break
            row = json.loads(line)
            expected = next(source, None)
            original = {key: value for key, value in row.items() if key != 'prediction'}
            if expected is None or original != expected or not isinstance(row.get('prediction'), str):
                raise ValueError(f'Resume mismatch at sample {count + 1}')
            count += 1
    if truncate_at is not None:
        with output_path.open('rb+') as output:
            output.truncate(truncate_at)
    return count


def request_prediction(session, url, headers, payload, timeout, retries):
    """Retry transient failures; never save an API error as a model prediction."""
    for attempt in range(retries + 1):
        try:
            response = session.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException:
            if attempt == retries:
                raise RuntimeError('API request failed after retries') from None
        else:
            if response.status_code == 200:
                result = response.json()
                content = result['choices'][0]['message']['content']
                if not isinstance(content, str) or not content.strip():
                    raise ValueError('API returned no prediction text')
                return content
            if response.status_code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f'API returned HTTP {response.status_code}')
            if attempt == retries:
                raise RuntimeError(f'API returned HTTP {response.status_code} after retries')
        time.sleep(min(2 ** attempt, 16))


def process_file(args, input_path, output_path, session, demonstrations):
    if input_path.resolve() == output_path.resolve():
        raise ValueError('Input and output must differ')
    completed = resume_count(input_path, output_path) if args.resume else 0
    if output_path.exists() and not args.resume:
        raise FileExistsError(f'{output_path} exists; use --resume or a new output path')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {'Content-Type': 'application/json'}
    if args.api_key:
        headers['Authorization'] = f'Bearer {args.api_key}'
    with output_path.open('a' if args.resume else 'w', encoding='utf-8') as output:
        for index, item in enumerate(tqdm(records(input_path), desc=input_path.name, unit='sample')):
            if index < completed:
                continue
            if not all(isinstance(item.get(key), str) for key in ('instruction', 'input')):
                raise ValueError(f'Sample {index + 1}: instruction/input strings are required')
            if 'prediction' in item:
                raise ValueError('Use unpredicted input records')
            payload = dict(model=args.model, messages=build_messages(item, demonstrations),
                           temperature=args.temperature, max_tokens=args.max_tokens, top_p=args.top_p)
            item['prediction'] = request_prediction(session, args.base_url, headers, payload,
                                                    args.timeout, args.retries)
            output.write(json.dumps(item, ensure_ascii=False) + '\n')
            output.flush()
    print(f'Saved {output_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--base_url', '--base-url', required=True, help='Complete Chat Completions URL')
    parser.add_argument('--api_key', '--api-key', default=None)
    parser.add_argument('--api-key-env', default='API_KEY', help='Environment variable containing the API key')
    parser.add_argument('--input_path', '--input', type=Path, required=True, help='JSONL file or directory')
    parser.add_argument('--output_path', '--output-dir', type=Path, required=True, help='Output directory')
    parser.add_argument('--mode', choices=['zero-shot', 'few-shot'], default='zero-shot')
    parser.add_argument('--demo_path', '--demo-path', type=Path)
    parser.add_argument('--demo_indices', '--demo-indices', type=int, nargs='+', default=DEFAULT_DEMO_INDICES,
                        help='Zero-based physical training-file line indices')
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--max_tokens', '--max-tokens', type=int, default=256)
    parser.add_argument('--top_p', '--top-p', type=float, default=1.0)
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.max_tokens < 1 or args.timeout <= 0 or args.retries < 0:
        parser.error('max_tokens/timeout must be positive; retries must be nonnegative')
    if args.mode == 'few-shot' and args.demo_path is None:
        parser.error('--demo_path is required for few-shot inference')
    if args.api_key is None:
        args.api_key = os.environ.get(args.api_key_env, '')
    if args.input_path.is_file():
        inputs = [args.input_path]
    elif args.input_path.is_dir():
        inputs = sorted(args.input_path.glob('*.jsonl'))
    else:
        parser.error('Input path does not exist')
    if not inputs:
        parser.error('No JSONL input files found')
    if args.input_path.is_dir() and args.input_path.resolve() == args.output_path.resolve():
        parser.error('Input and output directories must differ')
    demonstrations = load_demonstrations(args.demo_path, args.demo_indices) if args.mode == 'few-shot' else []
    with requests.Session() as session:
        for path in inputs:
            process_file(args, path, args.output_path / (path.stem + '_pre.jsonl'), session, demonstrations)


if __name__ == '__main__':
    main()
