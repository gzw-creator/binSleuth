"""Serialize compressed records and validate complete model input lengths."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.prompt_format import INSTRUCTION, normalize_code, prompt_ids


def process_jsonl(input_path, tokenizer, budget=2048, template='chatml'):
    input_path = Path(input_path)
    output_path = input_path.with_name(input_path.stem + '_prompt.jsonl')
    with input_path.open(encoding='utf-8') as source, output_path.open('w', encoding='utf-8') as output:
        for number, line in enumerate(source, 1):
            obj = json.loads(line)
            code = normalize_code(obj['zipcode'])
            count = len(prompt_ids(tokenizer, code, template=template))
            if count > budget:
                raise ValueError(f'Line {number}: complete prompt has {count} tokens, budget is {budget}')
            row = {'instruction':INSTRUCTION, 'input':code,
                   'output':f"The predicted function name is {obj['func_name']}",
                   'proj':obj.get('proj', '')}
            for key in ('arch', 'opt', 'chunk_time_sec', 'selection_time_sec', 'formatting_time_sec', 'compress_time_sec'):
                if key in obj:
                    row[key] = obj[key]
            output.write(json.dumps(row, ensure_ascii=False)+'\n')
    return output_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_path', type=Path)
    parser.add_argument('--tokenizer', required=True, help='Same checkpoint/tokenizer used for compression')
    parser.add_argument('--budget', type=int, default=2048)
    parser.add_argument('--prompt-template', default='chatml', choices=['chatml','instruct','role_tags','plain'])
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    print(process_jsonl(args.input_path, tokenizer, args.budget, args.prompt_template))
