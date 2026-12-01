#!/usr/bin/env python3
"""Generate cumulative NoCtx formatting variants for RQ1 training or testing."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re

# Literals and the task marker are atomic. Keep maximal C operators intact.
LEXER = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|'
    r'//[^\n]*|/\*[\s\S]*?\*/|\[MASK\]|'
    r'[A-Za-z_$][\w$]*|(?:\d[\w.]*(?:[eEpP][+-]?\d+)?)|'
    r'>>=|<<=|\.\.\.|->\*|::|->|\+\+|--|&&|\|\||==|!=|<=|>=|'
    r'\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|##|\s+|.', re.DOTALL,
)


LITERAL = r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
COMMENTS = re.compile(LITERAL + r'|//[^\n]*|/\*[\s\S]*?\*/')
WHITESPACE = re.compile(LITERAL + r'|\\\r?\n|\s+')
JOINING_PAIRS = {
    '++','--','&&','||','==','!=','<=','>=','<<','>>','+=','-=',
    '*=','/=','%=','&=','|=','^=','->','##','::','.*','/*','//','..',
    '<:',':>','<%','%>','%:',
}
# Preserve complete preprocessor lines, including continuation lines.
DIRECTIVE = re.compile(r'^[ \t]*#(?:[^\n]*\\\n)*[^\n]*(?:\n|$)',re.MULTILINE)


def remove_comments(code):
    def replace(match):
        token = match.group()
        if token.startswith('//'):
            return ' '
        if token.startswith('/*'):
            return '\n'*token.count('\n') if '\n' in token else ' '
        return token
    return COMMENTS.sub(replace,code)


def flatten(code, compact=False):
    """Collapse whitespace outside literals; retain lexical separators."""
    def segment(text):
        def replace(match):
            token = match.group()
            if not token.isspace():
                return token
            start,end = match.span()
            if not start or end==len(text):
                return ''
            if not compact:
                return ' '
            left,right = text[start-1],text[end]
            word = lambda char: char.isalnum() or char in '_$'
            required = (
                (word(left) and word(right)) or left+right in JOINING_PAIRS
                or (left=='.' and right.isdigit()) or (left.isdigit() and right=='.')
                or left in '\'"' or right in '\'"'
                or (word(left) and text.startswith('[MASK]',end))
                or (text.endswith('[MASK]',0,start) and word(right))
            )
            return ' ' if required else ''
        return WHITESPACE.sub(replace,text)
    parts = []
    cursor = 0
    for match in DIRECTIVE.finditer(code):
        # A directive needs its own line even if the preceding code was flattened.
        before = segment(code[cursor:match.start()])
        if before:
            parts.append(before.rstrip()+'\n')
        parts.append(match.group())
        cursor = match.end()
    parts.append(segment(code[cursor:]))
    return ''.join(parts).strip()



VARIANTS = ('no_comments', 'no_newlines', 'no_spaces')
FIELDS = ('id', 'instruction', 'input', 'output', 'arch', 'opt', 'proj')


def variants(code):
    comments = remove_comments(code)
    lines = flatten(comments)
    return dict(no_comments=comments, no_newlines=lines,
                no_spaces=flatten(lines, compact=True))


def build(source, output):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError('Output must be outside the input directory')
    files = [source] if source.is_file() else sorted(source.rglob('*.jsonl'))
    if not files:
        raise ValueError(f'No JSONL files found in {source}')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError('Output directory must be empty')
    total = 0
    for path in files:
        relative = Path(path.name) if source.is_file() else path.relative_to(source)
        with ExitStack() as stack:
            targets = {}
            for name in VARIANTS:
                target = output / name / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                targets[name] = stack.enter_context(target.open('w', encoding='utf-8'))
            with path.open(encoding='utf-8') as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        for key in ('instruction', 'input', 'output'):
                            if not isinstance(row.get(key), str):
                                raise ValueError(f'{key} must be a string')
                        code = row['input']
                        if '[MASK]' not in code:
                            raise ValueError('NoCtx input must contain [MASK]')
                        if 'Related context functions:' in code:
                            raise ValueError('Expected NoCtx input, received NormalCtx')
                        transformed = variants(code)
                        reference = [m.group() for m in LEXER.finditer(transformed['no_comments'])
                                     if not m.group().isspace()]
                        for name, text in transformed.items():
                            tokens = [m.group() for m in LEXER.finditer(text)
                                      if not m.group().isspace()]
                            if tokens != reference:
                                raise ValueError(f'{name}: lexical content changed')
                            result = {key: text if key == 'input' else row[key]
                                      for key in FIELDS if key in row}
                            targets[name].write(json.dumps(result, ensure_ascii=False) + '\n')
                        total += 1
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f'{path}:{number}: {exc}') from exc
        print(f'Prepared {relative}', flush=True)
    print(f'Completed: {total:,} records per variant in {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='NoCtx JSONL file or directory containing train/test JSONL files')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    build(args.input, args.output_dir)


if __name__ == '__main__':
    main()
