"""Shared prompt serialization and literal-aware formatting removal."""
import re

INSTRUCTION = (
    "Suppose you are an expert in software reverse engineering. Here is a piece of decompiled code, "
    "you should infer code semantics and tell me the original function name from the contents of the function to replace [MASK]. "
    "Now the decompiled codes are as follows:"
)
SYSTEM = "You are a helpful assistant."
# Match literals before comments, so comment-like strings remain untouched.
LEXEMES = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/|[^\S\n]+|\n|.',
    re.DOTALL,
)


def normalize_code(code):
    """Remove comments and redundant whitespace without rewriting literals.

    Preserve directive newlines and omission markers. Keep one separator where
    whitespace/comments existed to avoid joining identifiers or operators.
    """
    output = []
    pending_space = False
    line_start = True
    directive = False
    last_omission = False

    def newline():
        if output and output[-1] == ' ':
            output.pop()
        if output and output[-1] != '\n':
            output.append('\n')

    for match in LEXEMES.finditer(code):
        token = match.group()
        if token.startswith('//'):
            if re.fullmatch(r'//\s*\.\.\.\s*', token):
                newline()
                if not last_omission:
                    output.append('// ...')
                    newline()
                last_omission = True
                pending_space = False
            else:
                pending_space = True
            continue
        if token.startswith('/*'):
            pending_space = True
            continue
        if token == '\n':
            continuation = bool(output and output[-1].endswith('\\'))
            if directive or continuation:
                newline()
                pending_space = False
            else:
                pending_space = True
            if not continuation:
                directive = False
                line_start = True
            continue
        if token.isspace():
            pending_space = True
            continue
        if line_start:
            directive = token == '#'
            if directive:
                newline()
            line_start = False
        if pending_space and output and output[-1] != '\n':
            output.append(' ')
        output.append(token)
        pending_space = False
        last_omission = False
    return ''.join(output).strip()


def render_prompt(tokenizer, code, instruction=INSTRUCTION, template='chatml'):
    content = f'{instruction}\n\n{code}'
    if template == 'chatml':
        if not getattr(tokenizer, 'chat_template', None):
            raise ValueError('chatml requires a tokenizer chat_template; choose the model template explicitly')
        return tokenizer.apply_chat_template(
            [{'role':'system','content':SYSTEM}, {'role':'user','content':content}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    if template == 'instruct':
        return f'<s>[INST] <<SYS>>\n{SYSTEM}\n<</SYS>>\n\n{content} [/INST]'
    if template == 'role_tags':
        return f'<|system|>\n{SYSTEM}\n<|user|>\n{content}\n<|assistant|>'
    if template == 'plain':
        return content
    raise ValueError(f'Unknown prompt template: {template}')


def prompt_ids(tokenizer, code, instruction=INSTRUCTION, template='chatml'):
    prompt = render_prompt(tokenizer, code, instruction, template)
    return tokenizer(prompt, add_special_tokens=(template == 'plain'),
                     return_attention_mask=False).input_ids
