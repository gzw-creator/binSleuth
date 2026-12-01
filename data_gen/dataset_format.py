"""Dataset serialization and SymGen-R target-name masking."""
import re

INSTRUCTION = (
    "Suppose you are an expert in software reverse engineering. Here is a "
    "piece of decompiled code, you should infer code semantics and tell me "
    "the original function name from the contents of the function to replace "
    "[MASK]. Now the decompiled codes are as follows:"
)
CONTEXT_HEADER = "Related context functions:"
OUTPUT_PREFIX = "The predicted function name is "


def mask(code, name):
    # Lex tokens so string literals and comments remain byte-for-byte intact.
    pattern = r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/|[A-Za-z_$][\w$]*'
    return re.sub(pattern, lambda m: '[MASK]' if m.group() == name else m.group(), code)
