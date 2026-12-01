"""CodeBLEU C AST representation and symmetric syntax similarity.

Subtree membership uses sets; multiplicities and the minimum of both
directional scores are kept.
"""
from dataclasses import dataclass
from codebleu.syntax_match import remove_comments_and_docstrings
from codebleu.utils import get_tree_sitter_language
from tree_sitter import Parser


@dataclass
class AstParts:
    subtrees: tuple[str, ...]
    subtree_set: frozenset[str]
    parse_error: bool


class CodeBleuAstScorer:
    def __init__(self):
        self.language = get_tree_sitter_language("c")
        self.parser = Parser(self.language)

    def parse(self, code: str) -> AstParts:
        # This is the same preprocessing used by codebleu.syntax_match for C.
        cleaned = remove_comments_and_docstrings(code, "c")
        tree = self.parser.parse(cleaned.encode("utf-8", errors="replace"))
        subtrees = []
        # Match CodeBLEU's get_all_sub_trees: keep the root and internal
        # nodes, while omitting leaf nodes. CodeBLEU uses the S-expression
        # string of each retained node as the subtree representation.
        stack = [tree.root_node]
        while stack:
            node = stack.pop()
            subtrees.append(str(node))
            stack.extend(child for child in node.children if child.children)
        return AstParts(
            tuple(subtrees), frozenset(subtrees), bool(tree.root_node.has_error)
        )

    @staticmethod
    def symmetric_score(left: AstParts, right: AstParts) -> float:
        """Symmetric CodeBLEU syntax-match score in [0, 1]."""
        if not left.subtrees or not right.subtrees:
            return 0.0
        left_to_right = sum(
            subtree in right.subtree_set for subtree in left.subtrees
        ) / len(left.subtrees)
        right_to_left = sum(
            subtree in left.subtree_set for subtree in right.subtrees
        ) / len(right.subtrees)
        return min(left_to_right, right_to_left)
