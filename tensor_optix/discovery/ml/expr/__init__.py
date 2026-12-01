"""Expression Discovery: typed expression search with sealed, independent confirmation."""
from .canonical import canonicalize, fingerprint, near_duplicate, tree_hash
from .evaluate import EvalCache, evaluate, is_degenerate
from .grammar import (
    EXPR_GRAMMAR_VERSION, OPS, Context, GrammarError, Info, Node, check, family_of, struct_types, to_string,
)

__all__ = [
    "canonicalize", "fingerprint", "near_duplicate", "tree_hash", "EvalCache", "evaluate", "is_degenerate",
    "EXPR_GRAMMAR_VERSION", "OPS", "Context", "GrammarError", "Info", "Node", "check", "family_of",
    "struct_types", "to_string",
]
