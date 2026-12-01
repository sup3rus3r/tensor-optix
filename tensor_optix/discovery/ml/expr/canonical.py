"""
Canonical forms and numerical fingerprints.

``canonicalize`` rewrites a tree into a normal form so obvious algebraic
duplicates become identical trees:
  * constants are folded (an operator of constants becomes a constant);
  * commutative operands (add, mul, min, max) are sorted by key;
  * identities collapse: ``x + x -> 2 * x``, ``x * 1 -> x``, ``x + 0 -> x``,
    ``x * 0 -> 0``, ``x - x -> 0``, ``x / x -> 1``, ``x / 1 -> x``,
    ``min(x, x) -> x``, ``max(x, x) -> x``, ``abs(abs(x)) -> abs(x)``,
    ``abs(square(x)) -> square(x)``, ``square(abs(x)) -> square(x)``,
    ``lag_a(lag_b(x)) -> lag_{a+b}(x)`` when ``a+b`` is an allowed lag.

Canonicalisation cannot catch every equivalence (that is undecidable in
general); ``fingerprint`` / ``near_duplicate`` catch the rest numerically, on a
fixed reference sample.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np

from .grammar import LAGS, OPS, Node

_COMMUTATIVE = ("add", "mul", "min", "max")


def _is_const(n: Node, value: Optional[float] = None) -> bool:
    return n.op == "const" and (value is None or float(n.param) == float(value))


def _fold(op: str, vals) -> Optional[float]:
    import math
    a = vals[0]
    b = vals[1] if len(vals) > 1 else None
    try:
        r = {
            "add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b,
            "div": lambda: a / b if abs(b) > 1e-12 else float("nan"),
            "min": lambda: min(a, b), "max": lambda: max(a, b),
            "log1p": lambda: math.copysign(math.log1p(abs(a)), a),
            "sqrt": lambda: math.copysign(math.sqrt(abs(a)), a),
            "tanh": lambda: math.tanh(a), "square": lambda: a * a, "abs": lambda: abs(a),
        }[op]()
    except (KeyError, OverflowError, ValueError):
        return None
    return float(r) if math.isfinite(r) else None


def canonicalize(n: Node) -> Node:
    if n.op in ("col", "const"):
        return n
    args = tuple(canonicalize(a) for a in n.args)
    op = n.op
    spec = OPS[op]
    if not spec.temporal and all(_is_const(a) for a in args):
        v = _fold(op, [float(a.param) for a in args])
        if v is not None:
            return Node.const(v)
    if op in _COMMUTATIVE:
        args = tuple(sorted(args, key=lambda a: (a.op != "const", a.key())))      # constants first
    if op == "add":
        a, b = args
        if a == b:
            return canonicalize(Node("mul", (Node.const(2.0), a)))
        if _is_const(a, 0.0):
            return b
        if _is_const(b, 0.0):
            return a
    elif op == "sub":
        a, b = args
        if a == b:
            return Node.const(0.0)
        if _is_const(b, 0.0):
            return a
    elif op == "mul":
        a, b = args
        for x, y in ((a, b), (b, a)):
            if _is_const(x, 1.0):
                return y
            if _is_const(x, 0.0):
                return Node.const(0.0)
        if a.op == "const" and b.op == "mul" and b.args[0].op == "const":     # c1 * (c2 * x) -> (c1 c2) * x
            return canonicalize(Node("mul", (Node.const(float(a.param) * float(b.args[0].param)), b.args[1])))
    elif op == "div":
        a, b = args
        if a == b:
            return Node.const(1.0)
        if _is_const(b, 1.0):
            return a
    elif op in ("min", "max"):
        if args[0] == args[1]:
            return args[0]
    elif op == "abs":
        if args[0].op in ("abs", "square"):
            return args[0]
    elif op == "square":
        if args[0].op == "abs":
            return Node("square", (args[0].args[0],))
    elif op == "lag":
        inner = args[0]
        if inner.op == "lag" and int(n.param) + int(inner.param) in LAGS:
            return Node("lag", (inner.args[0],), int(n.param) + int(inner.param))
    return Node(op, args, n.param)


def tree_hash(n: Node) -> str:
    return hashlib.sha1(canonicalize(n).key().encode("utf-8")).hexdigest()[:12]


def fingerprint(values: np.ndarray, ref_rows: np.ndarray) -> np.ndarray:
    """Standardised values on a fixed reference sample (NaN where undefined), for duplicate checks."""
    v = np.asarray(values, dtype=np.float64)[ref_rows]
    ok = np.isfinite(v)
    out = np.full(len(v), np.nan)
    if ok.sum() >= 2:
        x = v[ok]
        sd = x.std()
        out[ok] = (x - x.mean()) / sd if sd > 0 else 0.0
    return out


def near_duplicate(fa: np.ndarray, fb: np.ndarray, threshold: float = 0.999, monotone: bool = False) -> bool:
    """
    True when two fingerprints carry the same information: |Pearson r| >= threshold on the rows both
    define, or -- with ``monotone=True`` (tree-like models, invariant to monotone transforms) -- the same
    for Spearman's rank correlation.
    """
    ok = np.isfinite(fa) & np.isfinite(fb)
    if ok.sum() < 10:
        return False
    a, b = fa[ok], fb[ok]
    if monotone:
        a = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)
        b = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(np.float64)
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return sa == sb
    r = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    return abs(r) >= threshold
