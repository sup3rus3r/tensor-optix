"""
The typed expression grammar of Expression Discovery.

An expression is a tree of ``Node``s. Leaves are feature columns (``col``) or
constants (``const``, produced only by canonicalisation). Inner nodes apply an
operator from ``OPS``. ``check(node, ctx)`` validates a tree against the
grammar and returns its metadata; an invalid tree raises ``GrammarError``, so
an invalid expression cannot be evaluated.

Leakage is impossible by construction:
  * there is no target leaf -- expressions use features only (target-history
    features are the feature-opportunity stage's ``target_lags``);
  * temporal operators exist only when the rows have a time order, and they
    read the current row and *earlier* rows of the same series only (``lag``,
    ``diff`` and trailing windows); there is no lead / centred window.

Structural types (inferred from the column profile, never guessed from names):
``numeric``, ``count`` (non-negative integers), ``ratio`` (values in [0, 1]).
Categorical, datetime, identifier and text columns are not leaves.

Optional units (``units={"open": "price", ...}``): when given, ``+``, ``-``,
``min`` and ``max`` need equal units, ``*`` / ``/`` combine exponents,
``square`` doubles them, ``abs`` / temporal operators keep them, and
``log1p`` / ``tanh`` / ``sqrt`` produce dimensionless values. A column without
a declared unit is dimensionless. Without ``units`` no unit checks run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

EXPR_GRAMMAR_VERSION = 1
MAX_DEPTH = 4
MAX_NODES = 15
LAGS = (1, 2, 3, 5)
WINDOWS = (3, 5, 10, 20)
STRUCT_TYPES = ("numeric", "count", "ratio")


class GrammarError(ValueError):
    pass


@dataclass(frozen=True)
class OpSpec:
    arity: int
    family: str                 # "arith" | "nonlinear" | "minmax" | "temporal"
    cost: float
    commutative: bool = False
    temporal: bool = False
    params: Tuple[int, ...] = ()


OPS: Dict[str, OpSpec] = {
    "add": OpSpec(2, "arith", 1.0, commutative=True),
    "sub": OpSpec(2, "arith", 1.0),
    "mul": OpSpec(2, "arith", 1.0, commutative=True),
    "div": OpSpec(2, "arith", 1.5),
    "min": OpSpec(2, "minmax", 1.0, commutative=True),
    "max": OpSpec(2, "minmax", 1.0, commutative=True),
    "log1p": OpSpec(1, "nonlinear", 1.5),       # sign(x) * log1p(|x|)
    "sqrt": OpSpec(1, "nonlinear", 1.5),        # sign(x) * sqrt(|x|)
    "tanh": OpSpec(1, "nonlinear", 1.5),
    "square": OpSpec(1, "nonlinear", 1.0),
    "abs": OpSpec(1, "nonlinear", 1.0),
    "lag": OpSpec(1, "temporal", 2.0, temporal=True, params=LAGS),
    "diff": OpSpec(1, "temporal", 2.0, temporal=True, params=LAGS),
    "rmean": OpSpec(1, "temporal", 3.0, temporal=True, params=WINDOWS),
    "rstd": OpSpec(1, "temporal", 3.0, temporal=True, params=WINDOWS),
    "rmin": OpSpec(1, "temporal", 3.0, temporal=True, params=WINDOWS),
    "rmax": OpSpec(1, "temporal", 3.0, temporal=True, params=WINDOWS),
}
LEAVES = ("col", "const")


@dataclass(frozen=True)
class Node:
    op: str
    args: Tuple["Node", ...] = ()
    param: Any = None           # column name (col), value (const), lag / window (temporal)

    # ---- construction helpers
    @staticmethod
    def col(name: str) -> "Node":
        return Node("col", (), name)

    @staticmethod
    def const(value: float) -> "Node":
        return Node("const", (), float(value))

    # ---- traversal
    def walk(self) -> Iterator["Node"]:
        yield self
        for a in self.args:
            yield from a.walk()

    @property
    def n_nodes(self) -> int:
        return sum(1 for _ in self.walk())

    @property
    def depth(self) -> int:
        return 1 + max((a.depth for a in self.args), default=0)

    def columns(self) -> Tuple[str, ...]:
        return tuple(sorted({n.param for n in self.walk() if n.op == "col"}))

    # ---- serialisation
    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"op": self.op}
        if self.param is not None:
            d["param"] = self.param
        if self.args:
            d["args"] = [a.to_dict() for a in self.args]
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Node":
        return cls(d["op"], tuple(cls.from_dict(a) for a in d.get("args", [])), d.get("param"))

    def key(self) -> str:
        """Compact, deterministic string (used for hashing and sorting)."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def __str__(self) -> str:
        return to_string(self)


_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/"}


def to_string(n: Node) -> str:
    if n.op == "col":
        return str(n.param)
    if n.op == "const":
        v = float(n.param)
        return str(int(v)) if v.is_integer() else f"{v:g}"
    if n.op in _INFIX:
        return f"({to_string(n.args[0])} {_INFIX[n.op]} {to_string(n.args[1])})"
    if OPS[n.op].temporal:
        return f"{n.op}{n.param}({to_string(n.args[0])})"
    return f"{n.op}({', '.join(to_string(a) for a in n.args)})"


# ---------------------------------------------------------------------------
# context and type checking
# ---------------------------------------------------------------------------

@dataclass
class Context:
    columns: Dict[str, str]                       # column -> structural type
    units: Optional[Dict[str, str]] = None        # column -> unit name (optional, declared by the user)
    temporal: bool = False                        # rows have a time order (temporal operators allowed)
    max_depth: int = MAX_DEPTH
    max_nodes: int = MAX_NODES


@dataclass(frozen=True)
class Info:
    type: str
    units: Tuple[Tuple[str, int], ...]            # sorted (unit, exponent) pairs; () = dimensionless
    deps: Tuple[str, ...]
    lookback: int
    cost: float
    complexity: int
    depth: int
    family: str
    needs_order: bool


def _units_of(ctx: Context, col: str) -> Tuple[Tuple[str, int], ...]:
    if not ctx.units or col not in ctx.units:
        return ()
    return ((str(ctx.units[col]), 1),)


def _combine(a: Tuple[Tuple[str, int], ...], b: Tuple[Tuple[str, int], ...], sign: int) -> Tuple[Tuple[str, int], ...]:
    out: Dict[str, int] = dict(a)
    for u, e in b:
        out[u] = out.get(u, 0) + sign * e
    return tuple(sorted((u, e) for u, e in out.items() if e != 0))


def check(node: Node, ctx: Context) -> Info:
    """Validate ``node`` against the grammar; returns its metadata or raises GrammarError."""
    if node.n_nodes > ctx.max_nodes:
        raise GrammarError(f"expression has {node.n_nodes} nodes (max {ctx.max_nodes})")
    if node.depth > ctx.max_depth:
        raise GrammarError(f"expression depth {node.depth} exceeds {ctx.max_depth}")
    return _check(node, ctx)


def _check(n: Node, ctx: Context) -> Info:
    if n.op == "col":
        if n.param not in ctx.columns:
            raise GrammarError(f"column {n.param!r} is not an allowed numeric input")
        t = ctx.columns[n.param]
        if t not in STRUCT_TYPES:
            raise GrammarError(f"column {n.param!r} has type {t!r}; only {STRUCT_TYPES} are leaves")
        return Info(t, _units_of(ctx, n.param), (n.param,), 0, 0.0, 1, 1, "leaf", False)
    if n.op == "const":
        if n.args or not isinstance(n.param, (int, float)):
            raise GrammarError("malformed constant")
        return Info("numeric", (), (), 0, 0.0, 1, 1, "leaf", False)
    spec = OPS.get(n.op)
    if spec is None:
        raise GrammarError(f"unknown operator {n.op!r}")
    if len(n.args) != spec.arity:
        raise GrammarError(f"{n.op} takes {spec.arity} argument(s), got {len(n.args)}")
    if spec.temporal:
        if not ctx.temporal:
            raise GrammarError(f"{n.op} needs a time order; the rows have none")
        if n.param not in spec.params:
            raise GrammarError(f"{n.op} parameter must be one of {spec.params}, got {n.param!r}")
    elif n.param is not None:
        raise GrammarError(f"{n.op} takes no parameter")
    kids = [_check(a, ctx) for a in n.args]
    deps = tuple(sorted(set().union(*[k.deps for k in kids])))
    if not deps:
        raise GrammarError("an expression must use at least one column")
    lookback = max(k.lookback for k in kids) + (int(n.param) if spec.temporal else 0)
    cost = spec.cost + sum(k.cost for k in kids)
    complexity = 1 + sum(k.complexity for k in kids)
    depth = 1 + max(k.depth for k in kids)
    needs_order = spec.temporal or any(k.needs_order for k in kids)
    units_on = ctx.units is not None
    if spec.arity == 2:
        a, b = kids
        if n.op in ("add", "sub", "min", "max"):
            if units_on and a.units != b.units:
                raise GrammarError(f"{n.op} of incompatible units {dict(a.units)} and {dict(b.units)}")
            t = a.type if a.type == b.type else "numeric"
            if n.op == "sub" and t == "count":
                t = "numeric"                                       # differences of counts can be negative
            u = a.units
        elif n.op == "mul":
            t, u = ("ratio" if a.type == b.type == "ratio" else "numeric"), _combine(a.units, b.units, 1)
        else:  # div
            t, u = "numeric", _combine(a.units, b.units, -1)
        return Info(t, u, deps, lookback, cost, complexity, depth, spec.family, needs_order)
    a = kids[0]
    if n.op in ("log1p", "tanh", "sqrt"):
        t, u = "numeric", ()
    elif n.op == "square":
        t, u = ("ratio" if a.type == "ratio" else "numeric"), tuple((x, 2 * e) for x, e in a.units)
    elif n.op == "abs":
        t, u = a.type, a.units
    elif n.op in ("diff",):
        t, u = "numeric", a.units
    elif n.op == "rstd":
        t, u = "numeric", a.units
    else:  # lag, rmean, rmin, rmax
        t, u = a.type if n.op != "rmean" or a.type != "count" else "numeric", a.units
    return Info(t, u, deps, lookback, cost, complexity, depth, spec.family, needs_order)


def family_of(node: Node) -> str:
    """Diversity family: root operator class, split by whether the tree uses temporal operators."""
    root = "leaf" if node.op in LEAVES else OPS[node.op].family
    temporal = any(n.op in OPS and OPS[n.op].temporal for n in node.walk())
    return f"{root}{'+t' if temporal else ''}"


def struct_types(table, types) -> Dict[str, str]:
    """Structural type per usable column from the discovery type profile."""
    import numpy as np
    from ..feature_gen import _num
    out: Dict[str, str] = {}
    for c, ct in types.items():
        if ct.type not in ("numeric_continuous", "numeric_discrete", "boolean", "embedded_number"):
            continue
        x = _num(table.columns[c])
        x = x[np.isfinite(x)]
        if len(x) == 0 or np.unique(x).size < 2:
            continue
        if ct.type == "boolean" or (x.min() >= 0 and x.max() <= 1 and not np.all(np.mod(x, 1) == 0)):
            out[c] = "ratio"
        elif x.min() >= 0 and np.all(np.mod(x, 1) == 0):
            out[c] = "count"
        else:
            out[c] = "numeric"
    return out
