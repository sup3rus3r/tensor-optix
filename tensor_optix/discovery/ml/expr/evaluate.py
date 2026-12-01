"""
Safe, vectorised evaluation of grammar expressions on a ``Table``.

* Numerically safe operators: division by |b| < eps, log / sqrt of negatives
  (signed versions), overflow -- all give NaN instead of inf or an exception;
  results are clipped to +-1e12.
* Temporal operators run per series (rows ordered by time, one series per
  group) and read only the current and earlier rows: ``lag``/``diff`` shift
  within the series, rolling windows are trailing windows that include the
  current row (features of the current row are known when predicting).
* ``EvalCache`` memoises sub-expressions by their canonical key, so a search
  that evaluates thousands of related trees computes each shared sub-tree once.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..data import Table
from ..feature_gen import _num, series_positions
from .grammar import OPS, Node

EPS = 1e-12
CLIP = 1e12


@dataclass
class EvalCache:
    table: Table
    order: Optional[np.ndarray] = None
    groups: Optional[np.ndarray] = None
    values: Dict[str, np.ndarray] = field(default_factory=dict)
    _positions: Optional[List[np.ndarray]] = None

    @property
    def n(self) -> int:
        return self.table.n_rows

    def positions(self) -> List[np.ndarray]:
        if self._positions is None:
            if self.order is None:
                raise ValueError("temporal operators need a time order")
            self._positions = series_positions(self.n, self.order, self.groups)
        return self._positions


def _clean(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    a = np.where(np.isfinite(a), a, np.nan)
    return np.clip(a, -CLIP, CLIP)


def _shift(s: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(s), np.nan)
    if k < len(s):
        out[k:] = s[:-k]
    return out


def _trailing_mean_std(s: np.ndarray, w: int):
    """Mean / sample std of the last ``w`` values including the current one (NaN-aware), vectorised."""
    L = len(s)
    ok = np.isfinite(s)
    v = np.where(ok, s, 0.0)
    c1 = np.concatenate([[0.0], np.cumsum(v)])
    c2 = np.concatenate([[0.0], np.cumsum(v * v)])
    cn = np.concatenate([[0.0], np.cumsum(ok.astype(np.float64))])
    hi = np.arange(1, L + 1)
    lo = np.maximum(0, hi - w)
    k = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (c1[hi] - c1[lo]) / k
        var = ((c2[hi] - c2[lo]) / k - mean * mean) * k / (k - 1)
    mean = np.where(k >= 1, mean, np.nan)
    std = np.where(k >= 2, np.sqrt(np.clip(var, 0.0, None)), np.nan)
    return mean, std


def _trailing_extreme(s: np.ndarray, w: int, fn) -> np.ndarray:
    out = s.copy()
    for j in range(1, w):
        out = fn(out, _shift(s, j))                     # fmin / fmax ignore NaN
    return out


def _temporal(op: str, p: int, x: np.ndarray, cache: EvalCache) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for pos in cache.positions():
        s = x[pos]
        if op == "lag":
            r = _shift(s, p)
        elif op == "diff":
            r = s - _shift(s, p)
        elif op in ("rmean", "rstd"):
            m, sd = _trailing_mean_std(s, p)
            r = m if op == "rmean" else sd
        elif op == "rmin":
            r = _trailing_extreme(s, p, np.fmin)
        else:
            r = _trailing_extreme(s, p, np.fmax)
        out[pos] = r
    return out


def evaluate(node: Node, cache: EvalCache) -> np.ndarray:
    k = node.key()
    hit = cache.values.get(k)
    if hit is not None:
        return hit
    if node.op == "col":
        v = _num(cache.table.columns[node.param])
    elif node.op == "const":
        v = np.full(cache.n, float(node.param))
    else:
        spec = OPS[node.op]
        args = [evaluate(a, cache) for a in node.args]
        with np.errstate(all="ignore"):
            if node.op == "add":
                v = args[0] + args[1]
            elif node.op == "sub":
                v = args[0] - args[1]
            elif node.op == "mul":
                v = args[0] * args[1]
            elif node.op == "div":
                b = args[1]
                v = np.where(np.abs(b) > EPS, args[0] / np.where(np.abs(b) > EPS, b, 1.0), np.nan)
            elif node.op == "min":
                v = np.fmin(args[0], args[1])
            elif node.op == "max":
                v = np.fmax(args[0], args[1])
            elif node.op == "log1p":
                v = np.sign(args[0]) * np.log1p(np.abs(args[0]))
            elif node.op == "sqrt":
                v = np.sign(args[0]) * np.sqrt(np.abs(args[0]))
            elif node.op == "tanh":
                v = np.tanh(args[0])
            elif node.op == "square":
                v = args[0] * args[0]
            elif node.op == "abs":
                v = np.abs(args[0])
            elif spec.temporal:
                v = _temporal(node.op, int(node.param), args[0], cache)
            else:                                            # pragma: no cover - grammar rejects it first
                raise ValueError(f"unknown operator {node.op!r}")
    v = _clean(v)
    cache.values[k] = v
    return v


def is_degenerate(v: np.ndarray, min_finite: float = 0.5) -> bool:
    """True when an expression's values cannot carry information: mostly NaN, or constant."""
    ok = np.isfinite(v)
    if ok.mean() < min_finite:
        return True
    x = v[ok]
    return x.size < 2 or float(np.nanstd(x)) <= 1e-12 * max(1.0, float(np.nanmax(np.abs(x))))
