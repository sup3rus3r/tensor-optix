"""
Evaluation harness for Expression Discovery: datasets with a known planted
relationship (or none), the expression(s) that capture it, and what the search
must *not* report.

Each generator returns a ``Case``. ``expected`` lists canonical expressions any
of which counts as recovering the planted relationship (an empty list means:
nothing should be confirmed).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from tensor_optix.discovery.ml.expr.canonical import canonicalize
from tensor_optix.discovery.ml.expr.grammar import Node

C = Node.col


def _n(op, *args, param=None):
    return canonicalize(Node(op, tuple(args), param))


@dataclass
class Case:
    name: str
    cols: Dict[str, np.ndarray]
    y: np.ndarray
    task: str = "regression"
    time: Optional[str] = None
    groups: Optional[str] = None
    expected: List[Node] = field(default_factory=list)
    note: str = ""


def _dates(n):
    return np.datetime64("2020-01-01") + np.arange(n).astype("timedelta64[D]")


def linear(n=2000, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 4))
    y = 2.0 * X[:, 0] - X[:, 1] + r.normal(scale=0.5, size=n)
    return Case("linear", {f"x{i}": X[:, i] for i in range(4)}, y,
                note="raw features suffice for a linear model: no expression should be confirmed")


def quadratic(n=2000, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 4))
    y = 1.5 * X[:, 0] ** 2 + X[:, 1] + r.normal(scale=0.5, size=n)
    return Case("quadratic", {f"x{i}": X[:, i] for i in range(4)}, y,
                expected=[_n("square", C("x0")), _n("abs", C("x0"))])


def interaction(n=2000, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 4))
    y = 2.0 * X[:, 0] * X[:, 1] + 0.5 * X[:, 2] + r.normal(scale=0.5, size=n)
    return Case("interaction", {f"x{i}": X[:, i] for i in range(4)}, y, expected=[_n("mul", C("x0"), C("x1"))])


def lagged(n=2000, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    z = r.normal(size=n)
    y = np.full(n, np.nan)
    y[2:] = 1.5 * x[:-2]
    y = np.nan_to_num(y) + 0.3 * z + r.normal(scale=0.5, size=n)
    perm = r.permutation(n)
    return Case("lagged", {"when": _dates(n)[perm], "x": x[perm], "z": z[perm]}, y[perm], time="when",
                expected=[_n("lag", C("x"), param=2)])


def volatility(n=3000, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n) * np.repeat(r.uniform(0.3, 3.0, n // 50 + 1), 50)[:n]
    rs = np.array([x[max(0, t - 9):t + 1].std(ddof=1) if t >= 1 else np.nan for t in range(n)])
    y = 2.0 * np.nan_to_num(rs, nan=np.nanmean(rs)) + r.normal(scale=0.3, size=n)
    return Case("volatility", {"when": _dates(n), "x": x}, y, time="when",
                expected=[_n("rstd", C("x"), param=10), _n("rstd", C("x"), param=5),
                          _n("rstd", C("x"), param=20)])


def nonlinear_interaction(n=2500, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 4))
    X[:, 0] = r.lognormal(0, 1, n)
    y = 1.5 * np.log1p(X[:, 0]) * X[:, 1] + r.normal(scale=0.4, size=n)
    return Case("nonlinear_interaction", {f"x{i}": X[:, i] for i in range(4)}, y,
                expected=[_n("mul", _n("log1p", C("x0")), C("x1")), _n("mul", _n("sqrt", C("x0")), C("x1"))])


def random_target(n=2000, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 5))
    return Case("random", {f"x{i}": X[:, i] for i in range(5)}, r.normal(size=n),
                note="no relationship at all: nothing may be confirmed")


def redundant(n=2000, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    return Case("redundant", {"x": x, "x_doubled": 2.0 * x, "w": r.normal(size=n)},
                3.0 * x + r.normal(scale=0.5, size=n),
                note="x + x, 2*x and x_doubled are the same information: no expression may be confirmed")


def forward_leak(n=2000, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    y = np.append(x[1:], 0.0) + r.normal(scale=0.3, size=n)          # y_t depends on x_{t+1}
    return Case("forward_leak", {"when": _dates(n), "x": x}, y, time="when",
                note="only a future value explains y; the grammar cannot express it: nothing may be confirmed")


def regime(n=3000, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 3))
    late = np.arange(n) >= n // 2
    y = X[:, 2] + np.where(late, 2.5 * X[:, 0] * X[:, 1], 0.0) + r.normal(scale=0.5, size=n)
    return Case("regime", {"when": _dates(n), "x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2]}, y, time="when",
                expected=[_n("mul", C("x0"), C("x1"))],
                note="the interaction exists only in the later half; halving must not prune it early")


CASES = [linear, quadratic, interaction, lagged, volatility, nonlinear_interaction, random_target, redundant,
         forward_leak, regime]
