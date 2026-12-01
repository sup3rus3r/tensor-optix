"""Expression Discovery phase 1: grammar, evaluator safety, canonical forms, fingerprints, FeatureSpec."""
import numpy as np
import pytest

from tensor_optix.discovery.ml.data import to_table
from tensor_optix.discovery.ml.expr import (
    Context, EvalCache, GrammarError, Node, canonicalize, check, evaluate, family_of, fingerprint, is_degenerate,
    near_duplicate, struct_types, tree_hash,
)
from tensor_optix.discovery.ml.feature_gen import FeatureSpec, generate
from tensor_optix.discovery.ml.types import infer_types

import expr_synth

C = Node.col


def N(op, *args, param=None):
    return Node(op, tuple(args), param)


def _ctx(temporal=False, units=None):
    return Context(columns={"a": "numeric", "b": "numeric", "n": "count", "p": "ratio"}, units=units,
                   temporal=temporal)


# ---------------------------------------------------------------- grammar
def test_type_checking_and_metadata():
    info = check(N("mul", C("a"), N("log1p", C("n"))), _ctx())
    assert info.deps == ("a", "n") and info.depth == 3 and info.complexity == 4 and info.lookback == 0
    assert check(N("mul", C("p"), C("p")), _ctx()).type == "ratio"
    assert check(N("sub", C("n"), C("n")), _ctx()).type == "numeric"          # count differences can be < 0
    with pytest.raises(GrammarError, match="not an allowed"):
        check(C("target"), _ctx())
    with pytest.raises(GrammarError, match="unknown operator"):
        check(N("exp", C("a")), _ctx())
    with pytest.raises(GrammarError, match="takes 2"):
        check(N("add", C("a")), _ctx())
    with pytest.raises(GrammarError, match="at least one column"):
        check(N("add", Node.const(1), Node.const(2)), _ctx())


def test_temporal_operators_need_order_and_valid_params():
    with pytest.raises(GrammarError, match="time order"):
        check(N("lag", C("a"), param=1), _ctx(temporal=False))
    with pytest.raises(GrammarError, match="parameter"):
        check(N("lag", C("a"), param=-1), _ctx(temporal=True))               # a lead is not expressible
    with pytest.raises(GrammarError, match="parameter"):
        check(N("rmean", C("a"), param=7), _ctx(temporal=True))
    info = check(N("diff", N("lag", C("a"), param=2), param=3), _ctx(temporal=True))
    assert info.lookback == 5 and info.needs_order


def test_size_limits():
    deep = C("a")
    for _ in range(4):
        deep = N("abs", deep)
    with pytest.raises(GrammarError, match="depth"):
        check(deep, _ctx())
    wide = C("a")
    for _ in range(8):
        wide = N("add", wide, C("b")) if wide.depth < 4 else wide
    assert wide.n_nodes <= 15 or pytest.raises(GrammarError)


def test_units_are_enforced_only_when_declared():
    units = {"a": "price", "b": "price", "n": "shares"}
    assert check(N("add", C("a"), C("b")), _ctx(units=units)).units == (("price", 1),)
    with pytest.raises(GrammarError, match="incompatible units"):
        check(N("add", C("a"), C("n")), _ctx(units=units))
    with pytest.raises(GrammarError, match="incompatible units"):
        check(N("max", C("a"), C("p")), _ctx(units=units))                   # p has no unit = dimensionless
    assert dict(check(N("mul", C("a"), C("n")), _ctx(units=units)).units) == {"price": 1, "shares": 1}
    assert check(N("div", C("a"), C("b")), _ctx(units=units)).units == ()
    assert check(N("log1p", C("a")), _ctx(units=units)).units == ()
    assert check(N("add", C("a"), C("n")), _ctx()).type == "numeric"          # no units declared: allowed


def test_serialisation_and_strings():
    t = N("div", N("diff", C("a"), param=1), N("rstd", C("a"), param=10))
    assert Node.from_dict(t.to_dict()) == t
    assert str(t) == "(diff1(a) / rstd10(a))"
    assert family_of(t) == "arith+t" and family_of(N("tanh", C("a"))) == "nonlinear"


def test_struct_types_from_profile():
    r = np.random.default_rng(0)
    cols = {"cont": r.normal(size=200), "cnt": r.poisson(3, 200), "share": r.uniform(size=200),
            "flag": r.integers(0, 2, 200).astype(bool), "cat": np.array(list("ab") * 100, dtype=object),
            "const": np.ones(200)}
    t = to_table(cols, target=r.normal(size=200))
    st = struct_types(t, infer_types(t, np.random.default_rng(0)))
    assert st["cont"] == "numeric" and st["cnt"] == "count" and st["share"] == "ratio" and st["flag"] == "ratio"
    assert "cat" not in st and "const" not in st


# ---------------------------------------------------------------- evaluator safety
def test_safe_arithmetic():
    t = to_table({"a": np.array([1.0, -4.0, 0.0, np.nan, 1e300]), "b": np.array([0.0, 2.0, 1e-15, 1.0, 1e300])})
    c = EvalCache(t)
    v = evaluate(N("div", C("a"), C("b")), c)
    assert np.isnan(v[0]) and v[1] == -2.0 and np.isnan(v[2]) and np.isnan(v[3])
    assert np.isfinite(evaluate(N("mul", C("a"), C("b")), c)[4])                   # overflow -> clipped
    assert evaluate(N("log1p", C("a")), c)[1] == -np.log1p(4.0)
    assert evaluate(N("sqrt", C("a")), c)[1] == -2.0
    assert is_degenerate(evaluate(N("sub", C("a"), C("a")), c))


def test_temporal_ops_are_past_only_and_per_series():
    n = 60
    x = np.arange(n, dtype=float)
    order = np.random.default_rng(1).permutation(n)                                 # time order != row order
    t = to_table({"x": x})
    base = {op: evaluate(N(op, C("x"), param=p), EvalCache(t, order))
            for op, p in (("lag", 2), ("diff", 1), ("rmean", 5), ("rstd", 5), ("rmin", 3), ("rmax", 3))}
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)
    for i in (10, 30, 50):
        x2 = x.copy()
        x2[i] += 1000.0
        t2 = to_table({"x": x2})
        for (op, p), v in zip((("lag", 2), ("diff", 1), ("rmean", 5), ("rstd", 5), ("rmin", 3), ("rmax", 3)),
                              base.values()):
            w = evaluate(N(op, C("x"), param=p), EvalCache(t2, order))
            before = pos < pos[i]                                                   # strictly earlier rows
            assert np.allclose(v[before], w[before], equal_nan=True), op
    lag = evaluate(N("lag", C("x"), param=1), EvalCache(to_table({"x": x}), np.arange(n), np.array([0, 1] * 30)))
    assert np.isnan(lag[0]) and np.isnan(lag[1]) and lag[2] == 0.0 and lag[3] == 1.0
    r5 = evaluate(N("rmean", C("x"), param=5), EvalCache(to_table({"x": x}), np.arange(n)))
    assert r5[10] == x[6:11].mean()


def test_cache_reuses_subexpressions():
    t = to_table({"a": np.arange(5.0), "b": np.ones(5)})
    c = EvalCache(t)
    sub = N("abs", C("a"))
    evaluate(N("add", sub, C("b")), c)
    assert sub.key() in c.values


# ---------------------------------------------------------------- canonical forms and fingerprints
def test_canonicalisation_identities():
    a, b = C("a"), C("b")
    assert canonicalize(N("add", a, a)) == canonicalize(N("mul", Node.const(2), a))
    assert canonicalize(N("add", a, b)) == canonicalize(N("add", b, a))
    assert canonicalize(N("mul", Node.const(1), a)) == a
    assert canonicalize(N("sub", a, a)) == Node.const(0)
    assert canonicalize(N("div", a, a)) == Node.const(1)
    assert canonicalize(N("max", a, a)) == a
    assert canonicalize(N("abs", N("abs", a))) == N("abs", a)
    assert canonicalize(N("square", N("abs", a))) == N("square", a)
    assert canonicalize(N("lag", N("lag", a, param=1), param=1)) == N("lag", a, param=2)
    assert canonicalize(N("mul", Node.const(3), N("mul", Node.const(2), a))) == canonicalize(N("mul", Node.const(6), a))
    assert tree_hash(N("add", a, b)) == tree_hash(N("add", b, a))


def test_fingerprints_catch_numeric_duplicates():
    r = np.random.default_rng(2)
    x = r.normal(size=500)
    t = to_table({"x": x, "y": r.normal(size=500)})
    c = EvalCache(t)
    ref = np.arange(0, 500, 2)
    f = lambda node: fingerprint(evaluate(node, c), ref)                          # noqa: E731
    assert near_duplicate(f(C("x")), f(N("mul", Node.const(2), C("x"))))        # linear rescale
    assert not near_duplicate(f(C("x")), f(N("sqrt", C("x"))))                  # linear probe: different
    assert near_duplicate(f(C("x")), f(N("sqrt", C("x"))), monotone=True)       # tree probe: same order
    assert not near_duplicate(f(C("x")), f(C("y")))


# ---------------------------------------------------------------- FeatureSpec integration
def test_expression_feature_spec_and_harness_expectations():
    tree = N("mul", C("x0"), C("x1"))
    case = expr_synth.interaction()
    t = to_table(case.cols)
    out = generate(FeatureSpec("expression", {"tree": tree.to_dict()}), t)
    (name, v), = out.items()
    assert name.startswith("fx__expr_") and np.allclose(v, case.cols["x0"] * case.cols["x1"])
    assert canonicalize(tree) in case.expected
    for gen in expr_synth.CASES:                                     # every expected expression is valid
        c = gen()
        tt = to_table(c.cols, target=c.y)
        ctx = Context(columns=struct_types(tt, infer_types(tt, np.random.default_rng(0))), temporal=c.time is not None)
        for e in c.expected:
            check(e, ctx)
