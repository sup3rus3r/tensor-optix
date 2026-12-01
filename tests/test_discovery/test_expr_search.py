"""Expression Discovery phase 2: residual screening and guided GP search on the harness."""
import numpy as np
import pytest

from tensor_optix.discovery.ml.data import to_table
from tensor_optix.discovery.ml.expr import Context, EvalCache, Node, canonicalize, evaluate
from tensor_optix.discovery.ml.expr.grammar import struct_types
from tensor_optix.discovery.ml.expr.screening import _eta_adj, oof_residuals, reference_rows, screen
from tensor_optix.discovery.ml.expr.search import ExpressionSearch, Hints
from tensor_optix.discovery.ml.families.base import get_family
from tensor_optix.discovery.ml.splits import KFold, RepeatedSplitter
from tensor_optix.discovery.ml.target import profile_target
from tensor_optix.discovery.ml.types import infer_types
from tensor_optix.discovery.rng import rng_for

import expr_synth


def _setup(case, probe=("linear", {"alpha": 1e-3}), seed=0):
    table = to_table(case.cols, target=case.y)
    types = infer_types(table, np.random.default_rng(0))
    prof, y, _, _ = profile_target(table.target)
    feats = {c: t for c, t in types.items() if c != case.time}
    folds = RepeatedSplitter(KFold(5, seed), 1).folds(len(y))
    R = oof_residuals(table, feats, y, folds, get_family(probe[0]), probe[1], task=prof.task,
                      n_classes=prof.n_classes, seed=seed)
    order = None
    if case.time:
        order = np.argsort(case.cols[case.time].astype("datetime64[ns]").astype(np.int64), kind="stable")
    ctx = Context(columns=struct_types(table, feats), temporal=order is not None)
    cache = EvalCache(table, order)
    return table, R, ctx, cache, order


def _found(pool, expected, cache, ref, k=10):
    from tensor_optix.discovery.ml.expr.search import unit_fingerprint
    exp_fp = [unit_fingerprint(evaluate(e, cache), ref) for e in expected]
    for c in pool[:k]:
        if canonicalize(c.node) in expected or any(abs(float(c.fp @ f)) >= 0.99 for f in exp_fp):
            return True
    return False


def test_screen_scores_monotone_and_u_shaped_signal():
    r = np.random.default_rng(0)
    x = r.normal(size=3000)
    noise = r.normal(size=3000)
    assert screen(x, (2 * x + noise)[:, None])[0] > 0.8
    s, parts = screen(x, (x ** 2 + 0.3 * noise)[:, None])                  # U-shape: rank corr ~ 0
    assert parts["spearman"] < 0.1 and parts["eta"] > 0.8 and s == parts["eta"]
    assert screen(x, noise[:, None])[0] < 0.1
    assert _eta_adj(r.normal(size=200), r.normal(size=200)) < 0.25          # bias-corrected under the null


def test_oof_residuals_never_use_the_scored_row():
    case = expr_synth.interaction(n=600)
    table = to_table(case.cols, target=case.y)
    types = infer_types(table, np.random.default_rng(0))
    _, y, _, _ = profile_target(table.target)
    folds = RepeatedSplitter(KFold(5, 0), 1).folds(len(y))
    R1 = oof_residuals(table, types, y, folds, get_family("linear"), {"alpha": 1e-3}, task="regression",
                       n_classes=0, seed=0)
    y2 = y.copy()
    y2[5] += 1000.0                                                           # a target change in one row
    R2 = oof_residuals(table, types, y2, folds, get_family("linear"), {"alpha": 1e-3}, task="regression",
                       n_classes=0, seed=0)
    fold_of_5 = next(te for _, _, te in folds if 5 in te)
    same_fold = np.setdiff1d(fold_of_5, [5])
    assert np.allclose(R1[same_fold], R2[same_fold])                         # its own fold's model never saw it
    assert abs(R2[5, 0] - R1[5, 0] - 1000.0) < 1e-9


def test_binary_and_multiclass_residual_shapes():
    r = np.random.default_rng(1)
    X = r.normal(size=(500, 3))
    for yv, k in (((X[:, 0] > 0).astype(int), 1), (np.digitize(X[:, 0], [-0.5, 0.5]), 3)):
        table = to_table({f"x{i}": X[:, i] for i in range(3)}, target=yv)
        types = infer_types(table, np.random.default_rng(0))
        prof, y, _, _ = profile_target(table.target)
        folds = RepeatedSplitter(KFold(5, 0), 1).folds(len(y))
        R = oof_residuals(table, types, y, folds, get_family("linear"), {"alpha": 1e-3}, task=prof.task,
                          n_classes=prof.n_classes, seed=0)
        assert R.shape == (500, k) and np.all(np.abs(R) <= 1.0)


@pytest.mark.parametrize("name", ["quadratic", "interaction", "lagged", "volatility", "nonlinear_interaction"])
def test_search_ranks_the_planted_expression_near_the_top(name):
    case = getattr(expr_synth, name)()
    table, R, ctx, cache, order = _setup(case)
    ref = reference_rows(table.n_rows, 0)
    hints = Hints(temporal=order is not None, variance=name == "volatility",
                  nonlinear=name in ("quadratic", "nonlinear_interaction"),
                  interactions=name in ("interaction", "nonlinear_interaction"),
                  top_columns=list(ctx.columns))
    s = ExpressionSearch(ctx, cache, R, ref, rng_for(0, "expr_search"), hints, raw_columns=list(ctx.columns))
    pool = s.run(population=150, generations=8, offspring=150)
    assert _found(pool, case.expected, cache, ref), [c.text for c in pool[:10]]
    assert s.stats.invalid + s.stats.duplicate_tree + s.stats.degenerate + s.stats.duplicate_value > 0


def test_search_is_deterministic_and_dedupes():
    case = expr_synth.redundant()
    table, R, ctx, cache, order = _setup(case)
    ref = reference_rows(table.n_rows, 0)

    def run():
        s = ExpressionSearch(ctx, EvalCache(table, order), R, ref, rng_for(0, "expr_search"), Hints(),
                             raw_columns=list(ctx.columns))
        return s, [c.hash for c in s.run(population=80, generations=4, offspring=80)]
    s1, a = run()
    _, b = run()
    assert a == b
    texts = [c.text for c in s1.pool.values()]
    assert "(2 * x)" not in texts and "(x + x)" not in texts                 # value-duplicates of raw columns
    M = np.array([c.fp for c in s1.pool.values()])
    sims = np.abs(M @ M.T)
    np.fill_diagonal(sims, 0.0)
    assert sims.max() < 0.999                                                 # no value-duplicates at all


def test_random_target_scores_stay_low():
    case = expr_synth.random_target()
    table, R, ctx, cache, order = _setup(case)
    ref = reference_rows(table.n_rows, 0)
    s = ExpressionSearch(ctx, cache, R, ref, rng_for(0, "expr_search"), Hints(), raw_columns=list(ctx.columns))
    pool = s.run(population=150, generations=6, offspring=150)
    assert pool[0].score < 0.15                                                # chance level at n=2000


def test_no_candidate_can_read_the_future():
    case = expr_synth.forward_leak()
    table, R, ctx, cache, order = _setup(case)
    ref = reference_rows(table.n_rows, 0)
    s = ExpressionSearch(ctx, cache, R, ref, rng_for(0, "expr_search"), Hints(temporal=True),
                         raw_columns=list(ctx.columns))
    pool = s.run(population=150, generations=6, offspring=150)
    assert pool[0].score < 0.15                                                # y_t = x_{t+1} stays invisible
    assert all(n.op != "lag" or int(n.param) > 0 for c in pool for n in c.node.walk())
    assert Node("lag", (Node.col("x"),), -1) is not None                      # constructible, but:
    from tensor_optix.discovery.ml.expr import GrammarError, check
    with pytest.raises(GrammarError):
        check(Node("lag", (Node.col("x"),), -1), ctx)
