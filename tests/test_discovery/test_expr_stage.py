"""Expression Discovery phases 3-4: halving, sealed confirmation, findings, build, report, ledger."""
import warnings

import numpy as np
import pytest

from tensor_optix.discovery import DiscoveryReport, discover
from tensor_optix.discovery.ml.data import to_table
from tensor_optix.discovery.ml.expr import canonicalize, evaluate, EvalCache
from tensor_optix.discovery.ml.expr.grammar import Node
from tensor_optix.discovery.ml.expr.halving import quota_select
from tensor_optix.discovery.ml.expr.nulls import null_target
from tensor_optix.discovery.ml.expr.search import unit_fingerprint
from tensor_optix.discovery.ml.expr.stage import expression_discovery
from tensor_optix.discovery.ml.target import profile_target
from tensor_optix.discovery.ml.types import infer_types

import expr_synth

warnings.filterwarnings("ignore")


def _run(case, **kw):
    return discover(case.cols, case.y, families=["linear"], seed=kw.pop("seed", 0), expressions=True, **kw)


def _confirmed(rep):
    return [f for f in rep.findings if f.id.startswith("features.expression:")]


def _matches(rep, case):
    """Does a confirmed expression equal (or carry the same information as) a planted one?"""
    ex = rep.profile.sections["features"]["expressions"]
    table = to_table(case.cols)
    order = None
    if case.time:
        order = np.argsort(case.cols[case.time].astype("datetime64[ns]").astype(np.int64), kind="stable")
    cache = EvalCache(table, order)
    ref = np.arange(table.n_rows)
    exp_fp = [unit_fingerprint(evaluate(e, cache), ref) for e in case.expected]
    for r in ex["finalists"]:
        if not r["confirmed"] or r["overlaps"]:
            continue
        node = canonicalize(Node.from_dict(r["tree"]))
        fp = unit_fingerprint(evaluate(node, cache), ref)
        if node in case.expected or any(abs(float(fp @ f)) >= 0.95 for f in exp_fp):
            return True
    return False


# ---------------------------------------------------------------- units
def test_quota_select_keeps_every_family():
    items = [("a", i) for i in range(20)] + [("b", 100)]
    out = quota_select(items, 5, family=lambda t: t[0], key=lambda t: t[1])
    assert ("b", 100) in out and len(out) == 5


def test_nulls_keep_structure():
    r = np.random.default_rng(0)
    y = np.cumsum(r.normal(size=500))
    order = np.arange(500)
    yn = null_target(y, r, structure="temporal", order=order)
    assert sorted(yn) == sorted(y) and not np.array_equal(yn, y)
    assert np.corrcoef(yn[1:], yn[:-1])[0, 1] > 0.9                         # autocorrelation preserved
    g = np.repeat(np.arange(50), 10)
    yg = np.repeat(r.normal(size=50), 10)
    ygn = null_target(yg, r, structure="grouped", groups=g)
    assert all(len(set(ygn[g == k])) == 1 for k in range(50))               # groups stay intact
    assert sorted(null_target(yg, r)) == sorted(yg)


# ---------------------------------------------------------------- isolation
def test_search_never_reads_confirmation_targets():
    case = expr_synth.interaction(n=1500)
    table = to_table(case.cols, target=case.y)
    types = infer_types(table, np.random.default_rng(0))
    prof, y, _, _ = profile_target(table.target)
    kw = dict(task="regression", n_classes=0, metric="rmse", seed=0, probe=("linear", {"alpha": 1e-3}),
              kind="iid", order=None, time_column=None, entity_groups=None, group_column=None, gap=0,
              signals={"interactions": True}, ranked_features=[], variance_hint=False, rope=0.01, effort="quick")
    a, _ = expression_discovery(table, types, y, **kw)
    from tensor_optix.discovery.ml.splits import carve_holdout
    from tensor_optix.discovery.ml.structure import _strat
    _, conf = carve_holdout(len(y), structure="iid", frac=0.2, seed=0, y=_strat(y, "regression"))
    y2 = y.copy()
    y2[conf] = np.random.default_rng(9).normal(size=len(conf)) * 100.0     # garbage in the sealed rows
    b, _ = expression_discovery(table, types, y2, **kw)
    # strat bins can move with y; compare only when the carve is unchanged
    _, conf2 = carve_holdout(len(y2), structure="iid", frac=0.2, seed=0, y=_strat(y2, "regression"))
    if np.array_equal(conf, conf2):
        assert a["top_screened"] == b["top_screened"] and a["rungs"] == b["rungs"]
        assert [r["expression"] for r in a["finalists"]] == [r["expression"] for r in b["finalists"]]


def test_insufficient_confirmation_data_is_reported_not_worked_around():
    case = expr_synth.interaction(n=400)
    rep = _run(case, holdout=0)
    ex = rep.profile.sections["features"]["expressions"]
    assert ex["status"] == "insufficient_confirmation_data"
    assert rep.finding("limitation.expression_confirmation") is not None
    assert "Not run" in rep.to_html()


# ---------------------------------------------------------------- power on the harness
@pytest.mark.parametrize("gen", ["quadratic", "interaction", "nonlinear_interaction", "lagged"])
def test_planted_relationships_are_confirmed(gen):
    case = getattr(expr_synth, gen)()
    rep = _run(case)
    assert _confirmed(rep), rep.profile.sections["features"]["expressions"]["finalists"]
    assert _matches(rep, case)


@pytest.mark.parametrize("gen", ["linear", "random_target", "redundant", "forward_leak"])
def test_nothing_is_manufactured(gen):
    rep = _run(getattr(expr_synth, gen)())
    assert _confirmed(rep) == [], [f.statement for f in _confirmed(rep)]


def test_regime_specific_expression_survives_search_and_is_reported_unstable():
    case = expr_synth.regime()
    rep = _run(case)
    fin = rep.profile.sections["features"]["expressions"]["finalists"]
    hit = [r for r in fin if canonicalize(Node.from_dict(r["tree"])) in case.expected]
    assert hit, [r["expression"] for r in fin]                              # not pruned by early rungs
    r = hit[0]
    assert r["gain"] > 0 and (r["confirmed"] or "unstable" in r["reason"])   # never silently dropped
    assert r["reason"] in rep.to_html() or r["confirmed"]


def test_one_discovery_per_idea():
    rep = _run(expr_synth.interaction())
    assert len(_confirmed(rep)) == 1                                        # look-alikes overlap / add nothing


# ---------------------------------------------------------------- acceptance, build, report, ledger
def test_accept_build_predict_roundtrip_and_report(tmp_path):
    case = expr_synth.lagged()
    rep = _run(case, store=str(tmp_path / "ledger.db"))
    f = _confirmed(rep)[0]
    assert f.suggested_action.kind == "add_feature_family" and not f.default_applied
    assert f.suggested_action.params["family"] == "expression" and f.suggested_action.params["time"] == "when"
    assert f.suggested_action.grammar_version == 2
    html = rep.to_html()
    assert "Expression discovery" in html and "confirmation rows (sealed)" in html.lower() or "Confirmation rows" in html
    assert DiscoveryReport.from_html(html).to_dict() == rep.to_dict()
    rep.accept(f.id)
    for fid in rep.profile.sections["applied_findings"]:
        rep.accept(fid)
    sol = rep.build(family=rep.recommendation.family or "linear")
    assert [x["family"] for x in sol.features] == ["expression"]
    sol.fit(case.cols, case.y)
    pred = sol.predict(case.cols)
    base = rep.build(family="linear")
    base.features = []
    base.fit(case.cols, case.y)
    err = lambda p: float(np.sqrt(np.mean((p - case.y) ** 2)))           # noqa: E731
    assert err(pred) < err(base.predict(case.cols)) - 0.1                  # the expression carries the lag
    from tensor_optix.ledger import ExperimentStore
    st = ExperimentStore(str(tmp_path / "ledger.db"))
    types = [e.event_type for e in st.get_events(rep.ledger_refs["experiment_id"])]
    st.close()
    assert "discovery.expr_rung" in types and "discovery.expr_finalists" in types


def test_expressions_are_off_by_default_and_deterministic():
    case = expr_synth.interaction(n=1500)
    rep = discover(case.cols, case.y, families=["linear"], seed=0)
    assert "expressions" not in rep.profile.sections["features"]
    a = _run(case)
    b = _run(case)
    fa = [r["expression"] for r in a.profile.sections["features"]["expressions"]["finalists"]]
    fb = [r["expression"] for r in b.profile.sections["features"]["expressions"]["finalists"]]
    assert fa == fb


def test_units_restrict_the_grammar():
    r = np.random.default_rng(3)
    n = 1500
    a, b = r.normal(size=n), r.normal(size=n)
    y = 2 * (a - b) ** 2 + r.normal(scale=0.3, size=n)
    rep = discover({"a": a, "b": b}, y, families=["linear"], seed=0, expressions=True,
                   units={"a": "price", "b": "volume"})
    for row in rep.profile.sections["features"]["expressions"]["finalists"]:
        node = Node.from_dict(row["tree"])
        assert not any(n.op in ("add", "sub", "min", "max") and {c for c in n.columns()} == {"a", "b"}
                       and all(x.op == "col" for x in n.args) for n in node.walk())


@pytest.mark.slow
@pytest.mark.parametrize("structure", ["iid", "grouped", "temporal"])
def test_expression_false_discovery_calibration(structure):
    """Full search + confirmation on null data (no relationship beyond the raw features):
    Clopper-Pearson upper bound of P(any confirmed expression) <= 0.08."""
    import os
    from test_calibration import _report
    N = int(os.environ.get("DISCOVERY_EXPR_CALIBRATION_N", "100"))
    hits, ex = 0, []
    for s in range(N):
        r = np.random.default_rng(20_000 + s)
        n = 1200
        X = r.normal(size=(n, 4))
        y = X[:, 0] - 0.5 * X[:, 1] + r.normal(size=n)
        cols = {f"x{i}": X[:, i] for i in range(4)}
        kw = {}
        if structure == "grouped":
            g = np.repeat(np.arange(n // 8), 8)
            cols["unit"] = np.array([f"u{v}" for v in g], dtype=object)
            kw["groups"] = "unit"
        if structure == "temporal":
            cols["when"] = np.datetime64("2020-01-01") + np.arange(n).astype("timedelta64[D]")
            kw["time"] = "when"
        rep = discover(cols, y, families=["linear"], seed=s, holdout=0, expressions=True,
                       expression_effort="quick", **kw)
        c = _confirmed(rep)
        if c:
            hits += 1
            ex.append((s, [f.statement[:80] for f in c]))
    _report(f"expressions/{structure}", hits, N, ex)
