"""
Expression Discovery stage (7c): carve -> screen -> search -> halve -> confirm.

Data responsibilities (never mixed):
  1. search partition   development rows minus the confirmation carve: residual
                        screening, GP search, successive halving;
  2. confirmation rows  carved from the development rows *before* any search
                        (structure-aware: most recent rows, whole groups, or a
                        stratified sample), touched once, by ``confirm``;
  3. recommendation holdout  -- not passed to this stage at all.

When the confirmation carve is too small the stage stops with
``insufficient_confirmation_data`` before searching; it never falls back to the
recommendation holdout.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...findings import Action, Category, Evidence, Finding, Severity
from ...rng import rng_for
from ..data import Table
from ..families.base import CLASSIFICATION, get_family
from ..splits import (
    ForwardChaining, GroupKFold, KFold, RepeatedSplitter, StratifiedGroupKFold, StratifiedKFold, carve_holdout,
)
from ..structure import _strat
from ..types import ColumnType
from .confirm import confirm, sufficiency
from .evaluate import EvalCache, evaluate
from .grammar import Context, struct_types
from .halving import Halving
from .nulls import null_target
from .screening import oof_residuals, probe_is_monotone_invariant, reference_rows
from .search import ExpressionSearch, Hints

CONFIRM_FRACTION = 0.2


def _search_folds(n: int, kind: str, task: str, y: np.ndarray, groups: Optional[np.ndarray],
                  tvals: Optional[np.ndarray], gap: int, seed: int):
    if kind in ("temporal", "grouped_temporal") and tvals is not None:
        return RepeatedSplitter(ForwardChaining(5, gap=gap, min_train_frac=0.3), 1).folds(n, time=tvals)
    if groups is not None:
        base = StratifiedGroupKFold(5, seed) if task in CLASSIFICATION else GroupKFold(5, seed)
        return RepeatedSplitter(base, 1).folds(n, y=_strat(y, task), groups=groups)
    base = StratifiedKFold(5, seed) if task in CLASSIFICATION else KFold(5, seed)
    return RepeatedSplitter(base, 1).folds(n, y=_strat(y, task))


def _search_once(dtab: Table, types, y, search_idx, conf_idx, *, task, k, metric, seed, probe, kind, order,
                 series_groups, entity_groups, tvals, gap, ctx, hints, rope, ledger, drop, sizes, verbose):
    fam = get_family(probe[0])
    table_s = dtab.take(search_idx)
    y_s = y[search_idx]
    g_s = None if entity_groups is None else entity_groups[search_idx]
    t_s = None if tvals is None else tvals[search_idx]
    folds = _search_folds(len(search_idx), kind, task, y_s, g_s, t_s, gap, seed)
    R = oof_residuals(table_s, types, y_s, folds, fam, probe[1], task=task, n_classes=k, seed=seed, drop=drop)
    cache = EvalCache(dtab, order, series_groups)
    ref = reference_rows(len(search_idx), seed)
    search = ExpressionSearch(ctx, cache, R, ref, rng_for(seed, "expr_search"), hints,
                              raw_columns=list(ctx.columns), monotone_probe=probe_is_monotone_invariant(probe[0]),
                              rows=search_idx)
    t0 = time.perf_counter()
    ranked = search.run(population=sizes["population"], generations=sizes["generations"],
                        offspring=sizes["offspring"])
    search_s = time.perf_counter() - t0
    if verbose:
        print(f"[discovery] expressions: {search.stats.evaluated} evaluated in {search_s:.1f}s", flush=True)
    halving = Halving(table_s, types, y_s, folds, fam, probe[1], task=task, n_classes=k, metric=metric, seed=seed,
                      values=lambda c: evaluate(c.node, cache)[search_idx], drop=drop, ledger=ledger, rope=rope)
    finalists = halving.run(ranked, widths=sizes["widths"], pool=list(search.pool.values()))
    conf_order = None
    if tvals is not None:
        conf_order = np.argsort(tvals[conf_idx], kind="stable")
    conf_groups = None if entity_groups is None else entity_groups[conf_idx]
    rows = []
    if finalists:
        rows = confirm(dtab, types, y, search_idx, conf_idx, finalists, lambda c: evaluate(c.node, cache), fam,
                       probe[1], task=task, n_classes=k, metric=metric, seed=seed, rope=rope,
                       conf_order=conf_order, conf_groups=conf_groups, drop=drop,
                       residual_fp=lambda h: search.pool[h].fp if h in search.pool else np.zeros(len(ref)))
    st = search.stats
    stats = {"generated": st.generated, "invalid": st.invalid, "duplicate_tree": st.duplicate_tree,
             "degenerate": st.degenerate, "duplicate_value": st.duplicate_value, "evaluated": st.evaluated,
             "family_best": {f: round(v, 4) for f, v in st.family_best.items()}, "search_seconds": round(search_s, 2)}
    top = [{"expression": c.text, "score": round(c.score, 4), "family": c.family, "complexity": c.info.complexity}
           for c in ranked[:15]]
    return rows, stats, halving.summary(), top


def expression_discovery(dtab: Table, types: Dict[str, ColumnType], y: np.ndarray, *, task: str, n_classes: int,
                         metric: str, seed: int, probe: Tuple[str, Dict[str, Any]], kind: str,
                         order: Optional[np.ndarray], time_column: Optional[str], entity_groups: Optional[np.ndarray],
                         group_column: Optional[str], gap: int, signals: Dict[str, Any],
                         ranked_features: Sequence[Dict[str, Any]], variance_hint: bool, rope: float, ledger=None,
                         units: Optional[Dict[str, str]] = None, drop: Sequence[str] = (), null_replicates: int = 0,
                         effort: str = "default", verbose: bool = False) -> Tuple[Dict[str, Any], List[Finding]]:
    n = dtab.n_rows
    summary: Dict[str, Any] = {"probe_family": probe[0], "probe_config": dict(probe[1]), "status": "ok"}
    tvals = None
    if order is not None:
        tvals = np.empty(n, dtype=np.float64)
        tvals[order] = np.arange(n, dtype=np.float64)
    carve_kind = {"temporal": "temporal", "grouped_temporal": "grouped_temporal",
                  "grouped": "grouped"}.get(kind, "grouped" if entity_groups is not None else "iid")
    if carve_kind == "temporal" and tvals is None:
        carve_kind = "iid"
    try:
        search_idx, conf_idx = carve_holdout(n, structure=carve_kind, frac=CONFIRM_FRACTION, seed=seed,
                                             y=_strat(y, task), groups=entity_groups, time=tvals)
    except ValueError as exc:
        summary.update(status="insufficient_confirmation_data", reason=str(exc))
        return summary, [_insufficient(str(exc))]
    summary.update(search_rows=int(len(search_idx)), confirmation_rows=int(len(conf_idx)),
                   confirmation_carve=carve_kind)
    why = sufficiency(y[conf_idx], task)
    if why is not None:
        summary.update(status="insufficient_confirmation_data", reason=why)
        return summary, [_insufficient(why)]
    feat_types = {c: t for c, t in types.items() if c not in (time_column, group_column) and c not in drop}
    columns = struct_types(dtab, feat_types)
    if not columns:
        summary.update(status="no_numeric_inputs", reason="no numeric feature columns to build expressions from")
        return summary, []
    ctx = Context(columns=columns, units=units, temporal=order is not None)
    hints = Hints(temporal=order is not None, variance=variance_hint, nonlinear=bool(signals.get("nonlinear")),
                  interactions=bool(signals.get("interactions")),
                  top_columns=[r["column"] for r in ranked_features if r.get("column") in columns])
    sizes = {"default": dict(population=200, generations=10, offspring=200, widths=(50, 12, 5)),
             "quick": dict(population=80, generations=4, offspring=80, widths=(20, 6, 3)),
             "thorough": dict(population=400, generations=20, offspring=400, widths=(100, 20, 8))}[effort]
    series_groups = entity_groups if order is not None else None
    common = dict(task=task, k=n_classes, metric=metric, seed=seed, probe=probe, kind=kind, order=order,
                  series_groups=series_groups, entity_groups=entity_groups, tvals=tvals, gap=gap, ctx=ctx,
                  hints=hints, rope=rope, ledger=ledger, drop=drop, sizes=sizes, verbose=verbose)
    rows, stats, rungs, top = _search_once(dtab, feat_types, y, search_idx, conf_idx, **common)
    summary.update(search=stats, rungs=rungs, top_screened=top, finalists=rows,
                   units=dict(units) if units else None, effort=effort)
    if null_replicates:
        hits = 0
        for r in range(int(null_replicates)):
            yn = null_target(y, rng_for(seed, "expr_null", r), structure=carve_kind if carve_kind != "iid" else "iid",
                             order=order, groups=entity_groups)
            nrows, *_ = _search_once(dtab, feat_types, yn, search_idx, conf_idx, **{**common, "verbose": False})
            hits += int(any(x["confirmed"] for x in nrows))
        summary["null_replicates"] = {"replicates": int(null_replicates), "with_a_confirmed_expression": hits,
                                      "rate": hits / int(null_replicates)}
    findings: List[Finding] = []
    meta = {"time": time_column or "<row order>", "groups": group_column if series_groups is not None else None} \
        if order is not None else {}
    for r in rows:
        if not r["confirmed"] or r["overlaps"]:
            continue
        lo, hi = r["interval"]
        params = {"family": "expression", "tree": r["tree"], **meta}
        findings.append(Finding(
            id=f"features.expression:{r['hash']}", category=Category.FEATURES, severity=Severity.ADVISORY,
            statement=(f"The expression {r['expression']} adds information the features do not carry: "
                       f"{probe[0]} improves by {r['gain']:+.4f} {metric} (95% CI {lo:+.4f} to {hi:+.4f}) on "
                       f"{len(conf_idx)} confirmation rows the search never used, with the gain positive in "
                       f"{r['blocks_positive']} blocks. A predictive transformation, not a claim about how the "
                       "data were generated."),
            evidence=(Evidence(test="sealed_confirmation", statistic=r["gain"], interval=(lo, hi),
                               p_value=r["p_holm"], null_value=0.0,
                               details={k: r[k] for k in ("expression", "complexity", "lookback", "screen_score",
                                                          "search_gain", "blocks_positive", "method", "rope")},
                               seed=seed),),
            confidence="high" if lo > 2 * r["rope"] else "moderate",
            confidence_basis="one-time paired test on a sealed confirmation partition, Holm-adjusted across "
                             "finalists, stable across blocks",
            suggested_action=Action("add_feature_family", params), default_applied=False))
    return summary, findings


def _insufficient(why: str) -> Finding:
    return Finding(
        id="limitation.expression_confirmation", category=Category.LIMITATION, severity=Severity.INFO,
        statement=f"Expression Discovery did not run: insufficient_confirmation_data ({why}). It needs an "
                  "independent confirmation sample and never reuses the recommendation holdout.",
        evidence=(Evidence(test="confirmation_size", details={"reason": why}),),
        confidence="high", confidence_basis="row counts")
