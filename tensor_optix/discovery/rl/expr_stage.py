"""
Expression Discovery for environments (RL discovery's stage after the
recommendation).

  1. Rollouts: the random-policy probe rollout plus evaluation episodes of the
     leading algorithm trained once (a fresh seed). Each step becomes a row:
     observation dimensions ``obs_0 .. obs_{d-1}``, the episode it belongs to,
     its position in the episode, and its discounted return-to-go.
  2. Cheap screen (the shared engine): a value baseline (linear, out-of-fold
     by episode) predicts returns-to-go from the current observation; grammar
     expressions over the observation *history within the episode* (temporal
     operators read only this and earlier steps) are screened on what that
     baseline leaves unexplained, searched by guided GP and halved on
     return-to-go regression refits.
  3. Confirmation with real RL: the leading algorithm is trained with and
     without each finalist (the expression appended to the observation by
     ``ExpressionObservation``) on *fresh* seeds never used by the RL trials or
     the rollouts above; paired t over seeds, ROPE as in RL discovery, Holm
     across finalists, and the gain must be positive on every seed.

If the remaining budget cannot pay for at least 3 seeds per arm the stage stops
with ``insufficient_confirmation_data``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..findings import Action, Category, Evidence, Finding, Severity
from ..rng import rng_for
from ..stats.compare import holm, rope_verdict
from ..stats.intervals import t_interval
from ..ml.data import Table
from ..ml.expr.evaluate import EvalCache, evaluate
from ..ml.expr.grammar import Context, struct_types
from ..ml.expr.halving import Halving
from ..ml.expr.screening import oof_residuals, reference_rows
from ..ml.expr.search import ExpressionSearch, Hints
from ..ml.families.base import get_family
from ..ml.splits import GroupKFold, RepeatedSplitter
from ..ml.types import infer_types
from .trials import Variant, run_trial

GAMMA = 0.99
CONFIRM_SEEDS = 3
MAX_FINALISTS = 2


def _rows_from(trajectories: Sequence[Tuple[np.ndarray, np.ndarray]]):
    obs, g, ep, rtg = [], [], [], []
    for k, (O, R) in enumerate(trajectories):
        G = np.zeros(len(R))
        acc = 0.0
        for t in range(len(R) - 1, -1, -1):
            acc = R[t] + GAMMA * acc
            G[t] = acc
        obs.append(O)
        rtg.append(G)
        ep.append(np.full(len(R), k))
        g.append(np.arange(len(R)))
    return np.vstack(obs), np.concatenate(rtg), np.concatenate(ep), np.concatenate(g)


def _random_trajectories(ro: Dict[str, Any]) -> List[Tuple[np.ndarray, np.ndarray]]:
    O, first, rew = ro.get("obs"), ro.get("first"), ro.get("rewards")
    if O is None or len(O) != len(rew):
        return []
    starts = list(np.flatnonzero(first)) + [len(O)]
    return [(O[a:b], rew[a:b]) for a, b in zip(starts[:-1], starts[1:]) if b - a >= 2]


def rl_expression_discovery(factory, facts: Dict[str, Any], leader: Variant, *, wrappers: Dict[str, Any],
                            obs_stats: Optional[Dict[str, Any]], steps: int, window: int, eval_episodes: int,
                            ledger, seed: int, random_mean: float, rope: float, effort: str = "quick",
                            verbose: bool = False) -> Tuple[Dict[str, Any], List[Finding]]:
    summary: Dict[str, Any] = {"status": "ok", "probe_family": "linear value baseline (returns-to-go)",
                               "confirmation": "fresh RL seeds", "effort": effort}
    fresh = [seed * 1000 + 500 + i for i in range(1 + 2 * CONFIRM_SEEDS * (MAX_FINALISTS + 1))]
    # ---- cost check before anything is spent: rollouts (1 trial) + base and finalists on fresh seeds
    need_trials = 1 + CONFIRM_SEEDS * (1 + MAX_FINALISTS)
    budget_steps = ledger.budget.env_steps
    if budget_steps is not None and ledger.env_steps + need_trials * steps > budget_steps * 1.5:
        why = (f"the remaining step budget cannot pay for {need_trials} trials of {steps:,} steps "
               f"(rollouts + {CONFIRM_SEEDS} fresh seeds per arm)")
        summary.update(status="insufficient_confirmation_data", reason=why)
        return summary, [_insufficient(why)]
    # ---- rollouts
    trajs = _random_trajectories(facts.get("rollout") or {})
    lead_run = run_trial(factory, leader, wrappers=wrappers, seed=fresh[0], steps=steps, window=window,
                         eval_episodes=max(eval_episodes, 10), obs_stats=obs_stats, record=True)
    ledger.record_steps(steps)
    trajs += lead_run.trajectories
    if not trajs:
        summary.update(status="no_rollouts", reason="no flat-observation trajectories to learn from")
        return summary, []
    O, G, ep, _ = _rows_from(trajs)
    d = O.shape[1]
    cols = {f"obs_{i}": O[:, i] for i in range(d)}
    table = Table(columns=cols, target=G)
    types = infer_types(table, np.random.default_rng(seed))
    columns = struct_types(table, types)
    summary.update(search_rows=int(len(G)), episodes=int(ep.max() + 1), obs_dims=d)
    if not columns or ep.max() + 1 < 10:
        summary.update(status="insufficient_rollouts", reason="too few episodes / varying observation dimensions")
        return summary, []
    order = np.arange(len(G))                                      # rows are in time order within episodes
    folds = RepeatedSplitter(GroupKFold(5, seed), 1).folds(len(G), groups=ep)
    fam = get_family("linear")
    R = oof_residuals(table, types, G, folds, fam, {"alpha": 1e-3}, task="regression", n_classes=0, seed=seed)
    cache = EvalCache(table, order, ep)
    ctx = Context(columns=columns, temporal=True)
    search = ExpressionSearch(ctx, cache, R, reference_rows(len(G), seed), rng_for(seed, "rl_expr_search"),
                              Hints(temporal=True, variance=True, nonlinear=True, interactions=True),
                              raw_columns=list(columns))
    sizes = {"quick": (80, 4, 80, (20, 6, 3)), "default": (150, 8, 150, (40, 10, 4)),
             "thorough": (300, 15, 300, (80, 16, 6))}[effort]
    ranked = search.run(population=sizes[0], generations=sizes[1], offspring=sizes[2])
    halving = Halving(table, types, G, folds, fam, {"alpha": 1e-3}, task="regression", n_classes=0, metric="rmse",
                      seed=seed, values=lambda c: evaluate(c.node, cache), ledger=None)
    finalists = halving.run(ranked, widths=sizes[3], pool=list(search.pool.values()))[:MAX_FINALISTS]
    st = search.stats
    summary.update(search={"generated": st.generated, "invalid": st.invalid, "duplicate_tree": st.duplicate_tree,
                           "degenerate": st.degenerate, "duplicate_value": st.duplicate_value,
                           "evaluated": st.evaluated}, rungs=halving.summary(),
                   top_screened=[{"expression": c.text, "score": round(c.score, 4), "family": c.family,
                                  "complexity": c.info.complexity} for c in ranked[:15]],
                   confirmation_seeds=CONFIRM_SEEDS)
    if not finalists:
        summary["finalists"] = []
        return summary, []
    # ---- confirmation with real RL on fresh seeds
    conf_seeds = fresh[1:1 + CONFIRM_SEEDS]

    def arm(extra: Optional[Dict[str, Any]]) -> List[Optional[float]]:
        w = dict(wrappers)
        if extra:
            w["obs_expressions"] = extra
        out = []
        for s in conf_seeds:
            r = run_trial(factory, leader, wrappers=w, seed=s, steps=steps, window=window,
                          eval_episodes=eval_episodes, obs_stats=obs_stats)
            ledger.record_steps(steps)
            out.append(r.score)
        return out

    if verbose:
        print(f"[discovery] expressions: confirming {len(finalists)} on {CONFIRM_SEEDS} fresh seeds", flush=True)
    base = arm(None)
    rows: List[Dict[str, Any]] = []
    for sc in finalists:
        c = sc.cand
        v = evaluate(c.node, cache)
        ok = np.isfinite(v)
        spec = {"trees": [c.node.to_dict()], "mean": [float(v[ok].mean())], "std": [float(v[ok].std() or 1.0)],
                "lookback": int(c.info.lookback)}
        scores = arm(spec)
        d_ = [a - b for a, b in zip(scores, base) if a is not None and b is not None]
        if len(d_) >= 2:
            iv = t_interval(d_)
            mean, lo, hi, p = iv.mean, iv.lo, iv.hi, (iv.p_two_sided if iv.p_two_sided is not None else 1.0)
        else:
            mean, lo, hi, p = (d_[0] if d_ else float("nan")), -math.inf, math.inf, 1.0
        positive = sum(1 for x in d_ if x > 0)
        rows.append({"hash": c.hash, "expression": c.text, "tree": c.node.to_dict(), "complexity": c.info.complexity,
                     "lookback": c.info.lookback, "screen_score": c.score, "search_gain": sc.gain,
                     "gain": mean, "interval": [lo, hi], "p": p, "rope": rope,
                     "verdict": rope_verdict(lo, hi, rope) if math.isfinite(lo) and math.isfinite(hi) else "undetermined",
                     "blocks_positive": f"{positive}/{len(d_)}", "stable": len(d_) > 0 and positive == len(d_),
                     "seed_scores": scores, "base_scores": base, "wrapper": spec,
                     "method": "paired t over fresh RL seeds"})
    adj = holm([r["p"] for r in rows])
    findings: List[Finding] = []
    for r, q in zip(rows, adj):
        r["p_holm"] = q
        r["overlaps"] = None
        r["confirmed"] = bool(r["verdict"] == "better" and q is not None and q < 0.05 and r["stable"])
        r["reason"] = "confirmed" if r["confirmed"] else (
            f"gain not clearly above the practical threshold ({r['verdict']})" if r["verdict"] != "better" else
            "not significant after Holm correction" if q is None or q >= 0.05 else
            f"not positive on every fresh seed ({r['blocks_positive']})")
        if not r["confirmed"]:
            continue
        lo, hi = r["interval"]
        findings.append(Finding(
            id=f"rl.expression:{r['hash']}", category=Category.FEATURES, severity=Severity.ADVISORY,
            statement=(f"Appending {r['expression']} (computed from this episode's observation history, past-only) "
                       f"to the observation improves {leader.key} by {r['gain']:+.2f} return (95% CI {lo:+.2f} to "
                       f"{hi:+.2f}) on {len(conf_seeds)} fresh seeds never used by the search."),
            evidence=(Evidence(test="fresh_seed_rl_confirmation", statistic=r["gain"], interval=(lo, hi),
                               p_value=q, null_value=0.0,
                               details={k: r[k] for k in ("expression", "complexity", "lookback", "screen_score",
                                                          "seed_scores", "base_scores", "rope")}, seed=seed),),
            confidence="moderate", confidence_basis="paired seeds, Holm-adjusted across finalists, positive on "
                                                    "every seed",
            suggested_action=Action("add_feature_family", {"family": "expression", "domain": "rl",
                                                           **r["wrapper"]}),
            default_applied=False))
    rows.sort(key=lambda r: (not r["confirmed"], -(r["gain"] if math.isfinite(r["gain"]) else -math.inf)))
    summary.update(finalists=rows, confirmation_rows=None, confirmation_carve="fresh seeds")
    return summary, findings


def _insufficient(why: str) -> Finding:
    return Finding(
        id="limitation.expression_confirmation", category=Category.LIMITATION, severity=Severity.INFO,
        statement=f"Expression Discovery did not run: insufficient_confirmation_data ({why}).",
        evidence=(Evidence(test="confirmation_budget", details={"reason": why}),),
        confidence="high", confidence_basis="budget ledger")
