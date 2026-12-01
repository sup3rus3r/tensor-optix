"""
Sealed, one-time confirmation of the search's finalists.

The probe is fitted on the *search* partition with and without each finalist
and evaluated on the *confirmation* rows -- rows whose targets the search never
saw (they were carved off before screening). Each finalist is compared with the
base on the same confirmation rows:

  * row-decomposable metrics (RMSE, MAE, log loss, Brier, Poisson deviance):
    per-row loss differences; standard error by structure -- Newey-West with
    the Andrews bandwidth in time order, cluster means for groups, plain for
    independent rows; RMSE differences reported on the RMSE scale;
  * other metrics (AUC, macro AUC, accuracy, ...): paired bootstrap of the
    metric difference, resampling rows / whole groups / moving blocks.

A finalist is **confirmed** when the 95% interval of its gain clears the ROPE,
its Holm-adjusted p (across finalists) is < 0.05 and its gain has the same sign
in at least 3 of 4 confirmation blocks (time blocks, group blocks or random
blocks). Confirmed expressions that overlap an earlier (larger-gain) confirmed
expression (|cosine| of residualised values >= 0.9) are reported as
overlapping rather than as separate discoveries.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...rng import int_seed_for, rng_for
from ...stats.compare import holm, rope_verdict
from ...stats.distributions import norm_sf
from ...stats.metrics import get_metric, score
from ..data import Table
from ..evaluate import ROW_LOSS_METRICS, per_row_losses
from ..families.base import CLASSIFICATION, Family
from ..preprocess import ColumnPipeline
from ..types import ColumnType

MIN_CONFIRM_ROWS = 200
MIN_CLASS_ROWS = 20
ALPHA = 0.05
STABLE_FRACTION = 0.75
OVERLAP_COS = 0.9
N_BOOT = 1000
N_BLOCKS = 4


def sufficiency(y_conf: np.ndarray, task: str) -> Optional[str]:
    """Reason the confirmation partition is too small, or None."""
    if len(y_conf) < MIN_CONFIRM_ROWS:
        return f"{len(y_conf)} confirmation rows (< {MIN_CONFIRM_ROWS})"
    if task in CLASSIFICATION:
        counts = np.bincount(np.asarray(y_conf).astype(int))
        counts = counts[counts > 0]
        if counts.min() < MIN_CLASS_ROWS or len(counts) < 2:
            return f"a class has only {int(counts.min())} confirmation rows (< {MIN_CLASS_ROWS})"
    return None


@dataclass
class Fitted:
    est: Any
    pipe: Any


def _fit_predict(table: Table, types: Dict[str, ColumnType], y: np.ndarray, train: np.ndarray, test: np.ndarray,
                 family: Family, config: Dict, task: str, k: int, seed: int, drop: Sequence[str], tag: str):
    from dataclasses import replace
    opts = family.preprocessing
    if drop:
        opts = replace(opts, drop=tuple(sorted(set(opts.drop) | set(drop))))
    pipe = ColumnPipeline(types, opts, task=task, n_classes=k, seed=int_seed_for(seed, "expr_confirm_pipe", tag))
    X = pipe.fit_transform(table, train, y[train])
    est = family.make(config, int_seed_for(seed, "expr_confirm_est", tag), task, k)
    est.fit(X, y[train])
    return est, pipe.transform(table, test)


def _metric(metric: str, task: str, k: int, y: np.ndarray, est, X: np.ndarray, rows: Optional[np.ndarray] = None):
    if task in CLASSIFICATION:
        P = est.predict_proba(X)
        return (lambda idx: score(metric, y[idx], proba=P[idx], n_classes=k)), P
    pred = est.predict(X)
    if task == "count":
        pred = np.clip(pred, 0.0, None)
    return (lambda idx: score(metric, y[idx], values=pred[idx], n_classes=k)), pred


def _blocks(n: int, order_local: Optional[np.ndarray], groups_local: Optional[np.ndarray], seed: int) -> List[np.ndarray]:
    if order_local is not None:
        return [b for b in np.array_split(order_local, N_BLOCKS) if len(b)]
    if groups_local is not None:
        g = np.unique(groups_local, return_inverse=True)[1].reshape(-1)
        perm = rng_for(seed, "expr_confirm_blocks").permutation(g.max() + 1)
        part = perm[g] % N_BLOCKS
        return [np.flatnonzero(part == b) for b in range(N_BLOCKS) if (part == b).any()]
    perm = rng_for(seed, "expr_confirm_blocks").permutation(n)
    return [np.sort(b) for b in np.array_split(perm, N_BLOCKS)]


def _interval_decomposable(d: np.ndarray, order_local, groups_local) -> Tuple[float, float, float, float]:
    from ..structure import andrews_lag, newey_west_se
    if order_local is not None:
        dd = d[order_local]
        dd = dd[np.isfinite(dd)]
        se = newey_west_se(dd, andrews_lag(dd))
        mean = float(dd.mean())
    elif groups_local is not None:
        g = np.unique(groups_local, return_inverse=True)[1].reshape(-1)
        ok = np.isfinite(d)
        sums = np.bincount(g[ok], weights=d[ok])
        cnt = np.bincount(g[ok])
        means = sums[cnt > 0] / cnt[cnt > 0]
        mean = float(d[ok].mean())
        se = float(means.std(ddof=1) / math.sqrt(len(means))) if len(means) > 1 else math.inf
    else:
        dd = d[np.isfinite(d)]
        mean = float(dd.mean())
        se = float(dd.std(ddof=1) / math.sqrt(len(dd))) if len(dd) > 1 else math.inf
    z = 1.959963984540054
    p = float(min(1.0, 2.0 * norm_sf(abs(mean) / se))) if se > 0 and math.isfinite(se) else (0.0 if se == 0 and mean != 0 else 1.0)
    return mean, mean - z * se, mean + z * se, p


def _bootstrap(stat_a, stat_b, n: int, order_local, groups_local, seed: int, hib: bool) -> Tuple[float, float, float, float]:
    rng = rng_for(seed, "expr_confirm_boot")
    idx_all = np.arange(n)
    point = (stat_a(idx_all) - stat_b(idx_all)) * (1 if hib else -1)
    boots = []
    if groups_local is not None and order_local is None:
        g = np.unique(groups_local, return_inverse=True)[1].reshape(-1)
        members = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    for _ in range(N_BOOT):
        if order_local is not None:
            block = max(1, int(round(n ** (1 / 3))))
            starts = rng.integers(0, max(1, n - block + 1), size=int(math.ceil(n / block)))
            idx = order_local[(starts[:, None] + np.arange(block)[None, :]).ravel()[:n]]
        elif groups_local is not None:
            pick = rng.integers(0, len(members), size=len(members))
            idx = np.concatenate([members[k] for k in pick])
        else:
            idx = rng.integers(0, n, size=n)
        try:
            v = (stat_a(idx) - stat_b(idx)) * (1 if hib else -1)
        except Exception:
            continue
        if v is not None and math.isfinite(v):
            boots.append(v)
    if len(boots) < 50:
        return point, -math.inf, math.inf, 1.0
    b = np.array(boots)
    lo, hi = np.quantile(b, [0.025, 0.975])
    p = float(min(1.0, 2.0 * min((np.sum(b <= 0) + 1) / (len(b) + 1), (np.sum(b >= 0) + 1) / (len(b) + 1))))
    return float(point), float(lo), float(hi), p


def confirm(table: Table, types: Dict[str, ColumnType], y: np.ndarray, search_idx: np.ndarray, conf_idx: np.ndarray,
            finalists: Sequence, values, family: Family, config: Dict, *, task: str, n_classes: int, metric: str,
            seed: int, rope: float, conf_order: Optional[np.ndarray], conf_groups: Optional[np.ndarray],
            drop: Sequence[str] = (), residual_fp=None) -> List[Dict[str, Any]]:
    """
    ``finalists``: halving results (``.cand``). ``values(cand)`` -> the candidate's values on all rows of
    ``table``. ``conf_order`` / ``conf_groups`` describe the confirmation rows (positions within ``conf_idx``).
    Returns one row per finalist (confirmed or not), best first.
    """
    hib = get_metric(metric).higher_is_better
    yc = y[conf_idx]
    n = len(conf_idx)
    base_est, Xb = _fit_predict(table, types, y, search_idx, conf_idx, family, config, task, n_classes, seed,
                                drop, "base")
    base_stat, _ = _metric(metric, task, n_classes, yc, base_est, Xb)
    decomposable = metric in ROW_LOSS_METRICS
    base_loss = per_row_losses(metric, base_est, Xb, yc, task, n_classes) if decomposable else None
    blocks = _blocks(n, conf_order, conf_groups, seed)
    rows: List[Dict[str, Any]] = []
    for s in finalists:
        cand = s.cand
        name = f"fx__expr_{cand.hash}"
        cols = dict(table.columns)
        cols[name] = values(cand)
        aug = Table(columns=cols, target=table.target)
        atypes = dict(types)
        atypes[name] = ColumnType(name=name, type="numeric_continuous", confidence="high", declared=True)
        est, Xa = _fit_predict(aug, atypes, y, search_idx, conf_idx, family, config, task, n_classes, seed, drop,
                               cand.hash)
        cand_stat, _ = _metric(metric, task, n_classes, yc, est, Xa)
        if decomposable:
            d = base_loss - per_row_losses(metric, est, Xa, yc, task, n_classes)       # + = candidate better
            mean, lo, hi, p = _interval_decomposable(d, conf_order, conf_groups)
            if metric == "rmse":
                scale = 2.0 * math.sqrt(max(float(np.mean(base_loss)), 1e-300))
                mean, lo, hi = mean / scale, lo / scale, hi / scale
        else:
            mean, lo, hi, p = _bootstrap(cand_stat, base_stat, n, conf_order, conf_groups, seed, hib)
        block_gain = []
        for b in blocks:
            try:
                g = (cand_stat(b) - base_stat(b)) * (1 if hib else -1)
            except Exception:
                g = float("nan")
            block_gain.append(g)
        positive = sum(1 for g in block_gain if g is not None and math.isfinite(g) and g > 0)
        rows.append({
            "hash": cand.hash, "expression": cand.text, "tree": cand.node.to_dict(), "family": cand.family,
            "complexity": cand.info.complexity, "lookback": cand.info.lookback, "screen_score": cand.score,
            "search_gain": s.gain, "search_interval": [s.lo, s.hi] if s.lo is not None else None,
            "gain": mean, "interval": [lo, hi], "p": p, "verdict": rope_verdict(lo, hi, rope) if math.isfinite(lo)
            and math.isfinite(hi) else "undetermined", "blocks_positive": f"{positive}/{len(block_gain)}",
            "stable": positive >= math.ceil(STABLE_FRACTION * len(block_gain)), "rope": rope,
            "method": "per-row loss differences" if decomposable else "paired bootstrap",
        })
    adj = holm([r["p"] for r in rows])
    for r, q in zip(rows, adj):
        r["p_holm"] = q
        r["confirmed"] = bool(r["verdict"] == "better" and q is not None and q < ALPHA and r["stable"])
        if r["confirmed"]:
            r["reason"] = "confirmed"
        elif r["verdict"] != "better":
            r["reason"] = f"gain not clearly above the practical threshold ({r['verdict']})"
        elif q is None or q >= ALPHA:
            r["reason"] = "not significant after Holm correction across finalists"
        else:
            r["reason"] = (f"unstable: gain positive in only {r['blocks_positive']} confirmation blocks "
                           "(regime-specific or fragile)")
    rows.sort(key=lambda r: (not r["confirmed"], -(r["gain"] if r["gain"] is not None else -math.inf),
                             r["complexity"]))
    # overlap among confirmed: group expressions carrying the same information (|cos| >= OVERLAP_COS of
    # residualised values); each group is represented by its *simplest* member whose gain is within the
    # ROPE of the group's best (simplest-equivalent rule); the others are marked as overlapping it
    for r in rows:
        r["overlaps"] = None
    conf = [r for r in rows if r["confirmed"]]
    if residual_fp is not None and conf:
        fps = {r["hash"]: residual_fp(r["hash"]) for r in conf}
        unassigned = list(conf)                                  # best gain first
        while unassigned:
            lead = unassigned[0]
            group = [r for r in unassigned if abs(float(fps[r["hash"]] @ fps[lead["hash"]])) >= OVERLAP_COS]
            best = max(r["gain"] for r in group)
            eligible = [r for r in group if r["gain"] >= best - r["rope"]]
            rep = min(eligible, key=lambda r: (r["complexity"], -r["gain"], r["hash"]))
            for r in group:
                if r is not rep:
                    r["overlaps"] = rep["hash"]
                    r["reason"] = "same information as a simpler (or equally good) confirmed expression"
            unassigned = [r for r in unassigned if r not in group]
    # conditional re-check: every further representative must improve the model that already includes the
    # stronger accepted expressions, on the same sealed rows -- otherwise it adds nothing beyond them
    by_hash = {s.cand.hash: s.cand for s in finalists}
    reps = sorted([r for r in rows if r["confirmed"] and r["overlaps"] is None], key=lambda r: -r["gain"])
    accepted = reps[:1]
    for r in reps[1:]:
        base_set = [by_hash[a["hash"]] for a in accepted]
        mean, lo, hi, p = _conditional(table, types, y, search_idx, conf_idx, base_set, by_hash[r["hash"]], values,
                                       family, config, task, n_classes, metric, seed, drop, conf_order, conf_groups,
                                       hib)
        verdict = rope_verdict(lo, hi, rope) if math.isfinite(lo) and math.isfinite(hi) else "undetermined"
        r["conditional"] = {"given": [a["hash"] for a in accepted], "gain": mean, "interval": [lo, hi], "p": p,
                            "verdict": verdict}
        if verdict == "better" and p < ALPHA:
            accepted.append(r)
        else:
            r["overlaps"] = accepted[0]["hash"]
            r["redundant_given"] = [a["hash"] for a in accepted]
            r["reason"] = "adds nothing beyond the stronger confirmed expression(s)"
    rows.sort(key=lambda r: (not r["confirmed"], r["overlaps"] is not None,
                             -(r["gain"] if r["gain"] is not None else -math.inf), r["complexity"]))
    return rows


def _with(table: Table, types: Dict[str, ColumnType], cands, values) -> Tuple[Table, Dict[str, ColumnType]]:
    cols = dict(table.columns)
    atypes = dict(types)
    for c in cands:
        name = f"fx__expr_{c.hash}"
        cols[name] = values(c)
        atypes[name] = ColumnType(name=name, type="numeric_continuous", confidence="high", declared=True)
    return Table(columns=cols, target=table.target), atypes


def _conditional(table, types, y, search_idx, conf_idx, base_set, cand, values, family, config, task, k, metric,
                 seed, drop, conf_order, conf_groups, hib) -> Tuple[float, float, float, float]:
    """Gain of adding ``cand`` to a model that already has ``base_set``, on the confirmation rows."""
    yc = y[conf_idx]
    tb, tyb = _with(table, types, base_set, values)
    ta, tya = _with(table, types, list(base_set) + [cand], values)
    tag = "+".join(c.hash for c in base_set)
    eb, Xb = _fit_predict(tb, tyb, y, search_idx, conf_idx, family, config, task, k, seed, drop, "cond_" + tag)
    ea, Xa = _fit_predict(ta, tya, y, search_idx, conf_idx, family, config, task, k, seed, drop,
                          "cond_" + tag + "+" + cand.hash)
    if metric in ROW_LOSS_METRICS:
        lb = per_row_losses(metric, eb, Xb, yc, task, k)
        d = lb - per_row_losses(metric, ea, Xa, yc, task, k)
        mean, lo, hi, p = _interval_decomposable(d, conf_order, conf_groups)
        if metric == "rmse":
            scale = 2.0 * math.sqrt(max(float(np.mean(lb)), 1e-300))
            mean, lo, hi = mean / scale, lo / scale, hi / scale
        return mean, lo, hi, p
    sa, _ = _metric(metric, task, k, yc, ea, Xa)
    sb, _ = _metric(metric, task, k, yc, eb, Xb)
    return _bootstrap(sa, sb, len(conf_idx), conf_order, conf_groups, seed, hib)
