"""
Successive halving of screened candidates on the search partition.

  rung 0  screening scores (no refit) -> keep ``widths[0]``
  rung 1  paired refits of the probe with vs without the candidate on a *few*
          folds (time-ordered data: blocks spread over the series, not just
          the first) -> keep ``widths[1]``
  rung 2  paired refits on all search folds -> finalists (positive mean gain)

Every rung keeps a per-family quota (``family_of``: root operator class,
temporal or not) so one kind of transformation cannot crowd out the rest, and
no candidate is eliminated on refits before ``MIN_FOLDS`` folds. Promotion on
refit rungs uses the mean paired gain *and* its uncertainty (lower bound of
the paired interval), with ties broken towards the simpler expression.

Everything here runs on the search partition only. Nothing in this module
sees the confirmation rows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace as dc_replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data import Table
from ..evaluate import evaluate_family
from ..families.base import Family
from ..types import ColumnType
from .search import Candidate

MIN_FOLDS = 2


@dataclass
class Rung:
    name: str
    entered: int
    kept: int
    folds: int
    seconds: float = 0.0
    kept_hashes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"rung": self.name, "entered": self.entered, "kept": self.kept, "folds": self.folds,
                "seconds": round(self.seconds, 3)}


@dataclass
class Scored:
    cand: Candidate
    gain: Optional[float] = None
    lo: Optional[float] = None
    hi: Optional[float] = None
    folds: int = 0
    deltas: List[float] = field(default_factory=list)


def quota_select(items: List[Any], k: int, family, key) -> List[Any]:
    """Best ``k`` by ``key`` (ascending = better), with every family guaranteed a share when it has members."""
    if len(items) <= k:
        return sorted(items, key=key)
    fams: Dict[str, List[Any]] = {}
    for it in sorted(items, key=key):
        fams.setdefault(family(it), []).append(it)
    per = max(1, k // (2 * max(1, len(fams))))                # half of the slots are shared out by family
    chosen, taken = [], set()
    for members in fams.values():
        for it in members[:per]:
            chosen.append(it)
            taken.add(id(it))
    for it in sorted(items, key=key):
        if len(chosen) >= k:
            break
        if id(it) not in taken:
            chosen.append(it)
            taken.add(id(it))
    return sorted(chosen, key=key)[:k] if len(chosen) > k else sorted(chosen, key=key)


def _spread(folds: Sequence, k: int) -> List:
    """``k`` folds spread evenly over the list (for forward chaining: early, middle and late blocks)."""
    if len(folds) <= k:
        return list(folds)
    idx = np.unique(np.round(np.linspace(0, len(folds) - 1, k)).astype(int))
    return [folds[i] for i in idx]


def _paired(a_scores, b_scores, hib: bool, n_tr: float, n_te: float) -> Tuple[float, float, float, List[float]]:
    from ...stats.intervals import corrected_resampled_t
    d = [((x - y) if hib else (y - x)) for x, y in zip(a_scores, b_scores) if x is not None and y is not None]
    if not d:
        return -math.inf, -math.inf, -math.inf, []
    if len(d) == 1:
        return d[0], -math.inf, math.inf, d
    iv = corrected_resampled_t(d, n_tr, n_te)
    return iv.mean, iv.lo, iv.hi, d


class Halving:
    def __init__(self, table: Table, types: Dict[str, ColumnType], y: np.ndarray, folds: Sequence, family: Family,
                 config: Dict, *, task: str, n_classes: int, metric: str, seed: int, values,
                 drop: Sequence[str] = (), ledger=None, rope: float = 0.0):
        """``values(candidate) -> np.ndarray`` gives a candidate's values on ``table``'s rows."""
        from ...stats.metrics import get_metric
        self.table, self.types, self.y, self.folds = table, types, y, list(folds)
        self.family, self.config = family, config
        self.task, self.k, self.metric, self.seed = task, n_classes, metric, seed
        self.values, self.drop, self.ledger = values, tuple(drop), ledger
        self.rope = float(rope)                    # differences smaller than this are ties: simpler wins
        self.hib = get_metric(metric).higher_is_better
        self._base: Dict[str, Optional[float]] = {}
        self.rungs: List[Rung] = []

    def _eval(self, cand: Optional[Candidate], folds) -> Dict[str, Optional[float]]:
        if cand is None:
            missing = [f for f in folds if f[0] not in self._base]
            if missing:
                r = evaluate_family(self.table, self.types, self.y, missing, self.family, self.config,
                                    task=self.task, n_classes=self.k, metric=self.metric, seed=self.seed,
                                    stage="trial", drop=self.drop, budget=self.ledger)
                self._base.update(dict(zip(r.fold_ids, r.scores)))
            return {f[0]: self._base.get(f[0]) for f in folds}
        name = f"fx__expr_{cand.hash}"
        cols = dict(self.table.columns)
        cols[name] = self.values(cand)
        aug = Table(columns=cols, target=self.table.target)
        types = dict(self.types)
        types[name] = ColumnType(name=name, type="numeric_continuous", confidence="high", declared=True)
        r = evaluate_family(aug, types, self.y, folds, self.family, self.config, task=self.task,
                            n_classes=self.k, metric=self.metric, seed=self.seed, stage="trial", drop=self.drop,
                            budget=self.ledger)
        return dict(zip(r.fold_ids, r.scores))

    def _refit_rung(self, name: str, items: List[Scored], n_folds: int, keep: int) -> List[Scored]:
        import time
        t0 = time.perf_counter()
        folds = _spread(self.folds, max(n_folds, MIN_FOLDS))
        base = self._eval(None, folds)
        n_tr = float(np.mean([len(f[1]) for f in folds]))
        n_te = float(np.mean([len(f[2]) for f in folds]))
        out = []
        for it in items:
            if self.ledger is not None and self.ledger.exhausted():
                self.ledger.record_cut("expressions", name, "budget exhausted during refits")
                break
            sc = self._eval(it.cand, folds)
            ids = [f[0] for f in folds]
            g, lo, hi, d = _paired([sc[i] for i in ids], [base[i] for i in ids], self.hib, n_tr, n_te)
            out.append(dc_replace(it, gain=g, lo=lo, hi=hi, folds=len(d), deltas=d))
        # promotion: lower bound when it is finite, otherwise the mean; simpler wins ties
        def key(s: Scored):
            primary = s.lo if s.lo is not None and math.isfinite(s.lo) else (s.gain if s.gain is not None else -math.inf)
            if self.rope > 0 and math.isfinite(primary):
                primary = math.floor(primary / self.rope)            # within one ROPE = a tie
            return (-primary, s.cand.info.complexity, s.cand.hash)
        kept = quota_select(out, keep, lambda s: s.cand.family, key)
        self.rungs.append(Rung(name, len(items), len(kept), len(folds), time.perf_counter() - t0,
                               [s.cand.hash for s in kept]))
        return kept

    def run(self, ranked: List[Candidate], widths: Tuple[int, int, int] = (50, 12, 5),
            rung1_folds: int = 2, pool: Optional[Sequence[Candidate]] = None,
            overlap_cos: float = 0.8) -> List[Scored]:
        # rung 0: screening only
        r0 = quota_select(ranked, widths[0], lambda c: c.family,
                          lambda c: (-round(c.score, 3), c.info.complexity, c.hash))
        self.rungs.append(Rung("screening", len(ranked), len(r0), 0, 0.0, [c.hash for c in r0]))
        items = [Scored(c) for c in r0]
        items = self._refit_rung("partial refit", items, rung1_folds, widths[1])
        if pool:
            # simplest-equivalent: each survivor brings the simplest pool member carrying the same information
            # (|cos| of residualised values >= overlap_cos), so a simpler form is judged on all folds
            # instead of having been lost to noise in an earlier, cheaper rung
            P = np.array([c.fp for c in pool])
            have = {s.cand.hash for s in items}
            extra = []
            for s in list(items):
                sims = np.abs(P @ s.cand.fp)
                group = [pool[j] for j in np.flatnonzero(sims >= overlap_cos)]
                simplest = min(group, key=lambda c: (c.info.complexity, -c.score, c.hash)) if group else None
                if simplest is not None and simplest.hash not in have:
                    have.add(simplest.hash)
                    extra.append(Scored(simplest))
            items = items + extra
        items = self._refit_rung("full refit", items, len(self.folds), widths[2])
        return [s for s in items if s.gain is not None and s.gain > 0]

    def summary(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.rungs]
