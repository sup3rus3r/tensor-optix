"""
Cheap candidate screening on out-of-fold residuals.

The probe model is fitted K times on the *search partition* only; each row's
residual comes from the fold in which it was held out, so no row is scored by
a model that trained on it. A candidate expression is scored by how much of
that residual it can still explain:

  * Spearman |rho| between the candidate and the residual (rank-based: robust
    to a few extreme rows, catches monotone signal);
  * the correlation ratio eta (sqrt of the between-bin share of residual
    variance over quantile bins of the candidate), bias-corrected for the
    number of bins -- catches U-shapes and thresholds correlation misses.

Before scoring, the candidate is *residualised on the existing features*
(``Projector``: least squares on the standardised raw numeric features plus
an intercept, fitted on the search partition). This is the added-variable
idea: what is left of the candidate is exactly the information the features
do not already carry, so an expression is not rewarded (or penalised) for a
component the model has already absorbed -- e.g. the slope of ``x1`` inside
``log1p(x0) * x1``.

Score = max(|rho|, eta_adj) of the residualised candidate. Scores *rank* candidates; they are never used as
significance tests (residuals of time-ordered data are autocorrelated, so
naive p-values would be wrong) -- promotion and acceptance happen later on
paired refits and the sealed confirmation partition.

Residuals per task: regression y - yhat; count Pearson (y - mu) / sqrt(mu);
binary y - p; multiclass one column per class (y_k - p_k), the score taking
the maximum over classes.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ...rng import int_seed_for
from ..data import Table
from ..families.base import CLASSIFICATION, Family
from ..preprocess import ColumnPipeline
from ..types import ColumnType

N_BINS = 10


def oof_residuals(table: Table, types: Dict[str, ColumnType], y: np.ndarray, folds: Sequence, family: Family,
                  config: Dict, *, task: str, n_classes: int, seed: int, drop: Sequence[str] = ()
                  ) -> np.ndarray:
    """(n, m) residual matrix; rows never covered by a test fold stay NaN."""
    from dataclasses import replace
    n = len(y)
    m = n_classes if task == "multiclass" else 1
    R = np.full((n, m), np.nan)
    opts = family.preprocessing
    if drop:
        opts = replace(opts, drop=tuple(sorted(set(opts.drop) | set(drop))))
    for fid, tr, te in folds:
        pipe = ColumnPipeline(types, opts, task=task, n_classes=n_classes,
                              seed=int_seed_for(seed, "expr_screen_pipe", fid))
        Xtr = pipe.fit_transform(table, tr, y[tr])
        est = family.make(config, int_seed_for(seed, "expr_screen_est", fid), task, n_classes)
        est.fit(Xtr, y[tr])
        Xte = pipe.transform(table, te)
        if task in CLASSIFICATION:
            P = np.asarray(est.predict_proba(Xte), dtype=np.float64)
            Y = np.zeros_like(P)
            Y[np.arange(len(te)), y[te].astype(int)] = 1.0
            R[te] = (Y - P)[:, 1:2] if task == "binary" else (Y - P)
        else:
            pred = np.asarray(est.predict(Xte), dtype=np.float64)
            yt = y[te].astype(np.float64)
            if task == "count":
                mu = np.clip(pred, 1e-6, None)
                R[te, 0] = (yt - mu) / np.sqrt(mu)
            else:
                R[te, 0] = yt - pred
    return R


class Projector:
    """Residualise candidates on the raw numeric features (search partition, least squares)."""

    def __init__(self, Z: np.ndarray, ridge: float = 1e-6):
        Z = np.asarray(Z, dtype=np.float64)
        if Z.shape[1]:
            mu = np.nanmean(Z, axis=0)
            Z = np.where(np.isfinite(Z), Z, mu)
            sd = Z.std(axis=0)
            keep = sd > 1e-12
            Z = (Z[:, keep] - Z[:, keep].mean(0)) / sd[keep]
        self.A = np.column_stack([np.ones(len(Z)), Z])
        self.G = np.linalg.inv(self.A.T @ self.A + ridge * np.eye(self.A.shape[1])) @ self.A.T

    def residualise(self, v: np.ndarray) -> np.ndarray:
        ok = np.isfinite(v)
        if ok.sum() < 3:
            return v
        filled = np.where(ok, v, np.nanmean(v))
        out = filled - self.A @ (self.G @ filled)
        return np.where(ok, out, np.nan)


def raw_matrix(table, columns: Sequence[str]) -> np.ndarray:
    from ..feature_gen import _num
    if not columns:
        return np.zeros((table.n_rows, 0))
    return np.column_stack([_num(table.columns[c]) for c in columns])


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(len(a), dtype=np.float64)
    # average ranks of ties
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    if len(vals) < len(a):
        sums = np.bincount(inv, weights=r)
        r = (sums / cnt)[inv]
    return r


def _spearman(x: np.ndarray, r: np.ndarray) -> float:
    a, b = _rank(x), _rank(r)
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def _eta_adj(x: np.ndarray, r: np.ndarray, bins: int = N_BINS) -> float:
    n = len(x)
    rk = _rank(x)
    b = np.minimum((rk * bins / n).astype(np.int64), bins - 1)
    nb = np.bincount(b, minlength=bins)
    used = nb > 0
    k = int(used.sum())
    if k < 2:
        return 0.0
    means = np.bincount(b, weights=r, minlength=bins)[used] / nb[used]
    tot = float(((r - r.mean()) ** 2).sum())
    if tot <= 0:
        return 0.0
    eta2 = float((nb[used] * (means - r.mean()) ** 2).sum()) / tot
    eta2_adj = eta2 - (k - 1) / max(n - 1, 1)             # E[eta^2] under no relationship
    return float(np.sqrt(max(eta2_adj, 0.0)))


def screen(values: np.ndarray, R: np.ndarray, min_rows: int = 30,
           projector: Optional[Projector] = None) -> Tuple[float, Dict[str, float]]:
    """Screening score of one candidate (higher = explains more residual)."""
    if projector is not None:
        values = projector.residualise(values)
    best, parts = 0.0, {"spearman": 0.0, "eta": 0.0}
    for j in range(R.shape[1]):
        r = R[:, j]
        ok = np.isfinite(values) & np.isfinite(r)
        if ok.sum() < min_rows:
            continue
        x, rr = values[ok], r[ok]
        if np.ptp(x) == 0:
            continue
        s, e = abs(_spearman(x, rr)), _eta_adj(x, rr)
        if max(s, e) > best:
            best, parts = max(s, e), {"spearman": s, "eta": e}
    return best, parts


def reference_rows(n: int, seed: int, size: int = 2000) -> np.ndarray:
    """Fixed, seeded rows of the search partition used for numerical fingerprints."""
    rng = np.random.default_rng(int_seed_for(seed, "expr_fingerprint"))
    return np.sort(rng.choice(n, min(n, size), replace=False))


def probe_is_monotone_invariant(family_name: str) -> Optional[bool]:
    """Tree-based probes do not change under monotone transforms of a single feature."""
    return family_name in ("lightgbm", "xgboost", "gbdt", "tree")
