"""
Off-policy evaluation (OPE): the expected reward a target policy would get,
estimated from decisions a different (logging) policy made.

Discrete arms, with w_i = pi(a_i | x_i) / mu(a_i | x_i):

    IPS    mean(w_i r_i)                                      unbiased; high variance
    SNIPS  sum(w_i r_i) / sum(w_i)                            small bias, lower variance
    DM     mean(sum_a pi(a | x_i) q(x_i, a))                  reward model only; biased if q is wrong
    DR     DM + mean(w_i (r_i - q(x_i, a_i)))                 unbiased if either mu or q is right

Continuous actions (Kallus & Zhou 2018): a target action never equals the
logged one exactly, so the weight uses a kernel K_h around the target action,
w_i = mean_j K_h(t_ij - a_i) / mu(a_i | x_i) with t_ij drawn from the target
policy; the estimators then target a smoothed policy (bias O(h^2), variance
O(1 / (n h^k))). Bandwidth: generalised Silverman per action dimension,
1.06 * sd_j * n^(-1/(k+4)), unless given.

Every result carries a bootstrap confidence interval, the effective sample size
of the weights (sum w)^2 / sum w^2, the largest weight, how many weights were
clipped, and notes stating every modelling assumption (estimated propensities,
model-based value, kernel smoothing, clipping bias).

The default reward model q (DM / DR) is cross-fitted: ridge regression per arm
on [x, 1] (discrete) or on degree-2 polynomial features of [x, a]
(continuous), each half of the data predicted by a model fitted on the other.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

import numpy as np

from .agent import LinearArmStats
from .data import LoggedBanditData

METHODS = ("ips", "snips", "dm", "dr")


@dataclass
class OPEResult:
    value: float
    ci_low: float
    ci_high: float
    method: str
    n: int
    std_error: float
    ess: Optional[float] = None
    max_weight: Optional[float] = None
    clipped: int = 0
    bandwidth: Optional[List[float]] = None
    propensities_estimated: bool = False
    notes: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        s = (f"{self.method.upper()}: {self.value:.4f}  "
             f"[{self.ci_low:.4f}, {self.ci_high:.4f}]  n={self.n}")
        if self.ess is not None:
            s += f"  ESS={self.ess:.0f}  max w={self.max_weight:.3g}"
        if self.clipped:
            s += f"  clipped={self.clipped}"
        return s


# ----------------------------------------------------------------------------
# reward models
# ----------------------------------------------------------------------------

def _poly2(Z: np.ndarray) -> np.ndarray:
    n, d = Z.shape
    iu = np.triu_indices(d)
    quad = (Z[:, :, None] * Z[:, None, :])[:, iu[0], iu[1]]
    return np.hstack([Z, quad, np.ones((n, 1))])


def _cross_fit_discrete_q(data: LoggedBanditData, lam: float, seed: int) -> np.ndarray:
    """[n, K] cross-fitted per-arm ridge predictions on [x, 1]."""
    X = np.hstack([data.contexts, np.ones((data.n, 1))])
    folds = np.random.default_rng(seed).permutation(data.n) % 2
    q = np.zeros((data.n, data.n_actions))
    for f in (0, 1):
        tr, te = folds != f, folds == f
        st = LinearArmStats(data.n_actions, X.shape[1], lam=lam)
        st.update(X[tr], data.actions[tr], data.rewards[tr])
        q[te] = st.mean_scores(X[te])
    return q


class _Poly2Ridge:
    def __init__(self, X, A, R, lam):
        F = _poly2(np.hstack([X, A]))
        self.mu, self.sd = F[:, :-1].mean(0), F[:, :-1].std(0) + 1e-12
        F = self._std(F)
        self.w = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ R)

    def _std(self, F):
        F = F.copy()
        F[:, :-1] = (F[:, :-1] - self.mu) / self.sd
        return F

    def __call__(self, X, A):
        return self._std(_poly2(np.hstack([X, A]))) @ self.w


def _cross_fit_continuous_q(data: LoggedBanditData, lam: float, seed: int):
    """Returns (q at the logged actions [n], function q(i_rows, A) for target actions)."""
    folds = np.random.default_rng(seed).permutation(data.n) % 2
    models = {}
    q_logged = np.zeros(data.n)
    for f in (0, 1):
        tr, te = folds != f, folds == f
        models[f] = _Poly2Ridge(data.contexts[tr], data.actions[tr], data.rewards[tr], lam)
        q_logged[te] = models[f](data.contexts[te], data.actions[te])

    def q_at(rows: np.ndarray, A: np.ndarray) -> np.ndarray:
        out = np.zeros(len(rows))
        for f in (0, 1):
            m = folds[rows] == f
            if m.any():
                out[m] = models[f](data.contexts[rows[m]], A[m])
        return out

    return q_logged, q_at


# ----------------------------------------------------------------------------
# target policy
# ----------------------------------------------------------------------------

def _target_probs(policy, data: LoggedBanditData, greedy: bool, n_policy_samples: int) -> np.ndarray:
    X = data.contexts
    if hasattr(policy, "action_probs"):
        try:
            P = policy.action_probs(X, greedy=greedy, n_samples=n_policy_samples)
        except TypeError:
            P = policy.action_probs(X, greedy=greedy)
    elif callable(policy):
        P = np.asarray(policy(X))
    else:
        raise TypeError("policy must have action_probs(X) or be a callable X -> [n, K] probabilities or [n] arms")
    P = np.asarray(P, dtype=np.float64)
    if P.ndim == 1:                                              # deterministic arms
        a = P.astype(np.int64)
        if np.any(a < 0) or np.any(a >= data.n_actions):
            raise ValueError("policy returned an arm outside [0, n_actions)")
        P = np.zeros((data.n, data.n_actions))
        P[np.arange(data.n), a] = 1.0
    if P.shape != (data.n, data.n_actions):
        raise ValueError(f"policy probabilities have shape {P.shape}, expected {(data.n, data.n_actions)}")
    if np.any(P < -1e-12) or not np.allclose(P.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("policy probabilities must be non-negative and sum to 1 per context")
    return np.clip(P, 0.0, None)


def _target_actions(policy, data: LoggedBanditData, greedy: bool, n_policy_samples: int) -> np.ndarray:
    X = data.contexts
    if hasattr(policy, "policy_sample"):
        T = policy.policy_sample(X, n_samples=1 if greedy else n_policy_samples, greedy=greedy)
    elif callable(policy):
        T = np.asarray(policy(X), dtype=np.float64)
    else:
        raise TypeError("policy must have policy_sample(X, n_samples, greedy) or be a callable X -> [n, k] actions")
    T = np.asarray(T, dtype=np.float64)
    if T.ndim == 2:
        T = T[:, None, :]
    if T.ndim != 3 or T.shape[0] != data.n or T.shape[2] != data.action_dim:
        raise ValueError(f"policy actions have shape {T.shape}, expected (n, m, {data.action_dim})")
    return T


# ----------------------------------------------------------------------------
# estimation
# ----------------------------------------------------------------------------

def _bootstrap(stat: Callable[[np.ndarray], float], n: int, n_boot: int, alpha: float, seed: int):
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(int(n_boot))])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), float(vals.std(ddof=1)) if vals.size > 1 else float("nan")


def estimate(policy: Any, data: LoggedBanditData, method: str = "dr", *, reward_model: Any = None,
             greedy: bool = True, n_policy_samples: int = 200, clip: Optional[float] = None,
             bandwidth=None, ridge: float = 1.0, n_boot: int = 1000, alpha: float = 0.05,
             seed: int = 0) -> OPEResult:
    """
    Off-policy value of `policy` on `data`.

    policy:         a bandit agent (its greedy policy by default; greedy=False evaluates its
                    exploring / Thompson policy), or a callable X -> [n, K] arm probabilities /
                    [n] arms (discrete) or X -> [n, k] actions (continuous).
    method:         "ips", "snips", "dm" or "dr" (default: doubly robust).
    reward_model:   for DM / DR. Discrete: callable X -> [n, K] or an object with
                    predict_rewards(X). Continuous: callable (X, A) -> [n] or an object with
                    predict_rewards(X, A). Default: cross-fitted ridge (see module docstring).
                    A reward model fitted on the same data the policy was trained on is
                    optimistic; prefer the default or one fitted on other data.
    clip:           cap on importance weights (reduces variance, adds bias; reported).
    bandwidth:      continuous only: kernel bandwidth per action dimension (scalar or [k]).
    """
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if clip is not None and clip <= 0:
        raise ValueError("clip must be > 0")
    notes: List[str] = list(data.notes)
    weighted = method in ("ips", "snips", "dr")
    if weighted and data.propensities is None:
        raise ValueError(
            f"{method.upper()} needs the logging policy's propensities (probability or density of each "
            "logged action). Log them at decision time, use method='dm' (model-based, unverifiable), or "
            "call estimate_propensities(data) (estimated; flagged in the result).")
    if data.propensities_estimated:
        notes.append("propensities are estimated from the logs, not recorded: the estimate is only as "
                     "good as the logging-policy model")
    if method == "dm":
        notes.append("DM is model-based: its value is only as right as the reward model, and the "
                     "interval reflects sampling noise, not model error")
    n, R = data.n, data.rewards
    mu = data.propensities
    h_used = None

    if data.discrete:
        P = _target_probs(policy, data, greedy, n_policy_samples)
        if not greedy and hasattr(policy, "action_probs"):
            notes.append(f"stochastic policy probabilities estimated from {n_policy_samples} posterior draws")
        w = P[np.arange(n), data.actions] / mu if weighted else None
        q_all = None
        if method in ("dm", "dr"):
            if reward_model is None:
                q_all = _cross_fit_discrete_q(data, ridge, seed)
                notes.append("reward model: cross-fitted per-arm ridge on [x, 1]")
            elif hasattr(reward_model, "predict_rewards"):
                q_all = np.asarray(reward_model.predict_rewards(data.contexts), dtype=np.float64)
            else:
                q_all = np.asarray(reward_model(data.contexts), dtype=np.float64)
            if q_all.shape != (n, data.n_actions):
                raise ValueError(f"reward model returned shape {q_all.shape}, expected {(n, data.n_actions)}")
            dm_i = np.sum(P * q_all, axis=1)
            q_logged = q_all[np.arange(n), data.actions]
    else:
        T = _target_actions(policy, data, greedy, n_policy_samples)
        k, m = data.action_dim, T.shape[1]
        if not greedy:
            notes.append(f"stochastic policy represented by {m} draws per context")
        if bandwidth is None:
            sd = data.actions.std(axis=0, ddof=1) if n > 1 else np.ones(k)
            sd = np.where(sd > 0, sd, 1.0)
            h = 1.06 * sd * n ** (-1.0 / (k + 4))
        else:
            h = np.broadcast_to(np.asarray(bandwidth, dtype=np.float64), (k,)).copy()
            if np.any(h <= 0):
                raise ValueError("bandwidth must be > 0")
        h_used = [float(v) for v in h]
        if weighted:
            u = (T - data.actions[:, None, :]) / h                    # [n, m, k]
            kern = np.exp(-0.5 * np.sum(u * u, axis=2)) / ((2 * np.pi) ** (k / 2) * np.prod(h))
            w = kern.mean(axis=1) / mu
            notes.append(f"kernel-smoothed weights (Gaussian, bandwidth {np.round(h, 4).tolist()}): the "
                         "estimate targets the policy smoothed by the kernel (bias grows with bandwidth, "
                         "variance as it shrinks)")
        if method in ("dm", "dr"):
            if reward_model is None:
                q_logged, q_at = _cross_fit_continuous_q(data, ridge, seed)
                notes.append("reward model: cross-fitted ridge on degree-2 features of [x, a]")
            else:
                fn = reward_model.predict_rewards if hasattr(reward_model, "predict_rewards") else reward_model
                q_logged = np.asarray(fn(data.contexts, data.actions), dtype=np.float64).reshape(-1)
                q_at = lambda rows, A: np.asarray(fn(data.contexts[rows], A), dtype=np.float64).reshape(-1)
            rows = np.arange(n)
            dm_i = np.mean([q_at(rows, T[:, j, :]) for j in range(m)], axis=0)

    clipped = 0
    if weighted:
        if clip is not None:
            clipped = int(np.sum(w > clip))
            w = np.minimum(w, clip)
            if clipped:
                notes.append(f"{clipped} weights clipped at {clip}: lower variance, biased toward the "
                             "logging policy's value")

    if method == "ips":
        c = w * R
        stat = lambda idx: float(np.mean(c[idx]))
    elif method == "snips":
        stat = lambda idx: (float(np.sum(w[idx] * R[idx]) / np.sum(w[idx])) if np.sum(w[idx]) > 0 else float("nan"))
    elif method == "dm":
        c = dm_i
        stat = lambda idx: float(np.mean(c[idx]))
    else:
        c = dm_i + w * (R - q_logged)
        stat = lambda idx: float(np.mean(c[idx]))

    value = stat(np.arange(n))
    if not np.isfinite(value):
        notes.append("no logged action has positive weight under the target policy: the value is not identified")
    lo, hi, se = _bootstrap(stat, n, n_boot, alpha, seed + 1)
    ess = max_w = None
    if weighted:
        sw, sw2 = float(np.sum(w)), float(np.sum(w * w))
        ess = (sw * sw / sw2) if sw2 > 0 else 0.0
        max_w = float(np.max(w))
        if ess < 0.1 * n:
            notes.append(f"effective sample size {ess:.0f} of {n}: the target policy rarely takes the "
                         "logged actions; the estimate rests on few decisions")
    return OPEResult(value=value, ci_low=lo, ci_high=hi, method=method, n=n, std_error=se, ess=ess,
                     max_weight=max_w, clipped=clipped, bandwidth=h_used,
                     propensities_estimated=bool(data.propensities_estimated), notes=notes)


# ----------------------------------------------------------------------------
# logging-policy model (for logs without propensities)
# ----------------------------------------------------------------------------

def _fit_softmax(X: np.ndarray, y: np.ndarray, K: int, l2: float, max_iter: int = 50) -> np.ndarray:
    """L2-regularised multinomial logistic regression by Newton's method with
    step halving. Returns W [d, K]."""
    n, d = X.shape
    W = np.zeros((d, K))
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1.0

    def loss(Wf):
        S = X @ Wf
        S -= S.max(axis=1, keepdims=True)
        return float(-np.sum(Y * (S - np.log(np.exp(S).sum(axis=1, keepdims=True)))) / n + 0.5 * l2 * np.sum(Wf ** 2))

    cur = loss(W)
    for _ in range(max_iter):
        S = X @ W
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (X.T @ (P - Y)) / n + l2 * W                                  # [d, K]
        H = np.zeros((d * K, d * K))
        for a in range(K):
            for b in range(a, K):
                coef = P[:, a] * ((a == b) - P[:, b])
                blk = (X * coef[:, None]).T @ X / n
                H[a * d:(a + 1) * d, b * d:(b + 1) * d] = blk
                H[b * d:(b + 1) * d, a * d:(a + 1) * d] = blk.T
        H += l2 * np.eye(d * K)
        step = np.linalg.solve(H, G.T.reshape(-1)).reshape(K, d).T
        t, new = 1.0, None
        while t > 1e-8:
            trial = loss(W - t * step)
            if trial <= cur:
                new = trial
                break
            t *= 0.5
        if new is None:                     # no descent along the Newton direction: converged
            break
        W -= t * step
        converged = abs(cur - new) < 1e-10
        cur = new
        if converged:
            break
    return W


def estimate_propensities(data: LoggedBanditData, l2: float = 1e-3, seed: int = 0) -> LoggedBanditData:
    """
    A copy of `data` with propensities from a cross-fitted model of the logging
    policy, flagged propensities_estimated=True. Discrete: multinomial logistic
    regression on [x, 1]. Continuous: a ~ N(W x + c, Sigma) (least squares).
    Use only when the logs lack propensities: a misspecified model biases every
    weighted estimate.
    """
    folds = np.random.default_rng(seed).permutation(data.n) % 2
    X1 = np.hstack([data.contexts, np.ones((data.n, 1))])
    P = np.zeros(data.n)
    for f in (0, 1):
        tr, te = folds != f, folds == f
        if data.discrete:
            W = _fit_softmax(X1[tr], data.actions[tr], data.n_actions, l2)
            S = X1[te] @ W
            S -= S.max(axis=1, keepdims=True)
            Pr = np.exp(S)
            Pr /= Pr.sum(axis=1, keepdims=True)
            P[te] = Pr[np.arange(int(te.sum())), data.actions[te]]
        else:
            B, *_ = np.linalg.lstsq(X1[tr], data.actions[tr], rcond=None)
            resid = data.actions[tr] - X1[tr] @ B
            k = data.action_dim
            Sigma = np.atleast_2d(np.cov(resid, rowvar=False)) + 1e-9 * np.eye(k)
            diff = data.actions[te] - X1[te] @ B
            Si = np.linalg.inv(Sigma)
            quad = np.einsum("ni,ij,nj->n", diff, Si, diff)
            P[te] = np.exp(-0.5 * quad) / np.sqrt((2 * np.pi) ** k * np.linalg.det(Sigma))
    P = np.maximum(P, 1e-12)
    out = data.subset(np.arange(data.n))
    out.propensities = P
    out.propensities_estimated = True
    out.notes.append("propensities estimated (cross-fitted " +
                     ("multinomial logistic" if data.discrete else "linear Gaussian") + " logging-policy model)")
    return out
