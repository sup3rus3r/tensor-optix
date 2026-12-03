"""
Shared machinery for contextual-bandit agents.

ContextualBanditAgent adapts a bandit learner to tensor-optix's BaseAgent: the
loop hands it EpisodeData windows from one-step episodes, and every step is one
decision (context, action, reward). Bandit agents add:

    act_greedy(x)                exploitation-only action (deployment, evaluation)
    fit_logged(data)             learn from LoggedBanditData
    predict_rewards(X)           [n, K] expected reward per arm (discrete)
    action_probs(X, greedy)      [n, K] probability of each arm (discrete)
    policy_sample(X, m, greedy)  [n, m, k] actions drawn from the policy (continuous)

LinearArmStats holds per-arm Bayesian linear regression statistics shared by
LinUCB, linear Thompson sampling and NeuralLinear.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional

import numpy as np

from tensor_optix.core.base_agent import BaseAgent
from tensor_optix.core.types import EpisodeData, HyperparamSet

logger = logging.getLogger(__name__)

STATE_FILE = "bandit_state.npz"
META_FILE = "bandit_meta.json"


class LinearArmStats:
    """
    Per-arm Bayesian linear regression r = theta_k . z + eps with a ridge
    (Gaussian) prior of precision `lam`:

        A_k = lam I + sum z z^T,   b_k = sum r z,   theta_hat_k = A_k^{-1} b_k

    For Thompson sampling the noise variance is unknown with an
    inverse-gamma(a0, b0) prior (Normal-inverse-gamma posterior):

        a_k = a0 + n_k / 2
        b_k' = b0 + (sum r^2 - theta_hat_k^T A_k theta_hat_k) / 2
        sigma^2 ~ IG(a_k, b_k'),   theta ~ N(theta_hat_k, sigma^2 A_k^{-1})

    Statistics are additive, so a window of decisions is applied at once and
    the inverses recomputed exactly (Cholesky) for the arms that changed.
    """

    def __init__(self, n_arms: int, dim: int, lam: float = 1.0):
        self.n_arms, self.dim = int(n_arms), int(dim)
        self.lam = float(lam)
        self.S = np.zeros((self.n_arms, self.dim, self.dim))
        self.b = np.zeros((self.n_arms, self.dim))
        self.yy = np.zeros(self.n_arms)
        self.n = np.zeros(self.n_arms, dtype=np.int64)
        self._refresh(range(self.n_arms))

    def _refresh(self, arms) -> None:
        if not hasattr(self, "A_inv"):
            self.A_inv = np.zeros((self.n_arms, self.dim, self.dim))
            self.theta = np.zeros((self.n_arms, self.dim))
            self.chol_inv = np.zeros((self.n_arms, self.dim, self.dim))
        eye = np.eye(self.dim)
        for k in arms:
            A = self.lam * eye + self.S[k]
            L = np.linalg.cholesky(A)
            L_inv = np.linalg.solve(L, eye)
            A_inv = L_inv.T @ L_inv
            self.A_inv[k] = 0.5 * (A_inv + A_inv.T)
            self.theta[k] = self.A_inv[k] @ self.b[k]
            self.chol_inv[k] = np.linalg.cholesky(self.A_inv[k])

    def update(self, Z: np.ndarray, arms: np.ndarray, r: np.ndarray) -> None:
        Z = np.asarray(Z, dtype=np.float64)
        arms = np.asarray(arms, dtype=np.int64).reshape(-1)
        r = np.asarray(r, dtype=np.float64).reshape(-1)
        touched = np.unique(arms)
        for k in touched:
            m = arms == k
            Zk, rk = Z[m], r[m]
            self.S[k] += Zk.T @ Zk
            self.b[k] += Zk.T @ rk
            self.yy[k] += float(rk @ rk)
            self.n[k] += int(m.sum())
        self._refresh(touched)

    def reset_counts(self) -> None:
        self.S[:] = 0.0
        self.b[:] = 0.0
        self.yy[:] = 0.0
        self.n[:] = 0
        self._refresh(range(self.n_arms))

    def set_lambda(self, lam: float) -> None:
        lam = float(lam)
        if lam <= 0:
            raise ValueError("lambda must be > 0")
        if lam != self.lam:
            self.lam = lam
            self._refresh(range(self.n_arms))

    def mean_scores(self, Z: np.ndarray) -> np.ndarray:
        """[n, K] posterior-mean rewards."""
        return np.asarray(Z, dtype=np.float64) @ self.theta.T

    def ucb_width(self, Z: np.ndarray) -> np.ndarray:
        """[n, K] sqrt(z^T A_k^{-1} z)."""
        Z = np.asarray(Z, dtype=np.float64)
        q = np.einsum("nd,kde,ne->nk", Z, self.A_inv, Z)
        return np.sqrt(np.maximum(q, 0.0))

    def noise_posterior(self, a0: float, b0: float):
        a = a0 + 0.5 * self.n.astype(np.float64)
        fit = np.einsum("kd,kde,ke->k", self.theta, self.lam * np.eye(self.dim)[None] + self.S, self.theta)
        b = b0 + 0.5 * np.maximum(self.yy - fit, 0.0)
        return a, b

    def sample_thetas(self, rng: np.random.Generator, n_samples: int, a0: float, b0: float,
                      v: float) -> np.ndarray:
        """[n_samples, K, d] draws from the Normal-inverse-gamma posterior;
        `v` scales the spread (1 = the posterior itself)."""
        a, b = self.noise_posterior(a0, b0)
        sigma2 = b[None, :] / rng.gamma(shape=a[None, :], scale=1.0, size=(n_samples, self.n_arms))
        eps = rng.standard_normal((n_samples, self.n_arms, self.dim))
        dev = np.einsum("kde,ske->skd", self.chol_inv, eps)
        return self.theta[None] + (v * np.sqrt(sigma2))[..., None] * dev

    def state(self) -> Dict[str, np.ndarray]:
        return {"S": self.S, "b": self.b, "yy": self.yy, "n": self.n, "lam": np.array(self.lam)}

    def load_state(self, st: Dict[str, np.ndarray]) -> None:
        if st["S"].shape != self.S.shape:
            raise ValueError(f"saved statistics have shape {st['S'].shape}, agent expects {self.S.shape}")
        self.S, self.b = st["S"].astype(np.float64), st["b"].astype(np.float64)
        self.yy, self.n = st["yy"].astype(np.float64), st["n"].astype(np.int64)
        self.lam = float(st["lam"])
        self._refresh(range(self.n_arms))


class ContextualBanditAgent(BaseAgent):
    """
    Base for contextual-bandit agents. Subclasses implement _observe, act,
    act_greedy and the policy queries; this class provides the EpisodeData
    and logged-data plumbing, hyperparameters, persistence and the RNG.
    """

    discrete: bool = True
    default_param_bounds: Dict[str, tuple] = {}
    default_log_params: list = []
    # A bandit's sufficient statistics come from all past decisions and are
    # never "wrong" data: like an off-policy replay buffer, no rollback.
    _warned_mdp = False

    def __init__(self, context_dim: int, hyperparams: Dict[str, float], seed: Optional[int] = None):
        self.context_dim = int(context_dim)
        if seed is None:
            # Follow numpy's global seed (np.random.seed), as torch agents follow torch's.
            seed = int(np.random.randint(0, 2 ** 31 - 1))
        self._rng = np.random.default_rng(seed)
        self._hyperparams = HyperparamSet(params=dict(hyperparams), episode_id=0)
        self.decisions = 0

    # -- BaseAgent ------------------------------------------------------------
    @property
    def is_on_policy(self) -> bool:
        return False

    def get_hyperparams(self) -> HyperparamSet:
        return self._hyperparams.copy()

    def set_hyperparams(self, hyperparams: HyperparamSet) -> None:
        params = dict(hyperparams.params)
        self._apply_hyperparams(params)
        self._hyperparams = HyperparamSet(params=params, episode_id=hyperparams.episode_id)

    def _apply_hyperparams(self, params: Dict[str, float]) -> None:
        """Validate / apply changed hyperparameters (override)."""

    def learn(self, episode_data: EpisodeData) -> dict:
        T = len(episode_data.rewards)
        if T == 0:
            return {"decisions": 0}
        if not all(episode_data.dones) and not ContextualBanditAgent._warned_mdp:
            ContextualBanditAgent._warned_mdp = True
            logger.warning(
                "%s received steps that did not end their episode: a contextual-bandit agent treats "
                "every step as an independent one-step decision and ignores future rewards. Use it on "
                "environments whose episodes are a single step. (Logged once.)", type(self).__name__,
            )
        X = self._contexts(episode_data.observations, T)
        A = np.asarray(episode_data.actions)
        R = np.asarray(episode_data.rewards, dtype=np.float64)
        self._observe(X, A, R)
        self.decisions += T
        return {"decisions": T, "mean_reward": float(R.mean())}

    def fit_logged(self, data) -> "ContextualBanditAgent":
        """Learn from LoggedBanditData (statistics add to what the agent already has)."""
        if bool(data.discrete) != bool(self.discrete):
            raise ValueError(f"{type(self).__name__} is a {'discrete' if self.discrete else 'continuous'}"
                             f"-action agent; the logged data has {'discrete' if data.discrete else 'continuous'} actions")
        if data.context_dim != self.context_dim:
            raise ValueError(f"logged contexts have {data.context_dim} features, agent expects {self.context_dim}")
        self._check_logged(data)
        self._observe(data.contexts, data.actions, data.rewards)
        self.decisions += data.n
        return self

    def _check_logged(self, data) -> None:
        """Action-space checks (override)."""

    def _contexts(self, observations, n: Optional[int] = None) -> np.ndarray:
        X = np.asarray(observations, dtype=np.float64)
        X = X.reshape(X.shape[0] if n is None else n, -1)
        if X.shape[1] != self.context_dim:
            raise ValueError(f"context has {X.shape[1]} features, agent expects {self.context_dim}")
        return X

    def _one(self, observation) -> np.ndarray:
        return self._contexts(np.asarray(observation, dtype=np.float64).reshape(1, -1))

    # -- subclass hooks ------------------------------------------------------
    def _observe(self, X: np.ndarray, A: np.ndarray, R: np.ndarray) -> None:
        raise NotImplementedError

    def act_greedy(self, observation):
        raise NotImplementedError

    # -- persistence ---------------------------------------------------------
    def _state(self) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def _load_state(self, st: Dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    def save_weights(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        np.savez(os.path.join(path, STATE_FILE), **self._state())
        with open(os.path.join(path, META_FILE), "w") as f:
            json.dump({"class": type(self).__name__, "context_dim": self.context_dim,
                       "decisions": self.decisions, "hyperparams": self._hyperparams.params}, f)

    def load_weights(self, path: str) -> None:
        with open(os.path.join(path, META_FILE)) as f:
            meta = json.load(f)
        if meta["class"] != type(self).__name__:
            raise ValueError(f"checkpoint is a {meta['class']}, not a {type(self).__name__}")
        with np.load(os.path.join(path, STATE_FILE)) as z:
            self._load_state({k: z[k] for k in z.files})
        self.decisions = int(meta.get("decisions", 0))
        self.set_hyperparams(HyperparamSet(params=meta["hyperparams"], episode_id=0))

    @property
    def resumable_components(self) -> frozenset:
        return frozenset({"statistics", "rng"})

    def save_full_state(self, path: str) -> None:
        self.save_weights(path)
        with open(os.path.join(path, "bandit_rng.json"), "w") as f:
            json.dump(self._rng.bit_generator.state, f)

    def load_full_state(self, path: str) -> None:
        self.load_weights(path)
        rng_path = os.path.join(path, "bandit_rng.json")
        if os.path.exists(rng_path):
            with open(rng_path) as f:
                self._rng.bit_generator.state = json.load(f)


def argmax_ties_random(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row-wise argmax; exact ties broken uniformly at random."""
    scores = np.atleast_2d(scores)
    best = scores.max(axis=1, keepdims=True)
    tied = scores >= best
    noise = np.where(tied, 1.0 + rng.random(scores.shape), 0.0)   # tied entries in [1, 2), others 0
    return np.argmax(noise, axis=1)


def one_hot_argmax(scores: np.ndarray) -> np.ndarray:
    """[n, K] probabilities of the argmax policy; exact ties share the mass."""
    scores = np.atleast_2d(scores)
    tied = (scores >= scores.max(axis=1, keepdims=True)).astype(np.float64)
    return tied / tied.sum(axis=1, keepdims=True)
