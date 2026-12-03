"""
Linear Thompson sampling contextual bandit (Agrawal & Goyal 2013), with a
Normal-inverse-gamma posterior so the noise scale is learned from the rewards
(no reward-scale tuning).

Per arm: theta ~ N(theta_hat, sigma^2 A^{-1}), sigma^2 ~ IG(a_n, b_n) (see
LinearArmStats). act() draws one parameter vector per arm and plays the best;
act_greedy() plays the posterior mean. `v` scales the posterior spread
(1 = exact posterior; < 1 explores less, > 1 more).
Pure numpy; discrete actions only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from tensor_optix.algorithms.linucb import _LinearBanditAgent
from tensor_optix.bandits.agent import argmax_ties_random, one_hot_argmax


class LinearTSAgent(_LinearBanditAgent):
    default_param_bounds = {"v": (0.05, 5.0), "lambda": (1e-3, 100.0)}
    default_log_params = ["v", "lambda"]

    def __init__(self, context_dim: int, n_arms: int, v: float = 1.0, lam: float = 1.0,
                 a0: float = 1.0, b0: float = 1.0, fit_intercept: bool = True,
                 seed: Optional[int] = None):
        if v <= 0 or a0 <= 0 or b0 <= 0:
            raise ValueError("v, a0 and b0 must be > 0")
        super().__init__(context_dim, n_arms, {"v": float(v), "lambda": float(lam)}, fit_intercept, seed)
        self.a0, self.b0 = float(a0), float(b0)

    def _apply_hyperparams(self, params) -> None:
        if float(params["v"]) <= 0:
            raise ValueError("v must be > 0")
        super()._apply_hyperparams(params)

    def _sample(self, rng, n_samples: int) -> np.ndarray:
        return self.stats.sample_thetas(rng, n_samples, self.a0, self.b0, float(self._hyperparams.params["v"]))

    def act(self, observation) -> int:
        theta = self._sample(self._rng, 1)[0]                          # [K, d]
        z = self._z(self._one(observation))                            # [1, d]
        return int(argmax_ties_random(z @ theta.T, self._rng)[0])

    def action_probs(self, X, greedy: bool = True, n_samples: int = 1000,
                     seed: Optional[int] = 0) -> np.ndarray:
        """[n, K]. greedy=True: the posterior-mean policy (deterministic).
        greedy=False: the Thompson policy's arm probabilities, estimated from
        n_samples posterior draws (Monte Carlo error ~ 1/sqrt(n_samples))."""
        Z = self._z(self._contexts(X))
        if greedy:
            return one_hot_argmax(self.stats.mean_scores(Z))
        rng = np.random.default_rng(seed)
        thetas = self._sample(rng, int(n_samples))                     # [S, K, d]
        counts = np.zeros((Z.shape[0], self.n_arms))
        for start in range(0, Z.shape[0], 2048):
            Zb = Z[start:start + 2048]
            best = np.argmax(np.einsum("nd,skd->nsk", Zb, thetas), axis=2)   # [n, S]
            for k in range(self.n_arms):
                counts[start:start + 2048, k] = (best == k).sum(axis=1)
        return counts / float(n_samples)
