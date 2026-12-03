"""
LinUCB — disjoint linear upper-confidence-bound contextual bandit
(Li, Chu, Langford & Schapire 2010).

Each arm k has a ridge regression of reward on the context z = [x, 1]:

    A_k = lambda I + sum z z^T,   theta_k = A_k^{-1} b_k
    act(x)        = argmax_k  theta_k . z + alpha * sqrt(z^T A_k^{-1} z)
    act_greedy(x) = argmax_k  theta_k . z

alpha scales exploration (the confidence width); lambda is the ridge prior.
Pure numpy; works with any framework. Discrete actions only.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from tensor_optix.bandits.agent import (
    ContextualBanditAgent, LinearArmStats, argmax_ties_random, one_hot_argmax,
)


class _LinearBanditAgent(ContextualBanditAgent):
    """Shared by LinUCB and linear Thompson sampling: features and statistics."""

    discrete = True

    def __init__(self, context_dim: int, n_arms: int, hyperparams: Dict[str, float],
                 fit_intercept: bool = True, seed: Optional[int] = None):
        super().__init__(context_dim, hyperparams, seed)
        self.n_arms = int(n_arms)
        if self.n_arms < 2:
            raise ValueError("a contextual bandit needs at least 2 arms")
        self.fit_intercept = bool(fit_intercept)
        self.stats = LinearArmStats(self.n_arms, self.context_dim + int(self.fit_intercept),
                                    lam=float(hyperparams["lambda"]))

    def _z(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.hstack([X, np.ones((X.shape[0], 1))]) if self.fit_intercept else X

    def _apply_hyperparams(self, params: Dict[str, float]) -> None:
        self.stats.set_lambda(float(params["lambda"]))

    def _check_logged(self, data) -> None:
        if int(data.n_actions) > self.n_arms:
            raise ValueError(f"logged data has {data.n_actions} arms, agent has {self.n_arms}")

    def _observe(self, X, A, R) -> None:
        A = np.asarray(A).reshape(-1)
        if np.any(A < 0) or np.any(A >= self.n_arms) or not np.all(np.equal(np.mod(A, 1), 0)):
            raise ValueError(f"actions must be integer arms in [0, {self.n_arms})")
        self.stats.update(self._z(X), A.astype(np.int64), R)

    def predict_rewards(self, X) -> np.ndarray:
        """[n, K] posterior-mean expected reward per arm."""
        return self.stats.mean_scores(self._z(self._contexts(X)))

    def act_greedy(self, observation) -> int:
        return int(np.argmax(self.predict_rewards(self._one(observation))[0]))

    def _state(self):
        return self.stats.state()

    def _load_state(self, st) -> None:
        self.stats.load_state(st)

    def export_onnx(self, path: str) -> None:
        """Export the greedy policy's per-arm expected rewards (argmax them to act):
        a linear layer x -> [K] scores. Requires torch and onnx."""
        import torch
        W = self.stats.theta[:, :self.context_dim]
        c = self.stats.theta[:, self.context_dim] if self.fit_intercept else np.zeros(self.n_arms)
        layer = torch.nn.Linear(self.context_dim, self.n_arms)
        with torch.no_grad():
            layer.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
            layer.bias.copy_(torch.as_tensor(c, dtype=torch.float32))
        torch.onnx.export(layer, torch.zeros(1, self.context_dim), path,
                          input_names=["context"], output_names=["expected_reward"],
                          dynamic_axes={"context": {0: "batch"}, "expected_reward": {0: "batch"}},
                          opset_version=17)


class LinUCBAgent(_LinearBanditAgent):
    default_param_bounds = {"alpha": (0.01, 5.0), "lambda": (1e-3, 100.0)}
    default_log_params = ["alpha", "lambda"]

    def __init__(self, context_dim: int, n_arms: int, alpha: float = 1.0, lam: float = 1.0,
                 fit_intercept: bool = True, seed: Optional[int] = None):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        super().__init__(context_dim, n_arms, {"alpha": float(alpha), "lambda": float(lam)},
                         fit_intercept, seed)

    def _apply_hyperparams(self, params) -> None:
        if float(params["alpha"]) < 0:
            raise ValueError("alpha must be >= 0")
        super()._apply_hyperparams(params)

    def _ucb(self, Z: np.ndarray) -> np.ndarray:
        alpha = float(self._hyperparams.params["alpha"])
        return self.stats.mean_scores(Z) + alpha * self.stats.ucb_width(Z)

    def act(self, observation) -> int:
        return int(argmax_ties_random(self._ucb(self._z(self._one(observation))), self._rng)[0])

    def action_probs(self, X, greedy: bool = True) -> np.ndarray:
        """[n, K]: the greedy policy (default) or the UCB policy, both deterministic
        (exact ties share the probability)."""
        Z = self._z(self._contexts(X))
        return one_hot_argmax(self.stats.mean_scores(Z) if greedy else self._ucb(Z))
