"""
Synthetic contextual-bandit environments with a known optimal policy.

Each episode is one decision: reset() draws a context, step(action) returns
the reward and terminated=True. ``info`` carries the action's expected reward,
the best expected reward for that context and the regret, so an agent's
learning can be measured exactly. They are Gymnasium environments, so every
pipeline and agent in tensor-optix runs on them unchanged.

    LinearContextualBandit      K arms, reward = theta_a . x + noise
    NonlinearContextualBandit   K arms, reward = exp(-|x - c_a|^2 / 2w^2) + noise
                                (no linear model can represent it)
    ContinuousContextualBandit  action a in [-1, 1]^k, reward = -|a - tanh(W x)|^2 + noise
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as _e:     # pragma: no cover
    raise ImportError("tensor_optix.bandits.envs requires gymnasium") from _e


class _ContextualBandit(gym.Env):
    """One decision per episode; subclasses define the context and the reward."""

    metadata = {"render_modes": []}

    def __init__(self, dim: int, noise: float, problem_seed: int):
        super().__init__()
        self.dim = int(dim)
        self.noise = float(noise)
        self._problem_rng = np.random.default_rng(problem_seed)   # fixes the problem, not the draws
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.dim,), np.float32)
        self._x: Optional[np.ndarray] = None

    # -- problem definition -----------------------------------------------
    def expected_reward(self, x: np.ndarray, action) -> float:
        raise NotImplementedError

    def optimal_action(self, x: np.ndarray):
        raise NotImplementedError

    def optimal_reward(self, x: np.ndarray) -> float:
        return self.expected_reward(x, self.optimal_action(x))

    # -- gymnasium ------------------------------------------------------------
    def _draw_context(self) -> np.ndarray:
        return self.np_random.standard_normal(self.dim).astype(np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._x = self._draw_context()
        return self._x.copy(), {}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._x is None:
            raise RuntimeError("call reset() before step()")
        x = self._x.astype(np.float64)
        expected = self.expected_reward(x, action)
        best = self.optimal_reward(x)
        reward = expected + self.noise * float(self.np_random.standard_normal())
        info = {"expected_reward": expected, "optimal_reward": best, "regret": best - expected}
        obs = self._x.copy()
        self._x = None
        return obs, float(reward), True, False, info


class LinearContextualBandit(_ContextualBandit):
    """K arms with linear expected rewards theta_a . x, x ~ N(0, I)."""

    def __init__(self, n_arms: int = 5, dim: int = 5, noise: float = 0.1, problem_seed: int = 0):
        super().__init__(dim, noise, problem_seed)
        self.n_arms = int(n_arms)
        self.action_space = spaces.Discrete(self.n_arms)
        self.theta = self._problem_rng.standard_normal((self.n_arms, self.dim)) / np.sqrt(self.dim)

    def expected_reward(self, x, action) -> float:
        return float(self.theta[int(action)] @ np.asarray(x, dtype=np.float64))

    def optimal_action(self, x) -> int:
        return int(np.argmax(self.theta @ np.asarray(x, dtype=np.float64)))


class NonlinearContextualBandit(_ContextualBandit):
    """K arms, each rewarding contexts near its own centre (an RBF bump)."""

    def __init__(self, n_arms: int = 4, dim: int = 2, noise: float = 0.05, width: float = 0.75,
                 problem_seed: int = 0):
        super().__init__(dim, noise, problem_seed)
        self.n_arms = int(n_arms)
        self.width = float(width)
        self.action_space = spaces.Discrete(self.n_arms)
        self.centres = self._problem_rng.standard_normal((self.n_arms, self.dim))

    def _all(self, x) -> np.ndarray:
        d2 = np.sum((self.centres - np.asarray(x, dtype=np.float64)) ** 2, axis=1)
        return np.exp(-d2 / (2.0 * self.width ** 2))

    def expected_reward(self, x, action) -> float:
        return float(self._all(x)[int(action)])

    def optimal_action(self, x) -> int:
        return int(np.argmax(self._all(x)))


class ContinuousContextualBandit(_ContextualBandit):
    """Action a in [-1, 1]^k; expected reward -|a - tanh(W x)|^2, maximised (0) at a* = tanh(W x)."""

    def __init__(self, action_dim: int = 2, dim: int = 3, noise: float = 0.05, problem_seed: int = 0):
        super().__init__(dim, noise, problem_seed)
        self.action_dim = int(action_dim)
        self.action_space = spaces.Box(-1.0, 1.0, (self.action_dim,), np.float32)
        self.W = self._problem_rng.standard_normal((self.action_dim, self.dim)) / np.sqrt(self.dim)

    def optimal_action(self, x) -> np.ndarray:
        return np.tanh(self.W @ np.asarray(x, dtype=np.float64))

    def expected_reward(self, x, action) -> float:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        return float(-np.sum((a - self.optimal_action(x)) ** 2))
