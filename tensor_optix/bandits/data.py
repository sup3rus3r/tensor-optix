"""
Logged contextual-bandit data: what a deployed policy saw, did and got.

    contexts      [n, d]  the context x_i the logging policy acted on
    actions       [n]     discrete arm indices, or [n, k] continuous actions
    rewards       [n]     the observed reward r_i
    propensities  [n]     probability (discrete) or density (continuous) the
                          logging policy assigned to the logged action,
                          mu(a_i | x_i). Optional, but required by every
                          importance-weighted off-policy estimator.

Propensities must be the logging policy's probabilities at decision time, not
something reconstructed later; estimate_propensities() exists for logs that
lack them and its result is always flagged as estimated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class LoggedBanditData:
    contexts: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    propensities: Optional[np.ndarray] = None
    n_actions: Optional[int] = None                    # discrete: number of arms
    action_low: Optional[np.ndarray] = None            # continuous: bounds
    action_high: Optional[np.ndarray] = None
    propensities_estimated: bool = False
    discrete: Optional[bool] = None                    # inferred when None
    notes: list = field(default_factory=list)

    def __post_init__(self):
        X = np.asarray(self.contexts, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError(f"contexts must be [n, d], got shape {X.shape}")
        n = X.shape[0]
        if n == 0:
            raise ValueError("logged data is empty")
        if not np.all(np.isfinite(X)):
            raise ValueError("contexts contain NaN or inf")
        R = np.asarray(self.rewards, dtype=np.float64).reshape(-1)
        if R.shape[0] != n:
            raise ValueError(f"rewards has {R.shape[0]} rows, contexts {n}")
        if not np.all(np.isfinite(R)):
            raise ValueError("rewards contain NaN or inf")

        A = np.asarray(self.actions)
        if self.discrete is None:
            self.discrete = bool(np.issubdtype(A.dtype, np.integer) or
                                 (A.ndim == 1 and self.n_actions is not None))
        if self.discrete:
            A = A.reshape(-1)
            if A.shape[0] != n:
                raise ValueError(f"actions has {A.shape[0]} rows, contexts {n}")
            if not np.all(np.equal(np.mod(A, 1), 0)):
                raise ValueError("discrete actions must be integers")
            A = A.astype(np.int64)
            if np.any(A < 0):
                raise ValueError("discrete actions must be >= 0")
            if self.n_actions is None:
                self.n_actions = int(A.max()) + 1
                self.notes.append(f"n_actions inferred as {self.n_actions} from the largest logged arm")
            elif np.any(A >= self.n_actions):
                raise ValueError(f"an action is >= n_actions={self.n_actions}")
            self.n_actions = int(self.n_actions)
        else:
            A = np.asarray(A, dtype=np.float64)
            if A.ndim == 1:
                A = A.reshape(-1, 1)
            if A.shape[0] != n:
                raise ValueError(f"actions has {A.shape[0]} rows, contexts {n}")
            if not np.all(np.isfinite(A)):
                raise ValueError("actions contain NaN or inf")
            k = A.shape[1]
            self.action_low = (np.full(k, -np.inf) if self.action_low is None
                               else np.broadcast_to(np.asarray(self.action_low, dtype=np.float64), (k,)).copy())
            self.action_high = (np.full(k, np.inf) if self.action_high is None
                                else np.broadcast_to(np.asarray(self.action_high, dtype=np.float64), (k,)).copy())

        P = None
        if self.propensities is not None:
            P = np.asarray(self.propensities, dtype=np.float64).reshape(-1)
            if P.shape[0] != n:
                raise ValueError(f"propensities has {P.shape[0]} rows, contexts {n}")
            if not np.all(np.isfinite(P)) or np.any(P <= 0):
                raise ValueError("propensities must be finite and > 0 (a logged action had positive "
                                 "probability under the logging policy)")
            if self.discrete and np.any(P > 1.0 + 1e-9):
                raise ValueError("discrete propensities are probabilities and must be <= 1")
        self.contexts, self.actions, self.rewards, self.propensities = X, A, R, P

    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.contexts.shape[0])

    @property
    def context_dim(self) -> int:
        return int(self.contexts.shape[1])

    @property
    def action_dim(self) -> int:
        return 1 if self.discrete else int(self.actions.shape[1])

    def subset(self, idx) -> "LoggedBanditData":
        idx = np.asarray(idx)
        return LoggedBanditData(
            contexts=self.contexts[idx], actions=self.actions[idx], rewards=self.rewards[idx],
            propensities=None if self.propensities is None else self.propensities[idx],
            n_actions=self.n_actions, action_low=self.action_low, action_high=self.action_high,
            propensities_estimated=self.propensities_estimated, discrete=self.discrete,
            notes=list(self.notes),
        )

    def split(self, fraction: float = 0.5, seed: int = 0) -> Tuple["LoggedBanditData", "LoggedBanditData"]:
        """Random disjoint split (e.g. train a policy on one part, evaluate it on the other)."""
        if not 0.0 < fraction < 1.0:
            raise ValueError("fraction must be in (0, 1)")
        perm = np.random.default_rng(seed).permutation(self.n)
        cut = int(round(fraction * self.n))
        if cut == 0 or cut == self.n:
            raise ValueError("split leaves one side empty")
        return self.subset(np.sort(perm[:cut])), self.subset(np.sort(perm[cut:]))

    @classmethod
    def from_episode_data(cls, episode_data, propensities=None, n_actions: Optional[int] = None,
                          action_low=None, action_high=None) -> "LoggedBanditData":
        """Every step of an EpisodeData window as one logged decision."""
        X = np.asarray(episode_data.observations, dtype=np.float64).reshape(len(episode_data.rewards), -1)
        return cls(contexts=X, actions=np.asarray(episode_data.actions),
                   rewards=np.asarray(episode_data.rewards, dtype=np.float64),
                   propensities=propensities, n_actions=n_actions,
                   action_low=action_low, action_high=action_high)
