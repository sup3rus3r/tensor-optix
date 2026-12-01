"""
Prioritized Experience Replay buffer with n-step return support.

Used by DQN and SAC agents (both Torch and TF).

PER reference: Schaul et al. 2016 — "Prioritized Experience Replay"
n-step reference: Sutton & Barto — multi-step TD targets

Design:
- alpha=0 (default): uniform sampling via simple deque — identical to classic DQN.
  Zero overhead, zero math change vs the original buffer.
- alpha>0: SumTree for O(log N) priority-weighted sampling with IS correction.
- n_step=1 (default): standard 1-step TD, no accumulation.
- n_step>1: n-step accumulation before committing to the buffer.
- alpha, beta, n_step are runtime-tunable (set_params) so SPSA can adapt them.
"""

import random
from collections import deque
from typing import Tuple

import numpy as np

from tensor_optix.core.trajectory_buffer import truncation_successors


def episode_n_envs(episode_data) -> int:
    """Number of interleaved parallel envs in a window (1 for single-env pipelines).

    VectorBatchPipeline records it in EpisodeData.metadata["n_envs"]."""
    metadata = getattr(episode_data, "metadata", None) or {}
    return max(1, int(metadata.get("n_envs", 1)))


def window_transition_pairs(T: int, n_envs: int = 1):
    """
    Yield, for each environment in a flat rollout window of T entries, the
    list of (t, t_next) index pairs of temporally consecutive steps.

    n_envs == 1: one list [(0, 1), (1, 2), ..., (T-2, T-1)].
    n_envs  > 1: the window interleaves envs as [timestep * n_envs + env], so
    env i's consecutive steps are n_envs apart. Pairing index t with t + 1
    there would stitch env i's observation to env i+1's as its "next state".

    The final step of each env has no successor inside the window and is not
    paired here. Use window_transitions() to get it paired as well.
    """
    n_envs = max(1, int(n_envs))
    for env_i in range(n_envs):
        yield [(t, t + n_envs) for t in range(env_i, T - n_envs, n_envs)]


def window_transitions(episode_data):
    """
    Every transition of a rollout window, including each env's last step.

    Returns (observations, pair_lists): `observations` is the window's
    observations with the extra successor observations appended, and
    pair_lists[env] is that env's list of (t, t_next) index pairs into it.

    A step that ended by truncation (a time limit) is paired with the
    observation the env returned at the cutoff (EpisodeData.truncation_obs),
    never with the next episode's first observation, so its future value can
    be bootstrapped (see window_transition_flags).

    An env's last step is otherwise paired with:
      * itself, when it was terminal: the done flag masks the bootstrap, so
        the next observation is never used, but the reward is kept;
      * the window's final_obs for that env, when the window ended mid-episode;
      * nothing, only if the window carries no final_obs to pair it with.

    final_obs is a single observation for single-env pipelines and a list
    with one entry per env when metadata["n_envs"] is set (VectorBatchPipeline).
    """
    observations = list(episode_data.observations)
    T = len(episode_data.rewards)
    n_envs = episode_n_envs(episode_data)
    dones = episode_data.dones
    successors = truncation_successors(episode_data)
    final = getattr(episode_data, "final_obs", None)
    per_env = "n_envs" in (getattr(episode_data, "metadata", None) or {})
    if per_env and isinstance(final, (list, tuple)) and len(final) == n_envs:
        finals = list(final)
    elif n_envs == 1 and not per_env:
        finals = [final]
    else:
        finals = [None] * n_envs

    def _successor(t):
        observations.append(successors[t])
        return len(observations) - 1

    pair_lists = []
    for env_i, pairs in enumerate(window_transition_pairs(T, n_envs)):
        pairs = [(t, _successor(t)) if t in successors else (t, t_next) for t, t_next in pairs]
        if env_i < T:
            last = env_i + n_envs * ((T - 1 - env_i) // n_envs)
            if last in successors:
                pairs.append((last, _successor(last)))
            elif dones[last]:
                pairs.append((last, last))
            elif finals[env_i] is not None:
                observations.append(finals[env_i])
                pairs.append((last, len(observations) - 1))
        pair_lists.append(pairs)
    return observations, pair_lists


def window_transition_flags(episode_data):
    """
    Per-step flags for pushing a window's transitions into a replay buffer.

    Returns (done, episode_end), both length T:
      * done[t]: 1.0 when the future value after step t is zero -- the step
        terminated, or it was truncated but the pipeline recorded no
        post-cutoff observation. Use it in the TD target (1 - done).
      * episode_end[t]: True when the episode ended at step t for any reason.
        Use it to stop n-step accumulation (push(..., episode_end=...)).

    A step truncated by a time limit has done 0.0 and episode_end True: its
    target bootstraps from the observation at the cutoff, which
    window_transitions() pairs it with.
    """
    successors = truncation_successors(episode_data)
    episode_end = list(episode_data.dones)
    done = [float(end and t not in successors) for t, end in enumerate(episode_end)]
    return done, episode_end


def _as_obs(obs):
    """Normalize a single observation for storage: flat/image arrays become
    float32 np.ndarray exactly as before; a dict observation (Dict space)
    is stored as a dict of float32 np.ndarray leaves instead of forcing
    through np.array(), which would otherwise raise or silently produce a
    1-D object-dtype array. This is the only change needed to let DQN/
    Rainbow's single shared q_network (used for both raw-obs act() and
    buffer-replayed learn() calls) see the same observation structure in
    both places -- see tensor_optix.encoders' module docstring for why
    DQN/Rainbow can't use the encode-before-buffer approach SAC/TD3 use."""
    if isinstance(obs, dict):
        return {k: np.asarray(v, dtype=np.float32) for k, v in obs.items()}
    return np.asarray(obs, dtype=np.float32)


def _stack_obs(obs_list):
    """Batch a list of _as_obs()-normalized observations the same way
    np.array(obs_list, dtype=np.float32) did before -- unchanged for the
    flat/image-array case; stacks per-key for a list of dicts."""
    if isinstance(obs_list[0], dict):
        keys = obs_list[0].keys()
        return {k: np.array([o[k] for o in obs_list], dtype=np.float32) for k in keys}
    return np.array(obs_list, dtype=np.float32)


class _SumTree:
    """
    Binary sum tree for O(log N) priority sampling.

    Leaves hold transition priorities. Internal nodes hold sums.
    """

    def __init__(self, capacity: int):
        self._capacity = capacity
        self._tree = np.zeros(2 * capacity, dtype=np.float64)
        self._data: list = [None] * capacity
        self._write = 0
        self._size = 0

    def _propagate(self, idx: int, delta: float) -> None:
        parent = idx // 2
        while parent >= 1:
            self._tree[parent] += delta
            parent //= 2

    def add(self, priority: float, data) -> None:
        idx = self._write + self._capacity
        old = self._tree[idx]
        self._tree[idx] = priority
        self._propagate(idx, priority - old)
        self._data[self._write] = data
        self._write = (self._write + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def update(self, idx: int, priority: float) -> None:
        old = self._tree[idx]
        self._tree[idx] = priority
        self._propagate(idx, priority - old)

    def get(self, value: float) -> Tuple[int, float, object]:
        idx = 1
        while idx < self._capacity:
            left = 2 * idx
            right = left + 1
            if value <= self._tree[left]:
                idx = left
            else:
                value -= self._tree[left]
                idx = right
        leaf_idx = idx
        data_idx = leaf_idx - self._capacity
        return leaf_idx, self._tree[leaf_idx], self._data[data_idx]

    @property
    def total(self) -> float:
        return float(self._tree[1])

    @property
    def size(self) -> int:
        return self._size

    @property
    def max_priority(self) -> float:
        if self._size == 0:
            return 1.0
        leaf_vals = self._tree[self._capacity: self._capacity + self._size]
        return float(leaf_vals.max()) if len(leaf_vals) > 0 else 1.0


class PrioritizedReplayBuffer:
    """
    Replay buffer supporting both uniform and prioritized sampling, plus n-step returns.

    alpha=0 (default): standard uniform replay — simple deque + random.sample.
        Identical behaviour to the original DQN/SAC buffer. Zero overhead.
    alpha>0: SumTree-based prioritized sampling with IS correction weights.

    n_step=1 (default): standard 1-step TD target.
    n_step>1: accumulates n steps before committing, uses γⁿ discounting.

    All params are runtime-tunable via set_params() so SPSA can adapt them.

    Sampling always returns:
        obs, actions, rewards, next_obs, dones, weights, indices, n_steps
    When alpha=0, weights are all 1.0 and indices are dummy zeros (not used).
    """

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.0,
        beta: float = 0.4,
        n_step: int = 1,
        gamma: float = 0.99,
        eps: float = 1e-6,
    ):
        self._capacity = capacity
        self._alpha = alpha
        self._beta = beta
        self._n_step = n_step
        self._gamma = gamma
        self._eps = eps

        # Uniform path: simple deque
        self._uniform_buf: deque = deque(maxlen=capacity)
        # PER path: SumTree (built lazily when alpha > 0)
        self._tree: _SumTree = None

        # n-step accumulation buffer
        self._n_buf: list = []

    def _ensure_tree(self) -> None:
        if self._tree is None:
            self._tree = _SumTree(self._capacity)

    def set_params(self, alpha: float = None, beta: float = None, n_step: int = None, gamma: float = None) -> None:
        """Update tunable params at runtime (called by agent.set_hyperparams).

        Switching between uniform (alpha=0) and prioritized (alpha>0) replay
        moves the stored transitions to the new storage, so nothing collected
        so far is lost. Transitions entering prioritized replay this way get
        the current max priority, as new transitions do."""
        if alpha is not None:
            new_alpha = float(alpha)
            was_uniform = self._alpha == 0
            self._alpha = new_alpha
            if was_uniform and new_alpha > 0:
                self._ensure_tree()
                priority = self._tree.max_priority
                for item in self._uniform_buf:
                    self._tree.add(priority, item)
                self._uniform_buf.clear()
            elif not was_uniform and new_alpha == 0 and self._tree is not None:
                self._uniform_buf.extend(self._tree_items_oldest_first())
                self._tree = None
        if beta is not None:
            self._beta = float(beta)
        if n_step is not None:
            self._n_step = max(1, int(n_step))
        if gamma is not None:
            self._gamma = float(gamma)

    def _tree_items_oldest_first(self) -> list:
        tree = self._tree
        if tree.size < tree._capacity:
            return list(tree._data[:tree.size])
        w = tree._write
        return tree._data[w:] + tree._data[:w]

    def push(self, obs, action, reward, next_obs, done, episode_end=None) -> None:
        """
        Store one transition.

        done:        1.0 when the future value after this step is zero (a true
                     termination). Enters the TD target as (1 - done).
        episode_end: True when the episode ended at this step for any reason,
                     including a time-limit truncation (done 0.0, next_obs the
                     observation at the cutoff). Flushes n-step accumulation so
                     no n-step return crosses into the next episode; each
                     flushed return of k < n steps bootstraps with
                     gamma**k * V(next_obs). Defaults to bool(done).
        """
        obs      = _as_obs(obs)
        next_obs = _as_obs(next_obs)
        if episode_end is None:
            episode_end = bool(done)

        if self._n_step == 1:
            # Fast path: commit immediately, no accumulation
            self._commit(obs, action, float(reward), next_obs, float(done), n=1)
        else:
            self._n_buf.append((obs, action, float(reward), next_obs, float(done)))
            while len(self._n_buf) >= self._n_step:
                self._commit_n_step()
            if episode_end or done:
                while self._n_buf:
                    self._commit_n_step()

    def _commit(self, obs, action, reward, next_obs, done, n: int) -> None:
        if self._alpha == 0:
            self._uniform_buf.append((obs, action, reward, next_obs, done, n))
        else:
            self._ensure_tree()
            # Leaves already hold p^alpha — new transitions enter at the current
            # max leaf priority (Schaul et al. 2016) without re-exponentiating.
            priority = self._tree.max_priority
            self._tree.add(priority, (obs, action, reward, next_obs, done, n))

    def _commit_n_step(self) -> None:
        obs_0, action_0 = self._n_buf[0][0], self._n_buf[0][1]
        n = min(self._n_step, len(self._n_buf))
        G = sum((self._gamma ** k) * self._n_buf[k][2] for k in range(n))
        _, _, _, next_obs_n, done_n = self._n_buf[n - 1][:5]
        self._commit(obs_0, action_0, G, next_obs_n, done_n, n)
        self._n_buf.pop(0)

    def sample(self, batch_size: int):
        """
        Returns: obs, actions, rewards, next_obs, dones, weights, indices, n_steps
        weights = 1.0 for all when alpha=0.
        """
        if self._alpha == 0:
            return self._sample_uniform(batch_size)
        return self._sample_per(batch_size)

    def _sample_uniform(self, batch_size: int):
        batch = random.sample(self._uniform_buf, batch_size)
        obs, actions, rewards, next_obs, dones, ns = zip(*batch)
        ones = np.ones(batch_size, dtype=np.float32)
        zeros = np.zeros(batch_size, dtype=np.int64)
        return (
            _stack_obs(obs),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            _stack_obs(next_obs),
            np.array(dones,   dtype=np.float32),
            ones, zeros,
            np.array(ns,      dtype=np.int32),
        )

    def _sample_per(self, batch_size: int):
        if self._tree.total <= 0 or self._tree.size < batch_size:
            raise ValueError("Not enough samples in PER buffer")

        indices  = np.zeros(batch_size, dtype=np.int64)
        priorities = np.zeros(batch_size, dtype=np.float64)
        obs_l, act_l, rew_l, nxt_l, don_l, ns_l = [], [], [], [], [], []

        segment = self._tree.total / batch_size
        for i in range(batch_size):
            val = np.random.uniform(segment * i, segment * (i + 1))
            leaf_idx, priority, data = self._tree.get(val)
            if data is None:
                val = np.random.uniform(0, self._tree.total)
                leaf_idx, priority, data = self._tree.get(val)
            obs_0, action_0, G, next_obs_n, done_n, n = data
            indices[i] = leaf_idx
            priorities[i] = priority
            obs_l.append(obs_0); act_l.append(action_0); rew_l.append(G)
            nxt_l.append(next_obs_n); don_l.append(done_n); ns_l.append(n)

        N = self._tree.size
        probs   = priorities / (self._tree.total + 1e-10)
        weights = (N * probs) ** (-self._beta)
        weights = (weights / weights.max()).astype(np.float32)

        return (
            _stack_obs(obs_l),
            np.array(act_l),
            np.array(rew_l,  dtype=np.float32),
            _stack_obs(nxt_l),
            np.array(don_l,  dtype=np.float32),
            weights, indices,
            np.array(ns_l,   dtype=np.int32),
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Update priorities after TD error is known. No-op when alpha=0."""
        if self._alpha == 0 or self._tree is None:
            return
        for idx, err in zip(indices, td_errors):
            self._tree.update(int(idx), (float(abs(err)) + self._eps) ** self._alpha)

    def flush_episode(self) -> None:
        """Flush n-step buffer at episode end."""
        self._n_buf.clear()

    def __len__(self) -> int:
        if self._alpha == 0:
            return len(self._uniform_buf)
        return self._tree.size if self._tree is not None else 0
