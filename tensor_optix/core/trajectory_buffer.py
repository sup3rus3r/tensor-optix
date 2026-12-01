import logging
import numpy as np
from typing import Any, Callable, Dict, Generator, List, Mapping, Optional

logger = logging.getLogger(__name__)

_warned_missing_truncation_obs = False


def truncation_successors(episode_data) -> Dict[int, Any]:
    """
    {t: observation after step t} for every step t of the window that ended by
    truncation (truncated and not terminated) and whose post-cutoff observation
    the pipeline recorded in EpisodeData.truncation_obs.

    A truncated step missing from the result is treated as terminal by the
    learners (future value zeroed); this is logged once per process. It only
    happens with pipelines that cannot observe the state after the cutoff
    (for example LivePipeline, whose data source supplies no successor).
    """
    global _warned_missing_truncation_obs
    stored = getattr(episode_data, "truncation_obs", None) or {}
    out: Dict[int, Any] = {}
    missing = 0
    for t, (term, trunc) in enumerate(zip(episode_data.terminated, episode_data.truncated)):
        if trunc and not term:
            obs = stored.get(t)
            if obs is None:
                missing += 1
            else:
                out[t] = obs
    if missing and not _warned_missing_truncation_obs:
        _warned_missing_truncation_obs = True
        logger.warning(
            "%d truncated step(s) carry no post-cutoff observation "
            "(EpisodeData.truncation_obs); their future value is zeroed as if the "
            "episode had terminated. BatchPipeline, VectorBatchPipeline and the "
            "PettingZoo pipelines record it; LivePipeline, custom pipelines and "
            "make_agent(neuroevo=True)'s SAC cannot. Custom pipelines should set "
            "truncation_obs for time-limit cutoffs. (Logged once.)",
            missing,
        )
    return out


def resolve_truncation_values(episode_data, critic_fn: Callable[[Any], float]) -> Dict[int, float]:
    """
    {t: V(observation after step t)} for every truncated step whose post-cutoff
    observation is known. Pass the result to compute_gae(truncation_values=...).

    critic_fn: callable obs -> float, the critic's V(obs) for one observation,
    the same function used for the window-end bootstrap.
    """
    return {t: float(critic_fn(obs)) for t, obs in truncation_successors(episode_data).items()}


def compute_gae(
    rewards: List[float],
    values: List[float],
    dones: List[bool],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    last_value=0.0,
    n_envs: int = 1,
    truncation_values: Optional[Mapping[int, float]] = None,
) -> tuple:
    """
    Generalized Advantage Estimation (GAE-λ) over a flat rollout buffer.

    Handles episode boundaries within the buffer correctly: when dones[t] is True,
    advantage propagation from the next episode is cut, and the next-state
    bootstrap is zeroed unless truncation_values supplies V of the state reached
    at step t (a time-limit cutoff, not a true ending). This means a single window
    can contain multiple episode fragments without needing separate per-episode
    buffers.

    truncation_values: {t: V(s_{t+1})} for steps t that ended by truncation, from
        resolve_truncation_values(). At such a step the TD error is
        r_t + gamma * V(s_{t+1}) - V(s_t); the advantage still does not
        propagate across the boundary. Entries for steps with dones[t] False
        are ignored. None (default) treats every done step as terminal.

    n_envs: number of parallel environments whose transitions are interleaved in
        the flat buffer, i.e. index t*n_envs + i holds env i's timestep t (the
        layout produced by VectorBatchPipeline). Default 1 treats the buffer as
        a single trajectory (array-index adjacency == timestep adjacency), which
        is the only layout a flat single-env pipeline ever produces. For n_envs
        > 1, the recurrence runs independently per env over its strided slice —
        entries belonging to a different env at the same timestep are never
        treated as temporally adjacent.

    last_value: V(s_T) — critic estimate of the state immediately after the window.
        Pass 0.0 (default) when the window ended at a terminal state.
        Pass the critic's value of the post-window observation when the window ended
        mid-episode (truncated by window_size, not by env termination). This corrects
        the bootstrap at the rollout boundary. TFPPOAgent and TorchPPOAgent compute
        this automatically from EpisodeData.final_obs; callers that bypass the agent
        should supply it explicitly.
        When n_envs > 1, pass a sequence of n_envs values (one bootstrap per env's
        own final observation) instead of a single scalar.

    Args:
        rewards:    per-step rewards, length T
        values:     V(s_t) from critic, length T
        dones:      terminated | truncated flags, length T
        gamma:      discount factor
        gae_lambda: GAE smoothing parameter (0 = TD(0), 1 = Monte Carlo)
        last_value: V(s_T) bootstrap for the post-window state(s)
        n_envs:     number of interleaved parallel environments (default 1)

    Returns:
        advantages: np.ndarray shape [T], GAE-λ advantages
        returns:    np.ndarray shape [T], advantages + values (TD-λ targets for critic)
    """
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    values_arr = np.array(values, dtype=np.float32)
    trunc_values = truncation_values or {}

    if n_envs > 1:
        last_values = np.broadcast_to(np.asarray(last_value, dtype=np.float32), (n_envs,))
    else:
        last_values = None

    for env_i in range(n_envs):
        env_indices = range(env_i, T, n_envs)
        last_gae = 0.0
        env_last_value = float(last_values[env_i]) if last_values is not None else float(last_value)
        for pos, t in enumerate(reversed(list(env_indices))):
            if dones[t]:
                # Episode boundary: nothing from the next episode flows back.
                # A truncated step still has a future, worth V(s_{t+1}).
                boot = trunc_values.get(t)
                delta = rewards[t] + (gamma * float(boot) if boot is not None else 0.0) - values_arr[t]
                last_gae = delta
            else:
                is_last_step_for_env = (pos == 0)
                next_value = env_last_value if is_last_step_for_env else values_arr[t + n_envs]
                delta = rewards[t] + gamma * next_value - values_arr[t]
                last_gae = delta + gamma * gae_lambda * last_gae
            advantages[t] = last_gae

    returns = advantages + values_arr
    return advantages, returns


def resolve_gae_bootstrap(episode_data, critic_fn) -> tuple:
    """
    Compute the (last_value, n_envs) bootstrap arguments for compute_gae()
    from an EpisodeData's final_obs field and its dones.

    final_obs is None (single-env pipelines) -> n_envs=1, scalar last_value,
    bootstrapped only when the single trajectory's last step wasn't terminal.

    final_obs is a list (VectorBatchPipeline) -> n_envs=len(final_obs), one
    last_value per env, each independently bootstrapped from that env's own
    final observation (None when that env's own last step was terminal).

    critic_fn: callable obs -> float, the critic's V(obs) for one observation.
    """
    final_obs = episode_data.final_obs
    dones = episode_data.dones

    if isinstance(final_obs, (list, tuple)):
        n_envs = len(final_obs)
        T = len(dones)
        last_value = [
            critic_fn(final_obs[i]) if final_obs[i] is not None else 0.0
            for i in range(n_envs)
        ]
        return last_value, n_envs

    n_envs = 1
    last_value = 0.0
    if not dones[-1] and final_obs is not None:
        last_value = critic_fn(final_obs)
    return last_value, n_envs


def _minibatch_first_dim(value) -> int:
    """T for either a plain ndarray or a dict-of-ndarrays (Dict observation
    space rollout value) -- recurses one level since observations are the
    only nested value make_minibatches ever receives."""
    if isinstance(value, dict):
        return next(iter(value.values())).shape[0]
    return value.shape[0]


def _minibatch_slice(value, batch_idx):
    """Slice a plain ndarray by batch_idx, or every sub-array of a dict
    value by the same batch_idx -- keeps obs/actions/advantages/etc. rows
    aligned across a Dict-observation rollout the same way plain ndarray
    slicing already keeps a flat-Box rollout aligned."""
    if isinstance(value, dict):
        return {k: v[batch_idx] for k, v in value.items()}
    return value[batch_idx]


def make_minibatches(
    data: Dict[str, np.ndarray],
    minibatch_size: int,
    shuffle: bool = True,
) -> Generator[Dict[str, np.ndarray], None, None]:
    """
    Yield shuffled minibatch dicts from a flat rollout dict.

    All values in `data` must share the same first dimension (T steps).
    Yields ceil(T / minibatch_size) minibatches per call.

    Args:
        data:           dict of str -> np.ndarray (shape [T, ...]), OR a
                         dict-of-ndarrays under the "obs" key for a Dict
                         observation space rollout (e.g.
                         {"obs": {"vector": arr, "image": arr}, "actions": arr, ...}) --
                         every sub-array of a dict value is sliced by the
                         same shuffled index as every plain array value, so
                         rows stay aligned across both shapes.
        minibatch_size: number of samples per minibatch
        shuffle:        whether to shuffle indices before slicing

    Yields:
        dict with same keys/structure as `data`, each array (or each
        sub-array of a dict value) sliced to [minibatch_size, ...]
    """
    T = _minibatch_first_dim(next(iter(data.values())))
    indices = np.arange(T)
    if shuffle:
        np.random.shuffle(indices)
    for start in range(0, T, minibatch_size):
        batch_idx = indices[start : start + minibatch_size]
        yield {key: _minibatch_slice(value, batch_idx) for key, value in data.items()}
