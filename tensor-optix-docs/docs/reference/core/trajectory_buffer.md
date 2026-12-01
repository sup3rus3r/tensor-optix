# tensor_optix.core.trajectory_buffer

## compute_gae

```python
def compute_gae(
    rewards: List[float],
    values: List[float],
    dones: List[bool],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    last_value: float = 0.0,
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
        propagate across the boundary. None (default) treats every done step
        as terminal.

    last_value: V(s_T) - critic estimate of the state immediately after the window.
        Pass 0.0 (default) when the window ended at a terminal state.
        Pass the critic's value of the post-window observation when the window ended
        mid-episode (truncated by window_size, not by env termination). This corrects
        the bootstrap at the rollout boundary. TFPPOAgent and TorchPPOAgent compute
        this automatically from EpisodeData.final_obs; callers that bypass the agent
        should supply it explicitly.

    Args:
        rewards:    per-step rewards, length T
        values:     V(s_t) from critic, length T
        dones:      terminated | truncated flags, length T
        gamma:      discount factor
        gae_lambda: GAE smoothing parameter (0 = TD(0), 1 = Monte Carlo)
        last_value: V(s_T) bootstrap for the post-window state (0.0 if terminal)
        n_envs:     number of interleaved parallel environments (default 1)

    Returns:
        advantages: np.ndarray shape [T], GAE-λ advantages
        returns:    np.ndarray shape [T], advantages + values (TD-λ targets for critic)
    """
```

## truncation_successors / resolve_truncation_values

```python
def truncation_successors(episode_data) -> Dict[int, Any]:
    """{t: observation after step t} for every step that ended by truncation
    (truncated and not terminated) whose post-cutoff observation the pipeline
    recorded in EpisodeData.truncation_obs. A truncated step without one is
    treated as terminal by the learners; this is logged once per process."""

def resolve_truncation_values(episode_data, critic_fn) -> Dict[int, float]:
    """{t: critic_fn(observation after step t)} for those steps; pass it to
    compute_gae(truncation_values=...)."""
```

## make_minibatches

```python
def make_minibatches(
    data: Dict[str, np.ndarray],
    minibatch_size: int,
    shuffle: bool = True,
) -> Generator[Dict[str, np.ndarray], None, None]:
    """
    Yield shuffled minibatch dicts from a flat rollout dict.

    All arrays in `data` must share the same first dimension (T steps).
    Yields ceil(T / minibatch_size) minibatches per call.

    Args:
        data:           dict of str → np.ndarray, all shape [T, ...]
        minibatch_size: number of samples per minibatch
        shuffle:        whether to shuffle indices before slicing

    Yields:
        dict with same keys, each value sliced to [minibatch_size, ...]
    """
```

Used internally by `TorchPPOAgent`, `TFPPOAgent`, and the neuroevo `GraphAgent` for PPO-style minibatch training.
