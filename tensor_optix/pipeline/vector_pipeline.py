import numpy as np
from typing import Any, Callable, Generator, List, Optional

from tensor_optix.core.base_pipeline import BasePipeline
from tensor_optix.core.types import EpisodeData
from tensor_optix.core.reward_shape import EPISODE_RETURNS_KEY, EpisodeReturnTracker


class VectorBatchPipeline(BasePipeline):
    """
    Parallel environment pipeline using gymnasium.vector.

    Runs N environments simultaneously and collects rollouts from all of them
    in lockstep, dramatically increasing sample throughput compared to a single
    BatchPipeline. The yielded EpisodeData contains observations and actions
    from ALL envs interleaved: shape [window_size * n_envs, ...].

    Usage:
        import gymnasium as gym
        from tensor_optix.pipeline.vector_pipeline import VectorBatchPipeline

        env_fns = [lambda: gym.make("CartPole-v1")] * 8   # 8 parallel envs

        pipeline = VectorBatchPipeline(env_fns=env_fns, window_size=256)

        # Or use AsyncVectorEnv for CPU-bound envs (true parallelism):
        pipeline = VectorBatchPipeline(
            env_fns=env_fns,
            window_size=256,
            async_envs=True,
        )

    The PPO agent's act() will be called with a BATCHED observation of shape
    [n_envs, obs_dim] at each parallel step. Agents (TFPPOAgent etc.) handle
    single observations; for vector envs you should subclass and override act()
    to accept and return batched arrays, OR use window_size * n_envs steps with
    per-env act() calls (the default behavior here: we iterate per-env).

    window_size: steps collected PER ENV per yielded EpisodeData.
                 Total steps per yield = window_size * n_envs.
    async_envs:  use AsyncVectorEnv (subprocess) instead of SyncVectorEnv.
                 Requires env_fns to be picklable — each function is sent to a
                 subprocess via pickle. If any fn captures a large array, a
                 non-picklable object (lambda with a closure over a TF/Torch
                 model, etc.), setup() will detect this and fall back to
                 SyncVectorEnv with a warning rather than letting gymnasium
                 raise a confusing TypeError deep in multiprocessing.

    Note: each env resets automatically when it terminates/truncates. Episode
    boundaries are tracked per-env and merged into the flat yielded arrays.

    GAE correctness: the yielded EpisodeData.final_obs is a list of n_envs
    entries (one per env's observation after the window's last step, None
    for an env whose last step was terminal) rather than a single array, and
    EpisodeData.metadata["n_envs"] records the env count. PPO agents detect
    this and pass n_envs through to compute_gae(), which resets its
    recurrence at each env's own stride instead of treating neighbouring
    entries from different envs as consecutive timesteps of one trajectory.

    Time-limit cutoffs: EpisodeData.truncation_obs maps the flat index of every
    step that ended by truncation to the observation that env reached, read
    from info["final_obs"] (same-step autoreset, gymnasium >= 1.1) or from the
    step's returned observation (next-step autoreset, gymnasium 1.0). Learners
    bootstrap the future value of a cut-off episode from it.

    Warning — gym.Env method name collision:
        gymnasium's VectorEnv wrapper exposes close(), step(), reset(),
        render(), and seed() as its own methods. If your env class defines
        an *attribute* with any of those names, the wrapper's method is
        shadowed, causing confusing AttributeErrors or silent misbehaviour.
        Rename any conflicting env attributes before passing env_fns here.
    """

    def __init__(
        self,
        env_fns: List[Callable],
        agent=None,
        window_size: int = 256,
        async_envs: bool = False,
    ):
        self._env_fns    = env_fns
        self._n_envs     = len(env_fns)
        self._agent      = agent
        self._window_size = window_size
        self._async_envs  = async_envs
        self._vec_env     = None
        self._same_step_autoreset = True
        self._window_counter = 0
        self._return_tracker = EpisodeReturnTracker(self._n_envs)

    def set_agent(self, agent) -> None:
        self._agent = agent

    def setup(self) -> None:
        import gymnasium as gym
        import pickle
        if self._async_envs:
            # AsyncVectorEnv sends each fn to a subprocess via pickle.
            # Test picklability up front to produce a clear warning instead of
            # a confusing TypeError buried in multiprocessing machinery.
            unpicklable = False
            for fn in self._env_fns:
                try:
                    pickle.dumps(fn)
                except (pickle.PicklingError, AttributeError, TypeError) as exc:
                    import logging
                    logging.getLogger(__name__).warning(
                        "VectorBatchPipeline: env_fns are not picklable (%s). "
                        "Falling back to SyncVectorEnv. "
                        "Pass async_envs=False to silence this warning, or "
                        "restructure env_fns to avoid closures over unpicklable objects "
                        "(e.g. TensorFlow/PyTorch models, open file handles).",
                        exc,
                    )
                    unpicklable = True
                    break
            if unpicklable:
                self._async_envs = False

        # gymnasium >= 1.0 defaults to NEXT_STEP autoreset: the step *after* a
        # terminal step ignores the action and just returns the reset obs with
        # reward 0. Recording that as a transition feeds one junk sample per
        # episode into training. SAME_STEP (gymnasium >= 1.1) resets inside the
        # terminal step, so next_obs is already the new episode's first obs —
        # exactly what episodes() assumes.
        kwargs = {}
        autoreset_mode = getattr(gym.vector, "AutoresetMode", None)
        if autoreset_mode is not None:
            kwargs["autoreset_mode"] = autoreset_mode.SAME_STEP
        # SAME_STEP: a truncated env's final observation is in info["final_obs"]
        # and next_obs is already the reset one. NEXT_STEP (gymnasium 1.0):
        # next_obs is the final observation itself.
        self._same_step_autoreset = autoreset_mode is not None
        if self._async_envs:
            self._vec_env = gym.vector.AsyncVectorEnv(self._env_fns, **kwargs)
        else:
            self._vec_env = gym.vector.SyncVectorEnv(self._env_fns, **kwargs)

    def episodes(self) -> Generator[EpisodeData, None, None]:
        """
        Yield EpisodeData windows collected from all parallel envs.

        At each step, act() is called once PER ENV with each env's current obs
        (single obs, not batched). Results are concatenated across envs and
        steps into flat arrays of length window_size * n_envs.
        """
        obs_vec, _ = self._vec_env.reset()   # [n_envs, obs_dim]

        while True:
            all_obs       = []
            all_actions   = []
            all_rewards   = []
            all_terminated = []
            all_truncated  = []
            all_infos     = []
            truncation_obs = {}

            for _ in range(self._window_size):
                # Collect one action per env using the agent's act()
                step_actions = np.array([
                    self._agent.act(obs_vec[i]) for i in range(self._n_envs)
                ])

                next_obs_vec, reward_vec, term_vec, trunc_vec, info_vec = \
                    self._vec_env.step(step_actions)
                final_obs_info, final_mask = _final_observations(info_vec)

                for i in range(self._n_envs):
                    all_obs.append(obs_vec[i])
                    all_actions.append(step_actions[i])
                    all_rewards.append(float(reward_vec[i]))
                    all_terminated.append(bool(term_vec[i]))
                    all_truncated.append(bool(trunc_vec[i]))
                    all_infos.append(info_vec[i] if isinstance(info_vec, (list, tuple))
                                     else {})
                    if trunc_vec[i] and not term_vec[i]:
                        if final_mask is not None and bool(final_mask[i]):
                            truncation_obs[len(all_obs) - 1] = final_obs_info[i]
                        elif not self._same_step_autoreset:
                            truncation_obs[len(all_obs) - 1] = next_obs_vec[i]

                obs_vec = next_obs_vec

            # One final-obs entry per env: the observation immediately after
            # the window's last step for that env. None per-env when that
            # env's last step was terminal (dones[-n_envs + i] True) -- there
            # is no post-window state to bootstrap for an env that just ended.
            final_obs_vec = [
                None if (all_terminated[-self._n_envs + i] or all_truncated[-self._n_envs + i])
                else obs_vec[i]
                for i in range(self._n_envs)
            ]

            yield EpisodeData(
                observations=np.array(all_obs),
                actions=np.array(all_actions),
                rewards=all_rewards,
                terminated=all_terminated,
                truncated=all_truncated,
                infos=all_infos,
                episode_id=self._window_counter,
                final_obs=final_obs_vec,
                truncation_obs=truncation_obs or None,
                metadata={
                    "n_envs": self._n_envs,
                    # Full per-env returns of episodes that finished this window.
                    EPISODE_RETURNS_KEY: self._return_tracker.update(
                        all_rewards,
                        [t or tr for t, tr in zip(all_terminated, all_truncated)],
                    ),
                },
            )
            self._window_counter += 1

    def teardown(self) -> None:
        if self._vec_env is not None:
            self._vec_env.close()

    @property
    def is_live(self) -> bool:
        return False

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def steps_per_episode(self) -> int:
        """Env steps per yielded window (window_size per env × n_envs) — lets
        TrialOrchestrator convert a trial_steps budget into a window count,
        same contract as BatchPipeline.steps_per_episode."""
        return self._window_size * self._n_envs


def _final_observations(info):
    """(final observations, mask) from a vector env's step info, or
    (None, None) when no env finished on this step. gymnasium >= 1.1 uses
    "final_obs" / "_final_obs"; older releases "final_observation"."""
    if not isinstance(info, dict):
        return None, None
    for key in ("final_obs", "final_observation"):
        if key in info and ("_" + key) in info:
            return info[key], info["_" + key]
    return None, None
