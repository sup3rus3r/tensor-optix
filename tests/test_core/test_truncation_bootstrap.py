"""
Time-limit truncation is not termination.

An episode cut by a time limit still has a future, worth V(state at the
cutoff). These tests pin down that every pipeline records that state and that
every learner bootstraps from it, while a true termination still zeroes the
future and nothing ever bootstraps from the next episode's first observation.
"""
import math
import queue
import threading

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
from gymnasium.spaces import Box, Discrete  # noqa: E402

from tensor_optix.core.replay_buffer import (  # noqa: E402
    PrioritizedReplayBuffer, window_transition_flags, window_transitions,
)
from tensor_optix.core.step_api import normalize_reset, normalize_step  # noqa: E402
from tensor_optix.core.trajectory_buffer import (  # noqa: E402
    compute_gae, resolve_truncation_values, truncation_successors,
)
from tensor_optix.core.types import EpisodeData  # noqa: E402
from tensor_optix.distributed.vtrace import compute_vtrace_targets  # noqa: E402
from tensor_optix.pipeline.batch_pipeline import BatchPipeline  # noqa: E402
from tensor_optix.pipeline.vector_pipeline import VectorBatchPipeline  # noqa: E402

LIMIT = 10                       # TimeLimit max_episode_steps
CUTOFF_OBS = np.array([1.0, 1.0], dtype=np.float32)   # observation the cutoff step returns
RESET_OBS = np.array([0.0, 1.0], dtype=np.float32)


class CountEnv(gym.Env):
    """obs = [k / 10, 1] after k steps; reward 1; terminates only at terminate_at."""

    def __init__(self, continuous=False, terminate_at=None):
        self.observation_space = Box(-10.0, 10.0, (2,), np.float32)
        self.action_space = Box(-1.0, 1.0, (1,), np.float32) if continuous else Discrete(2)
        self.terminate_at = terminate_at
        self.k = 0

    def _obs(self):
        return np.array([self.k / 10.0, 1.0], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.k = 0
        return self._obs(), {}

    def step(self, action):
        self.k += 1
        term = self.terminate_at is not None and self.k >= self.terminate_at
        return self._obs(), 1.0, term, False, {}


def limited(continuous=False, terminate_at=None):
    return gym.wrappers.TimeLimit(CountEnv(continuous, terminate_at), max_episode_steps=LIMIT)


class OldGymEnv:
    """gym < 0.26 API: reset -> obs, step -> (obs, reward, done, info); its own
    time limit at LIMIT steps reported through info["TimeLimit.truncated"]."""
    observation_space = Box(-10.0, 10.0, (2,), np.float32)
    action_space = Discrete(2)

    def __init__(self):
        self.k = 0

    def reset(self):
        self.k = 0
        return np.array([0.0, 1.0], dtype=np.float32)

    def step(self, action):
        self.k += 1
        obs = np.array([self.k / 10.0, 1.0], dtype=np.float32)
        done = self.k >= LIMIT
        return obs, 1.0, done, {"TimeLimit.truncated": True} if done else {}

    def close(self):
        pass


class ZeroAgent:
    def act(self, obs):
        return 0


def _window(env, window_size, agent=None):
    pipe = BatchPipeline(env=env, agent=agent or ZeroAgent(), window_size=window_size)
    pipe.setup()
    return next(pipe.episodes())


def _old_compute_gae(rewards, values, dones, gamma, lam, last_value=0.0, n_envs=1):
    """compute_gae as it was before truncation support (reference)."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    v = np.array(values, dtype=np.float32)
    lasts = np.broadcast_to(np.asarray(last_value, dtype=np.float32), (n_envs,)) if n_envs > 1 else None
    for e in range(n_envs):
        g = 0.0
        lv = float(lasts[e]) if lasts is not None else float(last_value)
        for pos, t in enumerate(reversed(list(range(e, T, n_envs)))):
            nnt = 1.0 - float(dones[t])
            nv = lv if pos == 0 else v[t + n_envs]
            d = rewards[t] + gamma * nv * nnt - v[t]
            g = d + gamma * lam * nnt * g
            adv[t] = g
    return adv, adv + v


# ---------------------------------------------------------------------------
# Step API normalisation
# ---------------------------------------------------------------------------

def test_normalize_step_maps_old_gym_time_limit_to_truncated():
    assert normalize_step((1, 0.5, True, {"TimeLimit.truncated": True}))[2:4] == (False, True)
    assert normalize_step((1, 0.5, True, {}))[2:4] == (True, False)
    assert normalize_step((1, 0.5, False, {}))[2:4] == (False, False)
    assert normalize_step((1, 0.5, False, True, {}))[2:4] == (False, True)
    assert normalize_reset("o") == ("o", {}) and normalize_reset(("o", {"a": 1})) == ("o", {"a": 1})


# ---------------------------------------------------------------------------
# GAE and V-trace
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_envs", [1, 3])
def test_compute_gae_unchanged_without_truncation_values(n_envs):
    rng = np.random.default_rng(0)
    T = 60
    r = rng.normal(size=T).tolist()
    v = rng.normal(size=T).tolist()
    d = (rng.random(T) < 0.15).tolist()
    last = rng.normal(size=n_envs).tolist() if n_envs > 1 else 0.7
    a_new, ret_new = compute_gae(r, v, d, 0.97, 0.9, last, n_envs=n_envs)
    a_old, ret_old = _old_compute_gae(r, v, d, 0.97, 0.9, last, n_envs=n_envs)
    np.testing.assert_array_equal(a_new, a_old)
    np.testing.assert_array_equal(ret_new, ret_old)


def test_compute_gae_bootstraps_truncated_steps_and_stops_the_trace():
    gamma, v_true = 0.99, 100.0          # reward 1 forever: V = 1 / (1 - gamma)
    T = 20
    dones = [t in (9, 19) for t in range(T)]
    adv, ret = compute_gae([1.0] * T, [v_true] * T, dones, gamma, 0.95, last_value=0.0,
                           truncation_values={9: v_true, 19: v_true})
    np.testing.assert_allclose(adv, 0.0, atol=1e-4)       # a perfect critic has zero advantage
    np.testing.assert_allclose(ret, v_true, atol=1e-4)
    # The cut also stops the trace: a huge advantage after the boundary must not leak back.
    rewards = [1.0] * T
    rewards[10] = 1000.0
    adv2, _ = compute_gae(rewards, [v_true] * T, dones, gamma, 0.95, truncation_values={9: v_true})
    assert abs(adv2[9]) < 1e-4


def test_compute_gae_truncation_ignores_non_done_entries():
    a1, _ = compute_gae([1.0] * 5, [0.5] * 5, [False] * 5, 0.9, 0.9, 0.3)
    a2, _ = compute_gae([1.0] * 5, [0.5] * 5, [False] * 5, 0.9, 0.9, 0.3, truncation_values={2: 99.0})
    np.testing.assert_array_equal(a1, a2)


def test_vtrace_bootstraps_truncated_steps():
    gamma, v_true, T = 0.99, 100.0, 20
    dones = np.array([t in (9, 19) for t in range(T)])
    values = np.full(T + 1, v_true, dtype=np.float32)
    values[10] = -50.0                    # V of the next episode's first state: must not be used at t=9
    lp = np.zeros(T, dtype=np.float32)
    tv = np.full(T, np.nan, dtype=np.float32)
    tv[[9, 19]] = v_true
    vs, adv = compute_vtrace_targets(np.ones(T, np.float32), values, lp, lp, dones, gamma=gamma,
                                     truncation_values=tv)
    assert vs[9] == pytest.approx(v_true, abs=1e-3) and adv[9] == pytest.approx(0.0, abs=1e-3)
    assert vs[19] == pytest.approx(v_true, abs=1e-3)
    # Without the bootstrap the cut step looks terminal (the old behaviour).
    vs0, _ = compute_vtrace_targets(np.ones(T, np.float32), values, lp, lp, dones, gamma=gamma)
    assert vs0[9] == pytest.approx(1.0, abs=1e-3)
    # All-NaN truncation values are identical to none.
    vs1, adv1 = compute_vtrace_targets(np.ones(T, np.float32), values, lp, lp, dones, gamma=gamma,
                                       truncation_values=np.full(T, np.nan))
    vs2, adv2 = compute_vtrace_targets(np.ones(T, np.float32), values, lp, lp, dones, gamma=gamma)
    np.testing.assert_array_equal(vs1, vs2)
    np.testing.assert_array_equal(adv1, adv2)


# ---------------------------------------------------------------------------
# Pipelines record the state at the cutoff
# ---------------------------------------------------------------------------

def test_batch_pipeline_records_cutoff_observation_mid_window():
    ep = _window(limited(), 25)
    assert [t for t, x in enumerate(ep.truncated) if x] == [9, 19]
    assert not any(ep.terminated)
    assert sorted(ep.truncation_obs) == [9, 19]
    for t in (9, 19):
        np.testing.assert_array_equal(ep.truncation_obs[t], CUTOFF_OBS)
        np.testing.assert_array_equal(ep.observations[t + 1], RESET_OBS)   # next row is the reset


def test_batch_pipeline_window_ending_exactly_on_a_cutoff():
    ep = _window(limited(), LIMIT)
    assert ep.truncated[-1] and ep.final_obs is None
    np.testing.assert_array_equal(ep.truncation_obs[LIMIT - 1], CUTOFF_OBS)


def test_batch_pipeline_terminations_are_not_bootstrapped():
    ep = _window(limited(terminate_at=4), 12)
    assert [t for t, x in enumerate(ep.terminated) if x] == [3, 7, 11]
    assert ep.truncation_obs is None
    assert truncation_successors(ep) == {}


def test_batch_pipeline_old_gym_time_limit():
    ep = _window(OldGymEnv(), 15)
    assert ep.truncated[LIMIT - 1] and not ep.terminated[LIMIT - 1]
    np.testing.assert_array_equal(ep.truncation_obs[LIMIT - 1], CUTOFF_OBS)


def test_vector_pipeline_records_cutoff_observation_per_env():
    pipe = VectorBatchPipeline([limited, limited], agent=ZeroAgent(), window_size=12)
    pipe.setup()
    try:
        ep = next(pipe.episodes())
    finally:
        pipe.teardown()
    # flat index = step * n_envs + env; both envs are cut at step 9.
    assert sorted(ep.truncation_obs) == [18, 19]
    for idx in (18, 19):
        np.testing.assert_array_equal(np.asarray(ep.truncation_obs[idx]), CUTOFF_OBS)
        np.testing.assert_array_equal(ep.observations[idx + 2], RESET_OBS)


def test_missing_cutoff_observation_falls_back_to_terminal():
    ep = EpisodeData(observations=np.zeros((3, 2)), actions=np.zeros(3), rewards=[1.0] * 3,
                     terminated=[False] * 3, truncated=[False, True, False], infos=[{}] * 3,
                     episode_id=0)
    assert truncation_successors(ep) == {}
    done, end = window_transition_flags(ep)
    assert done == [0.0, 1.0, 0.0] and end == [False, True, False]


# ---------------------------------------------------------------------------
# Replay: pairing, flags, n-step
# ---------------------------------------------------------------------------

def test_window_transitions_pair_cutoff_with_its_own_successor():
    ep = _window(limited(), 25)
    obs, pairs = window_transitions(ep)
    done, end = window_transition_flags(ep)
    by_t = dict(pairs[0])
    for t in (9, 19):
        np.testing.assert_array_equal(obs[by_t[t]], CUTOFF_OBS)     # never the reset observation
        assert done[t] == 0.0 and end[t] is True
    assert sum(done) == 0.0


def test_nstep_return_stops_at_cutoff_and_bootstraps_from_it():
    gamma = 0.5
    buf = PrioritizedReplayBuffer(capacity=100, n_step=3, gamma=gamma)
    o = [np.array([float(k)], dtype=np.float32) for k in range(6)]
    for t in range(5):                                  # steps 0..4, cut at step 4
        buf.push(o[t], 0, 1.0, o[t + 1], 0.0, episode_end=(t == 4))
    items = list(buf._uniform_buf)
    assert len(items) == 5                              # nothing left behind
    # (obs, action, G, next_obs, done, n)
    assert [it[5] for it in items] == [3, 3, 3, 2, 1]
    assert [float(it[3][0]) for it in items] == [3.0, 4.0, 5.0, 5.0, 5.0]
    assert all(it[4] == 0.0 for it in items)            # all bootstrap: gamma**n * V(next)
    assert items[3][2] == pytest.approx(1.0 + gamma)
    # The next episode never mixes into these returns.
    buf.push(np.array([100.0], np.float32), 0, 50.0, np.array([101.0], np.float32), 0.0)
    assert len(buf._uniform_buf) == 5


def test_nstep_default_episode_end_follows_done():
    buf = PrioritizedReplayBuffer(capacity=100, n_step=3, gamma=0.9)
    for t in range(2):
        buf.push(np.zeros(1), 0, 1.0, np.zeros(1), float(t == 1))
    assert len(buf._uniform_buf) == 2 and buf._uniform_buf[-1][4] == 1.0


def test_her_keeps_every_transition_of_a_cut_episode():
    from tensor_optix.core.her_buffer import HERReplayBuffer
    inner = PrioritizedReplayBuffer(capacity=1000, n_step=3, gamma=0.9)
    her = HERReplayBuffer(inner, k=1, strategy="final")
    T = 5
    obs = [np.array([t, 0.0, 9.0], np.float32) for t in range(T + 1)]
    her.store_episode(obs[:-1], [0] * T, [0.0] * T, obs[1:], [0.0] * T,
                      [np.array([t + 1.0]) for t in range(T)], lambda a, g, i: 0.0)
    assert len([it for it in inner._uniform_buf if float(it[0][2]) == 9.0]) == T


# ---------------------------------------------------------------------------
# Learners
# ---------------------------------------------------------------------------

def _capture_gae(monkeypatch, module):
    seen = {}
    real = module.compute_gae

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "compute_gae", spy)
    return seen


@pytest.mark.parametrize("framework", ["torch", "tf"])
def test_ppo_bootstraps_from_the_cutoff_state(monkeypatch, framework):
    if framework == "torch":
        pytest.importorskip("torch")
        import tensor_optix.algorithms.torch_ppo as mod
    else:
        pytest.importorskip("tensorflow")
        import tensor_optix.algorithms.tf_ppo as mod
    from tensor_optix.factory import make_agent
    env = limited()
    agent = make_agent(env, framework=framework, hidden_sizes=(16,), device="cpu") \
        if framework == "torch" else make_agent(env, framework=framework, hidden_sizes=(16,))
    seen = _capture_gae(monkeypatch, mod)
    ep = _window(env, 25, agent)
    if framework == "torch":
        import torch
        with torch.no_grad():
            expected = float(agent._critic(torch.as_tensor(CUTOFF_OBS[None])).squeeze())
    else:
        expected = float(agent._critic(CUTOFF_OBS[None]).numpy().squeeze())
    agent.learn(ep)
    tv = seen["truncation_values"]
    assert sorted(tv) == [9, 19]
    assert tv[9] == pytest.approx(expected, rel=1e-4, abs=1e-5)


def test_gaussian_ppo_bootstraps_from_the_cutoff_state(monkeypatch):
    pytest.importorskip("torch")
    import tensor_optix.algorithms.torch_ppo_continuous as mod
    from tensor_optix.factory import make_agent
    env = limited(continuous=True)
    agent = make_agent(env, algorithm="PPO", hidden_sizes=(16,), device="cpu")
    seen = _capture_gae(monkeypatch, mod)
    agent.learn(_window(env, 12, agent))
    assert sorted(seen["truncation_values"]) == [9]


def test_recurrent_ppo_cutoff_value_uses_the_episode_memory(monkeypatch):
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import tensor_optix.algorithms.torch_recurrent_ppo as mod
    from tensor_optix.core.types import HyperparamSet
    torch.manual_seed(0)
    rnn, actor, critic = nn.GRU(2, 8, batch_first=True), nn.Linear(8, 2), nn.Linear(8, 1)
    opt = torch.optim.Adam(list(rnn.parameters()) + list(actor.parameters()) + list(critic.parameters()))
    agent = mod.TorchRecurrentPPOAgent(rnn, actor, critic, 2, opt,
                                       HyperparamSet(params={"n_epochs": 1}, episode_id=0), device="cpu")
    seen = _capture_gae(monkeypatch, mod)
    ep = _window(limited(), 12, agent)
    # Expected: the GRU run from zero over the whole episode (steps 0..9), then the cutoff state.
    seq = np.vstack([np.asarray(ep.observations[:LIMIT], np.float32), CUTOFF_OBS[None]])
    with torch.no_grad():
        out, _ = rnn(torch.as_tensor(seq)[None])
        expected = float(critic(out[0, -1]).item())
    agent.learn(ep)
    assert sorted(seen["truncation_values"]) == [9]
    assert seen["truncation_values"][9] == pytest.approx(expected, rel=1e-4, abs=1e-5)


def test_graph_agent_bootstraps_from_the_cutoff_state(monkeypatch):
    pytest.importorskip("torch")
    import tensor_optix.neuroevo.agent.graph_agent as mod
    from tensor_optix.factory import make_agent
    env = limited()
    agent = make_agent(env, neuroevo=True, device="cpu")
    seen = _capture_gae(monkeypatch, mod)
    agent.learn(_window(env, 12, agent))
    assert sorted(seen["truncation_values"]) == [9]
    assert math.isfinite(seen["truncation_values"][9])


def _buffer_items(buf):
    return list(buf._uniform_buf) if buf._alpha == 0 else buf._tree_items_oldest_first()


@pytest.mark.parametrize("framework,algorithm,continuous", [
    ("torch", "SAC", True), ("torch", "TD3", True), ("torch", "DQN", False), ("torch", "RAINBOW", False),
    ("tf", "SAC", True), ("tf", "TD3", True), ("tf", "DQN", False),
])
def test_off_policy_stores_cutoff_as_bootstrapped_transition(framework, algorithm, continuous):
    pytest.importorskip("torch" if framework == "torch" else "tensorflow")
    from tensor_optix.factory import make_agent
    env = limited(continuous=continuous)
    kwargs = {"device": "cpu"} if framework == "torch" else {}
    agent = make_agent(env, algorithm=algorithm, framework=framework, hidden_sizes=(16,), **kwargs)
    # The window ends on a cutoff so n-step agents (Rainbow) have flushed every step.
    agent.learn(_window(env, 2 * LIMIT, agent))
    items = _buffer_items(agent._buffer)
    assert len(items) == 2 * LIMIT
    assert all(float(it[4]) == 0.0 for it in items)                      # no step was a termination
    to_cutoff = [it for it in items if np.allclose(np.asarray(it[3]).ravel()[:2], CUTOFF_OBS)]
    # Each cut step is stored with its real successor; with n-step returns the
    # n last steps of each episode bootstrap from it (k = n, ..., 1 steps).
    assert sorted(int(it[5]) for it in to_cutoff) == sorted(list(range(1, agent._buffer._n_step + 1)) * 2)


def test_off_policy_still_zeroes_true_terminations():
    pytest.importorskip("torch")
    from tensor_optix.factory import make_agent
    env = limited(terminate_at=4)
    agent = make_agent(env, algorithm="DQN", hidden_sizes=(16,), device="cpu")
    agent.learn(_window(env, 12, agent))
    items = _buffer_items(agent._buffer)
    assert sorted(i for i, it in enumerate(items) if float(it[4]) == 1.0) == [3, 7, 11]


def test_resolve_truncation_values_uses_the_critic_on_successors():
    ep = _window(limited(), 25)
    vals = resolve_truncation_values(ep, lambda o: float(np.sum(o)) * 10)
    assert vals == {9: pytest.approx(20.0), 19: pytest.approx(20.0)}


# ---------------------------------------------------------------------------
# PettingZoo pipelines
# ---------------------------------------------------------------------------

def _rps_seats(env, make_agent):
    from tensor_optix.multi_agent import SeatEnvView
    views, agents = {}, {}
    for aid in env.possible_agents:
        views[aid] = SeatEnvView(env, aid)
        agents[aid] = make_agent("PPO", views[aid], framework="torch", hidden_sizes=(16,), device="cpu")
    return views, agents


def test_parallel_pipeline_records_cutoff_observation():
    pytest.importorskip("pettingzoo")
    pytest.importorskip("torch")
    from pettingzoo.classic import rps_v2
    from tensor_optix.factory import make_agent
    from tensor_optix.multi_agent import ParallelMultiAgentPipeline
    env = rps_v2.parallel_env(max_cycles=5)
    env.reset()
    views, agents = _rps_seats(env, make_agent)
    pipe = ParallelMultiAgentPipeline(env=env, agents=agents, window_size=8, views=views)
    pipe.setup()
    window = next(pipe.episodes())
    for aid, ep in window.items():
        cut = [t for t, x in enumerate(ep.truncated) if x and not ep.terminated[t]]
        assert cut and sorted(ep.truncation_obs) == cut
        assert np.asarray(ep.truncation_obs[cut[0]]).shape == np.asarray(ep.observations[0]).shape
        agents[aid].learn(ep)
    env.close()


def test_aec_pipeline_records_cutoff_observation():
    pytest.importorskip("pettingzoo")
    pytest.importorskip("torch")
    from pettingzoo.classic import rps_v2
    from tensor_optix.factory import make_agent
    from tensor_optix.multi_agent import AECMultiAgentPipeline
    env = rps_v2.env(max_cycles=5)
    env.reset()
    views, agents = _rps_seats(env, make_agent)
    pipe = AECMultiAgentPipeline(env=env, agents=agents, window_size=16, views=views)
    pipe.setup()
    window = next(pipe.episodes())
    for aid, ep in window.items():
        cut = [t for t, x in enumerate(ep.truncated) if x and not ep.terminated[t]]
        assert cut and sorted(ep.truncation_obs) == cut
        agents[aid].learn(ep)
    env.close()


# ---------------------------------------------------------------------------
# IMPALA actor
# ---------------------------------------------------------------------------

def test_impala_actor_sends_cutoff_values():
    torch = pytest.importorskip("torch")
    import multiprocessing as mp
    import torch.nn as nn
    from tensor_optix.distributed.async_learner import _actor_loop
    torch.manual_seed(0)
    actor, critic = nn.Linear(2, 2), nn.Linear(2, 1)
    q, stop, counter = queue.Queue(), threading.Event(), mp.Value("l", 0)
    th = threading.Thread(target=_actor_loop,
                          args=(0, actor, critic, limited, 25, q, stop, counter, 0), daemon=True)
    th.start()
    traj = q.get(timeout=60)
    stop.set()
    th.join(timeout=30)
    tv = traj["truncation_values"]
    assert [t for t in range(25) if not np.isnan(tv[t])] == [9, 19]
    assert traj["dones"][9] and traj["dones"][19]
    with torch.no_grad():
        expected = float(critic(torch.as_tensor(CUTOFF_OBS[None])).squeeze())
    assert tv[9] == pytest.approx(expected, rel=1e-5, abs=1e-6)
