"""LinUCB and linear Thompson sampling: exact statistics, learning, persistence, contract."""
import logging

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from tensor_optix.algorithms.linear_ts import LinearTSAgent  # noqa: E402
from tensor_optix.algorithms.linucb import LinUCBAgent  # noqa: E402
from tensor_optix.bandits.agent import ContextualBanditAgent, LinearArmStats  # noqa: E402
from tensor_optix.bandits.data import LoggedBanditData  # noqa: E402
from tensor_optix.bandits.envs import LinearContextualBandit  # noqa: E402
from tensor_optix.core.types import EpisodeData, HyperparamSet  # noqa: E402


def decision(x, a, r):
    return EpisodeData(observations=np.array([x]), actions=np.array([a]), rewards=[float(r)],
                       terminated=[True], truncated=[False], infos=[{}], episode_id=0)


def play(agent, env, T, seed=0):
    env.reset(seed=seed)
    regret = []
    for _ in range(T):
        x, _ = env.reset()
        a = agent.act(x)
        _, r, _, _, info = env.step(a)
        regret.append(info["regret"])
        agent.learn(decision(x, a, r))
    return np.array(regret)


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def test_arm_statistics_are_the_exact_ridge_posterior():
    rng = np.random.default_rng(0)
    st = LinearArmStats(n_arms=3, dim=4, lam=0.7)
    Z = rng.standard_normal((200, 4))
    A = rng.integers(0, 3, 200)
    R = rng.standard_normal(200)
    for s in range(0, 200, 17):                       # uneven batches
        st.update(Z[s:s + 17], A[s:s + 17], R[s:s + 17])
    for k in range(3):
        m = A == k
        Ak = 0.7 * np.eye(4) + Z[m].T @ Z[m]
        np.testing.assert_allclose(st.A_inv[k], np.linalg.inv(Ak), atol=1e-10)
        np.testing.assert_allclose(st.theta[k], np.linalg.solve(Ak, Z[m].T @ R[m]), atol=1e-10)
    st.set_lambda(3.0)
    m = A == 0
    np.testing.assert_allclose(st.theta[0], np.linalg.solve(3.0 * np.eye(4) + Z[m].T @ Z[m], Z[m].T @ R[m]),
                               atol=1e-10)


def test_thompson_draws_match_the_posterior():
    rng = np.random.default_rng(1)
    st = LinearArmStats(n_arms=2, dim=3, lam=1.0)
    Z = rng.standard_normal((400, 3))
    st.update(Z, np.zeros(400, dtype=int), Z @ np.array([1.0, -0.5, 0.2]) + 0.3 * rng.standard_normal(400))
    draws = st.sample_thetas(np.random.default_rng(2), 20000, a0=1.0, b0=1.0, v=1.0)[:, 0, :]
    np.testing.assert_allclose(draws.mean(0), st.theta[0], atol=0.01)
    a, b = st.noise_posterior(1.0, 1.0)
    expected_cov = (b[0] / (a[0] - 1.0)) * st.A_inv[0]          # E[sigma^2] A^{-1}
    np.testing.assert_allclose(np.cov(draws.T), expected_cov, rtol=0.1, atol=1e-5)
    assert np.sqrt(b[0] / (a[0] - 1.0)) == pytest.approx(0.3, rel=0.15)   # noise level recovered


# ---------------------------------------------------------------------------
# learning
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [LinUCBAgent, LinearTSAgent])
def test_regret_is_sublinear_and_far_below_random(cls):
    for seed in range(3):
        env = LinearContextualBandit(n_arms=5, dim=5, noise=0.1, problem_seed=seed)
        reg = play(cls(5, 5, seed=seed), env, 3000, seed=seed)
        rnd = play(_Random(5, seed), LinearContextualBandit(n_arms=5, dim=5, noise=0.1, problem_seed=seed),
                   1000, seed=seed)
        assert reg[2000:].sum() < 0.02 * rnd.sum()
        assert reg[2000:].sum() < reg[:1000].sum() / 5


class _Random:
    def __init__(self, k, seed):
        self.k, self.rng = k, np.random.default_rng(seed)

    def act(self, x):
        return int(self.rng.integers(self.k))

    def learn(self, ep):
        return {}


@pytest.mark.parametrize("cls", [LinUCBAgent, LinearTSAgent])
def test_fit_logged_reaches_the_optimal_policy(cls):
    env = LinearContextualBandit(n_arms=4, dim=3, noise=0.2, problem_seed=3)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 3))
    A = rng.integers(0, 4, 3000)
    R = np.einsum("nd,nd->n", X, env.theta[A]) + 0.2 * rng.standard_normal(3000)
    agent = cls(3, 4, seed=0).fit_logged(LoggedBanditData(X, A, R, np.full(3000, 0.25), n_actions=4))
    Xt = rng.standard_normal((500, 3))
    got = np.mean([env.expected_reward(x, agent.act_greedy(x)) for x in Xt])
    best = np.mean([env.optimal_reward(x) for x in Xt])
    assert best - got < 0.01


def test_action_probabilities():
    env = LinearContextualBandit(n_arms=3, dim=2, noise=0.1, problem_seed=0)
    ucb, ts = LinUCBAgent(2, 3, seed=0), LinearTSAgent(2, 3, seed=0)
    play(ucb, env, 500)
    play(ts, LinearContextualBandit(n_arms=3, dim=2, noise=0.1, problem_seed=0), 500)
    X = np.random.default_rng(1).standard_normal((50, 2))
    for P in (ucb.action_probs(X), ucb.action_probs(X, greedy=False), ts.action_probs(X),
              ts.action_probs(X, greedy=False, n_samples=500)):
        assert P.shape == (50, 3)
        np.testing.assert_allclose(P.sum(1), 1.0)
    greedy = ts.action_probs(X)
    assert set(np.unique(greedy)) <= {0.0, 1.0}
    np.testing.assert_array_equal(np.argmax(greedy, 1), [ts.act_greedy(x) for x in X])
    # After 500 decisions the Thompson policy mostly agrees with the greedy one.
    stoch = ts.action_probs(X, greedy=False, n_samples=500)
    assert np.mean(stoch[np.arange(50), np.argmax(greedy, 1)]) > 0.8


# ---------------------------------------------------------------------------
# agent contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [LinUCBAgent, LinearTSAgent])
def test_save_load_round_trip(cls, tmp_path):
    env = LinearContextualBandit(n_arms=4, dim=3, problem_seed=1)
    a = cls(3, 4, seed=0)
    play(a, env, 300)
    a.save_full_state(str(tmp_path / "s"))
    b = cls(3, 4, seed=99)
    b.load_full_state(str(tmp_path / "s"))
    X = np.random.default_rng(2).standard_normal((40, 3))
    np.testing.assert_allclose(a.predict_rewards(X), b.predict_rewards(X))
    assert [a.act(x) for x in X] == [b.act(x) for x in X]           # same RNG stream too
    assert b.decisions == 300 and b.get_hyperparams().params == a.get_hyperparams().params
    with pytest.raises(ValueError):
        LinUCBAgent(3, 4).load_weights(str(tmp_path / "s")) if cls is LinearTSAgent else \
            LinearTSAgent(3, 4).load_weights(str(tmp_path / "s"))


def test_hyperparameters_and_bounds():
    a = LinUCBAgent(3, 4, alpha=0.5, lam=2.0)
    assert a.get_hyperparams().params == {"alpha": 0.5, "lambda": 2.0}
    a.set_hyperparams(HyperparamSet(params={"alpha": 1.5, "lambda": 4.0}, episode_id=1))
    assert a.stats.lam == 4.0
    assert set(LinUCBAgent.default_param_bounds) <= set(a.get_hyperparams().params)
    assert set(LinearTSAgent.default_param_bounds) <= set(LinearTSAgent(3, 4).get_hyperparams().params)
    with pytest.raises(ValueError):
        a.set_hyperparams(HyperparamSet(params={"alpha": -1.0, "lambda": 1.0}, episode_id=1))
    with pytest.raises(ValueError):
        LinearTSAgent(3, 4, v=0.0)
    assert a.is_on_policy is False


def test_invalid_actions_and_dimensions():
    a = LinUCBAgent(3, 4)
    with pytest.raises(ValueError):
        a.learn(decision(np.zeros(3), 7, 1.0))
    with pytest.raises(ValueError):
        a.act(np.zeros(5))
    with pytest.raises(ValueError):
        a.fit_logged(LoggedBanditData(np.zeros((5, 3)), np.zeros((5, 2)), np.zeros(5)))   # continuous


def test_multi_step_episodes_warn_once(caplog):
    ContextualBanditAgent._warned_mdp = False
    a = LinUCBAgent(2, 3)
    ep = EpisodeData(observations=np.zeros((3, 2)), actions=np.array([0, 1, 2]), rewards=[1.0, 0.0, 1.0],
                     terminated=[False, False, True], truncated=[False] * 3, infos=[{}] * 3, episode_id=0)
    with caplog.at_level(logging.WARNING):
        a.learn(ep)
        a.learn(ep)
    assert sum("independent one-step decision" in r.message for r in caplog.records) == 1


def test_seed_follows_numpy_global_seed():
    np.random.seed(5)
    a = LinearTSAgent(2, 3)
    np.random.seed(5)
    b = LinearTSAgent(2, 3)
    x = np.ones(2)
    assert [a.act(x) for _ in range(20)] == [b.act(x) for _ in range(20)]


def test_onnx_export_matches(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    a = LinUCBAgent(3, 4, seed=0)
    play(a, LinearContextualBandit(n_arms=4, dim=3, problem_seed=1), 200)
    a.export_onnx(str(tmp_path / "linucb.onnx"))
    X = np.random.default_rng(0).standard_normal((10, 3)).astype(np.float32)
    out = ort.InferenceSession(str(tmp_path / "linucb.onnx")).run(None, {"context": X})[0]
    np.testing.assert_allclose(out, a.predict_rewards(X), atol=1e-4)
