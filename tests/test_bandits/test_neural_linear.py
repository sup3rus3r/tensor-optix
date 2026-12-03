"""NeuralLinear: nonlinear discrete arms, continuous actions, persistence, RNG hygiene."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from tensor_optix.algorithms.linucb import LinUCBAgent  # noqa: E402
from tensor_optix.algorithms.torch_neural_linear import TorchNeuralLinearAgent  # noqa: E402
from tensor_optix.bandits.data import LoggedBanditData  # noqa: E402
from tensor_optix.bandits.envs import ContinuousContextualBandit, NonlinearContextualBandit  # noqa: E402
from tensor_optix.core.types import EpisodeData, HyperparamSet  # noqa: E402


def play(agent, env, T, seed=0):
    env.reset(seed=seed)
    regret = []
    for _ in range(T):
        x, _ = env.reset()
        a = agent.act(x)
        _, r, _, _, info = env.step(a)
        regret.append(info["regret"])
        agent.learn(EpisodeData(observations=np.array([x]), actions=np.array([a]), rewards=[r],
                                terminated=[True], truncated=[False], infos=[{}], episode_id=0))
    return np.array(regret)


def continuous_agent(env, seed=0, **kw):
    return TorchNeuralLinearAgent(env.dim, action_low=env.action_space.low, action_high=env.action_space.high,
                                  seed=seed, **kw)


def test_learns_nonlinear_arms_a_linear_model_cannot():
    env = NonlinearContextualBandit(problem_seed=1)
    nl = play(TorchNeuralLinearAgent(2, n_arms=4, seed=0), env, 3000)
    lin = play(LinUCBAgent(2, 4, seed=0), NonlinearContextualBandit(problem_seed=1), 3000)
    assert nl[2000:].sum() < 0.1 * lin[2000:].sum()


def test_continuous_actions_approach_the_optimum():
    env = ContinuousContextualBandit(problem_seed=1)
    agent = continuous_agent(env)
    play(agent, env, 3000)
    X = np.random.default_rng(5).standard_normal((200, env.dim))
    A = agent.greedy_actions(X)
    assert np.all(A >= -1.0) and np.all(A <= 1.0)
    regret = np.mean([env.optimal_reward(x) - env.expected_reward(x, a) for x, a in zip(X, A)])
    assert regret < 0.05                     # optimum 0; a random action loses ~0.7 on average


def test_fit_logged_continuous():
    env = ContinuousContextualBandit(problem_seed=2)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, env.dim))
    A = rng.uniform(-1, 1, (3000, env.action_dim))
    R = np.array([env.expected_reward(x, a) for x, a in zip(X, A)]) + 0.05 * rng.standard_normal(3000)
    agent = continuous_agent(env, refit_every=500, train_steps=300)
    agent.fit_logged(LoggedBanditData(X, A, R, np.full(3000, 0.25), action_low=-1, action_high=1))
    assert agent.refits >= 1
    Xt = rng.standard_normal((100, env.dim))
    regret = np.mean([-env.expected_reward(x, a) for x, a in zip(Xt, agent.greedy_actions(Xt))])
    assert regret < 0.1


def test_round_trip_and_full_state(tmp_path):
    env = NonlinearContextualBandit(problem_seed=1)
    a = TorchNeuralLinearAgent(2, n_arms=4, seed=0)
    play(a, env, 400)
    a.save_full_state(str(tmp_path / "s"))
    b = TorchNeuralLinearAgent(2, n_arms=4, seed=7)
    b.load_full_state(str(tmp_path / "s"))
    X = np.random.default_rng(1).standard_normal((30, 2))
    np.testing.assert_allclose(a.predict_rewards(X), b.predict_rewards(X), atol=1e-6)
    assert [a.act(x) for x in X] == [b.act(x) for x in X]
    assert len(b._R) == len(a._R) == 400 and b.refits == a.refits


def test_construction_leaves_the_global_torch_rng_alone():
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    TorchNeuralLinearAgent(4, n_arms=3, seed=0)
    assert torch.equal(torch.rand(3), expected)


def test_policy_queries_and_errors():
    env = ContinuousContextualBandit(problem_seed=1)
    c = continuous_agent(env, n_candidates=64, cem_iters=1)
    X = np.random.default_rng(0).standard_normal((5, env.dim))
    assert c.policy_sample(X).shape == (5, 1, env.action_dim)
    assert c.policy_sample(X, n_samples=3, greedy=False).shape == (5, 3, env.action_dim)
    np.testing.assert_allclose(c.greedy_actions(X), c.greedy_actions(X))      # deterministic
    with pytest.raises(ValueError):
        c.action_probs(X)
    d = TorchNeuralLinearAgent(env.dim, n_arms=3, seed=0)
    np.testing.assert_allclose(d.action_probs(X).sum(1), 1.0)
    with pytest.raises(ValueError):
        d.policy_sample(X)
    with pytest.raises(ValueError):
        TorchNeuralLinearAgent(3)                                               # neither arms nor bounds
    with pytest.raises(ValueError):
        TorchNeuralLinearAgent(3, action_low=[-np.inf], action_high=[1.0])
    with pytest.raises(NotImplementedError):
        c.export_onnx("x.onnx")


def test_hyperparameters_reach_the_optimizer():
    a = TorchNeuralLinearAgent(3, n_arms=3, seed=0)
    hp = a.get_hyperparams()
    hp.params["learning_rate"] = 5e-3
    a.set_hyperparams(hp)
    assert a.optimizer.param_groups[0]["lr"] == 5e-3
    assert set(TorchNeuralLinearAgent.default_param_bounds) <= set(hp.params)
    with pytest.raises(ValueError):
        a.set_hyperparams(HyperparamSet(params={**hp.params, "v": 0.0}, episode_id=0))
