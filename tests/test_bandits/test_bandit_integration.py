"""Bandits in the framework: make_agent routing, the training loop, discovery probes and trials."""
import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from tensor_optix.bandits.envs import ContinuousContextualBandit, LinearContextualBandit  # noqa: E402
from tensor_optix.core.types import HyperparamSet  # noqa: E402
from tensor_optix.factory import make_agent  # noqa: E402


# ---------------------------------------------------------------------------
# make_agent
# ---------------------------------------------------------------------------

def test_make_agent_routes_bandit_algorithms():
    from tensor_optix.algorithms.linear_ts import LinearTSAgent
    from tensor_optix.algorithms.linucb import LinUCBAgent
    env = LinearContextualBandit(n_arms=4, dim=3)
    assert isinstance(make_agent("LINUCB", env), LinUCBAgent)
    assert isinstance(make_agent(env, algorithm="lints"), LinearTSAgent)
    a = make_agent("LINUCB", env)
    assert a.n_arms == 4 and a.context_dim == 3


def test_make_agent_neural_linear_both_action_types():
    pytest.importorskip("torch")
    from tensor_optix.algorithms.torch_neural_linear import TorchNeuralLinearAgent
    d = make_agent("NEURAL_LINEAR", LinearContextualBandit(n_arms=4, dim=3), hidden_sizes=(16,), device="cpu")
    c = make_agent("NEURAL_LINEAR", ContinuousContextualBandit(action_dim=2, dim=3), hidden_sizes=(16,),
                   device="cpu")
    assert isinstance(d, TorchNeuralLinearAgent) and d.discrete and d.n_arms == 4
    assert not c.discrete and c.action_dim == 2


def test_make_agent_bandit_errors_and_hyperparams():
    with pytest.raises(NotImplementedError, match="NEURAL_LINEAR"):
        make_agent("LINUCB", ContinuousContextualBandit())
    img = LinearContextualBandit()
    img.observation_space = gym.spaces.Box(0, 1, (8, 8, 3), np.float32)
    with pytest.raises(NotImplementedError, match="flat"):
        make_agent("LINTS", img)
    env = LinearContextualBandit()
    a = make_agent("LINUCB", env, hyperparams=HyperparamSet(params={"alpha": 0.3}, episode_id=0))
    assert a.get_hyperparams().params == {"alpha": 0.3, "lambda": 1.0}
    with pytest.raises(ValueError, match="no hyperparameters"):
        make_agent("LINUCB", env, hyperparams=HyperparamSet(params={"epsilon": 0.1}, episode_id=0))
    with pytest.raises(ValueError, match="neuroevo"):
        make_agent("LINUCB", env, neuroevo=True)


# ---------------------------------------------------------------------------
# training loop
# ---------------------------------------------------------------------------

def test_rl_optimizer_trains_a_bandit_agent(tmp_path):
    from tensor_optix.optimizer import RLOptimizer
    from tensor_optix.pipeline.batch_pipeline import BatchPipeline
    np.random.seed(0)
    env = LinearContextualBandit(n_arms=5, dim=5, noise=0.1, problem_seed=1)
    agent = make_agent("LINUCB", env)
    opt = RLOptimizer(agent=agent, pipeline=BatchPipeline(env=env, agent=agent, window_size=64),
                      max_episodes=60, checkpoint_dir=str(tmp_path / "ckpt"))
    opt.run()
    assert opt.best_snapshot is not None and opt.selection_report is not None
    probe = LinearContextualBandit(n_arms=5, dim=5, noise=0.1, problem_seed=1)
    X = np.random.default_rng(1).standard_normal((300, 5))
    regret = np.mean([probe.optimal_reward(x) - probe.expected_reward(x, agent.act_greedy(x)) for x in X])
    assert regret < 0.02                  # the restored best checkpoint is a near-optimal policy


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------

def test_probes_detect_a_contextual_bandit_and_not_cartpole():
    from tensor_optix.discovery.rl.probes import probe_env
    _, f_bandit, facts = probe_env(lambda: LinearContextualBandit(), LinearContextualBandit(),
                                   steps=2000, seed=0)
    assert facts["bandit"] is True
    assert any(f.id == "env.contextual_bandit" for f in f_bandit)
    assert "pomdp" not in facts
    _, f_cp, facts_cp = probe_env(lambda: gym.make("CartPole-v1"), gym.make("CartPole-v1"), steps=2000, seed=0)
    assert facts_cp["bandit"] is False
    assert not any(f.id == "env.contextual_bandit" for f in f_cp)


def test_discovery_trial_runs_bandit_algorithms():
    pytest.importorskip("torch")
    from tensor_optix.discovery.rl.trials import Variant, run_trial
    factory = lambda: LinearContextualBandit(n_arms=5, dim=5, noise=0.1, problem_seed=1)
    for alg in ("LINUCB", "LINTS", "NEURAL_LINEAR"):
        r = run_trial(factory, Variant(alg), wrappers={}, seed=0, steps=1500, window=64, eval_episodes=300)
        assert r.status == "ok", r.error
        assert r.score > 0.6, (alg, r.score)        # optimal ~0.9; random ~0
    a = run_trial(factory, Variant("LINTS"), wrappers={}, seed=3, steps=600, window=64, eval_episodes=200)
    b = run_trial(factory, Variant("LINTS"), wrappers={}, seed=3, steps=600, window=64, eval_episodes=200)
    assert a.score == b.score                       # seeded trials are reproducible


def test_discovery_rejects_bandit_family_on_a_non_bandit_env():
    from tensor_optix.discovery import Budget, discover
    with pytest.raises(ValueError, match="options"):
        discover(gym.make("CartPole-v1"), families=["linucb"], budget=Budget(time_s=60, env_steps=5000))


@pytest.mark.slow
def test_discovery_recommends_a_bandit_family_on_a_linear_bandit():
    from tensor_optix.discovery import Budget, discover
    rep = discover(lambda: LinearContextualBandit(n_arms=5, dim=5, noise=0.1, problem_seed=1), kind="rl",
                   budget=Budget(time_s=1800, env_steps=150_000), seed=0)
    assert rep.finding("env.contextual_bandit") is not None
    assert rep.profile.sections["trials"]["eval_episodes"] >= 1000
    assert rep.recommendation.family is not None
    # On a linear bandit the simplest adequate family is a linear bandit method.
    assert rep.recommendation.family.split(" ")[0] in ("LINUCB", "LINTS")
    assert not any(f.id in ("rl.rnd", "rl.recurrent") for f in rep.findings)
