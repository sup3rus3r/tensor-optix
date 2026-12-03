"""Logged bandit data and off-policy evaluation: validation, accuracy, refusals, calibration."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")

from tensor_optix.algorithms.linucb import LinUCBAgent  # noqa: E402
from tensor_optix.bandits import LoggedBanditData, estimate, estimate_propensities  # noqa: E402
from tensor_optix.bandits.envs import ContinuousContextualBandit, LinearContextualBandit  # noqa: E402

ENV = LinearContextualBandit(n_arms=4, dim=3, noise=0.5, problem_seed=2)


def softmax_logs(n, seed, temp=0.7):
    """Logs from a softmax logging policy tilted toward good arms (known propensities)."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, 3))
    S = temp * 1.5 * (X @ ENV.theta.T)
    P = np.exp(S - S.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    A = (P.cumsum(1) > r.random((n, 1))).argmax(1)
    R = np.einsum("nd,nd->n", X, ENV.theta[A]) + 0.5 * r.standard_normal(n)
    return LoggedBanditData(X, A, R, P[np.arange(n), A], n_actions=4), P


def optimal(X):
    return np.argmax(X @ ENV.theta.T, axis=1)


TRUE = float(np.mean(np.max(np.random.default_rng(99).standard_normal((400_000, 3)) @ ENV.theta.T, axis=1)))


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def test_logged_data_validation():
    with pytest.raises(ValueError):
        LoggedBanditData(np.zeros((3, 2)), np.array([0, 1]), np.zeros(3))                 # length mismatch
    with pytest.raises(ValueError):
        LoggedBanditData(np.zeros((3, 2)), np.array([0, 1, 2]), np.zeros(3), np.array([0.5, 0.0, 0.5]))
    with pytest.raises(ValueError):
        LoggedBanditData(np.zeros((3, 2)), np.array([0, 1, 2]), np.zeros(3), np.array([0.5, 1.5, 0.5]))
    with pytest.raises(ValueError):
        LoggedBanditData(np.zeros((3, 2)), np.array([0, 1, 5]), np.zeros(3), n_actions=3)
    with pytest.raises(ValueError):
        LoggedBanditData(np.full((3, 2), np.nan), np.array([0, 1, 2]), np.zeros(3))
    d = LoggedBanditData(np.zeros((4, 2)), np.array([0, 1, 2, 1]), np.zeros(4))
    assert d.discrete and d.n_actions == 3 and d.notes                                  # inferred, noted
    c = LoggedBanditData(np.zeros((4, 2)), np.zeros((4, 2)), np.zeros(4), np.ones(4) * 3.0)   # densities > 1 ok
    assert not c.discrete and c.action_dim == 2
    a, b = d.split(0.5, seed=0)
    assert a.n == 2 and b.n == 2 and sorted(a.actions.tolist() + b.actions.tolist()) == [0, 1, 1, 2]


def test_from_episode_data():
    from tensor_optix.core.types import EpisodeData
    ep = EpisodeData(observations=np.ones((3, 2)), actions=np.array([0, 2, 1]), rewards=[1.0, 0.0, 0.5],
                     terminated=[True] * 3, truncated=[False] * 3, infos=[{}] * 3, episode_id=0)
    d = LoggedBanditData.from_episode_data(ep, propensities=[0.5, 0.25, 0.25], n_actions=3)
    assert d.n == 3 and d.discrete and d.propensities.tolist() == [0.5, 0.25, 0.25]


# ---------------------------------------------------------------------------
# discrete estimators
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["ips", "snips", "dm", "dr"])
def test_discrete_estimators_are_close_to_the_truth(method):
    d, _ = softmax_logs(20_000, 1)
    r = estimate(optimal, d, method, n_boot=200)
    tol = 0.08 if method == "dm" else 4 * r.std_error           # DM: linear model is correct here
    assert abs(r.value - TRUE) < tol
    assert r.ci_low < r.value < r.ci_high
    if method != "dm":
        assert 0 < r.ess <= d.n and r.max_weight > 0


def test_correct_reward_model_makes_dm_exact_and_dr_tighter_than_ips():
    q = lambda X: X @ ENV.theta.T                                            # the true expected reward
    se = {"ips": [], "dr": []}
    for s in range(30):
        d, _ = softmax_logs(1500, 100 + s)
        assert abs(estimate(optimal, d, "dm", reward_model=q, n_boot=50).value -
                   np.mean(np.max(d.contexts @ ENV.theta.T, 1))) < 1e-9
        for m in se:
            se[m].append(estimate(optimal, d, m, reward_model=q, n_boot=100).std_error)
    # DR removes the reward signal from the weighted term, leaving only noise: on the same
    # data its standard error is below IPS's (reward noise 0.5 bounds how far below).
    assert np.all(np.array(se["dr"]) < np.array(se["ips"]))
    assert np.mean(se["dr"]) < 0.9 * np.mean(se["ips"])


def test_importance_weighting_requires_propensities():
    d, _ = softmax_logs(500, 3)
    bare = LoggedBanditData(d.contexts, d.actions, d.rewards, n_actions=4)
    for m in ("ips", "snips", "dr"):
        with pytest.raises(ValueError, match="propensities"):
            estimate(optimal, bare, m)
    r = estimate(optimal, bare, "dm", n_boot=50)
    assert any("model-based" in n for n in r.notes)


def test_clipping_is_reported():
    d, _ = softmax_logs(2000, 4)
    r = estimate(optimal, d, "ips", clip=1.5, n_boot=50)
    assert r.clipped > 0 and r.max_weight <= 1.5 and any("clipped" in n for n in r.notes)


def test_estimated_propensities_recover_the_logging_policy():
    d, P = softmax_logs(6000, 5)
    e = estimate_propensities(d)
    assert e.propensities_estimated and d.propensities_estimated is False
    assert np.corrcoef(e.propensities, d.propensities)[0, 1] > 0.97
    r = estimate(optimal, e, "dr", n_boot=100)
    assert r.propensities_estimated and any("estimated" in n for n in r.notes)
    assert abs(r.value - TRUE) < 0.1


def test_policy_inputs_are_validated():
    d, _ = softmax_logs(100, 6)
    with pytest.raises(ValueError):
        estimate(lambda X: np.full((len(X), 4), 0.5), d, "ips")              # rows do not sum to 1
    with pytest.raises(ValueError):
        estimate(lambda X: np.full(len(X), 9), d, "ips")                      # arm out of range
    with pytest.raises(ValueError):
        estimate(optimal, d, "magic")


def test_bandit_agent_as_policy_trained_and_evaluated_on_disjoint_logs():
    d, _ = softmax_logs(8000, 7)
    train, test = d.split(0.5, seed=0)
    agent = LinUCBAgent(3, 4, seed=0).fit_logged(train)
    r = estimate(agent, test, "dr", n_boot=300)
    Xb = np.random.default_rng(3).standard_normal((50_000, 3))
    true_greedy = np.mean((Xb @ ENV.theta.T)[np.arange(len(Xb)), agent.predict_rewards(Xb).argmax(1)])
    assert r.ci_low - 0.02 <= true_greedy <= r.ci_high + 0.02


# ---------------------------------------------------------------------------
# continuous
# ---------------------------------------------------------------------------

CENV = ContinuousContextualBandit(action_dim=1, dim=2, noise=0.1, problem_seed=3)


def continuous_logs(n, seed, sd=0.4):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, 2))
    mean = 0.5 * np.tanh(X @ CENV.W.T)
    A = mean + sd * r.standard_normal((n, 1))                     # unclipped: exact Gaussian density
    mu = np.exp(-0.5 * ((A - mean) / sd) ** 2).ravel() / (sd * np.sqrt(2 * np.pi))
    opt = np.tanh(X @ CENV.W.T)
    R = -np.sum((A - opt) ** 2, axis=1) + 0.1 * r.standard_normal(n)
    return LoggedBanditData(X, A, R, mu)


def test_continuous_kernel_bias_shrinks_with_bandwidth():
    target = lambda X: 0.8 * np.tanh(X @ CENV.W.T)
    Xb = np.random.default_rng(0).standard_normal((200_000, 2))
    true = float(np.mean(-np.sum((0.2 * np.tanh(Xb @ CENV.W.T)) ** 2, axis=1)))
    d = continuous_logs(40_000, 1)
    wide = estimate(target, d, "snips", bandwidth=0.3, n_boot=100)
    narrow = estimate(target, d, "snips", bandwidth=0.05, n_boot=100)
    # reward -(a - a*)^2 smoothed by N(0, h^2) loses h^2: bias ~ -h^2
    assert abs(wide.value - (true - 0.09)) < 0.02
    assert abs(narrow.value - true) < abs(wide.value - true)
    assert narrow.bandwidth == [0.05] and any("kernel" in n for n in narrow.notes)
    auto = estimate(target, d, "ips", n_boot=50)
    assert auto.bandwidth and auto.bandwidth[0] > 0


def test_continuous_agent_policy_runs():
    torch = pytest.importorskip("torch")  # noqa: F841
    from tensor_optix.algorithms.torch_neural_linear import TorchNeuralLinearAgent
    d = continuous_logs(600, 2)
    agent = TorchNeuralLinearAgent(2, action_low=[-1.0], action_high=[1.0], seed=0, n_candidates=32,
                                   cem_iters=1, refit_every=10_000)
    agent.fit_logged(d)
    for m in ("ips", "dm", "dr"):
        r = estimate(agent, d, m, n_boot=20)
        assert np.isfinite(r.value)
    r = estimate(agent, d, "ips", greedy=False, n_policy_samples=3, n_boot=20)
    assert any("draws per context" in n for n in r.notes)


# ---------------------------------------------------------------------------
# calibration (slow)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("method", ["ips", "snips", "dr"])
def test_confidence_intervals_cover_at_the_nominal_rate(method):
    N = 200
    hits = sum(
        (lambda r: r.ci_low <= TRUE <= r.ci_high)(estimate(optimal, softmax_logs(1500, 1000 + s)[0], method,
                                                           n_boot=300, seed=s))
        for s in range(N)
    )
    # Nominal 95% coverage: misses ~ Binomial(200, 0.05), mean 10, sd 3.1. Fail only beyond
    # about 4 sd (more than 22 misses), i.e. clear undercoverage, not sampling error.
    assert N - hits <= 22
