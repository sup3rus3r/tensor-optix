"""Expression Discovery for environments: observation wrapper, budget refusal, build, slow power test."""
import os
import sys

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.masked_cartpole import MaskedCartPoleEnv  # noqa: E402

from tensor_optix.discovery import Budget, discover  # noqa: E402
from tensor_optix.discovery.findings import Action, Category, Evidence, Finding, Severity  # noqa: E402
from tensor_optix.discovery.ml.expr.grammar import Node  # noqa: E402
from tensor_optix.discovery.rl import env as E  # noqa: E402


def _diff_spec():
    tree = Node("diff", (Node.col("obs_0"),), 1).to_dict()
    return {"trees": [tree], "mean": [0.0], "std": [0.1], "lookback": 1}


def test_expression_observation_is_past_only_and_resets_per_episode():
    env = E.make_wrapped(lambda: gym.make("CartPole-v1"), {"obs_expressions": _diff_spec()})
    assert env.observation_space.shape == (5,)
    o0 = E.reset(env, seed=0)
    assert o0.shape == (5,) and o0[4] == 0.0                       # no history yet -> 0
    raw = [o0[0]]
    for _ in range(5):
        o, *_ = E.step(env, 1)
        raw.append(o[0])
        assert np.isclose(o[4], np.clip((raw[-1] - raw[-2]) / 0.1, -10, 10), atol=1e-5)
    o_new = E.reset(env, seed=1)
    assert o_new[4] == 0.0                                          # history cleared at episode start


def test_wrapper_composes_with_normalisation():
    w = {"obs_expressions": _diff_spec(), "obs_normalize": {"mean": [0.0] * 4, "std": [2.0] * 4}}
    env = E.make_wrapped(lambda: gym.make("CartPole-v1"), w)
    assert env.observation_space.shape == (5,)
    o = E.reset(env, seed=0)
    assert o.shape == (5,)


def test_rl_build_applies_accepted_expression():
    from tensor_optix.discovery.rl.build import build_rl
    from tensor_optix.discovery.schema import DiscoveryReport, Profile, Recommendation
    spec = _diff_spec()
    f = Finding(id="rl.expression:abc", category=Category.FEATURES, severity=Severity.ADVISORY, statement="x",
                evidence=(Evidence(test="t"),), confidence="moderate", confidence_basis="b",
                suggested_action=Action("add_feature_family", {"family": "expression", "domain": "rl", **spec}))
    rep = DiscoveryReport(domain="rl", profile=Profile(domain="rl"), findings=[f],
                          recommendation=Recommendation(family="PPO", config={"algorithm": "PPO"},
                                                        verdict="clear_winner", metric="return"))
    rep.accept(f.id)
    sol = build_rl(rep)
    assert sol.obs_expressions["trees"] == spec["trees"] and "rl.expression:abc" in sol.applied
    env = sol.make_env(lambda: gym.make("CartPole-v1"))
    agent = sol.make_agent(env, hidden_sizes=(16, 16), device="cpu")
    assert agent.act(E.reset(env, seed=0)) in (0, 1)


def test_stage_refuses_when_the_budget_cannot_pay_for_confirmation():
    rep = discover(gym.make("CartPole-v1"), families=["ppo"], seed=0, expressions=True,
                   budget=Budget(time_s=300, env_steps=14_000))
    ex = rep.profile.sections["features"]["expressions"]
    assert ex["status"] == "insufficient_confirmation_data"
    assert rep.finding("limitation.expression_confirmation") is not None
    assert "Not run" in rep.to_html()


@pytest.mark.slow
def test_history_expression_helps_masked_cartpole():
    rep = discover(MaskedCartPoleEnv, kind="rl", families=["ppo"], seed=0, expressions=True,
                   budget=Budget(time_s=3000, env_steps=400_000))
    ex = rep.profile.sections["features"]["expressions"]
    assert ex["status"] == "ok"
    temporal = [t for t in ex["top_screened"] if any(op in t["expression"] for op in ("diff", "lag", "rmean"))]
    assert temporal                                     # the screen finds velocity-like history features
