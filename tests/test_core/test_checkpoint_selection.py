"""
Best-checkpoint selection: grace period, rolling-mean selection score, the
collapse guard, and one score shared by the loop, the registry and
PolicyManager.

A single evaluation of a barely trained policy is mostly luck. Under the old
rule the cold-start baseline was always saved as best and every later policy
had to beat one noisy number, while rollback, spawning and run() restored it.
"""
import json
import os

import pytest

from conftest import DummyAgent, DummyEvaluator, DummyPipeline
from tensor_optix.core.backoff_scheduler import BackoffScheduler
from tensor_optix.core.checkpoint_registry import CheckpointRegistry
from tensor_optix.core.loop_controller import LoopController
from tensor_optix.core.policy_manager import PolicyManager
from tensor_optix.core.types import EvalMetrics, HyperparamSet
from tensor_optix.optimizers.backoff_optimizer import BackoffOptimizer


class StampAgent(DummyAgent):
    """Weights record the episode they were last trained on, so a restore is visible."""

    def learn(self, episode_data):
        self.learn_calls += 1
        self._weights = {"w": float(episode_data.episode_id)}
        return {"loss": 0.5}


def scores_to_sequence(scores):
    return [[float(s)] for s in scores]


def run_loop(tmp_path, scores, **kwargs):
    agent = StampAgent()
    registry = CheckpointRegistry(str(tmp_path / "ckpt"), max_snapshots=kwargs.pop("max_snapshots", 50))
    controller = LoopController(
        agent=agent,
        evaluator=DummyEvaluator(),
        optimizer=BackoffOptimizer(),
        pipeline=DummyPipeline(rewards_sequence=scores_to_sequence(scores)),
        checkpoint_registry=registry,
        backoff_scheduler=BackoffScheduler(base_interval=1, backoff_factor=1.0,
                                           plateau_threshold=500, dormant_threshold=1000),
        max_episodes=len(scores),
        **kwargs,
    )
    controller.run()
    return controller, agent, registry


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------

def test_legacy_settings_reproduce_the_old_rule(tmp_path):
    # grace 0 / window 1: the cold start is saved, and a later single spike wins.
    c, _, _ = run_loop(tmp_path, [100.0] + [10.0] * 9, checkpoint_grace=0, checkpoint_avg_window=1)
    assert c.best_snapshot.episode_id == 0 and c.best_snapshot.rank_score == 100.0
    c2, _, _ = run_loop(tmp_path / "b", [10.0] * 5 + [95.0] + [60.0] * 10,
                        checkpoint_grace=0, checkpoint_avg_window=1)
    assert c2.best_snapshot.episode_id == 5 and c2.best_snapshot.rank_score == 95.0


def test_cold_start_baseline_never_wins_by_default(tmp_path):
    c, agent, _ = run_loop(tmp_path, [100.0] + [10.0] * 19)
    assert c.best_snapshot is not None
    assert c.best_snapshot.episode_id != 0
    # grace = evaluations 0..9; first full average of 5 at evaluation 14.
    assert c.best_snapshot.episode_id == 14
    assert c.best_snapshot.rank_score == pytest.approx(10.0)
    assert agent._weights["w"] == 14.0                       # run() restored that snapshot


def test_run_ending_inside_grace_keeps_current_weights(tmp_path):
    c, agent, registry = run_loop(tmp_path, [100.0] + [10.0] * 7)
    assert c.best_snapshot is None
    assert registry._load_manifest() == []                  # nothing was saved
    assert agent._weights["w"] == 7.0                       # final weights, not the baseline


def test_single_spike_is_averaged_not_crowned(tmp_path):
    # Post-grace: steady 10s, one 50 spike, then a sustained 20.
    scores = [10.0] * 10 + [10.0] * 5 + [50.0] + [10.0] * 4 + [20.0] * 10
    c, _, _ = run_loop(tmp_path, scores)
    # The spike's window averages (4*10 + 50) / 5 = 18 -- not 50 -- and the
    # sustained 20s (average 20) displace it.
    assert c.best_snapshot.rank_score == pytest.approx(20.0)
    assert c.best_snapshot.eval_metrics.primary_score == 20.0


def test_collapse_guard_blocks_saving_a_policy_that_just_dropped(tmp_path):
    # Post-grace scores: 10, 30, 30, 30, 30 -> average 26 is the first best (eval 14).
    # Eval 15 scores 20: the window average rises to 28, but the policy itself
    # is below the best average, so it must not be saved. Eval 16 (30) is.
    scores = [5.0] * 10 + [10.0, 30.0, 30.0, 30.0, 30.0, 20.0, 30.0]
    saved = []

    class Spy:
        def on_improvement(self, snapshot):
            saved.append((snapshot.episode_id, snapshot.rank_score))

    run_loop(tmp_path, scores, callbacks=[Spy()])
    assert saved == [(14, pytest.approx(26.0)), (16, pytest.approx(28.0))]


def test_selection_score_events_and_property(tmp_path):
    seen = []

    class Spy:
        def on_selection_score(self, episode_id, score):
            seen.append((episode_id, score))

    c, _, _ = run_loop(tmp_path, [1.0] * 10 + [2.0, 4.0, 6.0, 8.0, 10.0, 12.0], callbacks=[Spy()])
    assert [s for _, s in seen[:14]] == [None] * 14
    assert seen[14] == (14, pytest.approx(6.0))
    assert seen[15] == (15, pytest.approx(8.0))
    assert c.selection_score == pytest.approx(8.0)


def test_invalid_settings_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_loop(tmp_path, [1.0] * 3, checkpoint_grace=-1)
    with pytest.raises(ValueError):
        run_loop(tmp_path, [1.0] * 3, checkpoint_avg_window=0)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def _save(registry, agent, primary, selection=None, episode=0):
    agent._weights = {"w": float(episode)}
    m = EvalMetrics(primary_score=primary, metrics={}, episode_id=episode)
    return registry.save(agent, m, agent.get_hyperparams(), selection_score=selection)


def test_registry_ranks_by_selection_score(tmp_path):
    reg = CheckpointRegistry(str(tmp_path / "r"))
    agent = DummyAgent()
    _save(reg, agent, primary=500.0, selection=10.0, episode=1)    # high training score, low selection
    _save(reg, agent, primary=1.0, selection=20.0, episode=2)
    fresh = CheckpointRegistry(str(tmp_path / "r"))                  # another object on the same dir
    snap = fresh.load_best(agent)
    assert snap.episode_id == 2 and snap.rank_score == 20.0
    assert agent._weights["w"] == 2.0


def test_registry_reads_manifests_without_selection_score(tmp_path):
    reg = CheckpointRegistry(str(tmp_path / "r"))
    agent = DummyAgent()
    _save(reg, agent, primary=5.0, episode=1)
    _save(reg, agent, primary=9.0, episode=2)
    # Strip the new keys, as a manifest written by an earlier version.
    path = os.path.join(str(tmp_path / "r"), "manifest.json")
    manifest = json.load(open(path))
    for e in manifest:
        e.pop("selection_score")
        meta = os.path.join(e["snapshot_dir"], "metadata.json")
        d = json.load(open(meta))
        d.pop("selection_score")
        json.dump(d, open(meta, "w"))
    json.dump(manifest, open(path, "w"))
    snap = CheckpointRegistry(str(tmp_path / "r")).load_best(agent)
    assert snap.episode_id == 2 and snap.selection_score is None and snap.rank_score == 9.0


def test_pruning_never_deletes_the_best(tmp_path):
    reg = CheckpointRegistry(str(tmp_path / "r"), max_snapshots=3)
    agent = DummyAgent()
    best = _save(reg, agent, primary=0.0, selection=100.0, episode=0)
    for k in range(1, 8):
        _save(reg, agent, primary=0.0, selection=float(k), episode=k)
    manifest = reg._load_manifest()
    assert len(manifest) == 3
    assert best.snapshot_id in {e["snapshot_id"] for e in manifest}
    assert os.path.isdir(os.path.dirname(best.weights_path))
    assert [e["episode_id"] for e in manifest] == [0, 6, 7]


def test_registry_load_restores_a_specific_snapshot(tmp_path):
    reg = CheckpointRegistry(str(tmp_path / "r"))
    agent = DummyAgent()
    first = _save(reg, agent, primary=1.0, selection=1.0, episode=1)
    _save(reg, agent, primary=2.0, selection=2.0, episode=2)
    reg.load(agent, first)
    assert agent._weights["w"] == 1.0


# ---------------------------------------------------------------------------
# PolicyManager
# ---------------------------------------------------------------------------

def _callback(tmp_path, agent, factory=None):
    reg = CheckpointRegistry(str(tmp_path / "pm"))
    pm = PolicyManager(reg, max_spawns=3)
    return pm.as_callback(agent, agent_factory=factory), reg


def test_policy_manager_does_nothing_at_dormant_before_any_best(tmp_path):
    agent = DummyAgent()
    agent._weights = {"w": 42.0}
    made = []
    cb, reg = _callback(tmp_path, agent, factory=lambda: made.append(1) or DummyAgent())
    # A snapshot left in the directory by another run must not be restored.
    other = DummyAgent()
    _save(reg, other, primary=999.0, selection=999.0, episode=7)
    cb.on_selection_score(3, None)
    cb.on_dormant(3)
    assert agent._weights["w"] == 42.0
    assert made == [] and cb.consume_dormant_resume() is False


def test_policy_manager_rolls_back_to_the_loops_own_best(tmp_path):
    agent = DummyAgent()
    cb, reg = _callback(tmp_path, agent)
    other = DummyAgent()
    _save(reg, other, primary=999.0, selection=999.0, episode=7)    # another run's snapshot
    loop_best = _save(reg, agent, primary=1.0, selection=50.0, episode=20)
    agent._weights = {"w": 99.0}
    cb.on_improvement(loop_best)
    cb.on_selection_score(30, 40.0)                                    # current is worse
    cb.on_dormant(30)
    assert agent._weights["w"] == 20.0                                 # the loop's best, not episode 7


def test_policy_manager_keeps_weights_when_current_is_not_worse(tmp_path):
    agent = DummyAgent()
    cb, reg = _callback(tmp_path, agent)
    loop_best = _save(reg, agent, primary=1.0, selection=50.0, episode=20)
    agent._weights = {"w": 99.0}
    cb.on_improvement(loop_best)
    cb.on_selection_score(30, 50.0)
    cb.on_dormant(30)
    assert agent._weights["w"] == 99.0


def test_spawned_variant_clones_the_loops_best(tmp_path):
    agent = DummyAgent()
    shells = []

    def factory():
        a = DummyAgent()
        shells.append(a)
        return a

    cb, reg = _callback(tmp_path, agent, factory=factory)
    _save(reg, DummyAgent(), primary=999.0, selection=999.0, episode=7)
    loop_best = _save(reg, agent, primary=1.0, selection=50.0, episode=20)
    cb.on_improvement(loop_best)
    cb.on_selection_score(30, 60.0)
    cb.on_dormant(30)
    assert len(shells) == 1 and shells[0]._weights["w"] == 20.0
    assert cb.consume_dormant_resume() is True


def test_policy_manager_without_selection_events_uses_evolve(tmp_path):
    # A driver that never reports selection scores keeps the previous behaviour.
    agent = DummyAgent()
    cb, reg = _callback(tmp_path, agent)
    _save(reg, agent, primary=10.0, episode=3)
    agent._weights = {"w": 99.0}
    cb.on_episode_end(5, EvalMetrics(primary_score=1.0, metrics={}, episode_id=5))
    cb.on_dormant(5)
    assert agent._weights["w"] == 3.0


# ---------------------------------------------------------------------------
# MultiAgentRunner (same rule, per seat)
# ---------------------------------------------------------------------------

def _seat_run(tmp_path, scores, **kwargs):
    from tensor_optix.multi_agent.multi_agent_runtime import MultiAgentRunner
    agent = StampAgent()
    runner = MultiAgentRunner(pipeline=object(), agents={"p0": agent}, optimizer=None,
                              checkpoint_dir=str(tmp_path / "ma"), max_snapshots=50, **kwargs)
    seat = runner._seats["p0"]
    for w, s in enumerate(scores):
        agent._weights = {"w": float(w)}
        runner._update_seat(seat, EvalMetrics(primary_score=float(s), metrics={}, episode_id=w), w)
    return runner, seat, agent


def test_multi_agent_seat_first_score_never_wins(tmp_path):
    _, seat, _ = _seat_run(tmp_path, [100.0] + [10.0] * 19)
    assert seat.best_snapshot is not None and seat.best_snapshot.episode_id == 14
    assert seat.best_score == pytest.approx(10.0)


def test_multi_agent_seat_legacy_rule(tmp_path):
    _, seat, _ = _seat_run(tmp_path, [100.0] + [10.0] * 9, checkpoint_grace=0, checkpoint_avg_window=1)
    assert seat.best_snapshot.episode_id == 0 and seat.best_score == 100.0


def test_multi_agent_seat_inside_grace_keeps_current_weights(tmp_path):
    runner, seat, agent = _seat_run(tmp_path, [100.0] + [10.0] * 5)
    assert seat.best_snapshot is None
    runner._restore_best_weights()
    assert agent._weights["w"] == 5.0


def test_multi_agent_seat_restores_its_own_best(tmp_path):
    runner, seat, agent = _seat_run(tmp_path, [1.0] * 10 + [10.0] * 5 + [1.0] * 5)
    assert seat.best_snapshot.episode_id == 14
    runner._restore_best_weights()
    assert agent._weights["w"] == 14.0


# ---------------------------------------------------------------------------
# Winner's curse: holdout score, inflation estimate, cautious (LCB) selection
# ---------------------------------------------------------------------------

def test_expected_max_of_standard_normals():
    from tensor_optix.core.checkpoint_selection import expected_max_standard_normal as emax
    assert emax(1) == 0.0 and emax(0) == 0.0
    assert emax(2) == pytest.approx(1 / (3.141592653589793 ** 0.5), abs=1e-4)   # 0.5642
    assert emax(10) == pytest.approx(1.5388, abs=1e-3)
    assert emax(100) == pytest.approx(2.5076, abs=1e-3)


def test_holdout_scores_the_returned_policy_once(tmp_path):
    calls = []

    def holdout(agent):
        calls.append(agent._weights["w"])
        return 7.5

    c, agent, _ = run_loop(tmp_path, [1.0] * 10 + [10.0] * 5 + [1.0] * 5, holdout_score_fn=holdout)
    assert calls == [14.0]                       # once, on the restored best (episode 14)
    assert c.holdout_score == 7.5
    rep = c.selection_report
    assert rep["holdout_score"] == 7.5
    assert rep["best_selection_score"] == pytest.approx(10.0)
    assert rep["selection_minus_holdout"] == pytest.approx(2.5)
    assert rep["best_episode"] == 14


def test_holdout_not_scored_when_the_run_fails(tmp_path):
    calls = []

    class Boom(StampAgent):
        def learn(self, episode_data):
            if episode_data.episode_id == 3:
                raise RuntimeError("boom")
            return super().learn(episode_data)

    registry = CheckpointRegistry(str(tmp_path / "ckpt"))
    c = LoopController(
        agent=Boom(), evaluator=DummyEvaluator(), optimizer=BackoffOptimizer(),
        pipeline=DummyPipeline(rewards_sequence=scores_to_sequence([1.0] * 10)),
        checkpoint_registry=registry,
        backoff_scheduler=BackoffScheduler(base_interval=1, backoff_factor=1.0,
                                           plateau_threshold=500, dormant_threshold=1000),
        max_episodes=10, holdout_score_fn=lambda a: calls.append(1) or 0.0,
    )
    with pytest.raises(RuntimeError):
        c.run()
    assert calls == [] and c.selection_report is None


def test_selection_report_estimates_inflation(tmp_path):
    import numpy as np
    rng = np.random.default_rng(0)
    scores = list(10.0 + rng.normal(0.0, 2.0, size=60))     # flat policy, noisy scores
    reported = []

    class Spy:
        def on_selection_report(self, report):
            reported.append(report)

    c, _, _ = run_loop(tmp_path, scores, callbacks=[Spy()])
    rep = c.selection_report
    assert reported == [rep]
    assert rep["evaluations"] == 60 and rep["candidates"] == 60 - 10 - 4
    assert rep["effective_candidates"] == 10
    assert rep["noise_sd_single"] == pytest.approx(2.0, rel=0.35)
    assert rep["noise_sd_selection"] == pytest.approx(rep["noise_sd_single"] / 5 ** 0.5)
    assert rep["expected_inflation"] > 0
    # The true value is 10: the best selection score sits above it by luck alone.
    assert rep["best_selection_score"] > 10.0


def test_lcb_rule_penalises_an_inconsistent_window():
    from tensor_optix.core.checkpoint_selection import CheckpointSelector
    import numpy as np
    noisy = [30.0, 0.0, 30.0, 0.0, 30.0]
    mean_sel = CheckpointSelector(grace=0, avg_window=5, rule="mean")
    lcb_sel = CheckpointSelector(grace=0, avg_window=5, rule="lcb", lcb_z=1.0)
    for v in noisy:
        m = mean_sel.observe(v, None)
        l = lcb_sel.observe(v, None)
    assert m == pytest.approx(18.0)
    assert l == pytest.approx(18.0 - np.std(noisy, ddof=1) / 5 ** 0.5)
    steady = CheckpointSelector(grace=0, avg_window=5, rule="lcb")
    for v in [12.0] * 5:
        s = steady.observe(v, None)
    assert s == pytest.approx(12.0) and s > l          # consistent 12 beats noisy 18 under LCB


def test_lcb_settings_validated(tmp_path):
    with pytest.raises(ValueError):
        run_loop(tmp_path, [1.0] * 3, checkpoint_select="lcb", checkpoint_avg_window=1)
    with pytest.raises(ValueError):
        run_loop(tmp_path, [1.0] * 3, checkpoint_select="median")


def test_lcb_rule_runs_in_the_loop(tmp_path):
    c, _, _ = run_loop(tmp_path, [1.0] * 10 + [10.0] * 5 + [1.0] * 5,
                       checkpoint_select="lcb", checkpoint_lcb_z=2.0)
    assert c.best_snapshot.episode_id == 14 and c.best_snapshot.rank_score == pytest.approx(10.0)
    assert c.selection_report["rule"] == "lcb" and c.selection_report["lcb_z"] == 2.0


def test_multi_agent_holdout_and_report(tmp_path):
    runner, seat, agent = _seat_run(tmp_path, [1.0] * 10 + [10.0] * 5 + [1.0] * 5,
                                    holdout_score_fn=lambda aid, a: a._weights["w"])
    runner._restore_best_weights()
    runner._finish_selection_reports()
    assert seat.holdout_score == 14.0
    assert seat.selection_report["best_episode"] == 14
    assert seat.selection_report["selection_minus_holdout"] == pytest.approx(10.0 - 14.0)


# ---------------------------------------------------------------------------
# Cold start uses the validation pipeline like every later evaluation
# ---------------------------------------------------------------------------

def test_cold_start_is_scored_on_validation(tmp_path):
    agent = StampAgent()
    seen = []

    class Spy:
        def on_episode_end(self, episode_id, eval_metrics):
            seen.append((episode_id, eval_metrics))

    reset_calls = []
    agent.reset_cache = lambda: reset_calls.append(1)
    controller = LoopController(
        agent=agent, evaluator=DummyEvaluator(), optimizer=BackoffOptimizer(),
        pipeline=DummyPipeline(rewards_sequence=[[1.0]]),            # training windows score 1
        val_pipeline=DummyPipeline(rewards_sequence=[[100.0]]),      # validation scores 100
        checkpoint_registry=CheckpointRegistry(str(tmp_path / "ckpt")),
        backoff_scheduler=BackoffScheduler(base_interval=1, backoff_factor=1.0,
                                           plateau_threshold=500, dormant_threshold=1000),
        max_episodes=3, callbacks=[Spy()],
        checkpoint_grace=0, checkpoint_avg_window=1,
    )
    controller.run()
    ep0 = dict(seen)[0]
    assert ep0.primary_score == 100.0                                 # validation, not the training 1.0
    assert ep0.metrics["train_score"] == 1.0 and ep0.metrics["val_score"] == 100.0
    assert controller.best_snapshot.rank_score == 100.0
    assert controller.monitor.peak in (None, 100.0)
    assert len(reset_calls) == 3                                      # cache cleared after every val rollout
