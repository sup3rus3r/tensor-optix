import logging
import warnings
from collections import deque
from typing import Optional, List
import numpy as np
from .base_agent import BaseAgent
from .base_evaluator import BaseEvaluator
from .base_optimizer import BaseOptimizer
from .base_pipeline import BasePipeline
from .checkpoint_registry import CheckpointRegistry
from .backoff_scheduler import BackoffScheduler
from .convergence import ConvergenceMonitor, ConvergenceRegime, ConvergenceReport
from .checkpoint_confirmation import CheckpointConfirmationTracker
from .checkpoint_selection import CheckpointSelector
from .reward_shape import episode_breadth
from .types import LoopState, EvalMetrics, PolicySnapshot
from .diagnostic_controller import DiagnosticController
from tensor_optix.utils.console import safe_print

logger = logging.getLogger(__name__)


class LoopCallback:
    """
    Hook into the loop at key events.
    Subclass and override any methods you care about.

    Example:
        class MyLogger(LoopCallback):
            def on_improvement(self, snapshot):
                print(f"New best: {snapshot.eval_metrics.primary_score:.4f}")
    """

    def on_loop_start(self) -> None: ...
    def on_loop_stop(self) -> None: ...
    def on_episode_end(self, episode_id: int, eval_metrics: Optional[EvalMetrics]) -> None: ...
    def on_improvement(self, snapshot: PolicySnapshot) -> None: ...
    def on_plateau(self, episode_id: int, state: LoopState) -> None: ...
    def on_dormant(self, episode_id: int) -> None: ...
    def on_degradation(self, episode_id: int, eval_metrics: EvalMetrics) -> None: ...
    def on_hyperparam_update(self, old_params: dict, new_params: dict) -> None: ...
    def on_convergence(self, episode_id: int, report: ConvergenceReport) -> None:
        """Fired when the convergence regime or loop state changes."""
    def on_selection_score(self, episode_id: int, score: Optional[float]) -> None:
        """Fired after every checkpoint evaluation with the current selection
        score (rolling mean of the recent checkpoint scores, the measure the
        best checkpoint is chosen by), or None while it is not yet defined
        (grace period, average still filling)."""
    def on_selection_report(self, report: dict) -> None:
        """Fired once at the end of run() with LoopController.selection_report:
        the best selection score, an estimate of how much of it is luck
        (winner's curse), and the holdout score when holdout_score_fn is set."""


class LoopController:
    """
    The heart of the library.

    Orchestrates the full autonomous improvement loop:
    1. Cold start: run baseline episode, store snapshot
    2. Main loop: interact → evaluate → compare → tune → repeat
    3. Convergence via ConvergenceMonitor (what the score curve is doing,
       ACTIVE / COOLING / DORMANT); evaluation cadence via BackoffScheduler
    4. Checkpoint management via CheckpointRegistry
    5. Graceful shutdown on stop(), DORMANT, or max_episodes

    Default behaviour (no configuration needed):
    - DORMANT fires → loop stops. Best known weights are restored before
      run() returns. Caller always gets the optimal policy, not the last one.
    - Callbacks may call stop() to halt early (e.g. PolicyManager after
      spawning variants). Core behaviour is independent of callbacks.

    This class has NO knowledge of TensorFlow or any ML framework.
    This class has NO knowledge of PPO, SAC, DQN, or any RL algorithm.
    All interaction is via the abstract interfaces exclusively.
    """

    def __init__(
        self,
        agent: BaseAgent,
        evaluator: BaseEvaluator,
        optimizer: BaseOptimizer,
        pipeline: BasePipeline,
        checkpoint_registry: CheckpointRegistry,
        backoff_scheduler: BackoffScheduler,
        rollback_on_degradation: bool = False,
        improvement_margin: float = 0.0,
        max_episodes: Optional[int] = None,
        callbacks: Optional[List[LoopCallback]] = None,
        val_pipeline: Optional[BasePipeline] = None,
        score_smoothing: int = 2,
        checkpoint_score_fn=None,
        verbose: bool = False,
        verbose_log_file: Optional[str] = None,
        diagnostic_controller: Optional["DiagnosticController"] = None,
        min_consecutive_degradations: int = 3,
        convergence_patience: int = 5,
        cv_threshold: Optional[float] = None,
        gap_threshold: Optional[float] = None,
        target_score: Optional[float] = None,
        criteria_mode: str = "none",
        criteria_k: float = 2.0,
        checkpoint_confirmation: bool = False,
        checkpoint_confirm_window: int = 3,
        checkpoint_noise_k: float = 2.0,
        min_completed_episodes_before_dormant: int = 10,
        convergence_monitor: Optional[ConvergenceMonitor] = None,
        checkpoint_grace: int = 10,
        checkpoint_avg_window: int = 5,
        checkpoint_select: str = "mean",
        checkpoint_lcb_z: float = 1.0,
        holdout_score_fn=None,
    ):
        if cv_threshold is not None or gap_threshold is not None:
            warnings.warn(
                "cv_threshold / gap_threshold are deprecated and have no effect: "
                "convergence is judged by ConvergenceMonitor (see its report's "
                "regime and gap_to_peak).",
                DeprecationWarning, stacklevel=2,
            )
        self._agent = agent
        self._evaluator = evaluator
        self._optimizer = optimizer
        self._pipeline = pipeline
        self._val_pipeline = val_pipeline
        self._registry = checkpoint_registry
        self._scheduler = backoff_scheduler
        self._monitor = convergence_monitor or self._monitor_from_scheduler(
            backoff_scheduler, min_consecutive_degradations,
        )
        backoff_scheduler.attach_monitor(self._monitor)
        # Every training window is scored when scoring is free (no validation
        # pipeline, no external checkpoint_score_fn): the monitor then sees
        # the whole curve, and the backoff interval only paces the costly
        # steps (validation rollouts, optimizer.suggest).
        self._observe_every_window = val_pipeline is None and checkpoint_score_fn is None
        self._rollback_on_degradation = rollback_on_degradation
        self._improvement_margin = improvement_margin
        self._max_episodes = max_episodes
        self._callbacks: List[LoopCallback] = callbacks or []
        self._checkpoint_score_fn = checkpoint_score_fn
        self._verbose = verbose
        self._diagnostic = diagnostic_controller or DiagnosticController(verbose=verbose)
        self._log_file = open(verbose_log_file, "w", encoding="utf-8", buffering=1) if verbose_log_file else None  # line-buffered
        self._stop_requested = False
        self._best_snapshot: Optional[PolicySnapshot] = None
        self._metrics_history: List[EvalMetrics] = []
        self._val_gen = None
        self._rnd_eta_base: Optional[float] = None  # set on first state-aware eta call
        self._convergence_patience = convergence_patience
        self._target_score = target_score
        self._consecutive_above_target: int = 0
        self._restored_unrecovered = False   # rolled back, not yet back at the peak
        # Three separate concerns — kept deliberately independent:
        #
        # 1. Checkpoint saving  → checkpoint_score (raw external eval when
        #    checkpoint_score_fn is provided, otherwise raw primary_score).
        #    The best checkpoint = weights with the highest true policy quality.
        #    External eval (deterministic, fixed seed) is more accurate than
        #    the noisy training window mean, which diverges from real performance.
        #
        # 2. Convergence / degradation detection → smoothed primary_score.
        #    Rolling mean of the last score_smoothing evals. Prevents a single
        #    lucky window from setting an unreachable "best" that permanently
        #    blocks DORMANT. score_smoothing=2 is intentionally light — just
        #    enough to filter single-episode noise without over-smoothing the
        #    signal and delaying convergence detection.
        #
        # 3. checkpoint_score_fn: Optional[Callable[[BaseAgent], float]]
        #    When provided, called after every eval episode to measure true
        #    policy quality. Drives checkpoint saving independently of the
        #    training signal. When None, falls back to raw primary_score.
        self._score_window: deque = deque(maxlen=max(1, score_smoothing))
        self._best_smoothed: Optional[float] = None
        # Best checkpoint selection. A single evaluation of a barely trained
        # policy is mostly luck, and whatever wins first is what every later
        # policy must beat and what rollback / spawn / run() restore:
        #   - no evaluation in the first checkpoint_grace (the cold start is
        #     evaluation 0) can win;
        #   - after that a checkpoint is ranked by the mean of the last
        #     checkpoint_avg_window checkpoint scores, all taken after the
        #     grace period, and the current weights are saved when that mean
        #     sets a new best -- provided the current score itself is not
        #     below the previous best (so a policy that just collapsed is not
        #     saved on the strength of its predecessors' scores).
        # checkpoint_grace=0, checkpoint_avg_window=1 is the legacy rule
        # (every single score competes, the first one wins) exactly.
        # checkpoint_select="lcb" ranks by mean - checkpoint_lcb_z standard
        # errors instead of the mean (see CheckpointSelector).
        self._selector = CheckpointSelector(
            grace=checkpoint_grace, avg_window=checkpoint_avg_window,
            rule=checkpoint_select, lcb_z=checkpoint_lcb_z,
        )
        self._best_raw: Optional[float] = None     # best selection score
        # Optional Callable[[BaseAgent], float]: scores the returned policy once,
        # after the end-of-run restore, on data no checkpoint was selected on.
        # Reported next to the selection score; never used for any decision.
        self._holdout_score_fn = holdout_score_fn
        self._holdout_score: Optional[float] = None
        self._selection_report: Optional[dict] = None

        # Finished-episode accounting (see _account_episodes). Only active
        # when the evaluator reports "episodes_completed".
        self._min_completed_episodes_before_dormant = max(0, int(min_completed_episodes_before_dormant))
        self._total_completed_episodes: int = 0
        self._evaluator_reports_episodes: bool = False
        self._checkpoint_confirm_args = dict(
            noise_k=checkpoint_noise_k, confirm_window=checkpoint_confirm_window,
        )

        # Checkpoint measurement/acceptance — off by default (bit-identical
        # to legacy raw-point comparison unless explicitly opted into).
        # See docs/reference/core/base_evaluator.md and loop_controller.md
        # for why a single raw scalar can crown a lucky ("unicorn") episode
        # as a permanent, unbeatable "best".
        self._criteria_mode = criteria_mode
        self._criteria_k = criteria_k
        self._checkpoint_confirmation_enabled = checkpoint_confirmation or criteria_mode != "none"
        self._breadth_history: deque = deque(maxlen=20)
        self._confirmation = CheckpointConfirmationTracker(
            noise_k=checkpoint_noise_k,
            confirm_window=checkpoint_confirm_window,
        )

    def run(self) -> None:
        """
        Start the loop. Blocks until convergence, stop(), or max_episodes.

        When run() returns, the agent always holds the best known weights —
        whether stopped by convergence, budget, or manual stop().
        """
        self._stop_requested = False
        if self._monitor.n_observations:
            # A repeated run() restarts episode numbering at 0: start a new
            # monitor segment (the peak to beat is kept).
            self._monitor.restart()
        self._restored_unrecovered = False
        self._pipeline.setup()
        if self._val_pipeline is not None:
            self._val_pipeline.setup()
            self._val_gen = self._val_pipeline.episodes()
            logger.info("Validation pipeline active — primary_score driven by val performance")
        self._fire("on_loop_start")
        completed_ok = False
        try:
            self._cold_start()
            self._main_loop()
            completed_ok = True
        except Exception as e:
            logger.exception("Loop terminated with exception: %s", e)
            raise
        finally:
            # Always restore best known weights before returning.
            # Caller gets the optimal policy regardless of how the loop ended.
            # No best yet (the run ended inside the grace period): the current
            # weights are returned as they are.
            if self._best_snapshot is not None:
                self._registry.load(self._agent, self._best_snapshot)
                logger.info(
                    "run() complete — restored best weights (episode %d, selection score=%.4f)",
                    self._best_snapshot.episode_id,
                    self._best_snapshot.rank_score,
                )
            else:
                logger.info("run() complete — no best checkpoint yet; keeping the current weights")
            if completed_ok:
                # Scored on the restored policy, before teardown / on_loop_stop.
                self._finish_selection_report()
            self._pipeline.teardown()
            if self._val_pipeline is not None:
                self._val_pipeline.teardown()
            self._fire("on_loop_stop")
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None

    def stop(self) -> None:
        """Signal the loop to stop cleanly after the current episode."""
        self._stop_requested = True

    def set_optimizer(self, optimizer: BaseOptimizer) -> None:
        """Swap the active tuning BaseOptimizer mid-run. Additive hook
        for tensor_optix/strategy/grammar.py's OptimizationMethodChoiceOp;
        no other caller needs this today. The replaced optimizer's own
        state (e.g. a backoff/probe counter) is simply discarded -- the
        new optimizer starts fresh from the next suggest() call."""
        self._optimizer = optimizer

    def _selection_candidate(self, episode_id: int, ckpt_score: float) -> Optional[float]:
        """
        Record one checkpoint evaluation. Returns the selection score this
        evaluation may compete with for best checkpoint, or None when it may
        not compete (grace period, average not yet full, or the current score
        is below the best). Fires on_selection_score.
        """
        candidate = self._selector.observe(ckpt_score, self._best_raw)
        self._fire("on_selection_score", episode_id, self._selector.selection_score)
        return candidate

    @property
    def selection_score(self) -> Optional[float]:
        """Current selection score (rolling mean of the last
        checkpoint_avg_window post-grace checkpoint scores, or its lower
        confidence bound with checkpoint_select="lcb"), or None."""
        return self._selector.selection_score

    @property
    def holdout_score(self) -> Optional[float]:
        """holdout_score_fn(agent) on the returned policy, or None."""
        return self._holdout_score

    @property
    def selection_report(self) -> Optional[dict]:
        """Set when run() completes: CheckpointSelector.report() for this run --
        best selection score, the estimated winner's-curse inflation and, with
        holdout_score_fn, the holdout score and the gap to it."""
        return self._selection_report

    def _finish_selection_report(self) -> None:
        if self._holdout_score_fn is not None:
            try:
                self._holdout_score = float(self._holdout_score_fn(self._agent))
            except Exception as e:
                logger.warning("holdout_score_fn raised: %s", e)
                self._holdout_score = None
        report = self._selector.report(self._best_raw, self._holdout_score)
        report["best_episode"] = None if self._best_snapshot is None else self._best_snapshot.episode_id
        self._selection_report = report
        fmt = lambda v: "n/a" if v is None else f"{v:.4f}"
        logger.info(
            "Checkpoint selection: best=%s over %d candidates (~%d independent); "
            "expected luck in that score ~ +%s; holdout=%s",
            fmt(report["best_selection_score"]), report["candidates"],
            report["effective_candidates"], fmt(report["expected_inflation"]),
            fmt(report["holdout_score"]),
        )
        self._fire("on_selection_report", report)

    def _score_with_validation(self, episode_id: int, episode_data, train_diagnostics) -> EvalMetrics:
        """Score a training window; with a val_pipeline, also score one
        validation episode and combine the two (primary_score = validation)."""
        train_metrics = self._evaluator.score(episode_data, train_diagnostics)
        train_metrics.episode_id = episode_id
        if self._val_gen is None:
            return train_metrics
        val_episode = next(self._val_gen)
        val_episode.episode_id = episode_id
        val_metrics = self._evaluator.score_validation(val_episode)
        # Val pipeline calls agent.act() to collect rollouts, which
        # populates the on-policy rollout cache. That data must never
        # be consumed by the next training learn() call. Clear it now.
        if hasattr(self._agent, "reset_cache"):
            self._agent.reset_cache()
        eval_metrics = self._evaluator.combine(train_metrics, val_metrics)
        eval_metrics.episode_id = episode_id
        logger.debug(
            "Episode %d: train=%.4f val=%.4f gap=%.4f",
            episode_id,
            train_metrics.primary_score,
            val_metrics.primary_score,
            train_metrics.primary_score - val_metrics.primary_score,
        )
        return eval_metrics

    def _cold_start(self) -> Optional[PolicySnapshot]:
        """
        Run episode 0 to establish the baseline.
        No hyperparameter tuning — just run, evaluate, store.
        """
        logger.info("Cold start: running baseline episode")
        episode_gen = self._pipeline.episodes()
        episode_data = next(episode_gen)
        episode_data.episode_id = 0

        train_diagnostics = self._agent.learn(episode_data)
        # Same basis as every later evaluation: with a val_pipeline, episode 0
        # is scored on validation too, so the first checkpoint score, the
        # monitor's first observation and the history are not training scores.
        eval_metrics = self._score_with_validation(0, episode_data, train_diagnostics)

        breadths = episode_breadth(
            episode_data.rewards, episode_data.dones,
            int((episode_data.metadata or {}).get("n_envs", 1)),
        )
        if breadths:
            self._breadth_history.append(breadths[-1])

        self._account_episodes(eval_metrics)

        if self._checkpoint_score_fn is not None:
            ckpt_score = self._checkpoint_score_fn(self._agent)
        elif self._checkpoint_confirmation_enabled:
            ckpt_score = self._evaluator.composite_score(
                eval_metrics, episode_data, train_diagnostics,
                self._breadth_history,
                criteria_mode=self._criteria_mode,
                criteria_k=self._criteria_k,
            )
        else:
            ckpt_score = eval_metrics.primary_score
        if self._checkpoint_confirmation_enabled:
            self._confirmation.observe(ckpt_score)
        # The baseline is evaluation 0: it is a checkpoint only when there is
        # no grace period (legacy rule).
        snapshot = None
        candidate = self._selection_candidate(0, ckpt_score)
        if candidate is not None:
            hyperparams = self._agent.get_hyperparams()
            snapshot = self._registry.save(self._agent, eval_metrics, hyperparams,
                                           selection_score=candidate)
            self._best_snapshot = snapshot
            self._best_raw = candidate
        self._score_window.append(eval_metrics.primary_score)
        self._best_smoothed = float(np.mean(self._score_window))
        report = self._monitor.observe(eval_metrics.primary_score, at=0)
        self._metrics_history.append(eval_metrics)
        self._fire("on_convergence", 0, report)

        logger.info(
            "Baseline established: score=%.4f smoothed=%.4f state=%s",
            eval_metrics.primary_score,
            self._best_smoothed,
            self._monitor.state.name,
        )
        self._fire("on_episode_end", 0, eval_metrics)
        return snapshot

    def _main_loop(self) -> None:
        """
        Core loop. Runs until stop() called, DORMANT reached, or max_episodes.
        """
        episode_gen = self._pipeline.episodes()
        episode_id = 1

        for episode_data in episode_gen:
            if self._stop_requested:
                logger.info("Stop requested — exiting loop at episode %d", episode_id)
                break
            if self._max_episodes is not None and episode_id >= self._max_episodes:
                logger.info("Max episodes (%d) reached", self._max_episodes)
                break

            episode_data.episode_id = episode_id
            train_diagnostics = self._agent.learn(episode_data)
            self._diagnostic.step(episode_id, self._agent, train_diagnostics or {})

            eval_metrics: Optional[EvalMetrics] = None

            eval_due = self._scheduler.should_adapt(episode_id)
            if eval_due or self._observe_every_window:
                eval_metrics = self._score_with_validation(episode_id, episode_data, train_diagnostics)

                if not self._account_episodes(eval_metrics):
                    # No episode finished in this window, so there is no
                    # return to score — only the per-step fallback, which is
                    # on a different scale. Train on the window, but do not
                    # treat it as an evaluation: no checkpoint decision, no
                    # trend update, no plateau count, no optimizer step.
                    self._fire("on_episode_end", episode_id, None)
                    episode_id += 1
                    continue

                self._metrics_history.append(eval_metrics)

                raw = eval_metrics.primary_score
                self._score_window.append(raw)
                smoothed = float(np.mean(self._score_window))

                if self._verbose:
                    self._verbose_header(episode_id, raw, smoothed)

                # ── Checkpoint saving: checkpoint_score ───────────────────────
                # When checkpoint_score_fn is provided, use it to measure true
                # policy quality (e.g. deterministic external eval). This decouples
                # checkpoint selection from the noisy training signal — the training
                # window mean diverges from real performance under fixed-seed
                # deterministic evaluation, causing the wrong weights to be restored.
                # When not provided, falls back to raw primary_score (default).
                ckpt_score = (
                    self._checkpoint_score_fn(self._agent)
                    if self._checkpoint_score_fn is not None
                    else raw
                )

                # Track this episode's reward-magnitude-concentration shape
                # regardless of mode, so breadth_typicality() always has a
                # warmed-up history by the time criteria_mode="auto" needs it.
                breadths = episode_breadth(
                    episode_data.rewards, episode_data.dones,
                    int((episode_data.metadata or {}).get("n_envs", 1)),
                )
                if breadths:
                    self._breadth_history.append(breadths[-1])

                if not self._checkpoint_confirmation_enabled:
                    candidate = self._selection_candidate(episode_id, ckpt_score)
                    is_new_best = candidate is not None and (
                        self._best_raw is None
                        or candidate > self._best_raw + self._improvement_margin
                    )
                else:
                    # checkpoint_score_fn is already presumed trustworthy (its own
                    # docstring: "more accurate than the noisy training window") —
                    # skip the composite criteria adjustment, still require
                    # confirmation as a backstop against a fluke in the external
                    # eval itself.
                    composite = (
                        ckpt_score
                        if self._checkpoint_score_fn is not None
                        else self._evaluator.composite_score(
                            eval_metrics, episode_data, train_diagnostics,
                            self._breadth_history,
                            criteria_mode=self._criteria_mode,
                            criteria_k=self._criteria_k,
                        )
                    )
                    self._confirmation.observe(composite)
                    candidate = self._selection_candidate(episode_id, composite)
                    candidate_metrics = EvalMetrics(
                        primary_score=composite if candidate is None else candidate,
                        metrics=eval_metrics.metrics,
                        episode_id=episode_id,
                    )
                    # Compare against the composite score that won last time
                    # (self._best_raw), not eval_metrics.primary_score on the
                    # saved snapshot — those are different scales once
                    # composite scoring is active, and comparing composite
                    # against raw would be apples-to-oranges.
                    if candidate is None:
                        is_new_best = False
                    elif self._best_raw is None:
                        is_new_best = True
                    else:
                        baseline_metrics = EvalMetrics(
                            primary_score=self._best_raw, metrics={}, episode_id=0,
                        )
                        is_new_best = self._evaluator.compare(
                            candidate_metrics, baseline_metrics, confirmation=self._confirmation
                        )
                    ckpt_score = composite

                if is_new_best:
                    hyperparams = self._agent.get_hyperparams()
                    self._best_snapshot = self._registry.save(
                        self._agent, eval_metrics, hyperparams, selection_score=candidate,
                    )
                    self._best_raw = candidate
                    self._fire("on_improvement", self._best_snapshot)
                    if self._verbose:
                        self._vprint(
                            f"  CKPT     SAVED  ckpt_score={ckpt_score:.2f}  "
                            f"selection={candidate:.2f}  (new best)"
                        )
                    logger.info(
                        "Episode %d: NEW BEST (ckpt) score=%.4f smoothed=%.4f state=%s interval=%d",
                        episode_id, ckpt_score, smoothed,
                        self._monitor.state.name,
                        self._scheduler.current_interval,
                    )
                elif self._verbose:
                    if self._selector.selection_score is None:
                        self._vprint(
                            f"  CKPT     skipped (grace / averaging)  ckpt_score={ckpt_score:.2f}  "
                            f"evaluation {self._selector.evaluations}, grace {self._selector.grace}, "
                            f"average of {self._selector.avg_window}"
                        )
                    elif self._best_raw is None:
                        self._vprint(f"  CKPT     skipped  ckpt_score={ckpt_score:.2f}")
                    elif self._checkpoint_confirmation_enabled and self._confirmation.last_reason == "unconfirmed":
                        self._vprint(
                            f"  CKPT     skipped (unconfirmed)  ckpt_score={ckpt_score:.2f} "
                            f">= best={self._best_raw:.2f} — awaiting corroboration"
                        )
                    elif ckpt_score < self._best_raw:
                        # The window's own score is below the best (whatever
                        # its window's selection score): never saved.
                        self._vprint(
                            f"  CKPT     skipped (below best)  ckpt_score={ckpt_score:.2f} < best={self._best_raw:.2f}"
                        )
                    else:
                        margin = f"+{self._improvement_margin:g}" if self._improvement_margin else ""
                        self._vprint(
                            f"  CKPT     skipped (below best)  selection={self._selector.selection_score:.2f} "
                            f"<= best{margin}={self._best_raw + self._improvement_margin:.2f}  "
                            f"ckpt_score={ckpt_score:.2f}"
                        )

                # ── Convergence: multi-timescale detection ───────────────────
                # The monitor reads short / medium / long trends together
                # against the run's own peak and reports one regime plus the
                # ACTIVE / COOLING / DORMANT state. A score taken under an
                # optimizer probe is self-inflicted, so it can never confirm
                # a collapse.
                optimizer_is_probing = bool(getattr(self._optimizer, "is_probing", False))
                # Too few finished episodes to call anything converged yet:
                # DORMANT is held (not entered, not reported) until there are.
                self._monitor.hold_dormant(
                    self._evaluator_reports_episodes
                    and self._total_completed_episodes < self._min_completed_episodes_before_dormant
                )
                report = self._monitor.observe(raw, at=episode_id, probing=optimizer_is_probing)
                if self._verbose:
                    self._verbose_trend(report)
                if report.improved:
                    self._best_smoothed = smoothed
                    self._optimizer.on_improvement(eval_metrics)
                    self._update_rnd_eta("improvement")
                    self._scheduler.advance_interval(True)
                elif eval_due and report.regime != ConvergenceRegime.WARMUP:
                    # Back off only once trends are readable: backing off
                    # during warm-up would starve the monitor of observations
                    # exactly when it has too few to judge anything.
                    self._scheduler.advance_interval(False)
                self._act_on_report(episode_id, report, eval_metrics)
                logger.debug(
                    "Episode %d: score=%.4f smoothed=%.4f regime=%s state=%s interval=%d",
                    episode_id, raw, smoothed, report.regime.name,
                    report.state.name, self._scheduler.current_interval,
                )

                # ── Target score early stop ───────────────────────────────────
                # When target_score is provided, stop as soon as the checkpoint
                # score (deterministic external eval) has held at or above it
                # for convergence_patience consecutive evals. Uses ckpt_score
                # rather than the noisy smoothed training score — the external
                # eval is stable and accurately reflects true policy quality.
                # No score is hard-coded in the library — the caller supplies
                # the domain knowledge (e.g. env solve threshold).
                if self._target_score is not None and not self._stop_requested:
                    if ckpt_score >= self._target_score:
                        self._consecutive_above_target += 1
                        if self._consecutive_above_target >= self._convergence_patience:
                            logger.info(
                                "Episode %d: ckpt_score %.2f >= target %.2f held for %d evals — stopping early",
                                episode_id, ckpt_score, self._target_score, self._convergence_patience,
                            )
                            if self._verbose:
                                self._vprint(
                                    f"  TARGET     ckpt={ckpt_score:.2f} >= {self._target_score:.2f}"
                                    f" for {self._convergence_patience} evals — early stop"
                                )
                            self._stop_requested = True
                    else:
                        self._consecutive_above_target = 0

                if eval_due:
                    old_params = self._agent.get_hyperparams().params.copy()
                    new_hyperparams = self._optimizer.suggest(
                        self._agent.get_hyperparams(),
                        self._metrics_history,
                    )
                    self._agent.set_hyperparams(new_hyperparams)
                    self._fire("on_hyperparam_update", old_params, new_hyperparams.params)
                    if self._verbose:
                        self._verbose_spsa(old_params, new_hyperparams.params)

            self._fire("on_episode_end", episode_id, eval_metrics)
            episode_id += 1

    def _account_episodes(self, eval_metrics: EvalMetrics) -> bool:
        """
        Track finished episodes and decide whether this window is a usable
        evaluation. Returns False when it should be skipped.

        The default evaluators report metrics["episodes_completed"] (or
        "val_episodes_completed" when a validation pipeline drives the
        score): how many finished episodes the score is the mean return of.
        An evaluator that does not report it is always treated as usable.

          - completed > 0: usable. If this is the first finished episode
            after windows scored by the per-step fallback, the score scale
            just changed, so everything measured so far is discarded.
          - completed == 0, and an episode has finished before: skip.
          - completed == 0, and none ever has: usable (per-step fallback) —
            an env whose episodes never end must still be trainable.
        """
        metrics = eval_metrics.metrics or {}
        completed = metrics.get("val_episodes_completed", metrics.get("episodes_completed"))
        if completed is None:
            return True
        completed = int(completed)
        self._evaluator_reports_episodes = True
        if completed == 0:
            return self._total_completed_episodes == 0
        if self._total_completed_episodes == 0 and self._metrics_history:
            logger.info(
                "First finished episode — score scale changes from per-step reward "
                "to episode return; resetting best score and trend window."
            )
            self._reset_score_scale()
        self._total_completed_episodes += completed
        return True

    def _reset_score_scale(self) -> None:
        self._score_window.clear()
        self._best_smoothed = None
        self._best_raw = None
        # Scores on the old scale are not comparable: the grace period and
        # the average start over.
        self._selector.reset()
        self._metrics_history.clear()
        self._consecutive_above_target = 0
        self._confirmation = CheckpointConfirmationTracker(**self._checkpoint_confirm_args)
        self._scheduler.reset_scale()
        self._monitor.reset_scale()

    @staticmethod
    def _monitor_from_scheduler(scheduler: BackoffScheduler, persist: int) -> ConvergenceMonitor:
        """
        Default monitor. Patience comes from the scheduler's thresholds when
        the caller set them explicitly (counted in episodes, i.e. pipeline
        windows), otherwise from the monitor's own defaults.
        """
        defaults = ConvergenceMonitor()
        dormant = scheduler.explicit_dormant_threshold
        cooling = scheduler.explicit_plateau_threshold
        dormant = defaults.dormant_patience if dormant is None else float(dormant)
        cooling = defaults.cooling_patience if cooling is None else float(cooling)
        return ConvergenceMonitor(
            cooling_patience=min(cooling, dormant),
            dormant_patience=dormant,
            z=scheduler._noise_k,
            persist=persist,
            min_at_before_dormant=scheduler._min_episodes_before_dormant,
        )

    def _act_on_report(self, episode_id: int, report: ConvergenceReport, eval_metrics: EvalMetrics) -> None:
        """Run the actions a convergence report calls for, each once, on entry."""
        if report.regime_changed or report.entered_cooling or report.entered_dormant:
            self._fire("on_convergence", episode_id, report)
        if report.regime in (ConvergenceRegime.PLATEAU, ConvergenceRegime.IMPROVING):
            self._restored_unrecovered = False      # back at (or above) the peak
        if report.collapse_confirmed:
            self._handle_degradation(episode_id, eval_metrics)
            return
        if report.entered_cooling:
            self._update_rnd_eta("plateau")
            self._optimizer.on_cooling(self._metrics_history)
            self._fire("on_plateau", episode_id, report.state)
        if not report.entered_dormant:
            return
        self._update_rnd_eta("dormant")
        self._optimizer.on_plateau(self._metrics_history)
        self._fire("on_dormant", episode_id)
        # A callback that acted on DORMANT in a way that warrants more
        # training (PolicyManagerCallback spawning / pruning a variant)
        # says so via consume_dormant_resume(). Poll every callback —
        # the flag is one-shot and must be cleared on each of them.
        resume = [
            bool(getattr(cb, "consume_dormant_resume")())
            for cb in self._callbacks
            if callable(getattr(cb, "consume_dormant_resume", None))
        ]
        if self._stop_requested or not any(resume):
            if not self._stop_requested:
                logger.info(
                    "Episode %d: DORMANT (%s) — no callback resumed the loop,"
                    " stopping by default",
                    episode_id, report.regime.name,
                )
            self._stop_requested = True
            return       # stays DORMANT: state / convergence report the real outcome
        self._update_rnd_eta("restart")
        # Restarts the monitor too (attached in __init__): a resumed variant
        # keeps the peak it must beat but gets fresh trend history.
        self._scheduler.record_restart()

    def _handle_degradation(self, episode_id: int, eval_metrics: EvalMetrics) -> None:
        """
        Called when watchdog detects performance drop.

        Rollback is skipped for off-policy agents (agent.is_on_policy == False)
        even when rollback_on_degradation=True. Off-policy agents maintain a
        replay buffer containing experience from all past policies — restoring
        weights without clearing the buffer produces corrupted Bellman targets
        that immediately drag the policy back down. Their buffers naturally
        smooth through degradations without rollback.
        """
        if self._verbose:
            logger.debug(
                "Episode %d: DEGRADATION detected score=%.4f best=%.4f",
                episode_id,
                eval_metrics.primary_score,
                self._monitor.peak or 0.0,
            )
        agent_supports_rollback = getattr(self._agent, "is_on_policy", True)
        if (
            self._rollback_on_degradation
            and agent_supports_rollback
            and self._best_snapshot is not None
            and self._restored_unrecovered
        ):
            # The last restore never got back to the peak: the collapse is not
            # caused by the weights (environment / hyperparameters changed),
            # so restoring again would loop forever. Report only.
            logger.info(
                "Episode %d: collapse again after a restore that never recovered — "
                "not rolling back a second time", episode_id,
            )
        elif (
            self._rollback_on_degradation
            and agent_supports_rollback
            and self._best_snapshot is not None
        ):
            self._registry.load(self._agent, self._best_snapshot)
            # Scores before the restore describe the collapsed policy.
            self._monitor.note_restored(at=episode_id)
            self._restored_unrecovered = True
            logger.info("Rolled back to best snapshot (episode %d)", self._best_snapshot.episode_id)
        elif self._rollback_on_degradation and not agent_supports_rollback:
            logger.debug(
                "Episode %d: rollback skipped — off-policy agent, replay buffer intact",
                episode_id,
            )
        self._fire("on_degradation", episode_id, eval_metrics)

    # ------------------------------------------------------------------
    # Verbose diagnostic helpers
    # ------------------------------------------------------------------

    def _vprint(self, *args, **kwargs) -> None:
        """Print to log file when configured, otherwise stdout."""
        kwargs.pop("flush", None)
        if self._log_file is not None:
            safe_print(*args, file=self._log_file)
        else:
            safe_print(*args, flush=True)

    def _verbose_header(self, episode_id: int, raw: float, smoothed: float) -> None:
        """Print score line at start of each eval block."""
        best = self._best_smoothed if self._best_smoothed is not None else float("nan")
        self._vprint(
            f"\n━━ ep={episode_id:4d} ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        )
        self._vprint(
            f"  SCORE    raw={raw:8.2f}  smoothed={smoothed:8.2f}  best={best:8.2f}",
        )

    def _verbose_trend(self, report: ConvergenceReport) -> None:
        """Print the multi-timescale reading and state machine status."""
        parts = []
        for name in ("short", "medium", "long"):
            r = report.scales.get(name)
            if r is not None:
                parts.append(f"{name}[{r.n}] lvl={r.level:.2f} slope={r.slope:+.4f}±{r.slope_se:.4f}")
        peak = f"{report.peak:.2f}" if report.peak is not None else "n/a"
        sigma = f"{report.sigma:.3f}" if report.sigma is not None else "n/a"
        self._vprint(f"  TREND    {'  '.join(parts) or 'warm-up'}")
        self._vprint(
            f"  REGIME   {report.regime.name}  peak={peak}  gap={report.gap_to_peak:+.2f}sigma  "
            f"sigma={sigma}  rho={report.rho:.2f}"
        )
        self._vprint(
            f"  STATE    {report.state.name}  since_improvement={report.since_improvement:.0f}"
            f"/{self._monitor.dormant_patience:.0f}  cooling@{self._monitor.cooling_patience:.0f}"
            f"  interval={self._scheduler.current_interval}",
        )

    def _verbose_spsa(self, old_params: dict, new_params: dict) -> None:
        """Print SPSA phase and what changed."""
        optimizer = self._optimizer
        phase = getattr(optimizer, "_phase", None)
        is_probing = getattr(optimizer, "is_probing", False)
        phase_str = f"phase={phase}" if phase is not None else ""
        probe_str = " [PROBE — degradation suppressed]" if is_probing else ""

        tuned = {k for k in new_params if k in getattr(optimizer, "_param_bounds", {})}
        if not tuned:
            self._vprint(f"  SPSA     no bounded params — optimizer inactive")
            return

        parts = []
        for k in sorted(tuned):
            if k not in old_params:
                continue
            old_v = float(old_params[k])
            new_v = float(new_params[k])
            diff = new_v - old_v
            if abs(diff) > 1e-9 * max(1.0, abs(old_v)):
                pct = diff / abs(old_v) * 100 if abs(old_v) > 1e-12 else 0
                parts.append(f"{k}: {old_v:.5g}→{new_v:.5g} ({pct:+.1f}%)")
            else:
                parts.append(f"{k}: {old_v:.5g} (no change)")

        self._vprint(f"  SPSA     {phase_str}{probe_str}")
        for p in parts:
            self._vprint(f"           {p}")

    def _update_rnd_eta(self, event: str) -> None:
        """
        Adjust RND exploration scale based on loop state transitions.
        Called only when the pipeline supports set_eta (i.e. RNDPipeline is active).
        No-op otherwise — zero cost for users not using RND.

        Schedule:
            improvement → eta *= 0.9   (getting better, pull back exploration)
            plateau     → eta *= 1.5   (stuck, push exploration)
            dormant     → eta = 0      (converged, stop injecting noise)
            restart     → eta = base   (reset after dormant restart)
        """
        # Exploration bonus lives on the training pipeline; fall back to the
        # validation pipeline only if that is the one exposing set_eta.
        pipeline = self._pipeline
        if not hasattr(pipeline, "set_eta"):
            pipeline = self._val_pipeline
        if pipeline is None or not hasattr(pipeline, "set_eta"):
            return

        if self._rnd_eta_base is None:
            # Capture initial eta as the base on first call
            self._rnd_eta_base = getattr(pipeline, "_eta", 0.1)

        current = getattr(pipeline, "_eta", self._rnd_eta_base)

        if event == "improvement":
            pipeline.set_eta(current * 0.9)
        elif event == "plateau":
            pipeline.set_eta(min(current * 1.5, self._rnd_eta_base * 4.0))
        elif event == "dormant":
            pipeline.set_eta(0.0)
        elif event == "restart":
            pipeline.set_eta(self._rnd_eta_base)

    def _fire(self, event: str, *args) -> None:
        for cb in self._callbacks:
            fn = getattr(cb, event, None)
            if fn is None:
                continue   # duck-typed callback without this hook
            try:
                fn(*args)
            except Exception as e:
                logger.warning("Callback %s raised during %s: %s", cb, event, e)

    @property
    def state(self) -> LoopState:
        return self._monitor.state

    @property
    def monitor(self) -> ConvergenceMonitor:
        """The ConvergenceMonitor driving this loop (pass it to
        TopologyController.set_scheduler or read it from callbacks)."""
        return self._monitor

    @property
    def convergence(self) -> Optional[ConvergenceReport]:
        """The most recent convergence report."""
        return self._monitor.last_report

    @property
    def best_snapshot(self) -> Optional[PolicySnapshot]:
        return self._best_snapshot
