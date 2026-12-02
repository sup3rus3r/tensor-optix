import logging
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import numpy as np

from .meta_controller import MetaAction

from .base_agent import BaseAgent
from .checkpoint_registry import CheckpointRegistry, _rank
from .loop_controller import LoopCallback
from .types import EvalMetrics, PolicySnapshot
from tensor_optix.utils.console import safe_print

logger = logging.getLogger(__name__)


class PolicyManager:
    """
    Manages model evolution and ensemble logic.

    Separation of concerns:
        Optimizer  → tunes hyperparameters
        PolicyManager → evolves models (swap, variant spawn)

    Core responsibilities:
    1. evolve(): On DORMANT, compare current score vs registry best.
                 If current < best: rollback agent to best checkpoint.
                 If current >= best: no-op (system is at its best known state).
    2. spawn_variant(): Clone best checkpoint into a new agent shell and apply
                        hyperparam mutation. Produces a candidate for the ensemble.
    3. prune(): Remove the lowest-performing agents to keep the ensemble lean.
    4. boost(): Multiply a specific agent's weight — use after regime detection.
    5. ensemble_action(): Combine actions from multiple registered agents
                          via weighted averaging.
    6. update_weights() / auto_update_weights(): Adjust agent weights based on
                          externally provided or internally recorded score history.
    7. adaptive_noise_scale(): Compute a dynamic noise_scale for spawn_variant
                          based on recent improvement — high noise on plateau,
                          low noise when improving.
    8. status(): Structured snapshot of all ensemble state for observability.

    Minimal usage (evolution only):
        pm = PolicyManager(registry)
        cb = pm.as_callback(agent)
        optimizer = RLOptimizer(..., callbacks=[cb])

    Ensemble with spawning:
        pm = PolicyManager(registry)
        pm.add_agent(primary_agent, weight=1.0)
        variant = pm.spawn_variant(SecondAgent(...), noise_scale=0.05)
        pm.add_agent(variant, weight=1.0)
        ensemble = EnsembleAgent(pm, primary_agent=primary_agent)
    """

    def __init__(
        self,
        registry: CheckpointRegistry,
        score_window: int = 10,
        max_spawns: Optional[int] = None,
        max_ensemble_size: Optional[int] = None,
    ):
        self._registry = registry
        self._ensemble: List[Tuple[BaseAgent, float]] = []
        self._score_history: Dict[int, Deque[float]] = {}
        self._score_window = score_window
        self._max_spawns = max_spawns
        self._max_ensemble_size = max_ensemble_size
        self._spawn_count: int = 0
        self._prune_count: int = 0
        self._current_regime: Optional[str] = None

    # ------------------------------------------------------------------
    # Ensemble management
    # ------------------------------------------------------------------

    def add_agent(self, agent: BaseAgent, weight: float = 1.0) -> None:
        """Add an agent to the ensemble pool."""
        self._ensemble.append((agent, weight))

    def ensemble_action(self, obs: Any) -> Any:
        """
        Return a combined action from all registered agents.

        Single agent: equivalent to agent.act(obs).

        Multiple agents — two modes depending on whether agents expose action_probs():
          Discrete (agents implement action_probs):
            Weighted average is computed in probability space AFTER softmax,
            not over sampled actions or logits. Averaging logits before softmax
            is not equivalent to averaging policies and produces incorrect results.
            Returns a probability array; caller argmaxes or samples from it.
          Continuous (agents do not implement action_probs):
            Falls back to weighted average of sampled actions. This is correct
            for unimodal continuous policies but loses distributional information
            for multimodal policies.
        """
        if not self._ensemble:
            raise RuntimeError("No agents registered in PolicyManager")

        if len(self._ensemble) == 1:
            return self._ensemble[0][0].act(obs)

        total_weight = sum(w for _, w in self._ensemble)
        if total_weight == 0:
            total_weight = float(len(self._ensemble))
            weights = [1.0] * len(self._ensemble)
        else:
            weights = [w for _, w in self._ensemble]

        # Prefer probability averaging for discrete agents (correct ensemble combination).
        all_probs = [
            getattr(agent, "action_probs", lambda _: None)(obs)
            for agent, _ in self._ensemble
        ]
        if all(p is not None for p in all_probs):
            combined = sum(
                np.asarray(p, dtype=float) * w
                for p, w in zip(all_probs, weights)
            ) / total_weight
            return combined

        # Fallback for continuous agents: average sampled actions.
        combined = sum(
            np.asarray(agent.act(obs), dtype=float) * w
            for (agent, _), w in zip(self._ensemble, weights)
        ) / total_weight

        return combined

    def update_weights(self, agent_scores: Dict[int, float]) -> None:
        """
        Update ensemble weights based on recent performance.

        agent_scores: {index_in_ensemble: score}
        Weights are set proportional to shifted scores (ensuring positivity).
        Agents not in agent_scores keep their current weight.
        """
        if not agent_scores:
            return

        scores = list(agent_scores.values())
        shift = max(0.0, -min(scores))  # shift so minimum score becomes 0

        new_ensemble = []
        for i, (agent, old_weight) in enumerate(self._ensemble):
            if i in agent_scores:
                new_weight = agent_scores[i] + shift + 1e-8
            else:
                new_weight = old_weight
            new_ensemble.append((agent, new_weight))

        self._ensemble = new_ensemble

    def record_agent_score(self, agent_idx: int, score: float) -> None:
        """
        Record a performance score for a specific agent.

        agent_idx: index in the ensemble (order of add_agent calls).
        score: comparable scalar — higher is better.

        Scores are stored in a rolling window of size score_window.
        Call auto_update_weights() to apply the recorded history to weights.
        """
        if agent_idx not in self._score_history:
            self._score_history[agent_idx] = deque(maxlen=self._score_window)
        self._score_history[agent_idx].append(score)

    def auto_update_weights(self) -> None:
        """
        Recompute ensemble weights from internally recorded score history.

        For each agent with recorded scores, weight = mean(recent_scores).
        Agents without recorded scores keep their current weight.
        No-op if no scores have been recorded via record_agent_score().
        """
        if not self._score_history:
            return
        agent_scores = {
            idx: float(np.mean(list(scores)))
            for idx, scores in self._score_history.items()
            if scores
        }
        if agent_scores:
            self.update_weights(agent_scores)

    def prune(self, bottom_k: int = 1) -> List[BaseAgent]:
        """
        Remove the bottom_k agents by current weight from the ensemble.

        Keeps the ensemble lean — call after spawn_variant() if the
        population has grown beyond a desired size.

        Returns the list of removed agents (in ascending weight order).
        No-op and returns [] if ensemble has bottom_k or fewer agents.
        """
        if len(self._ensemble) <= bottom_k:
            logger.debug("PolicyManager.prune: ensemble too small to prune (%d agents)", len(self._ensemble))
            return []

        order = sorted(range(len(self._ensemble)), key=lambda i: self._ensemble[i][1])
        to_remove = set(order[:bottom_k])

        removed_agents = [self._ensemble[i][0] for i in sorted(to_remove)]

        new_ensemble: List[Tuple[BaseAgent, float]] = []
        new_score_history: Dict[int, Deque[float]] = {}
        new_idx = 0
        for old_idx, (agent, weight) in enumerate(self._ensemble):
            if old_idx not in to_remove:
                new_ensemble.append((agent, weight))
                if old_idx in self._score_history:
                    new_score_history[new_idx] = self._score_history[old_idx]
                new_idx += 1

        self._ensemble = new_ensemble
        self._score_history = new_score_history
        self._prune_count += bottom_k

        for agent in removed_agents:
            agent.teardown()

        logger.info(
            "PolicyManager.prune: removed %d agent(s), ensemble size now %d",
            len(removed_agents),
            len(self._ensemble),
        )
        return removed_agents

    def boost(self, agent: BaseAgent, factor: float = 2.0) -> None:
        """
        Multiply the weight of a specific agent by factor.

        Use after regime detection to shift action weight toward the most
        relevant policy without zeroing out the others.

        ensemble_action() normalises by total weight, so boosting one
        agent proportionally reduces the influence of all others.

        Example:
            regime = detector.detect(metrics_history)
            if regime == "volatile":
                pm.boost(agent_volatile, factor=2.0)
        """
        for i, (a, w) in enumerate(self._ensemble):
            if a is agent:
                self._ensemble[i] = (a, w * factor)
                logger.info(
                    "PolicyManager.boost: agent[%d] weight %.4f → %.4f (factor=%.2f)",
                    i, w, w * factor, factor,
                )
                return
        logger.warning("PolicyManager.boost: agent not found in ensemble")

    def set_regime(self, regime: str) -> None:
        """
        Record the current regime label for observability.

        Call this after RegimeDetector.detect() so that status() reflects
        the active regime. Logs a message when the regime changes.

        Example:
            regime = detector.detect(metrics_history)
            pm.set_regime(regime)
            pm.boost(regime_agents[regime], factor=2.0)
        """
        if regime != self._current_regime:
            logger.info(
                "PolicyManager.set_regime: %s → %s",
                self._current_regime or "none",
                regime,
            )
            self._current_regime = regime

    def adaptive_noise_scale(
        self,
        metrics_history: List[EvalMetrics],
        min_scale: float = 0.001,
        max_scale: float = 0.1,
        window: int = 10,
    ) -> float:
        """
        Compute a dynamic noise_scale for spawn_variant().

        Driven by three signals, not one:

        1. val_score slope: improving val → less noise (don't disrupt)
        2. generalization_gap: large train-val gap → more noise (overfitting,
           need to explore different solutions)
        3. train/val correlation: low correlation → more noise (train is lying —
           val is not following the training signal)

        Without val data (no val_pipeline), falls back to slope-only mode.

        Pass directly to spawn_variant():
            scale = pm.adaptive_noise_scale(metrics_history)
            pm.spawn_variant(MyAgent(...), noise_scale=scale)
        """
        if len(metrics_history) < 3:
            return max_scale

        recent = metrics_history[-window:]
        scores = np.array([m.primary_score for m in recent], dtype=float)
        mean = float(np.mean(scores))
        if mean == 0.0:
            return max_scale

        # --- Signal 1: val (or train) slope ---
        x = np.arange(len(scores), dtype=float)
        slope = float(np.polyfit(x, scores, 1)[0])
        normalized_slope = slope / abs(mean)
        # t=1 → strongly improving, t=0 → plateau/declining
        t = min(1.0, max(0.0, normalized_slope / 0.05))

        # --- Signals 2 & 3: gap and correlation (only when val data present) ---
        train_scores = [m.metrics.get("train_score") for m in recent]
        val_scores = [m.metrics.get("val_score") for m in recent]
        has_val = all(v is not None for v in train_scores + val_scores)

        gap_penalty = 0.0
        corr_penalty = 0.0

        if has_val:
            train_arr = np.array(train_scores, dtype=float)
            val_arr = np.array(val_scores, dtype=float)

            # Signal 2: mean generalization gap, normalized by |mean val|
            mean_val = float(np.mean(val_arr))
            if mean_val != 0.0:
                mean_gap = float(np.mean(train_arr - val_arr))
                gap_penalty = min(1.0, max(0.0, mean_gap / abs(mean_val)))

            # Signal 3: Pearson correlation between train and val trends
            # corr=1 → moving together (healthy), corr≈0 or negative → diverging
            if len(train_arr) >= 3 and np.std(train_arr) > 0 and np.std(val_arr) > 0:
                corr = float(np.corrcoef(train_arr, val_arr)[0, 1])
                # corr_penalty: 0 when perfectly correlated, 1 when fully decorrelated
                corr_penalty = min(1.0, max(0.0, 1.0 - corr))

        # Combine: t reduces noise (improvement), gap and corr penalties increase it
        # effective_t is reduced by overfitting and decorrelation signals
        effective_t = t * (1.0 - 0.5 * gap_penalty) * (1.0 - 0.5 * corr_penalty)
        scale = float(max_scale - effective_t * (max_scale - min_scale))

        logger.debug(
            "PolicyManager.adaptive_noise_scale: slope_t=%.2f gap_penalty=%.2f "
            "corr_penalty=%.2f effective_t=%.2f scale=%.4f",
            t, gap_penalty, corr_penalty, effective_t, scale,
        )
        return scale

    def status(self) -> dict:
        """
        Structured snapshot of current ensemble state.

        Returns a dict with:
        - ensemble_size: number of active agents
        - agents: list of {index, weight, mean_score, recent_scores}
        - regime: current regime label (if set via set_regime())
        - spawn_count: total spawns since construction
        - prune_count: total agents pruned since construction

        Use for logging, dashboards, or debugging:
            import json; print(json.dumps(pm.status(), indent=2))
        """
        agents_info = []
        for i, (_, weight) in enumerate(self._ensemble):
            history = list(self._score_history.get(i, []))
            agents_info.append({
                "index": i,
                "weight": round(weight, 6),
                "mean_score": round(float(np.mean(history)), 4) if history else None,
                "recent_scores": [round(s, 4) for s in history],
            })
        return {
            "ensemble_size": len(self._ensemble),
            "max_ensemble_size": self._max_ensemble_size,
            "agents": agents_info,
            "regime": self._current_regime,
            "spawn_count": self._spawn_count,
            "max_spawns": self._max_spawns,
            "spawns_remaining": self.spawns_remaining,
            "budget_exhausted": self.budget_exhausted,
            "prune_count": self._prune_count,
        }

    def training_report(self) -> dict:
        """
        Structured training report for display after training completes.

        Returns a superset of status() enriched with:
        - best_score: primary_score from the best registry checkpoint
        - best_val_score: val_score from that checkpoint (if a val pipeline was used)
        - best_generalization_gap: train - val from that checkpoint (if available)
        - termination_reason: why training stopped ("budget_exhausted", "meta_stop", "natural_dormant")

        Use pm.training_report() after opt.run() returns, or read it from the
        formatted stdout block that PolicyManagerCallback prints automatically.
        """
        report = self.status()

        # Enrich with best checkpoint info
        best_score = None
        best_val_score = None
        best_gap = None
        if self._registry is not None:
            manifest = self._registry._load_manifest()
            if manifest:
                best_entry = max(manifest, key=_rank)
                best_score = _rank(best_entry)[0]
                # Load full snapshot to access the complete metrics dict
                snap = self._registry._load_snapshot_from_dir(best_entry["snapshot_dir"])
                if snap is not None:
                    m = snap.eval_metrics.metrics or {}
                    best_val_score = m.get("val_score")
                    best_gap = m.get("generalization_gap")

        report["best_score"] = best_score
        report["best_val_score"] = best_val_score
        report["best_generalization_gap"] = best_gap
        return report

    # ------------------------------------------------------------------
    # Evolution
    # ------------------------------------------------------------------

    def evolve(self, agent: BaseAgent, current_score: float) -> bool:
        """
        Called when the loop enters DORMANT state.

        Compares current_score against the best checkpoint in the registry
        (its selection score; primary_score for snapshots saved without one).
        - If current < best: loads best weights into agent. Returns True.
        - If current >= best: no-op. Returns False.

        When no checkpoint exists yet, returns False (nothing to roll back to).
        """
        best: Optional[PolicySnapshot] = self._registry.best
        if best is None:
            # Read metadata only — do NOT load weights yet.
            manifest = self._registry._load_manifest()
            if not manifest:
                logger.debug("PolicyManager.evolve: registry empty — skipping")
                return False
            best_entry = max(manifest, key=_rank)
            best = self._registry._load_snapshot_from_dir(best_entry["snapshot_dir"])
            if best is None:
                logger.debug("PolicyManager.evolve: could not load snapshot metadata — skipping")
                return False

        if current_score < best.rank_score:
            logger.info(
                "PolicyManager.evolve: current=%.4f < best=%.4f — rolling back to %s",
                current_score,
                best.rank_score,
                best.snapshot_id,
            )
            self._registry.load_best(agent)
            return True

        logger.debug(
            "PolicyManager.evolve: current=%.4f >= best=%.4f — no rollback",
            current_score,
            best.rank_score,
        )
        return False

    def spawn_variant(
        self,
        agent_shell: BaseAgent,
        noise_scale: float = 0.01,
        mutation_fn: Optional[Callable[[BaseAgent], None]] = None,
        snapshot: Optional[PolicySnapshot] = None,
    ) -> BaseAgent:
        """
        Clone best checkpoint into agent_shell and apply mutation.

        Loads the best known weights into agent_shell, then perturbs its
        hyperparameters with multiplicative Gaussian noise. If mutation_fn
        is provided, it is called after weight loading for custom weight
        perturbation (e.g. adding noise directly to network parameters).

        agent_shell: pre-instantiated, compatible agent. Its weights will
                     be overwritten with the best-known checkpoint weights.
        noise_scale: std dev for multiplicative Gaussian noise on each
                     numeric hyperparam. Default 0.01 (1% perturbation).
        mutation_fn: optional callable(agent) -> None for weight-space
                     perturbation. Called after hyperparams are applied.
        snapshot:    clone this snapshot instead of the registry's best
                     (PolicyManagerCallback passes the loop's own best).

        Returns agent_shell (mutated in place, also returned for chaining).

        Example:
            variant = pm.spawn_variant(MyAgent(...), noise_scale=0.05)
            pm.add_agent(variant, weight=0.5)
        """
        if snapshot is not None:
            self._registry.load(agent_shell, snapshot)
        else:
            snapshot = self._registry.load_best(agent_shell)
        if snapshot is None:
            logger.warning(
                "PolicyManager.spawn_variant: registry empty — variant starts from scratch"
            )
            return agent_shell

        hp = snapshot.hyperparams.copy()
        rng = np.random.default_rng()
        for key, val in list(hp.params.items()):
            if isinstance(val, bool):
                # bool is a subclass of int — flags are not tunable magnitudes.
                continue
            if isinstance(val, float):
                hp.params[key] = float(val * (1.0 + rng.normal(0.0, noise_scale)))
            elif isinstance(val, int):
                perturbed = round(val * (1.0 + rng.normal(0.0, noise_scale)))
                # Positive counts stay >= 1; zero / negative ints keep their sign
                # (multiplicative noise cannot move 0, and must not turn it into 1).
                hp.params[key] = max(1, perturbed) if val >= 1 else perturbed
        agent_shell.set_hyperparams(hp)

        if mutation_fn is not None:
            mutation_fn(agent_shell)

        self._spawn_count += 1
        logger.info(
            "PolicyManager.spawn_variant: cloned %s with noise_scale=%.4f (total spawns: %d)",
            snapshot.snapshot_id,
            noise_scale,
            self._spawn_count,
        )
        return agent_shell

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def as_callback(
        self,
        agent: BaseAgent,
        agent_factory: Optional[Callable[[], BaseAgent]] = None,
        meta_controller: Optional[Any] = None,
    ) -> "PolicyManagerCallback":
        """
        Returns a LoopCallback that wires PolicyManager into the loop.

        agent_factory: callable that returns a fresh agent shell for spawning.
            When provided, DORMANT triggers spawn-until-budget-exhausted.
            When omitted, DORMANT stops immediately.

        meta_controller: optional MetaController that overrides spawn/stop
            decisions with custom logic.

        Decision logic at DORMANT (math-driven, no external thresholds):
            1. Rollback to best checkpoint weights always.
            2. Spawn budget remaining? → spawn variant, keep training.
               Budget exhausted?       → stop. Best known weights are final.

        Wiring:
            pm = PolicyManager(registry, max_spawns=3)
            cb = pm.as_callback(agent, agent_factory=lambda: MyAgent(...))
            opt = RLOptimizer(..., callbacks=[cb])
            cb.set_stop_fn(opt.stop)
        """
        return PolicyManagerCallback(self, agent, agent_factory, meta_controller)

    @property
    def ranked_snapshots(self) -> List[dict]:
        """
        All registry snapshots ranked like CheckpointRegistry ranks them:
        selection score (primary_score for snapshots saved without one),
        highest first. Returns raw manifest dicts.
        """
        manifest = self._registry._load_manifest()
        return sorted(manifest, key=_rank, reverse=True)

    @property
    def ensemble_size(self) -> int:
        return len(self._ensemble)

    @property
    def budget_exhausted(self) -> bool:
        """True when max_spawns is set and the spawn budget has been fully used."""
        return self._max_spawns is not None and self._spawn_count >= self._max_spawns

    @property
    def spawns_remaining(self) -> Optional[int]:
        """Remaining spawns in budget. None if no budget was set."""
        if self._max_spawns is None:
            return None
        return max(0, self._max_spawns - self._spawn_count)


class PolicyManagerCallback(LoopCallback):
    """
    Wires PolicyManager into the LoopController event system.

    Minimal wiring (rollback + budget termination only):
        cb = pm.as_callback(agent)
        opt = RLOptimizer(..., callbacks=[cb])
        cb.set_stop_fn(opt.stop)

    Fully autonomous (rollback + spawn + prune + MetaController decisions):
        mc = MetaController(gap_threshold=0.2, corr_threshold=0.5)
        cb = pm.as_callback(
            agent,
            agent_factory=lambda: MyAgent(...),
            meta_controller=mc,
        )
        opt = RLOptimizer(..., callbacks=[cb])
        cb.set_stop_fn(opt.stop)

    On every DORMANT event:
    1. Auto-rebalance ensemble weights from score history
    2. Rollback to best checkpoint if current score < best
    3. If agent_factory provided:
       - If MetaController present: delegate SPAWN/PRUNE/STOP/NO_OP decision to it
       - If no MetaController: spawn whenever budget allows (default behaviour)
    4. If budget exhausted: call stop_fn → opt.run() returns cleanly
    """

    def __init__(
        self,
        policy_manager: PolicyManager,
        agent: BaseAgent,
        agent_factory: Optional[Callable[[], BaseAgent]] = None,
        meta_controller: Optional[Any] = None,
    ):
        self._pm = policy_manager
        self._agent = agent
        self._agent_factory = agent_factory
        self._meta = meta_controller
        self._last_score: Optional[float] = None
        self._stop_fn: Optional[Callable[[], None]] = None
        self._metrics_history: List[EvalMetrics] = []
        self._reported: bool = False
        self._resume_after_dormant: bool = False
        # The loop's own best checkpoint and current selection score, from
        # on_improvement / on_selection_score. Rollback and spawning use these
        # rather than the registry directory (which another run may share)
        # and compare like with like (selection score vs selection score).
        self._loop_best: Optional[PolicySnapshot] = None
        self._selection: Optional[float] = None
        self._loop_reports_selection: bool = False

    def consume_dormant_resume(self) -> bool:
        """
        One-shot flag read by LoopController right after on_dormant():
        True when this DORMANT event spawned or pruned a variant, i.e. the
        ensemble changed and training should continue instead of stopping.
        """
        resume, self._resume_after_dormant = self._resume_after_dormant, False
        return resume

    def set_stop_fn(self, fn: Callable[[], None]) -> None:
        """
        Register a callable invoked when the spawn budget is exhausted.
        Typically: cb.set_stop_fn(optimizer.stop)
        """
        self._stop_fn = fn

    def on_episode_end(self, episode_id: int, eval_metrics: Optional[EvalMetrics]) -> None:
        if eval_metrics is not None:
            self._last_score = eval_metrics.primary_score
            self._metrics_history.append(eval_metrics)

    def on_improvement(self, snapshot: PolicySnapshot) -> None:
        self._loop_best = snapshot

    def on_selection_score(self, episode_id: int, score: Optional[float]) -> None:
        self._loop_reports_selection = True
        self._selection = score

    def _rollback_to_best(self) -> None:
        """Restore the best weights if the current policy is worse than them.

        With a LoopController (which reports selection scores) the loop's own
        best snapshot is restored when the current selection score is below
        its selection score; nothing happens while no best exists yet (grace
        period) or while the current selection score is undefined. Other
        drivers fall back to PolicyManager.evolve on the last raw score."""
        if not self._loop_reports_selection:
            if self._last_score is not None:
                self._pm.evolve(self._agent, self._last_score)
            return
        best = self._loop_best
        if best is None or self._selection is None or self._selection >= best.rank_score:
            return
        logger.info(
            "PolicyManager: selection score %.4f < best %.4f — rolling back to %s",
            self._selection, best.rank_score, best.snapshot_id,
        )
        self._pm._registry.load(self._agent, best)

    def on_dormant(self, episode_id: int) -> None:
        """
        Decision tree at DORMANT — math-driven, no external thresholds:

        1. Rollback to best checkpoint always.
           If recent_mean < peak - noise_k×sigma the policy has genuinely
           declined from its best. Restore best weights before deciding.

        2. Spawn budget remaining?
              YES → spawn variant from best weights + perturbed hyperparams,
                    reset to ACTIVE and keep training.
              NO  → best known weights ARE the answer. Stop.
        """
        self._resume_after_dormant = False
        spawns_before = self._pm._spawn_count
        prunes_before = self._pm._prune_count

        # Step 1: rebalance ensemble weights from score history
        self._pm.auto_update_weights()

        # Step 2: rollback to the best checkpoint if the current policy is
        # worse (no-op otherwise, and while no best exists yet).
        self._rollback_to_best()

        # Step 3: spawn or stop — determined purely by budget.
        # agent_factory is not None signals the user wants spawning enabled.
        # _do_spawn mutates self._agent in-place (see its docstring).
        if (
            self._agent_factory is not None and not self._pm.budget_exhausted
            and self._loop_reports_selection and self._loop_best is None
        ):
            # No best checkpoint yet (grace period): a variant would have
            # nothing to clone. Leave the loop's default (stop) in place.
            logger.info(
                "Episode %d: DORMANT before any best checkpoint — not spawning", episode_id,
            )
        elif self._agent_factory is not None and not self._pm.budget_exhausted:
            # Budget remaining → spawn variant into active agent, keep training.
            if self._meta is not None:
                action = self._meta.decide(self._metrics_history, self._pm.status())
                self._execute(action, episode_id)
            else:
                self._do_spawn(episode_id)
        elif self._pm.budget_exhausted:
            # Spawn budget explicitly exhausted → stop cleanly.
            logger.info(
                "Episode %d: DORMANT — spawn budget exhausted, best weights restored, stopping",
                episode_id,
            )
            self._print_training_report("budget_exhausted")
            if self._stop_fn is not None:
                self._stop_fn()
        # else: no factory provided — PolicyManager is passive; loop_controller
        # handles convergence and stopping via its own DORMANT state.

        # The ensemble changed (a variant was spawned or pruned) → ask the
        # loop to keep training. Anything else (budget exhausted, STOP,
        # NO_OP, passive mode) leaves the loop's default stop in place.
        if (
            self._pm._spawn_count > spawns_before
            or self._pm._prune_count > prunes_before
        ):
            self._resume_after_dormant = True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _do_spawn(self, episode_id: int) -> None:
        """
        Spawn a policy variant.

        Two modes depending on whether agent_factory was provided:

        Factory mode (agent_factory is not None):
            Create a new agent shell via factory, load best checkpoint weights
            into it, perturb its hyperparams and weights, add it to the ensemble.
            The active training agent is left unchanged — spawning grows the ensemble.

        In-place mode (no factory):
            Mutate the active agent in-place from the best checkpoint.
            Useful when the LoopController/BatchPipeline must reuse the same object.

        Weight perturbation scale grows exponentially with spawn count:
            σ_k = min(0.1, 0.01 × 2^k),  k = spawns used so far
        """
        hp_noise = self._pm.adaptive_noise_scale(self._metrics_history)

        base_noise = 0.01
        if len(self._metrics_history) >= 2:
            recent_scores = [m.primary_score for m in self._metrics_history[-10:]]
            best_recent = max(recent_scores)
            baseline = self._metrics_history[0].primary_score
            if abs(baseline) > 1e-8:
                improvement_ratio = max(0.0, (best_recent - baseline) / abs(baseline))
                weight_noise = float(np.clip(base_noise / (1.0 + improvement_ratio), 0.005, 0.1))
            else:
                weight_noise = base_noise
        else:
            k = self._pm._spawn_count
            weight_noise = min(0.1, base_noise * (2.0 ** k))

        if self._agent_factory is not None:
            # Factory mode: create a fresh agent shell, clone best weights into it.
            new_agent = self._agent_factory()
            self._pm.spawn_variant(new_agent, noise_scale=hp_noise, snapshot=self._loop_best)
            new_agent.perturb_weights(weight_noise)
            self._pm.add_agent(new_agent, weight=1.0)
        else:
            # In-place mode: mutate the active agent from the best checkpoint.
            self._pm.spawn_variant(self._agent, noise_scale=hp_noise, snapshot=self._loop_best)
            self._agent.perturb_weights(weight_noise)

        logger.info(
            "Episode %d: spawned variant "
            "(hp_noise=%.4f weight_noise=%.4f spawns=%d/%s)",
            episode_id, hp_noise, weight_noise,
            self._pm._spawn_count,
            str(self._pm._max_spawns) if self._pm._max_spawns is not None else "∞",
        )

    def _execute(self, action: MetaAction, episode_id: int) -> None:
        """Execute a MetaController decision."""
        if action == MetaAction.STOP:
            logger.info("Episode %d: MetaController → STOP", episode_id)
            self._print_training_report("meta_stop")
            if self._stop_fn is not None:
                self._stop_fn()
        elif action == MetaAction.SPAWN:
            if not self._pm.budget_exhausted:
                self._do_spawn(episode_id)
            else:
                logger.debug("Episode %d: MetaController → SPAWN but budget exhausted", episode_id)
        elif action == MetaAction.PRUNE:
            if self._pm.ensemble_size > 1:
                removed = self._pm.prune(bottom_k=1)
                logger.info(
                    "Episode %d: MetaController → PRUNE (removed %d agent)",
                    episode_id, len(removed),
                )
        elif action == MetaAction.NO_OP:
            logger.debug("Episode %d: MetaController → NO_OP", episode_id)

    def _print_training_report(self, reason: str) -> None:
        """Print a human-readable training summary to stdout."""
        report = self._pm.training_report()
        sep = "━" * 54

        reason_label = {
            "budget_exhausted": "Spawn budget exhausted",
            "meta_stop": "MetaController decision",
            "natural_dormant": "Plateau — model converged",
        }.get(reason, reason)

        lines = [
            "",
            sep,
            "  Training Complete",
            f"  Reason           : {reason_label}",
            sep,
        ]

        best = report.get("best_score")
        if best is not None:
            lines.append(f"  Best score       : {best:.4f}")

        val = report.get("best_val_score")
        if val is not None:
            lines.append(f"  Val score        : {val:.4f}")

        gap = report.get("best_generalization_gap")
        if gap is not None:
            lines.append(f"  Generalization   : {gap:.4f}  (train − val)")

        max_sp = report.get("max_spawns")
        sp = report.get("spawn_count", 0)
        if max_sp is not None:
            lines.append(f"  Spawns used      : {sp} / {max_sp}")
        else:
            lines.append(f"  Spawns used      : {sp}")

        lines.append(f"  Pruned agents    : {report.get('prune_count', 0)}")
        lines.append(f"  Ensemble size    : {report.get('ensemble_size', 0)}")

        regime = report.get("regime")
        if regime:
            lines.append(f"  Regime           : {regime}")

        agents = report.get("agents", [])
        if agents:
            lines.append("  Agents           :")
            for a in agents:
                ms = f"{a['mean_score']:.4f}" if a["mean_score"] is not None else "n/a"
                lines.append(f"    [{a['index']}] weight={a['weight']:.4f}  mean_score={ms}")

        lines += [sep, ""]
        safe_print("\n".join(lines))
