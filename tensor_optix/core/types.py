from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional
import time
import numpy as np


class LoopState(Enum):
    ACTIVE = auto()
    COOLING = auto()
    DORMANT = auto()
    WATCHDOG = auto()


@dataclass
class EpisodeData:
    """Raw interaction data produced by one episode."""
    observations: Any                    # np.ndarray or tf.Tensor, shape [T, obs_dim]
    actions: Any                         # np.ndarray or tf.Tensor, shape [T, act_dim] or [T]
    rewards: List[float]                 # per-step rewards
    terminated: List[bool]               # Gymnasium terminated flags
    truncated: List[bool]                # Gymnasium truncated flags
    infos: List[Dict]                    # per-step info dicts from env
    episode_id: int
    values: Optional[List[float]] = None     # V(s_t) estimates from critic, shape [T]
                                             # Required for A2C advantage baseline.
                                             # When None, TFAgent falls back to REINFORCE.
    log_probs: Optional[List[float]] = None  # log π(a_t|s_t) at collection time, shape [T]
                                             # Required for PPO importance ratio computation.
                                             # Populated by PPOAgent.act() during rollout.
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    episode_starts: Optional[List[int]] = None
    # Indices into the window where a new episode begins (index 0 is always
    # an episode start and is included). Populated by BatchPipeline.
    # Use this instead of scanning dones manually:
    #   for start in episode_data.episode_starts: ...
    final_obs: Optional[Any] = None
    # The observation immediately after the last step in the window.
    # None when the window ended at a terminal state (done[-1] is True).
    # Set by BatchPipeline and used by on-policy agents to bootstrap V(s_T)
    # correctly when the window ends mid-episode.
    hidden_states: Optional[List] = None
    # Per-step hidden state tuples stored by recurrent agents.
    # Shape: List[T] of (h, c) for LSTM, or List[T] of h for GRU.
    # Each h / c has shape [num_layers, hidden_size] (batch dim squeezed).
    # None for non-recurrent agents — existing agents are unaffected.
    truncation_obs: Optional[Dict[int, Any]] = None
    # Observation returned by every step that ended by truncation (a time
    # limit) rather than termination, keyed by the step's index in the window.
    # The pipeline resets the env right after such a step, so this is the only
    # record of the state at the cutoff. Learners bootstrap the future value
    # from it: an episode cut by a time limit has a future, a terminated one
    # does not. Indices of steps with terminated=True are never present.

    @property
    def dones(self) -> List[bool]:
        """Convenience: True when episode ended for any reason.

        Use it for episode boundaries (resetting traces, hidden states, return
        accumulators). Do not use it to zero the future value: a truncated step
        has one (see truncation_obs)."""
        return [t or tr for t, tr in zip(self.terminated, self.truncated)]

    @property
    def total_reward(self) -> float:
        return sum(self.rewards)

    @property
    def length(self) -> int:
        return len(self.rewards)


@dataclass
class EvalMetrics:
    """
    Scored output from BaseEvaluator.score().
    primary_score is the single comparable scalar — higher is always better.
    metrics holds the full breakdown for logging/debugging.
    """
    primary_score: float
    metrics: Dict[str, float]
    episode_id: int
    timestamp: float = field(default_factory=time.time)

    def beats(self, other: "EvalMetrics", margin: float = 0.0) -> bool:
        """True if this score beats other by at least margin."""
        return self.primary_score > other.primary_score + margin

    @property
    def generalization_gap(self) -> Optional[float]:
        """
        train_score - val_score if both are present in metrics, else None.
        Positive gap = overfitting. Zero = perfect generalization.
        Only available when a val_pipeline is configured.
        """
        train = self.metrics.get("train_score")
        val = self.metrics.get("val_score")
        if train is not None and val is not None:
            return float(train) - float(val)
        return None


@dataclass
class HyperparamSet:
    """
    A snapshot of hyperparameters at a point in time.

    params is a completely open dict. Core never reads, writes, or assumes
    any specific key names. Keys and value types are defined entirely by
    the agent implementation and the optimizer.

    Examples:
        PPO:   {"learning_rate": 3e-4, "clip_ratio": 0.2, "entropy_coeff": 0.01, "gamma": 0.99}
        DQN:   {"learning_rate": 1e-3, "epsilon": 0.1, "gamma": 0.99, "target_update_freq": 100}
        CMA-ES: {"sigma": 0.3, "population_size": 16}
    """
    params: Dict[str, Any]
    episode_id: int
    timestamp: float = field(default_factory=time.time)

    def copy(self) -> "HyperparamSet":
        return HyperparamSet(
            params=dict(self.params),
            episode_id=self.episode_id,
            timestamp=self.timestamp,
        )


@dataclass
class PolicySnapshot:
    """
    A complete checkpoint: weights + hyperparams + eval score.
    Stored by CheckpointRegistry whenever a new best is achieved.
    """
    snapshot_id: str
    eval_metrics: EvalMetrics
    hyperparams: HyperparamSet
    weights_path: str
    episode_id: int
    timestamp: float = field(default_factory=time.time)
    resumable_components: frozenset = field(default_factory=frozenset)
    # Which pieces of full training state were captured beyond weights
    # (e.g. {"optimizer", "rng"}) — see BaseAgent.resumable_components.
    # Empty (default) means this snapshot is weights-only: loading it
    # restores the model, not optimizer/scheduler/RNG continuity, so
    # "resume training" from it can only be approximate, not exact.
    selection_score: Optional[float] = None
    # The score this snapshot won best checkpoint with (LoopController: the
    # rolling mean of recent checkpoint scores). Snapshots are ranked by it.
    # None for snapshots saved without one; rank_score falls back to
    # eval_metrics.primary_score.

    @property
    def rank_score(self) -> float:
        """Score used to rank snapshots: selection_score, else primary_score."""
        if self.selection_score is not None:
            return float(self.selection_score)
        return float(self.eval_metrics.primary_score)
