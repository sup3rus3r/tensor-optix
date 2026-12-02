import json
import os
import shutil
import uuid
from typing import Optional, List
from .types import PolicySnapshot, EvalMetrics, HyperparamSet


def _rank(entry: dict) -> tuple:
    """Manifest sort key: selection score (primary_score for entries written
    without one), newest first on ties."""
    score = entry.get("selection_score")
    if score is None:
        score = entry["primary_score"]
    return (float(score), float(entry.get("timestamp", 0.0)))


class CheckpointRegistry:
    """
    Manages policy snapshots on disk.

    Responsibilities:
    - Save a new best snapshot when improvement is detected
    - Load the best snapshot (for watchdog rollback, if configured)
    - Maintain a manifest of all snapshots with metadata
    - Prune old snapshots beyond max_snapshots

    Ranking: snapshots are ranked by their selection score -- the score a
    snapshot won best checkpoint with (LoopController stores the rolling mean
    of recent checkpoint scores) -- falling back to primary_score for
    snapshots saved without one, including manifests written by earlier
    versions. Ties go to the newest snapshot.

    Directory structure:
        checkpoint_dir/
            manifest.json
            snapshot_<id>/
                weights/        ← agent.save_weights() writes here
                metadata.json   ← EvalMetrics + HyperparamSet
    """

    def __init__(self, checkpoint_dir: str, max_snapshots: int = 10):
        self.checkpoint_dir = checkpoint_dir
        self.max_snapshots = max_snapshots
        self._best: Optional[PolicySnapshot] = None
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save(
        self,
        agent,
        eval_metrics: EvalMetrics,
        hyperparams: HyperparamSet,
        selection_score: Optional[float] = None,
    ) -> PolicySnapshot:
        """
        Save current agent weights + metadata as a new snapshot.
        Automatically prunes oldest snapshots beyond max_snapshots, never
        the best-ranked one.
        Returns the created PolicySnapshot.

        selection_score: the score this snapshot is ranked by (see the class
            docstring). Defaults to eval_metrics.primary_score.
        """
        if selection_score is None:
            selection_score = eval_metrics.primary_score
        selection_score = float(selection_score)
        snapshot_id = str(uuid.uuid4())[:8]
        snapshot_dir = os.path.join(self.checkpoint_dir, f"snapshot_{snapshot_id}")
        weights_path = os.path.join(snapshot_dir, "weights")
        os.makedirs(snapshot_dir, exist_ok=True)

        # save_full_state() defaults to save_weights() for any agent that
        # hasn't opted into full resumability. Fall back directly to
        # save_weights() for duck-typed agents that don't subclass
        # BaseAgent (and so don't inherit that default) at all.
        save_fn = getattr(agent, "save_full_state", agent.save_weights)
        save_fn(weights_path)
        resumable_components = sorted(getattr(agent, "resumable_components", frozenset()))

        snapshot = PolicySnapshot(
            snapshot_id=snapshot_id,
            eval_metrics=eval_metrics,
            hyperparams=hyperparams,
            weights_path=weights_path,
            episode_id=eval_metrics.episode_id,
            resumable_components=frozenset(resumable_components),
            selection_score=selection_score,
        )

        metadata = {
            "snapshot_id": snapshot.snapshot_id,
            "episode_id": snapshot.episode_id,
            "timestamp": snapshot.timestamp,
            "primary_score": eval_metrics.primary_score,
            "selection_score": selection_score,
            "metrics": eval_metrics.metrics,
            "hyperparams": hyperparams.params,
            "weights_path": weights_path,
            "resumable_components": resumable_components,
        }
        with open(os.path.join(snapshot_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        manifest = self._load_manifest()
        manifest.append({
            "snapshot_id": snapshot_id,
            "snapshot_dir": snapshot_dir,
            "primary_score": eval_metrics.primary_score,
            "selection_score": selection_score,
            "episode_id": eval_metrics.episode_id,
            "timestamp": snapshot.timestamp,
        })
        self._save_manifest(manifest)
        self._prune()

        self._best = snapshot
        return snapshot

    def load_ensemble(self, agent, top_k: int = 3, score_band: float = 0.1) -> Optional[PolicySnapshot]:
        """
        Average the weights of the top-k checkpoints within a score band
        of the best, then apply the averaged weights to the agent.

        Only checkpoints whose score ≥ best_score × (1 - score_band) are
        included. This prevents averaging across checkpoints from very
        different training stages (e.g. pre/post collapse), which would
        produce a broken policy.

        Falls back to load_best() if fewer than 2 valid checkpoints exist
        or if the agent does not implement average_weights().

        Args:
            top_k:       Maximum number of checkpoints to average (default 3).
            score_band:  Maximum relative score drop allowed for inclusion
                         (default 0.1 = within 10% of best score).

        Returns the best snapshot (for metadata — the weights are the average).
        """
        manifest = self._load_manifest()
        if len(manifest) < 2:
            return self.load_best(agent)

        best_score = max(_rank(e)[0] for e in manifest)
        threshold  = best_score * (1.0 - score_band) if best_score > 0 else best_score - abs(best_score) * score_band

        candidates = [
            e for e in manifest
            if _rank(e)[0] >= threshold
        ]
        candidates.sort(key=_rank, reverse=True)
        candidates = candidates[:top_k]

        # BaseAgent ships a no-op average_weights(); an agent that merely
        # inherits it cannot average, and calling it would load nothing at all.
        from .base_agent import BaseAgent
        avg_fn = getattr(type(agent), "average_weights", None)
        can_average = avg_fn is not None and avg_fn is not BaseAgent.average_weights
        if len(candidates) < 2 or not can_average:
            return self.load_best(agent)

        paths = [e["snapshot_dir"] + "/weights" for e in candidates]
        agent.average_weights(paths)

        # Return best snapshot for metadata purposes
        best_entry = candidates[0]
        if self._best is None or self._best.snapshot_id != best_entry["snapshot_id"]:
            self._best = self._load_snapshot_from_dir(best_entry["snapshot_dir"])
        return self._best

    def load_best(self, agent) -> Optional[PolicySnapshot]:
        """
        Restore agent weights from the best known snapshot.
        Returns the snapshot or None if no snapshots exist.
        """
        if self._best is None:
            manifest = self._load_manifest()
            if not manifest:
                return None
            best_entry = max(manifest, key=_rank)
            self._best = self._load_snapshot_from_dir(best_entry["snapshot_dir"])

        if self._best is not None:
            self.load(agent, self._best)
        return self._best

    def load(self, agent, snapshot: PolicySnapshot) -> PolicySnapshot:
        """Restore agent weights from this specific snapshot."""
        load_fn = getattr(agent, "load_full_state", agent.load_weights)
        load_fn(snapshot.weights_path)
        return snapshot

    @property
    def best(self) -> Optional[PolicySnapshot]:
        return self._best

    def _prune(self) -> None:
        """Remove oldest snapshots beyond max_snapshots."""
        manifest = self._load_manifest()
        if len(manifest) <= self.max_snapshots:
            return

        # Keep the best-ranked snapshot plus the newest others, max_snapshots
        # in all: the best must survive however many saves follow it.
        best_entry = max(manifest, key=_rank)
        others = sorted((e for e in manifest if e is not best_entry), key=lambda e: e["timestamp"])
        n_remove = len(manifest) - self.max_snapshots
        to_remove = others[:n_remove]
        removed_ids = {e["snapshot_id"] for e in to_remove}
        to_keep = [e for e in manifest if e["snapshot_id"] not in removed_ids]
        to_keep.sort(key=lambda e: e["timestamp"])

        for entry in to_remove:
            snapshot_dir = entry["snapshot_dir"]
            if os.path.isdir(snapshot_dir):
                shutil.rmtree(snapshot_dir, ignore_errors=True)

        self._save_manifest(to_keep)

    def _load_manifest(self) -> List[dict]:
        manifest_path = os.path.join(self.checkpoint_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            return []
        with open(manifest_path) as f:
            return json.load(f)

    def _save_manifest(self, manifest: List[dict]) -> None:
        manifest_path = os.path.join(self.checkpoint_dir, "manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    def _load_snapshot_from_dir(self, snapshot_dir: str) -> Optional[PolicySnapshot]:
        metadata_path = os.path.join(snapshot_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            return None
        with open(metadata_path) as f:
            data = json.load(f)
        eval_metrics = EvalMetrics(
            primary_score=data["primary_score"],
            metrics=data["metrics"],
            episode_id=data["episode_id"],
            timestamp=data["timestamp"],
        )
        hyperparams = HyperparamSet(
            params=data["hyperparams"],
            episode_id=data["episode_id"],
            timestamp=data["timestamp"],
        )
        return PolicySnapshot(
            snapshot_id=data["snapshot_id"],
            eval_metrics=eval_metrics,
            hyperparams=hyperparams,
            weights_path=data["weights_path"],
            episode_id=data["episode_id"],
            timestamp=data["timestamp"],
            resumable_components=frozenset(data.get("resumable_components", [])),
            selection_score=data.get("selection_score"),
        )
