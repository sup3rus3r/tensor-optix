"""
Best-checkpoint selection shared by LoopController and MultiAgentRunner.

Picking the best of many noisy checkpoint scores has two failure modes:

1. Early luck. A barely trained policy's single score is mostly noise; if it
   can win, every later policy must beat it and rollback / spawning / the
   end-of-run restore bring it back. -> grace period + rolling mean.
2. The winner's curse. Even among legitimate candidates, the highest score is
   partly the best policy and partly the luckiest measurement, so the winning
   score overstates the winner. -> report an estimate of that inflation, and
   score the winner once on data it was not selected on (holdout).

CheckpointSelector implements the selection rule and keeps what is needed to
report on it; the owner (loop / runner) keeps the best snapshot itself.
"""

import math
from collections import deque
from typing import Dict, List, Optional

import numpy as np

SELECTION_RULES = ("mean", "lcb")


def expected_max_standard_normal(n: int) -> float:
    """E[max of n independent standard normals] (0 for n <= 1), by numerical
    integration of x * n * phi(x) * Phi(x)**(n-1)."""
    n = int(n)
    if n <= 1:
        return 0.0
    x = np.linspace(-10.0, 10.0, 8001)
    phi = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + np.array([math.erf(v / math.sqrt(2.0)) for v in x]))
    y = x * n * phi * Phi ** (n - 1)
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0)


class CheckpointSelector:
    """
    The rule that decides which evaluations may become the best checkpoint.

    grace:      the first `grace` evaluations (the cold start is the first)
                can never win.
    avg_window: after the grace period, an evaluation competes with a
                selection score computed from the last `avg_window` scores,
                all taken after the grace period.
    rule:       "mean" (default) -- the selection score is their mean;
                "lcb" -- mean minus lcb_z standard errors (needs
                avg_window >= 2), so a candidate needs a high and consistent
                window to win. The window spans consecutive policies, so its
                spread includes genuine change as well as noise: during fast
                learning "lcb" is more conservative than its z suggests.
    Collapse guard: an evaluation whose own score is below the current best
                selection score never wins, even if its window's selection
                score does (that would credit it with its predecessors' scores).

    grace=0, avg_window=1, rule="mean" is the legacy rule: every evaluation
    competes on its own score and the first one always wins.
    """

    def __init__(self, grace: int = 10, avg_window: int = 5, rule: str = "mean", lcb_z: float = 1.0):
        if int(grace) < 0:
            raise ValueError(f"checkpoint_grace must be >= 0, got {grace}")
        if int(avg_window) < 1:
            raise ValueError(f"checkpoint_avg_window must be >= 1, got {avg_window}")
        if rule not in SELECTION_RULES:
            raise ValueError(f"checkpoint_select must be one of {SELECTION_RULES}, got {rule!r}")
        if rule == "lcb" and int(avg_window) < 2:
            raise ValueError("checkpoint_select='lcb' needs checkpoint_avg_window >= 2 (a spread)")
        if float(lcb_z) < 0:
            raise ValueError(f"checkpoint_lcb_z must be >= 0, got {lcb_z}")
        self.grace = int(grace)
        self.avg_window = int(avg_window)
        self.rule = rule
        self.lcb_z = float(lcb_z)
        self.reset()

    def reset(self) -> None:
        """Start over (the score scale changed): grace, window and history."""
        self._evals = 0
        self._window: deque = deque(maxlen=self.avg_window)
        self._history: List[float] = []          # post-grace scores, in order
        self._selection: Optional[float] = None
        self._n_candidates = 0                    # evaluations with a selection score

    @property
    def selection_score(self) -> Optional[float]:
        """Selection score of the latest evaluation, or None (grace / filling)."""
        return self._selection

    @property
    def evaluations(self) -> int:
        return self._evals

    def observe(self, score: float, best: Optional[float]) -> Optional[float]:
        """
        Record one evaluation. Returns the selection score it may compete with
        for best checkpoint, or None when it may not compete (grace period,
        window not yet full, or its own score below `best`). The caller decides
        whether that selection score beats `best` (margin, confirmation).
        """
        index = self._evals
        self._evals += 1
        if index >= self.grace:
            self._window.append(float(score))
            self._history.append(float(score))
        if len(self._window) < self.avg_window:
            self._selection = None
            return None
        w = np.asarray(self._window, dtype=float)
        sel = float(np.mean(w))
        if self.rule == "lcb":
            sel -= self.lcb_z * float(np.std(w, ddof=1)) / math.sqrt(len(w))
        self._selection = sel
        self._n_candidates += 1
        if best is not None and float(score) < best:
            return None
        return sel

    def report(self, best: Optional[float], holdout: Optional[float] = None) -> Dict[str, object]:
        """
        How much of the best selection score is likely luck.

        noise_sd_single: noise of one checkpoint score, estimated from
            successive differences of the post-grace scores (slow genuine
            change largely cancels), sd(diff) / sqrt(2).
        noise_sd_selection: the same for a selection score (/ sqrt(window)).
        effective_candidates: overlapping windows share scores, so the number
            of roughly independent candidates is candidates / window.
        expected_inflation: noise_sd_selection * E[max of
            effective_candidates standard normals] -- how far above its true
            value the best-scoring candidate is expected to land by luck
            alone. An estimate: it assumes independent, normal noise.
        holdout_score / selection_minus_holdout: the best checkpoint scored
            once on data it was not selected on, when a holdout was given.
        """
        hist = np.asarray(self._history, dtype=float)
        noise_single = None
        if hist.size >= 3:
            noise_single = float(np.std(np.diff(hist), ddof=1) / math.sqrt(2.0))
        noise_sel = None if noise_single is None else noise_single / math.sqrt(self.avg_window)
        n_eff = int(math.ceil(self._n_candidates / self.avg_window)) if self._n_candidates else 0
        inflation = None
        if noise_sel is not None and n_eff >= 1:
            inflation = noise_sel * expected_max_standard_normal(n_eff)
        return {
            "rule": self.rule,
            "grace": self.grace,
            "avg_window": self.avg_window,
            "lcb_z": self.lcb_z if self.rule == "lcb" else None,
            "evaluations": self._evals,
            "candidates": self._n_candidates,
            "effective_candidates": n_eff,
            "best_selection_score": best,
            "noise_sd_single": noise_single,
            "noise_sd_selection": noise_sel,
            "expected_inflation": inflation,
            "holdout_score": holdout,
            "selection_minus_holdout": (None if best is None or holdout is None
                                        else float(best) - float(holdout)),
        }
