"""
Structure-aware null targets: the target with its link to the features broken
but its own structure kept.

  iid                 permutation of the target
  grouped             whole groups' target blocks permuted between groups of equal size
                      (otherwise a permutation of group labels, rows keep their order)
  time-ordered        circular shift of the target by a random offset in time order
                      (keeps the target's autocorrelation, breaks alignment)
  seasonal (optional) block permutation in time order (blocks of the season length)

Used by the offline calibration suite (the whole search reruns per null
replicate) and by optional runtime replicates.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def null_target(y: np.ndarray, rng: np.random.Generator, *, structure: str = "iid",
                order: Optional[np.ndarray] = None, groups: Optional[np.ndarray] = None,
                block: Optional[int] = None) -> np.ndarray:
    y = np.asarray(y)
    n = len(y)
    if structure in ("temporal", "grouped_temporal") and order is not None:
        out = y.copy()
        ordered = y[order]
        if block and block > 1:
            starts = np.arange(0, n, block)
            perm = rng.permutation(len(starts))
            shuffled = np.concatenate([ordered[starts[k]:starts[k] + block] for k in perm])
        else:
            lo = max(1, n // 10)                                  # avoid near-zero shifts
            shuffled = np.roll(ordered, int(rng.integers(lo, n - lo + 1)))
        out[order] = shuffled
        return out
    if structure == "grouped" and groups is not None:
        g = np.unique(np.asarray(groups), return_inverse=True)[1].reshape(-1)
        out = y.copy()
        members = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
        by_size = {}
        for k, m in enumerate(members):
            by_size.setdefault(len(m), []).append(k)
        for size, ks in by_size.items():                          # swap whole groups of the same size
            perm = rng.permutation(len(ks))
            for src, dst in zip(ks, [ks[i] for i in perm]):
                out[members[dst]] = y[members[src]]
        return out
    return y[rng.permutation(n)]
