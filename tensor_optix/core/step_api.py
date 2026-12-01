"""
Normalise env.reset() / env.step() results to the Gymnasium API.

Gymnasium (and gym >= 0.26) return ``(obs, info)`` from reset and
``(obs, reward, terminated, truncated, info)`` from step. Older gym returns
``obs`` from reset and ``(obs, reward, done, info)`` from step, where a
time-limit cutoff is reported as ``done=True`` plus
``info["TimeLimit.truncated"] = True``. Pipelines read both through these
helpers so that a time-limit cutoff is always reported as truncated, never
as terminated, whichever API the environment speaks.
"""

from typing import Any, Dict, Tuple


def normalize_reset(result) -> Tuple[Any, Dict]:
    """(obs, info) from either reset API."""
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[0], result[1]
    return result, {}


def normalize_step(result) -> Tuple[Any, Any, bool, bool, Dict]:
    """(obs, reward, terminated, truncated, info) from either step API.

    A 4-tuple ``done`` is split with ``info["TimeLimit.truncated"]``: old gym's
    TimeLimit sets that key to True only when the time limit, not the task,
    ended the episode."""
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, bool(terminated), bool(truncated), info
    obs, reward, done, info = result
    info = info if isinstance(info, dict) else {}
    truncated = bool(done) and bool(info.get("TimeLimit.truncated", False))
    return obs, reward, bool(done) and not truncated, truncated, info
