"""Policy error and cumulative decision error.

policy error   e[p, t, a] = |pi_agent[p, t, a] - pi*[p, t]|   (allocation units)
CDE            sum of e over a set of steps                   (allocation x steps)

NaN (missing decision) propagates: the elementwise error is NaN, and a CDE over a
window that contains a NaN is NaN, so a gap is never silently counted as zero
error. mean_policy_error skips NaNs and reports how many steps it used.
"""

from __future__ import annotations

import numpy as np

from bench.metrics._shape import as_agents, as_oracle, check_pt


def policy_error(pi_agent, pi_oracle) -> np.ndarray:
    """|pi_agent - pi_oracle|.

    Same-shape inputs give an elementwise result of that shape (any dimension).
    A (P, T, A) agent array against a (P, T) oracle gives (P, T, A).
    """
    pi_agent, pi_oracle = np.asarray(pi_agent, float), np.asarray(pi_oracle, float)
    if pi_agent.shape == pi_oracle.shape:
        return np.abs(pi_agent - pi_oracle)
    if pi_agent.ndim == 3 and pi_oracle.ndim == 2:
        check_pt(pi_agent, pi_oracle, "policy_error")
        return np.abs(pi_agent - as_oracle(pi_oracle))
    raise ValueError(f"shape mismatch: {pi_agent.shape} vs {pi_oracle.shape}")


def cumulative_decision_error(err, mask: np.ndarray | None = None) -> np.ndarray:
    """Sum of policy error over the steps selected by `mask` (P, T); all steps if None.

    Returns (P, A). A path whose mask is empty gets NaN (nothing was measured),
    and so does a path with any NaN error inside the mask.
    """
    err = as_agents(err, "err")
    if mask is None:
        mask = np.ones(err.shape[:2], dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != err.shape[:2]:
        raise ValueError(f"mask must have shape {err.shape[:2]}, got {mask.shape}")
    out = np.where(mask[:, :, None], err, 0.0).sum(axis=1)  # NaN inside the mask propagates
    out[~mask.any(axis=1)] = np.nan
    return out


def mean_policy_error(err, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """NaN-skipping mean of policy error over masked steps. Returns (mean (P, A), n_obs (P, A))."""
    err = as_agents(err, "err")
    if mask is None:
        mask = np.ones(err.shape[:2], dtype=bool)
    use = mask[:, :, None] & np.isfinite(err)
    n = use.sum(axis=1)
    s = np.where(use, err, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return mean, n
