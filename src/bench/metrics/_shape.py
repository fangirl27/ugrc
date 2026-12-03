"""Array conventions shared by every metric.

Agent quantities are stacked as (P, T, A): paths, decision steps, agents.
Wealth-like quantities have T+1 time entries: (P, T+1, A).
The oracle has no agent axis: (P, T). It is broadcast against every agent, so
an oracle can never be mistaken for one of the agents being scored.
Shock times are per path: tau has shape (P,), integer, 0 < tau < T. A path with
no shock has tau = -1 and gets NaN for every post-shock metric.

Missing observations are NaN. Each metric documents what NaN does to it.
"""

from __future__ import annotations

import numpy as np

NO_SHOCK = -1


def as_agents(x, name: str = "x") -> np.ndarray:
    """Return a float (P, T, A) array. A 2-D input is treated as a single agent."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[:, :, None]
    if x.ndim != 3:
        raise ValueError(f"{name} must have shape (paths, time, agents) or (paths, time), got {x.shape}")
    return x


def as_oracle(x, name: str = "oracle") -> np.ndarray:
    """Return the oracle as (P, T, 1) so it broadcasts over agents."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 3:
        if x.shape[2] != 1:
            raise ValueError(f"{name} must not have an agent axis; got {x.shape}")
        return x
    if x.ndim != 2:
        raise ValueError(f"{name} must have shape (paths, time), got {x.shape}")
    return x[:, :, None]


def check_pt(a: np.ndarray, b: np.ndarray, what: str) -> None:
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f"{what}: (paths, time) mismatch {a.shape[:2]} vs {b.shape[:2]}")


def as_tau(tau, n_paths: int, n_steps: int) -> np.ndarray:
    """Per-path shock step as int (P,). Scalars broadcast. -1 means no shock."""
    tau = np.asarray(tau)
    if tau.ndim == 0:
        tau = np.full(n_paths, int(tau))
    if tau.shape != (n_paths,):
        raise ValueError(f"tau must have shape ({n_paths},), got {tau.shape}")
    tau = tau.astype(np.int64)
    bad = (tau != NO_SHOCK) & ((tau < 0) | (tau >= n_steps))
    if np.any(bad):
        raise ValueError(f"tau must be -1 or in [0, {n_steps}); got {tau[bad][:5]}")
    return tau


def window_mask(tau: np.ndarray, n_steps: int, start: int, end: int) -> np.ndarray:
    """Boolean (P, T) mask of steps t with tau + start <= t < tau + end, clipped to
    [0, T). Paths with no shock get an all-False row."""
    t = np.arange(n_steps)[None, :]
    lo = tau[:, None] + start
    hi = tau[:, None] + end
    m = (t >= lo) & (t < hi)
    m[tau == NO_SHOCK] = False
    return m


def window_complete(tau: np.ndarray, n_steps: int, start: int, end: int) -> np.ndarray:
    """(P,) True where the whole window [tau+start, tau+end) fits inside [0, T)."""
    return (tau != NO_SHOCK) & (tau + start >= 0) & (tau + end <= n_steps)
