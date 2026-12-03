"""Observation of the RL agent (D-050), shared by training and evaluation.

At decision step t the agent sees, per path:

    [ r_{t-L}/c, ..., r_{t-1}/c,  min(t, L)/L,  (pi_{t-1} - mid)/half,  2 t/horizon - 1 ]

with r_k = log(S_{k+1}/S_k) computed from observed prices S_0..S_t only, entries with
k < 0 set to 0, c = return_scale, pi_{t-1} the previous *executed* (clipped) allocation
(initial_prev_pi at t = 0) and [pi_min, pi_max] = [mid - half, mid + half]. The training
environment and the evaluation agent both call `observation` on a price block, so the
two see bit-identical inputs (tested).
"""

from __future__ import annotations

import numpy as np


def obs_dim(window: int) -> int:
    return window + 3


def window_returns(prices: np.ndarray, t: int, window: int) -> np.ndarray:
    """(P, window) log returns r_{t-window}..r_{t-1} from prices[:, :t+1]; zeros before r_0."""
    P = prices.shape[0]
    out = np.zeros((P, window))
    k0 = max(0, t - window)
    if t > 0:
        r = np.diff(np.log(prices[:, k0: t + 1]), axis=1)    # r_{k0} .. r_{t-1}
        out[:, window - r.shape[1]:] = r
    return out


def observation(prices: np.ndarray, t: int, prev_pi: np.ndarray, window: int, return_scale: float,
                horizon: int, pi_min: float, pi_max: float) -> np.ndarray:
    """(P, window + 3) float32 observation at step t. `prices` may hold more than
    t + 1 columns; only columns 0..t are read."""
    P = prices.shape[0]
    mid, half = 0.5 * (pi_min + pi_max), 0.5 * (pi_max - pi_min)
    o = np.empty((P, window + 3))
    o[:, :window] = window_returns(prices, t, window) / return_scale
    o[:, window] = min(t, window) / window
    o[:, window + 1] = (np.asarray(prev_pi, float) - mid) / half
    o[:, window + 2] = 2.0 * t / horizon - 1.0
    return o.astype(np.float32)


def action_to_pi(a: np.ndarray, pi_min: float, pi_max: float) -> np.ndarray:
    """Unclipped linear map a -> pi with a = -1 -> pi_min and a = +1 -> pi_max."""
    return pi_min + (np.asarray(a, float) + 1.0) * 0.5 * (pi_max - pi_min)
