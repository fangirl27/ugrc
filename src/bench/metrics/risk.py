"""Risk and exposure metrics.

Maximum drawdown       MDD = max_t (1 - W_t / max_{s<=t} W_s), in [0, 1).
                       Computed from log wealth for stability. A path with any NaN
                       wealth inside the range gets NaN.
CVaR_alpha             mean loss over the worst (1 - alpha) share of paths, using the
                       exact empirical estimator (fractional weight on the boundary
                       observation), so CVaR95 of 10 paths is the single worst loss,
                       of 30 paths it is (L1 + 0.5 L2) / 1.5. Losses are computed
                       across paths, separately for each agent. NaN losses are dropped
                       and counted. When n (1 - alpha) < min_tail_obs the value is still
                       returned but flagged unstable.
Window return          simple return of wealth over decision steps [tau+start, tau+end);
                       the crash-window loss is minus this.
Gross exposure         mean and max of |pi_t| over the run.
Turnover               mean over steps of |pi_t - pi_{t-1}| (changes in the target
                       allocation; drift of weights between rebalances is not counted).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.metrics._shape import as_agents, as_tau, window_complete


def max_drawdown(log_wealth, start: int | np.ndarray = 0, end: int | np.ndarray | None = None) -> np.ndarray:
    """(P, A) maximum drawdown of wealth over wealth indices [start, end] (inclusive).
    start/end may be per-path arrays (P,)."""
    lw = as_agents(log_wealth, "log_wealth")
    P, T1, A = lw.shape
    idx = np.arange(T1)[None, :]
    s = np.broadcast_to(np.asarray(start), (P,))[:, None]
    e = np.broadcast_to(np.asarray(T1 - 1 if end is None else end), (P,))[:, None]
    inside = ((idx >= s) & (idx <= e))[:, :, None]
    x = np.where(inside, lw, -np.inf)
    peak = np.maximum.accumulate(x, axis=1)
    with np.errstate(invalid="ignore"):
        dd = -np.expm1(x - peak)                                    # 1 - W/peak, exact near 0
    dd = np.where(inside, dd, 0.0)
    out = dd.max(axis=1)
    has_nan = (inside & ~np.isfinite(lw)).any(axis=1)
    out[has_nan] = np.nan
    return out


@dataclass(frozen=True)
class CVaR:
    value: np.ndarray     # (A,)
    var: np.ndarray       # (A,) smallest loss inside the tail
    n: np.ndarray         # (A,) non-NaN observations used
    tail_obs: np.ndarray  # (A,) n * (1 - alpha), may be fractional
    unstable: np.ndarray  # (A,) bool


def cvar(losses, alpha: float = 0.95, min_tail_obs: int = 10) -> CVaR:
    """CVaR of losses (larger = worse). losses: (n,) or (n, A); axis 0 is paths."""
    L = np.asarray(losses, float)
    if L.ndim == 1:
        L = L[:, None]
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    A = L.shape[1]
    value, var, n_obs, tail = (np.full(A, np.nan) for _ in range(4))
    for a in range(A):
        x = np.sort(L[np.isfinite(L[:, a]), a])[::-1]               # worst first
        n = x.size
        n_obs[a] = n
        if n == 0:
            continue
        m_raw = n * (1.0 - alpha)
        m = round(m_raw, 9) or m_raw                                # tail mass in observations; strip float fuzz
        tail[a] = m
        full = int(np.floor(m))
        frac = m - full
        if full >= n:
            value[a], var[a] = x.mean(), x[-1]
            continue
        num = x[:full].sum() + frac * x[full]
        value[a] = num / m
        var[a] = x[full - 1] if frac == 0 else x[full]
    return CVaR(value=value, var=var, n=n_obs.astype(int), tail_obs=tail, unstable=tail < min_tail_obs)


def window_return(log_wealth, tau, start: int, end: int) -> np.ndarray:
    """(P, A) simple return of wealth over decision steps [tau+start, tau+end).
    NaN where there is no shock or the window does not fit."""
    lw = as_agents(log_wealth, "log_wealth")
    P, T1, A = lw.shape
    tau = as_tau(tau, P, T1 - 1)
    ok = window_complete(tau, T1 - 1, start, end)
    rows = np.arange(P)
    i0 = np.clip(tau + start, 0, T1 - 1)
    i1 = np.clip(tau + end, 0, T1 - 1)
    out = np.expm1(lw[rows, i1, :] - lw[rows, i0, :])
    out[~ok] = np.nan
    return out


def gross_exposure(pi) -> tuple[np.ndarray, np.ndarray]:
    """(mean |pi|, max |pi|) over time, each (P, A). NaN steps skipped; all-NaN -> NaN."""
    x = np.abs(as_agents(pi, "pi"))
    fin = np.isfinite(x)
    n = fin.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.where(fin, x, 0).sum(axis=1) / np.maximum(n, 1), np.nan)
    mx = np.where(fin, x, -np.inf).max(axis=1)
    mx[np.isneginf(mx)] = np.nan
    return mean, mx


def turnover(pi) -> np.ndarray:
    """(P, A) mean |pi_t - pi_{t-1}| over t = 1..T-1. NaN if any step is NaN."""
    x = as_agents(pi, "pi")
    if x.shape[1] < 2:
        return np.full((x.shape[0], x.shape[2]), np.nan)
    return np.abs(np.diff(x, axis=1)).mean(axis=1)
