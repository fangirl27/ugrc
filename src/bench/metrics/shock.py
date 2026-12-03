"""Post-shock metrics: maximum deviation, adaptation latency, recovery quality.

All windows are offsets from the shock step tau and half-open, [tau+start, tau+end).
Decision tau is the first one made under the new parameters: the oracle switches
there (D-004), so error at tau measures how far the agent is from the new optimum.

Maximum post-shock deviation
    max of e_t over [tau, tau+H). NaN if the window is empty or all NaN.

Adaptation latency (censored)
    L = min { t - tau : t >= tau and e_s <= epsilon for all s in [t, t+k) }.
    A missing (NaN) error never counts as within epsilon, so it breaks a run.
    If no qualifying t exists with t + k <= T, the path is right-censored at
    c = T - k - tau: we know only that L > c. Censored paths are kept and reported
    through the censoring rate and a Kaplan-Meier median, never dropped.
    A path is not applicable (NaN, not censored) when there is no shock or
    tau + k > T, since then not even L = 0 could be confirmed.

Recovery quality
    RQ = 1 - mean(e over late window) / mean(e over early window), with the windows
    in configs/metrics.yaml (default: early = first month, late = sixth month).
    RQ = 1: error fully gone; 0: no improvement; < 0: worse than right after the shock.
    Both windows must fit entirely inside the horizon and contain no NaN, otherwise
    RQ is NaN. If the early-window error is <= zero_tol there was nothing to recover
    from; RQ is NaN with status NO_INITIAL_ERROR, and late-window error is still
    reported, so an agent that tracked the oracle through the shock is not penalised
    or rewarded by a 0/0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.metrics._shape import NO_SHOCK, as_agents, as_tau, window_complete, window_mask


# ---------------------------------------------------------------- max deviation
def max_post_shock_deviation(err, tau, horizon: int) -> np.ndarray:
    """(P, A) maximum policy error over [tau, tau + horizon), clipped to the run."""
    err = as_agents(err, "err")
    P, T, A = err.shape
    tau = as_tau(tau, P, T)
    m = window_mask(tau, T, 0, horizon)[:, :, None]
    vals = np.where(m & np.isfinite(err), err, -np.inf).max(axis=1)
    vals[np.isneginf(vals)] = np.nan
    return vals


# ---------------------------------------------------------------- latency
@dataclass(frozen=True)
class Censored:
    """Time-to-event result. time is the event time where observed, else the
    censoring time; NaN where the metric does not apply."""

    time: np.ndarray        # (P, A) float
    censored: np.ndarray    # (P, A) bool
    applicable: np.ndarray  # (P, A) bool

    @property
    def observed(self) -> np.ndarray:
        return self.applicable & ~self.censored

    def censoring_rate(self) -> np.ndarray:
        """(A,) share of applicable paths that never recovered within the horizon."""
        n = self.applicable.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, (self.censored & self.applicable).sum(axis=0) / np.maximum(n, 1), np.nan)


def adaptation_latency(err, tau, epsilon: float, k: int) -> Censored:
    err = as_agents(err, "err")
    P, T, A = err.shape
    tau = as_tau(tau, P, T)
    if k < 1 or k > T:
        raise ValueError(f"k must be in [1, {T}]")
    ok = (err <= epsilon) & np.isfinite(err)                       # NaN -> False
    c = np.concatenate([np.zeros((P, 1, A), int), np.cumsum(ok, axis=1)], axis=1)
    run = (c[:, k:, :] - c[:, :-k, :]) == k                         # (P, T-k+1, A): ok on [t, t+k)
    starts = np.arange(T - k + 1)[None, :, None]
    eligible = run & (starts >= tau[:, None, None]) & (tau[:, None, None] != NO_SHOCK)
    hit = eligible.any(axis=1)
    first = np.argmax(eligible, axis=1)

    applicable = np.broadcast_to(((tau != NO_SHOCK) & (tau + k <= T))[:, None], (P, A)).copy()
    time = np.where(hit, first - tau[:, None], (T - k - tau)[:, None]).astype(float)
    censored = applicable & ~hit
    time[~applicable] = np.nan
    return Censored(time=time, censored=censored, applicable=applicable)


def kaplan_meier(time: np.ndarray, censored: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier survival curve for one agent. Inputs (n,), NaN times ignored.
    Returns (event times, S(t) just after each). Events at a time are processed
    before censorings at the same time (standard convention)."""
    time = np.asarray(time, float)
    censored = np.asarray(censored, bool)
    keep = np.isfinite(time)
    time, censored = time[keep], censored[keep]
    ev_times, d = np.unique(time[~censored], return_counts=True)
    at_risk = time.size - np.searchsorted(np.sort(time), ev_times, side="left")
    return ev_times, np.cumprod(1.0 - d / at_risk)


def km_median(time: np.ndarray, censored: np.ndarray) -> float:
    """Smallest t with S(t) <= 0.5. +inf if survival never drops to 0.5 (more than
    half the paths censored before that), NaN if there is no applicable path."""
    time = np.asarray(time, float)
    if not np.any(np.isfinite(time)):
        return float("nan")
    t, s = kaplan_meier(time, censored)
    below = np.nonzero(s <= 0.5 + 1e-12)[0]
    return float(t[below[0]]) if below.size else float("inf")


# ---------------------------------------------------------------- recovery
OK, NO_SHOCK_STATUS, WINDOW_INCOMPLETE, MISSING, NO_INITIAL_ERROR = 0, 1, 2, 3, 4
RECOVERY_STATUS = {OK: "ok", NO_SHOCK_STATUS: "no_shock", WINDOW_INCOMPLETE: "window_incomplete",
                   MISSING: "missing", NO_INITIAL_ERROR: "no_initial_error"}


@dataclass(frozen=True)
class Recovery:
    rq: np.ndarray          # (P, A) recovery quality, NaN unless status == OK
    early: np.ndarray       # (P, A) mean error in the early window
    late: np.ndarray        # (P, A) mean error in the late window
    status: np.ndarray      # (P, A) int, see RECOVERY_STATUS


def _window_mean(err, tau, T, w):
    m = window_mask(tau, T, *w)[:, :, None]
    n = m.sum(axis=1)
    s = np.where(m, err, 0.0).sum(axis=1)                          # NaN propagates
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def recovery_quality(err, tau, early: tuple[int, int], late: tuple[int, int], zero_tol: float = 1e-12) -> Recovery:
    err = as_agents(err, "err")
    P, T, A = err.shape
    tau = as_tau(tau, P, T)
    if early[1] > late[0]:
        raise ValueError("early window must end before the late window starts")
    e_mean = _window_mean(err, tau, T, early)
    l_mean = _window_mean(err, tau, T, late)
    complete = (window_complete(tau, T, *early) & window_complete(tau, T, *late))[:, None]

    status = np.full((P, A), OK, dtype=np.int8)
    status[~np.isfinite(e_mean) | ~np.isfinite(l_mean)] = MISSING
    status[np.isfinite(e_mean) & np.isfinite(l_mean) & (e_mean <= zero_tol)] = NO_INITIAL_ERROR
    status[np.broadcast_to(~complete, (P, A))] = WINDOW_INCOMPLETE
    status[tau == NO_SHOCK] = NO_SHOCK_STATUS

    with np.errstate(invalid="ignore", divide="ignore"):
        rq = 1.0 - l_mean / e_mean
    rq = np.where(status == OK, rq, np.nan)
    e_mean = np.where(np.broadcast_to(complete, (P, A)), e_mean, np.nan)
    l_mean = np.where(np.broadcast_to(complete, (P, A)), l_mean, np.nan)
    return Recovery(rq=rq, early=e_mean, late=l_mean, status=status)
