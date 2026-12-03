"""Early-warning metrics for a scalar signal s[p, t] (higher = more alarming).

Labels (step t on a path with change point tau, horizon h):
  mode "precursor": positive if tau - h <= t < tau, negative if t < tau - h,
                    ignored if t >= tau. Asks: does the signal rise *before* the change?
  mode "detection": positive if tau <= t < tau + h, negative if t < tau,
                    ignored if t >= tau + h. Asks: does it rise *soon after* the change?
  Paths with no change are all negative in both modes.
  lag (detection mode only): a change at tau first shows in return r_tau, which is
  observed at step tau + 1, so a signal at t = tau cannot know about it. With
  lag = 1 the detection window starts at tau + lag: positives [tau + lag,
  tau + lag + h), negatives t < tau + lag, and detection delay is counted from
  tau + lag. Phase 3 uses lag = 1 (D-071); lag = 0 is the original D-016 convention.
If changes are memoryless (Markov switching) no causal signal can beat chance in
precursor mode, so H3 should be judged on detection mode and detection delay unless
the scenario has precursors (Project instructions, "Claims to watch").

AUROC           Mann-Whitney statistic over all labelled (path, t) cells, ties get
                half credit. NaN if either class is empty. Non-finite scores are dropped.
Detection delay first t >= tau + lag with s_t > threshold, minus (tau + lag).
                Censored at T - 1 - (tau + lag) if the alarm never fires (same
                Censored type as latency).
Lead time       tau - (first t in [tau - h, tau) with s_t > threshold), in [1, h].
                NaN if there was no alarm in that window ("no warning").
False alarms    any alarm at t < tau - h (precursor) or t < tau (detection); on
                no-change paths, any alarm at all.

Thresholds are inputs. They must be fixed on training/validation seeds, never on
test seeds, and the signal must be built from observable data only.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from bench.metrics._shape import NO_SHOCK, as_tau
from bench.metrics.shock import Censored

MODES = ("precursor", "detection")


def labels(tau, n_steps: int, horizon: int, mode: str = "detection", lag: int = 0) -> np.ndarray:
    """int8 (P, T): 1 positive, 0 negative, -1 ignored."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if lag < 0 or (lag and mode != "detection"):
        raise ValueError("lag must be >= 0 and is only defined for detection mode")
    tau = np.atleast_1d(np.asarray(tau)).astype(np.int64)
    tau = as_tau(tau, tau.shape[0], n_steps)
    t = np.arange(n_steps)[None, :]
    tc = tau[:, None] + lag
    if mode == "precursor":
        pos = (t >= tc - horizon) & (t < tc)
        neg = t < tc - horizon
    else:
        pos = (t >= tc) & (t < tc + horizon)
        neg = t < tc
    out = np.full((tau.shape[0], n_steps), -1, dtype=np.int8)
    out[neg] = 0
    out[pos] = 1
    out[tau == NO_SHOCK] = 0
    return out


def auroc(score, lab) -> float:
    s = np.asarray(score, float).ravel()
    y = np.asarray(lab).ravel()
    use = (y >= 0) & np.isfinite(s)
    s, y = s[use], y[use]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _first_alarm(alarm: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """First t in [lo, hi) per path with alarm[p, t]; -1 if none."""
    t = np.arange(alarm.shape[1])[None, :]
    m = alarm & (t >= lo[:, None]) & (t < hi[:, None])
    return np.where(m.any(axis=1), np.argmax(m, axis=1), -1)


def detection_delay(score, tau, threshold: float, lag: int = 0) -> Censored:
    s = np.asarray(score, float)
    P, T = s.shape
    tau = as_tau(tau, P, T)
    if lag < 0:
        raise ValueError("lag must be >= 0")
    te = tau + lag                                     # first step the change is observable
    alarm = np.isfinite(s) & (s > threshold)
    first = _first_alarm(alarm, te, np.full(P, T))
    applicable = (tau != NO_SHOCK) & (te < T)
    hit = first >= 0
    time = np.where(hit, first - te, T - 1 - te).astype(float)
    time[~applicable] = np.nan
    return Censored(time=time[:, None], censored=(applicable & ~hit)[:, None], applicable=applicable[:, None])


def lead_time(score, tau, threshold: float, horizon: int) -> np.ndarray:
    """(P,) tau minus first alarm in [tau - h, tau); NaN if no warning or no change."""
    s = np.asarray(score, float)
    P, T = s.shape
    tau = as_tau(tau, P, T)
    alarm = np.isfinite(s) & (s > threshold)
    first = _first_alarm(alarm, np.maximum(tau - horizon, 0), tau)
    out = np.where(first >= 0, tau - first, np.nan).astype(float)
    out[tau == NO_SHOCK] = np.nan
    return out


def false_alarm(score, tau, threshold: float, horizon: int, mode: str = "detection", lag: int = 0) -> np.ndarray:
    """(P,) True if the signal alarmed in the negative region."""
    s = np.asarray(score, float)
    lab = labels(tau, s.shape[1], horizon, mode, lag)
    alarm = np.isfinite(s) & (s > threshold)
    return (alarm & (lab == 0)).any(axis=1)
