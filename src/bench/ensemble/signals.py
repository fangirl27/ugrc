"""Early-warning signals (D-039, D-040). Column t of every signal uses returns
r_0 .. r_{t-1} only (the information behind the allocation pi_t), or agents'
executed allocations and beliefs at t, which use the same information.

log_ret is (P, T): r_k is the log return over (k, k+1], observed at step k+1.
Undefined cells are NaN. Higher values mean "more alarming" for every signal.
"""

from __future__ import annotations

import numpy as np

from bench.metrics.disagreement import disagreement


def _lagged(log_ret: np.ndarray) -> np.ndarray:
    """x[:, t] = r_{t-1}; x[:, 0] = NaN."""
    lr = np.asarray(log_ret, float)
    return np.concatenate([np.full((lr.shape[0], 1), np.nan), lr[:, :-1]], axis=1)


def rolling_vol(log_ret: np.ndarray, window: int, dt: float) -> np.ndarray:
    """(P, T) annualised std (ddof 1) of r_{t-window} .. r_{t-1}; NaN for t < window."""
    lr = np.asarray(log_ret, float)
    P, T = lr.shape
    c1 = np.concatenate([np.zeros((P, 1)), np.cumsum(lr, axis=1)], axis=1)        # c1[:, t] = sum r_0..r_{t-1}
    c2 = np.concatenate([np.zeros((P, 1)), np.cumsum(lr * lr, axis=1)], axis=1)
    out = np.full((P, T), np.nan)
    t = np.arange(window, T)
    s1 = c1[:, t] - c1[:, t - window]
    s2 = c2[:, t] - c2[:, t - window]
    var = (s2 - s1 * s1 / window) / (window - 1)
    out[:, t] = np.sqrt(np.maximum(var, 0.0) / dt)
    return out


def standardized_returns(log_ret: np.ndarray, ref_window: int, min_ref: int) -> np.ndarray:
    """(P, T) z_s = (r_s - m_s) / sd_s, with m_s, sd_s (ddof 1) from the up-to-ref_window
    returns before r_s; NaN when fewer than min_ref of them exist."""
    lr = np.asarray(log_ret, float)
    P, T = lr.shape
    c1 = np.concatenate([np.zeros((P, 1)), np.cumsum(lr, axis=1)], axis=1)
    c2 = np.concatenate([np.zeros((P, 1)), np.cumsum(lr * lr, axis=1)], axis=1)
    z = np.full((P, T), np.nan)
    s = np.arange(min_ref, T)
    lo = np.maximum(s - ref_window, 0)
    n = (s - lo).astype(float)
    s1 = c1[:, s] - c1[:, lo]
    s2 = c2[:, s] - c2[:, lo]
    m = s1 / n
    var = (s2 - n * m * m) / (n - 1)
    z[:, s] = (lr[:, s] - m) / np.sqrt(var)
    return z


def _cusum(x: np.ndarray) -> np.ndarray:
    """C_t = max(0, C_{t-1} + x_{t-1}) over the defined x; NaN before the first defined x."""
    P, T = x.shape
    out = np.full((P, T), np.nan)
    c = np.full(P, np.nan)
    for t in range(1, T):
        xv = x[:, t - 1]
        ok = np.isfinite(xv)
        c = np.where(ok, np.maximum(0.0, np.where(np.isfinite(c), c, 0.0) + np.where(ok, xv, 0.0)), c)
        out[:, t] = c
    return out


def cusum_mean(log_ret, ref_window: int, min_ref: int, k: float) -> np.ndarray:
    """One-sided CUSUM for a downward shift in the mean of standardised returns."""
    z = standardized_returns(log_ret, ref_window, min_ref)
    return _cusum(-z - k)


def cusum_var(log_ret, ref_window: int, min_ref: int, k: float) -> np.ndarray:
    """One-sided CUSUM for an upward shift in the variance of standardised returns."""
    z = standardized_returns(log_ret, ref_window, min_ref)
    return _cusum(z * z - 1.0 - k)


def agent_disagreement(pi_by_agent: dict[str, np.ndarray], agents) -> np.ndarray:
    """Population std of the executed allocations of the named agents (D-016, D-039)."""
    return disagreement(np.stack([np.asarray(pi_by_agent[a], float) for a in agents], axis=2), "std")


SIGNALS = ("disagreement", "disagreement_all", "disagreement_volnorm", "rolling_vol", "cusum_mean", "cusum_var",
           "hmm_p_bear")


def all_signals(log_ret: np.ndarray, pi_by_family: dict[str, np.ndarray], p_bear: np.ndarray, ew, dt: float
                ) -> dict[str, np.ndarray]:
    """Every H3 signal for one market. pi_by_family maps the population family names
    (fixed_mix, rolling_merton, hmm_online) to executed allocations; p_bear is the
    online HMM agent's P(low-drift state)."""
    vol = rolling_vol(log_ret, ew.vol_window, dt)
    D = agent_disagreement(pi_by_family, ew.disagreement_agents)
    return {
        "disagreement": D,
        "disagreement_all": agent_disagreement(pi_by_family, ew.disagreement_all_agents),
        "disagreement_volnorm": D * vol ** 2,
        "rolling_vol": vol,
        "cusum_mean": cusum_mean(log_ret, ew.cusum_ref_window, ew.cusum_min_ref, ew.cusum_k),
        "cusum_var": cusum_var(log_ret, ew.cusum_ref_window, ew.cusum_min_ref, ew.cusum_k),
        "hmm_p_bear": np.asarray(p_bear, float),
    }
