"""Utility regret, two estimators of the same quantity.

1. Paired Monte Carlo (the headline number, as the Phases doc asks):
       R[p, a] = log W_T^oracle[p] - log W_T^agent[p, a]
   on identical paths, so the market noise common to both largely cancels.

2. Expected step regret (noise-free, evaluation only):
       r[p, t, a] = g(pi*_t; theta_t) - g(pi_t; theta_t)
   where g is the exact one-step expected log growth from bench.oracle and
   theta_t = (mu_t, sigma_t, jump_t) is the true parameter. Because pi_t is chosen
   from information up to t and return t is independent of that information,
   E[sum_t r_t] equals E[R]. The sum has far lower variance than R because the
   realised return noise is integrated out. It uses true parameters, so it may only
   ever be computed by the evaluator, never fed back to an agent or allocator.

Both are >= 0 in expectation when the oracle is optimal for every step. On a jump
step the full-information oracle is not optimal (D-004), so r can be negative there.
"""

from __future__ import annotations

import numpy as np

from bench.metrics._shape import as_agents, as_tau, window_complete
from bench.optimize import mixture_log_growth
from bench.oracle import expected_log_growth


def _oracle_lw(log_wealth_oracle, n_agents: int) -> np.ndarray:
    lw = np.asarray(log_wealth_oracle, float)
    if lw.ndim == 3:
        raise ValueError("oracle log wealth must not have an agent axis")
    return lw[:, :, None] if lw.ndim == 2 else lw[:, None]


def terminal_regret(log_wealth_oracle, log_wealth_agents) -> np.ndarray:
    """Paired terminal log-utility regret, (P, A). Inputs are log wealth paths:
    oracle (P, T+1) or terminal (P,); agents (P, T+1, A) or terminal (P, A)."""
    la = np.asarray(log_wealth_agents, float)
    if la.ndim == 3:
        la = la[:, -1, :]
    if la.ndim == 1:
        la = la[:, None]
    lo = _oracle_lw(log_wealth_oracle, la.shape[1])
    lo = lo[:, -1, :] if lo.ndim == 3 else lo
    if lo.shape[0] != la.shape[0]:
        raise ValueError(f"path count mismatch: {lo.shape[0]} vs {la.shape[0]}")
    return lo - la


def window_regret(log_wealth_oracle, log_wealth_agents, tau, start: int, end: int) -> np.ndarray:
    """Paired regret in log growth over decision steps [tau+start, tau+end), (P, A).
    Wealth index t is wealth before decision t, so the window runs from wealth index
    tau+start to tau+end. NaN where the window does not fit or there is no shock."""
    la = as_agents(log_wealth_agents, "log_wealth_agents")
    lo = _oracle_lw(log_wealth_oracle, la.shape[2])
    P, T1, _ = la.shape
    tau = as_tau(tau, P, T1 - 1)
    ok = window_complete(tau, T1 - 1, start, end)
    i0 = np.clip(tau + start, 0, T1 - 1)
    i1 = np.clip(tau + end, 0, T1 - 1)
    rows = np.arange(P)
    g_a = la[rows, i1, :] - la[rows, i0, :]
    g_o = lo[rows, i1, :] - lo[rows, i0, :]
    out = g_o - g_a
    out[~ok] = np.nan
    return out


def expected_step_regret(pi_agents, pi_oracle, mu, sigma, log_jump, r: float, dt: float, n_nodes: int = 64,
                         chunk: int = 256) -> np.ndarray:
    """Exact one-step expected log-growth shortfall of each agent vs the oracle, (P, T, A).

    mu, sigma, log_jump are the true (P, T) parameter paths. NaN decisions give NaN.
    """
    pa = as_agents(pi_agents, "pi_agents")
    po = np.asarray(pi_oracle, float)
    mu, sigma, log_jump = (np.asarray(a, float) for a in (mu, sigma, log_jump))
    for nm, a in (("pi_oracle", po), ("mu", mu), ("sigma", sigma), ("log_jump", log_jump)):
        if a.shape != pa.shape[:2]:
            raise ValueError(f"{nm} must have shape {pa.shape[:2]}, got {a.shape}")
    P, T, A = pa.shape
    out = np.full((P, T, A), np.nan)
    for s in range(0, P, chunk):
        sl = slice(s, s + chunk)
        g_o = expected_log_growth(po[sl], mu[sl], sigma[sl], r, dt, log_jump[sl], n_nodes)
        for a in range(A):
            x = pa[sl, :, a]
            fin = np.isfinite(x)
            g_a = expected_log_growth(np.where(fin, x, 0.0), mu[sl], sigma[sl], r, dt, log_jump[sl], n_nodes)
            out[sl, :, a] = np.where(fin, g_o - g_a, np.nan)
    # identical decisions give exactly zero, not a rounding residue
    out[pa == po[:, :, None]] = 0.0
    return out


def expected_step_regret_mixture(pi_agents, pi_oracle, q, mu_states, sigma_states, r: float, dt: float,
                                 n_nodes: int = 64, chunk: int = 20000) -> np.ndarray:
    """Information-matched expected step regret, (P, T, A) (Phase 2, D-024).

        r[p, t, a] = G(pi*_t; q_t) - G(pi_t; q_t),   G(pi; q) = sum_i q_i g(pi; mu_i, sigma_i)

    with q_t the true-model predictive regime probabilities behind the
    information-matched oracle. Because pi*_t maximises G, every entry is >= 0, and
    because E[g(pi_t; theta(s_t)) | prices up to t] = G(pi_t; q_t) for any price-only
    pi_t, its sum has the same expectation as the paired regret against that oracle.
    Uses the true model, so it is computed by the evaluator only.
    """
    pa = as_agents(pi_agents, "pi_agents")
    po = np.asarray(pi_oracle, float)
    q = np.asarray(q, float)
    P, T, A = pa.shape
    if po.shape != (P, T) or q.shape[:2] != (P, T):
        raise ValueError("pi_oracle and q must match the agents' (paths, time)")
    K = q.shape[2]
    qf = q.reshape(-1, K)
    out = np.full((P, T, A), np.nan)
    flat_o = po.reshape(-1)
    g_o = np.concatenate([mixture_log_growth(flat_o[s:s + chunk], qf[s:s + chunk], mu_states, sigma_states, r, dt,
                                             n_nodes) for s in range(0, flat_o.size, chunk)])
    for a in range(A):
        x = pa[:, :, a].reshape(-1)
        fin = np.isfinite(x)
        xs = np.where(fin, x, 0.0)
        g_a = np.concatenate([mixture_log_growth(xs[s:s + chunk], qf[s:s + chunk], mu_states, sigma_states, r, dt,
                                                 n_nodes) for s in range(0, xs.size, chunk)])
        out[:, :, a] = np.where(fin, g_o - g_a, np.nan).reshape(P, T)
    out[pa == po[:, :, None]] = 0.0
    return out
