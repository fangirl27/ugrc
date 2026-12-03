"""Regime filters for the two-state Gaussian HMM on daily log returns.

Emission: given s_k = i, the log return over (k, k+1] is
    r_k ~ N(m_i, v_i),  m_i = (mu_i - sigma_i^2 / 2) dt,  v_i = sigma_i^2 dt.

Predictive regime probability for decision t (what any price-only investor can know
when choosing pi_t):
    q_t(i) = P(s_t = i | r_0, ..., r_{t-1}),   q_0 = p0,
    f_t(i) propto q_t(i) N(r_t; m_i, v_i),     q_{t+1} = f_t P.

Two implementations on purpose (D-021):
  predictive_log   offline, log space, whole path at once. Used by the
                   information-matched oracle.
  OnlineFilter     one step at a time, probability space with per-step
                   rescaling. Used by the filter agents through MarketView.
They share only the emission parameterisation, so the critical Phase 2 check
(true-parameter filter agent == information-matched oracle) catches timing and
plumbing errors rather than comparing a function with itself. A brute-force
enumeration over all 2^T regime paths in the tests checks both.

baum_welch() fits the HMM to observed returns for the online-estimated filter
agent (D-023): scaled forward-backward, vectorised over paths, MAP transition
probabilities with pseudo-counts, a variance floor, and states ordered so that
state 0 has the higher drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

LOG_2PI = float(np.log(2.0 * np.pi))


def emission_moments(mu, sigma, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """(m, v): mean and variance of the daily log return per state."""
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    return (mu - 0.5 * sigma**2) * dt, sigma**2 * dt


def to_annual(m, v, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of emission_moments: (mu, sigma) from daily log-return mean and variance."""
    m, v = np.asarray(m, float), np.asarray(v, float)
    return m / dt + 0.5 * v / dt, np.sqrt(v / dt)


def emission_logpdf(r, mu, sigma, dt: float) -> np.ndarray:
    """log N(r; m_i, v_i). r (...), mu/sigma (K,) -> (..., K)."""
    m, v = emission_moments(mu, sigma, dt)
    r = np.asarray(r, float)[..., None]
    return -0.5 * (LOG_2PI + np.log(v) + (r - m) ** 2 / v)


def predictive_log(log_ret, mu, sigma, P, p0, dt: float) -> np.ndarray:
    """q[p, t, i] = P(s_t = i | r_0..r_{t-1}) for t = 0..T-1, from returns (P, T).
    The last return r_{T-1} is never used: no decision follows it."""
    log_ret = np.asarray(log_ret, float)
    n_paths, T = log_ret.shape
    lb = emission_logpdf(log_ret, mu, sigma, dt)                      # (P, T, K)
    with np.errstate(divide="ignore"):
        logP = np.log(np.asarray(P, float))                           # -inf allowed
        lq = np.broadcast_to(np.log(np.asarray(p0, float)), (n_paths, len(p0))).copy()
    out = np.empty(lb.shape)
    out[:, 0] = np.exp(lq)
    for t in range(T - 1):
        lf = lq + lb[:, t]
        lf = lf - logsumexp(lf, axis=1, keepdims=True)
        lq = logsumexp(lf[:, :, None] + logP[None], axis=1)
        out[:, t + 1] = np.exp(lq)
    return out


class OnlineFilter:
    """Causal predictive filter, one return at a time, in probability space.

    q is P(s_t | r_0..r_{t-1}) for the next decision. mu, sigma: (K,) shared or
    (paths, K) per path; P: (K, K) shared or (paths, K, K) per path.
    """

    def __init__(self, mu, sigma, P, q0, dt: float):
        self.m, self.v = emission_moments(mu, sigma, dt)
        self.P = np.asarray(P, float)
        self.q = np.array(q0, dtype=float, copy=True)

    def update(self, r: np.ndarray) -> np.ndarray:
        """Observe r_t (one per path) and return q_{t+1}."""
        r = np.asarray(r, float)[:, None]
        logd = -0.5 * (np.log(self.v) + (r - self.m) ** 2 / self.v)   # 2*pi constant cancels
        d = np.exp(logd - logd.max(axis=1, keepdims=True))             # rescaled densities in (0, 1]
        f = self.q * d
        f /= f.sum(axis=1, keepdims=True)
        P = self.P if self.P.ndim == 3 else self.P[None]
        self.q = (f[:, :, None] * P).sum(axis=1)                       # q_{t+1}(j) = sum_i f(i) P[i, j]
        return self.q


# ------------------------------------------------------------------ Baum-Welch (2 states)
@dataclass
class HMMFit:
    m: np.ndarray        # (P, 2) daily log-return mean per state
    v: np.ndarray        # (P, 2) daily log-return variance per state
    A: np.ndarray        # (P, 2, 2) transition matrix
    loglik: np.ndarray   # (P,) log likelihood of the data under the fit
    logpost: np.ndarray  # (P,) loglik + log prior of A (the EM objective)
    filt: np.ndarray     # (P, 2) P(s_{n-1} | r_0..r_{n-1}) under the fit
    occ: np.ndarray | None = None   # (P, 2) expected number of returns spent in each state (smoothed)

    def predictive(self) -> np.ndarray:
        """P(s_n | r_0..r_{n-1}): the belief for the next decision."""
        return (self.filt[:, :, None] * self.A).sum(axis=1)


def _e_step(r, m, v, A, p0):
    """Scaled forward-backward for 2 states, vectorised over paths. r (P, n).

    Arrays are time-major (n, P) so each step touches contiguous memory, and the
    loops do only the recursions; everything else is vectorised over time.
    Returns an EStep with the log likelihood, posterior state weights gamma (n, P)
    per state, expected transition counts xi (P, 2, 2), and the filtered
    distribution at the last step (P, 2)."""
    n_paths, n = r.shape
    rt = np.ascontiguousarray(r.T)                                     # (n, P)
    lb0 = -0.5 * (LOG_2PI + np.log(v[:, 0]) + (rt - m[:, 0]) ** 2 / v[:, 0])
    lb1 = -0.5 * (LOG_2PI + np.log(v[:, 1]) + (rt - m[:, 1]) ** 2 / v[:, 1])
    mx = np.maximum(lb0, lb1)
    b0 = np.exp(lb0 - mx)                                              # rescaled densities, (n, P)
    b1 = np.exp(lb1 - mx)
    A00, A01, A10, A11 = (np.ascontiguousarray(A[:, i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    D0, D1 = A00 - A10, A01 - A11
    # forward: alpha normalised to sum to 1, so predictive_j = A1j + alpha0 (A0j - A1j)
    al0 = np.empty((n, n_paths))
    al1 = np.empty((n, n_paths))
    c = np.empty((n, n_paths))
    a0, a1 = p0[0] * b0[0], p0[1] * b1[0]
    np.add(a0, a1, out=c[0])
    np.divide(a0, c[0], out=al0[0])
    np.divide(a1, c[0], out=al1[0])
    for t in range(1, n):
        x0 = al0[t - 1]
        a0 = (A10 + x0 * D0) * b0[t]
        a1 = (A11 + x0 * D1) * b1[t]
        ct = c[t]
        np.add(a0, a1, out=ct)
        np.divide(a0, ct, out=al0[t])
        np.divide(a1, ct, out=al1[t])
    # backward: u_j(t) = b_j(t+1) beta_j(t+1) / c(t+1),  beta_i(t) = sum_j A_ij u_j(t)
    bc0 = b0 / c
    bc1 = b1 / c
    U0 = np.empty((n - 1, n_paths))
    U1 = np.empty((n - 1, n_paths))
    be0 = np.ones((n, n_paths))
    be1 = np.ones((n, n_paths))
    for t in range(n - 2, -1, -1):
        u0 = np.multiply(bc0[t + 1], be0[t + 1], out=U0[t])
        u1 = np.multiply(bc1[t + 1], be1[t + 1], out=U1[t])
        np.add(A00 * u0, A01 * u1, out=be0[t])
        np.add(A10 * u0, A11 * u1, out=be1[t])
    h0, h1 = al0 * be0, al1 * be1
    hs = h0 + h1
    g0, g1 = h0 / hs, h1 / hs
    xi = np.empty((n_paths, 2, 2))
    if n > 1:
        xi[:, 0, 0] = A00 * (al0[:-1] * U0).sum(axis=0)
        xi[:, 0, 1] = A01 * (al0[:-1] * U1).sum(axis=0)
        xi[:, 1, 0] = A10 * (al1[:-1] * U0).sum(axis=0)
        xi[:, 1, 1] = A11 * (al1[:-1] * U1).sum(axis=0)
    else:
        xi[:] = 0.0
    loglik = np.log(c).sum(axis=0) + mx.sum(axis=0)
    filt = np.stack([al0[n - 1], al1[n - 1]], axis=1)
    return EStep(loglik=loglik, g0=g0, g1=g1, xi=xi, filt=filt, rt=rt)


@dataclass
class EStep:
    loglik: np.ndarray   # (P,)
    g0: np.ndarray       # (n, P) P(s_t = 0 | all data)
    g1: np.ndarray       # (n, P)
    xi: np.ndarray       # (P, 2, 2) expected transition counts
    filt: np.ndarray     # (P, 2) P(s_{n-1} | all data)
    rt: np.ndarray       # (n, P) returns, time-major

    @property
    def gamma(self) -> np.ndarray:
        """(P, n, 2)"""
        return np.stack([self.g0.T, self.g1.T], axis=2)


def _order(m, v, A, dt):
    """Relabel so that state 0 has the higher annualised drift."""
    mu = m / dt + 0.5 * v / dt
    sw = mu[:, 1] > mu[:, 0]
    if sw.any():
        m, v, A = m.copy(), v.copy(), A.copy()
        m[sw] = m[sw][:, ::-1]
        v[sw] = v[sw][:, ::-1]
        A[sw] = A[sw][:, ::-1, ::-1]
    return m, v, A


def baum_welch(r, m, v, A, p0, n_iter: int, var_floor: np.ndarray, kappa: float, dt: float,
               tol: float = 1e-8) -> HMMFit:
    """EM for a 2-state Gaussian HMM on returns r (P, n), starting from (m, v, A).

    M-step: weighted means and variances (variance floored at var_floor, (P,));
    A[i, j] = (expected transitions i->j + kappa) / (expected visits to i + 2 kappa),
    i.e. the MAP estimate under a Dirichlet(kappa + 1) prior per row.
    p0 is held fixed. States are reordered after every M-step (state 0 = higher drift).
    A path stops iterating once its EM objective improves by less than tol (or after
    n_iter iterations); the result does not depend on which other paths are in the batch.
    """
    r = np.asarray(r, float)
    p0 = np.asarray(p0, float)
    m, v, A = np.array(m, float), np.array(v, float), np.array(A, float)
    floor = np.asarray(var_floor, float)
    n_paths = r.shape[0]
    active = np.arange(n_paths)
    prev = np.full(n_paths, -np.inf)
    for _ in range(n_iter):
        if active.size == 0:
            break
        e = _e_step(r[active], m[active], v[active], A[active], p0)
        obj = e.loglik + kappa * np.log(A[active]).sum(axis=(1, 2))   # objective at the current params
        conv = obj - prev[active] < tol
        prev[active] = obj
        keep = ~conv
        active, e_g0, e_g1, e_xi, rt = active[keep], e.g0[:, keep], e.g1[:, keep], e.xi[keep], e.rt[:, keep]
        if active.size == 0:
            break
        new_m, new_v = np.empty((active.size, 2)), np.empty((active.size, 2))
        for k, g in enumerate((e_g0, e_g1)):
            gs = g.sum(axis=0)
            ok = gs > 1e-8
            mk = (g * rt).sum(axis=0) / np.maximum(gs, 1e-300)
            vk = (g * (rt - mk) ** 2).sum(axis=0) / np.maximum(gs, 1e-300)
            new_m[:, k] = np.where(ok, mk, m[active, k])
            new_v[:, k] = np.maximum(np.where(ok, vk, v[active, k]), floor[active])
        new_A = (e_xi + kappa) / (e_xi.sum(axis=2, keepdims=True) + 2.0 * kappa)
        m[active], v[active], A[active] = _order(new_m, new_v, new_A, dt)
    e = _e_step(r, m, v, A, p0)
    logpost = e.loglik + kappa * np.log(A).sum(axis=(1, 2))
    occ = np.stack([e.g0.sum(axis=0), e.g1.sum(axis=0)], axis=1)
    return HMMFit(m=m, v=v, A=A, loglik=e.loglik, logpost=logpost, filt=e.filt, occ=occ)
