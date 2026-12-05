"""Simulators for E3 (jumps inside hidden regimes) and E4 (stochastic volatility), D-089.

E3  The two-state regime of E2 (regime.py) plus jumps. Given the regime i governing return k, a jump
    happens with probability p_i = rate_i dt (at most one per step) and its log size is N(m_i, s_i^2).
    The jumps are compensated: the normal part's drift is lowered so the regime's mean return stays mu_i.
    Occurrence and size come from their own seed stream (Stream.JUMPS), so Z and the regime path are
    those of the same path in E2.
E4  The variance follows a K-state reversible Markov chain built from CIR (vol_chain). State s_k governs return k.
    The state path uses the regime stream (Stream.REGIME). Drift is constant.

schedule.regime holds the full-information state: the regime in E3, the variance state in E4.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.stats import gamma

from bench.config import Config
from bench.env.regime import build_regime_schedule, regime_uniforms
from bench.env.shocks import Schedule
from bench.rng import Stream, path_rng


def _freeze(*arrs) -> None:
    for a in arrs:
        a.setflags(write=False)


# ------------------------------------------------------------------ E3
def jump_draws(cfg: Config, split: str, paths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(u, e), each (P, T): uniforms for occurrence, standard normals for size."""
    T = cfg.market.n_steps
    u, e = np.empty((len(paths), T)), np.empty((len(paths), T))
    for i, p in enumerate(paths):
        rng = path_rng(cfg.seeds.master, split, int(p), Stream.JUMPS)
        u[i] = rng.random(T)
        e[i] = rng.standard_normal(T)
    return u, e


def diffusion_drift(cfg: Config) -> np.ndarray:
    """(2,) drift of the normal part per regime, lowered so that each regime's expected one-step gross return is
    exp(mu_i dt), as without jumps (compensated jumps, D-089 section 2): exp(mu_d dt) (1 + p (E[e^J] - 1)) = exp(mu dt)."""
    j, dt = cfg.jumps, cfg.market.dt
    p = np.asarray(j.rate) * dt
    k = np.expm1(np.asarray(j.mean) + 0.5 * np.asarray(j.sd) ** 2)
    return np.asarray(cfg.regime.mu) - np.log1p(p * k) / dt


def build_jump_regime_schedule(cfg: Config, split: str, paths: np.ndarray) -> Schedule:
    """schedule.mu is the drift of the normal part (diffusion_drift), so log_returns() needs no change."""
    base = build_regime_schedule(cfg, split, paths)
    j, s = cfg.jumps, base.regime
    u, e = jump_draws(cfg, split, paths)
    p = np.asarray(j.rate) * cfg.market.dt
    hit = u < p[s]
    log_jump = np.where(hit, np.asarray(j.mean)[s] + np.asarray(j.sd)[s] * e, 0.0)
    mu = diffusion_drift(cfg)[s]
    _freeze(log_jump, mu)
    return Schedule(mu=mu, sigma=base.sigma, log_jump=log_jump, tau=base.tau, regime=s)


# ------------------------------------------------------------------ E4
@lru_cache(maxsize=16)
def _vol_chain(theta: float, kappa: float, xi: float, K: int, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reversible birth-death chain for CIR (D-089 section 3). Bins: K equal-probability bins of the stationary
    gamma law. State variance: the bin's conditional mean. Rates: the finite-volume form of the Fokker-Planck
    flux J = -a p_s d/dv (p / p_s), a(v) = xi^2 v / 2, across each bin edge, so the chain's stationary law is
    exactly 1/K per bin and its mean reverts at rate kappa. P = expm(Q dt)."""
    a, scale = 2 * kappa * theta / xi**2, xi**2 / (2 * kappa)          # stationary gamma of CIR
    edges = gamma.ppf(np.arange(K + 1) / K, a, scale=scale)            # 0, ..., inf
    v = theta * K * np.diff(gamma.cdf(edges, a + 1, scale=scale))      # E[v | bin]
    p0 = np.full(K, 1.0 / K)
    Q = np.zeros((K, K))
    for j in range(1, K):
        c = 0.5 * xi**2 * edges[j] * gamma.pdf(edges[j], a, scale=scale) / (v[j] - v[j - 1])
        Q[j - 1, j], Q[j, j - 1] = c / p0[j - 1], c / p0[j]
    Q -= np.diag(Q.sum(axis=1))
    P = np.clip(expm(Q * dt), 0.0, None)
    P /= P.sum(axis=1, keepdims=True)
    return v, P, p0


def vol_chain(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(v, P, p0): state variances (K,), transition matrix (K, K), stationary start distribution (K,). Read-only."""
    sv = cfg.stochvol
    if sv is None:
        raise ValueError("vol_chain needs an E4 config")
    out = tuple(np.array(x) for x in _vol_chain(sv.theta, sv.kappa, sv.xi, sv.n_states, cfg.market.dt))
    _freeze(*out)
    return out


def sample_chain(u: np.ndarray, P: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """(paths, T) state path of a Markov chain by inversion: u_0 picks s_0 from p0, u_k picks s_k from row s_{k-1}."""
    K = len(p0)
    cp0, cP = np.cumsum(p0), np.cumsum(P, axis=1)
    s = np.empty(u.shape, dtype=np.int16)
    s[:, 0] = np.minimum((u[:, :1] >= cp0[None]).sum(axis=1), K - 1)
    for k in range(1, u.shape[1]):
        s[:, k] = np.minimum((u[:, k:k + 1] >= cP[s[:, k - 1]]).sum(axis=1), K - 1)
    return s


def build_stochvol_schedule(cfg: Config, split: str, paths: np.ndarray) -> Schedule:
    v, P, p0 = vol_chain(cfg)
    s = sample_chain(regime_uniforms(cfg, split, paths), P, p0)
    mu = np.full(s.shape, cfg.market.mu)
    sigma = np.sqrt(v)[s]
    log_jump = np.zeros(s.shape)
    tau = np.empty((len(paths), 0), dtype=np.int64)                    # no shock times in E4
    _freeze(mu, sigma, log_jump, tau, s)
    return Schedule(mu=mu, sigma=sigma, log_jump=log_jump, tau=tau, regime=s)
