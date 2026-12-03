"""Hidden two-state Markov regime environment (E2).

The regime s_k in {0 = bull, 1 = bear} governs return k over (k, k+1]:

    log S[k+1] - log S[k] = (mu_{s_k} - sigma_{s_k}^2 / 2) dt + sigma_{s_k} sqrt(dt) Z_k

    s_0 ~ p0,   P(s_{k+1} = j | s_k = i) = P[i, j],   P[i, 1-i] = 1 / expected_duration_i.

Prices reuse the E0/E1 machinery unchanged: the regime path is turned into a
per-path parameter schedule (mu[:, k], sigma[:, k]) and gbm.log_returns does the
rest, with the same diffusion draws Z as E0/E1 for the same path index. The regime
draws come from their own seed stream (Stream.REGIME), so they never shift Z.

The regime path is stored on the Schedule for logging and evaluation only. It is
never reachable from a MarketView. For the H1 post-shock metrics the shock time of
a path is its first switch out of the starting state (D-020); paths that never
switch get tau = -1.
"""

from __future__ import annotations

import numpy as np

from bench.config import Config
from bench.env.shocks import Schedule
from bench.rng import Stream, path_rng


def regime_uniforms(cfg: Config, split: str, paths: np.ndarray) -> np.ndarray:
    T = cfg.market.n_steps
    u = np.empty((len(paths), T))
    for i, p in enumerate(paths):
        u[i] = path_rng(cfg.seeds.master, split, int(p), Stream.REGIME).random(T)
    return u


def sample_regimes(cfg: Config, split: str, paths: np.ndarray) -> np.ndarray:
    """(P, T) int8 regime path. u_0 picks s_0 from p0; u_k < switch_prob[s_{k-1}] switches."""
    g = cfg.regime
    if g is None:
        raise ValueError("sample_regimes needs an E2 config")
    u = regime_uniforms(cfg, split, paths)
    p_switch = np.asarray(g.switch_prob)
    s = np.empty(u.shape, dtype=np.int8)
    s[:, 0] = (u[:, 0] >= g.p0[0]).astype(np.int8)
    for k in range(1, u.shape[1]):
        prev = s[:, k - 1]
        s[:, k] = np.where(u[:, k] < p_switch[prev], 1 - prev, prev)
    return s


def first_switch(s: np.ndarray) -> np.ndarray:
    """(P,) first k >= 1 with s_k != s_0, or -1 if the path never leaves its start state."""
    moved = s != s[:, :1]
    return np.where(moved.any(axis=1), np.argmax(moved, axis=1), -1).astype(np.int64)


def build_regime_schedule(cfg: Config, split: str, paths: np.ndarray) -> Schedule:
    g = cfg.regime
    s = sample_regimes(cfg, split, paths)
    mu = np.asarray(g.mu)[s]
    sigma = np.asarray(g.sigma)[s]
    log_jump = np.zeros(s.shape)
    tau = first_switch(s)[:, None]
    for a in (mu, sigma, log_jump, tau, s):
        a.setflags(write=False)
    return Schedule(mu=mu, sigma=sigma, log_jump=log_jump, tau=tau, regime=s)
