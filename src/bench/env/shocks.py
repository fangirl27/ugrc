"""Shock scheduler: turns the shock list in a config into per-path parameter paths.

Index convention (shared with gbm.py, portfolio.py and oracle.py):
  prices S[:, 0..T], returns indexed k = 0..T-1 over the interval (k, k+1].
  mu[:, k], sigma[:, k] and log_jump[:, k] govern return k.
  A drift/vol shock at tau sets mu/sigma for every k >= tau (persistent).
  A jump at tau adds log(1 + value) to return tau only (one-off).
  A ramp at tau moves mu or sigma linearly from the base value to `value` over
  [tau, tau + length), reaching it at the last ramp step, then holds it (D-032).
A policy chosen at step k is held over return k.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.config import Config
from bench.rng import Stream, path_rng


@dataclass(frozen=True)
class Schedule:
    mu: np.ndarray        # (paths, T) drift governing return k
    sigma: np.ndarray     # (paths, T) volatility governing return k
    log_jump: np.ndarray  # (paths, T) deterministic log-jump added to return k
    tau: np.ndarray       # (paths, n_shocks) realised shock step per shock; E2: (paths, 1) first switch, -1 = none
    regime: np.ndarray | None = None  # (paths, T) int8 hidden state governing return k (E2 only)

    @property
    def n_paths(self) -> int:
        return self.mu.shape[0]


def draw_shock_times(cfg: Config, split: str, paths: np.ndarray) -> np.ndarray:
    """Realised tau for each (path, shock). Fixed taus are broadcast; random ones are
    drawn from the SHOCK_TIMES stream so they never disturb the diffusion draws."""
    n_shocks = len(cfg.shocks)
    tau = np.empty((len(paths), n_shocks), dtype=np.int64)
    random_idx = [j for j, s in enumerate(cfg.shocks) if s.is_random]
    for j, s in enumerate(cfg.shocks):
        if not s.is_random:
            tau[:, j] = s.tau
    if random_idx:
        for i, p in enumerate(paths):
            rng = path_rng(cfg.seeds.master, split, int(p), Stream.SHOCK_TIMES)
            for j in random_idx:
                lo, hi = cfg.shocks[j].tau_range
                tau[i, j] = rng.integers(lo, hi + 1)
    return tau


def build_schedule(cfg: Config, split: str, paths: np.ndarray) -> Schedule:
    n, T = len(paths), cfg.market.n_steps
    k = np.arange(T)[None, :]
    tau = draw_shock_times(cfg, split, paths)

    mu = np.full((n, T), cfg.market.mu)
    sigma = np.full((n, T), cfg.market.sigma)
    log_jump = np.zeros((n, T))
    # For persistent shocks, the most recent one (largest tau <= k) wins.
    # Ties at the same tau go to the shock listed later in the config.
    mu_since = np.full((n, T), -1)
    sig_since = np.full((n, T), -1)

    for j, s in enumerate(cfg.shocks):
        tj = tau[:, j][:, None]
        if s.type == "drift":
            m = (k >= tj) & (tj >= mu_since)
            mu = np.where(m, s.value, mu)
            mu_since = np.where(m, tj, mu_since)
        elif s.type == "vol":
            m = (k >= tj) & (tj >= sig_since)
            sigma = np.where(m, s.value, sigma)
            sig_since = np.where(m, tj, sig_since)
        elif s.type in ("drift_ramp", "vol_ramp"):
            frac = np.minimum((k - tj + 1) / s.length, 1.0)
            m = (k >= tj) & (tj >= (mu_since if s.type == "drift_ramp" else sig_since))
            if s.type == "drift_ramp":
                mu = np.where(m, cfg.market.mu + (s.value - cfg.market.mu) * frac, mu)
                mu_since = np.where(m, tj, mu_since)
            else:
                sigma = np.where(m, cfg.market.sigma + (s.value - cfg.market.sigma) * frac, sigma)
                sig_since = np.where(m, tj, sig_since)
        elif s.type == "jump":
            log_jump[np.arange(n), tau[:, j]] += np.log1p(s.value)
        else:  # pragma: no cover - validated in config
            raise ValueError(s.type)

    for a in (mu, sigma, log_jump, tau):
        a.setflags(write=False)
    return Schedule(mu=mu, sigma=sigma, log_jump=log_jump, tau=tau)
