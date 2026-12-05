"""Geometric Brownian motion simulator (E0) with scheduled shocks (E1) or a hidden
Markov regime (E2, see regime.py); E3 and E4 (D-089) in hidden.py.

Prices use the exact GBM log increment, so there is no Euler error in the price
path itself:

    log S[k+1] - log S[k] = (mu_k - sigma_k^2 / 2) dt + sigma_k sqrt(dt) Z_k + J_k

with Z_k ~ N(0, 1) i.i.d. and J_k the scheduled log-jump (zero except at jump shocks).
The only discretisation left in the system is that portfolios rebalance once per step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.config import Config
from bench.env.hidden import build_jump_regime_schedule, build_stochvol_schedule
from bench.env.regime import build_regime_schedule
from bench.env.shocks import Schedule, build_schedule
from bench.rng import Stream, path_indices, path_rng


@dataclass(frozen=True)
class MarketPaths:
    """Everything the simulator knows. Agents never see this object directly;
    they receive a MarketView (see bench.views)."""

    cfg: Config
    split: str
    paths: np.ndarray      # (P,) global path indices within the split
    prices: np.ndarray     # (P, T+1)
    log_ret: np.ndarray    # (P, T) log return over (k, k+1], jumps included
    z: np.ndarray          # (P, T) standard normal draws
    schedule: Schedule     # true mu, sigma, jumps, realised shock times (E2: also the regime path)

    @property
    def n_paths(self) -> int:
        return self.prices.shape[0]

    @property
    def n_steps(self) -> int:
        return self.log_ret.shape[1]

    @property
    def gross_ret(self) -> np.ndarray:
        return np.exp(self.log_ret)


def draw_normals(cfg: Config, split: str, paths: np.ndarray) -> np.ndarray:
    T = cfg.market.n_steps
    z = np.empty((len(paths), T))
    for i, p in enumerate(paths):
        z[i] = path_rng(cfg.seeds.master, split, int(p), Stream.DIFFUSION).standard_normal(T)
    return z


def log_returns(z: np.ndarray, sched: Schedule, dt: float) -> np.ndarray:
    return (sched.mu - 0.5 * sched.sigma**2) * dt + sched.sigma * np.sqrt(dt) * z + sched.log_jump


def simulate(cfg: Config, split: str, n_paths: int | None = None, paths: np.ndarray | None = None) -> MarketPaths:
    """Simulate paths `paths` (or 0..n_paths-1) of `split`. Pure function of (cfg, split, paths)."""
    if paths is None:
        if n_paths is None:
            raise ValueError("give n_paths or paths")
        paths = path_indices(n_paths)
    paths = np.asarray(paths, dtype=np.int64)
    build = {"E3": build_jump_regime_schedule, "E4": build_stochvol_schedule}.get(cfg.environment)
    if build is None:
        build = build_regime_schedule if cfg.regime is not None else build_schedule
    sched = build(cfg, split, paths)
    z = draw_normals(cfg, split, paths)
    lr = log_returns(z, sched, cfg.market.dt)
    log_s = np.log(cfg.market.s0) + np.concatenate([np.zeros((len(paths), 1)), np.cumsum(lr, axis=1)], axis=1)
    prices = np.exp(log_s)
    for a in (paths, prices, lr, z):
        a.setflags(write=False)
    return MarketPaths(cfg=cfg, split=split, paths=paths, prices=prices, log_ret=lr, z=z, schedule=sched)
