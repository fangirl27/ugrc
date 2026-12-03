"""Information boundaries.

Agents receive a MarketView: observed prices up to and including step t, plus
public constants (r, dt, allocation bounds). Nothing else. The view holds a
*copy* of the price history, so there is no way to reach future prices through
array bases, and it has no attribute for mu, sigma, shocks or the oracle.

The full-information oracle receives an OracleView: the true parameters that
govern the *next* return (mu_t, sigma_t) and nothing about later steps. Jumps
are not part of its information set (see DECISIONS.md, D-004).
"""

from __future__ import annotations

import numpy as np

from bench.env.gbm import MarketPaths


def _frozen_copy(a: np.ndarray) -> np.ndarray:
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


class MarketView:
    """What a trading agent may see at decision step t (0 <= t < T)."""

    __slots__ = ("t", "prices", "r", "dt", "pi_min", "pi_max", "n_paths")

    def __init__(self, market: MarketPaths, t: int):
        if not 0 <= t < market.n_steps:
            raise IndexError(f"decision step must be in [0, {market.n_steps}), got {t}")
        cfg = market.cfg
        self.t = int(t)
        self.prices = _frozen_copy(market.prices[:, : t + 1])  # (P, t+1), S_0..S_t
        self.r = cfg.market.r
        self.dt = cfg.market.dt
        self.pi_min = cfg.portfolio.pi_min
        self.pi_max = cfg.portfolio.pi_max
        self.n_paths = market.n_paths

    @classmethod
    def from_history(cls, history: "PriceHistory", t: int) -> "MarketView":
        """Cheap view used during rollouts: a read-only slice of a buffer whose
        entries after t have not been filled yet (they are NaN), so nothing
        reachable from the view, its .base included, holds future prices."""
        if t != history.revealed:
            raise ValueError(f"history revealed up to {history.revealed}, view requested at {t}")
        v = object.__new__(cls)
        prices = history.buf[:, : t + 1].view()
        prices.setflags(write=False)
        for k, val in (("t", int(t)), ("prices", prices), ("r", history.r), ("dt", history.dt),
                       ("pi_min", history.pi_min), ("pi_max", history.pi_max), ("n_paths", history.buf.shape[0])):
            object.__setattr__(v, k, val)
        return v

    @property
    def log_returns(self) -> np.ndarray:
        """Observed log returns up to t, shape (P, t)."""
        return np.diff(np.log(self.prices), axis=1)

    def __setattr__(self, name, value):
        if hasattr(self, name):
            raise AttributeError("MarketView is read-only")
        object.__setattr__(self, name, value)


class PriceHistory:
    """Prices revealed one step at a time during a rollout. Unrevealed entries are NaN."""

    def __init__(self, market: MarketPaths):
        cfg = market.cfg
        self._prices = market.prices
        self.buf = np.full_like(market.prices, np.nan)
        self.revealed = -1
        self.r, self.dt = cfg.market.r, cfg.market.dt
        self.pi_min, self.pi_max = cfg.portfolio.pi_min, cfg.portfolio.pi_max

    def reveal(self, t: int) -> None:
        if t != self.revealed + 1:
            raise ValueError("prices must be revealed in order")
        self.buf[:, t] = self._prices[:, t]
        self.revealed = t


class OracleView:
    """What the full-information oracle may see at decision step t."""

    __slots__ = ("t", "mu", "sigma", "r", "dt", "pi_min", "pi_max", "n_paths")

    def __init__(self, market: MarketPaths, t: int):
        if not 0 <= t < market.n_steps:
            raise IndexError(f"decision step must be in [0, {market.n_steps}), got {t}")
        cfg = market.cfg
        self.t = int(t)
        self.mu = _frozen_copy(market.schedule.mu[:, t])        # (P,)
        self.sigma = _frozen_copy(market.schedule.sigma[:, t])  # (P,)
        self.r = cfg.market.r
        self.dt = cfg.market.dt
        self.pi_min = cfg.portfolio.pi_min
        self.pi_max = cfg.portfolio.pi_max
        self.n_paths = market.n_paths

    def __setattr__(self, name, value):
        if hasattr(self, name):
            raise AttributeError("OracleView is read-only")
        object.__setattr__(self, name, value)
