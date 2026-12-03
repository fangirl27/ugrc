"""Wealth dynamics, constraints, utility and policy rollout.

Wealth update over one step, with the fraction pi_k held over (k, k+1]:

    W[k+1] = W[k] * ((1 - pi_k) * exp(r dt) + pi_k * S[k+1] / S[k])

Rebalancing back to the target fraction happens at every step; there are no
transaction costs in Phase 0. Allocations are clipped to [pi_min, pi_max] by the
environment, so every policy (oracle included) faces the same constraint.
Utility is log utility (gamma = 1) of terminal wealth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from bench.env.gbm import MarketPaths
from bench.views import MarketView, OracleView, PriceHistory


class Agent(Protocol):
    name: str

    def decide(self, view: MarketView) -> np.ndarray: ...


class Oracle(Protocol):
    name: str

    def decide(self, view: OracleView) -> np.ndarray: ...


class RuinError(RuntimeError):
    """Wealth hit zero or below. Should be impossible under validated configs."""


def clip(pi: np.ndarray, pi_min: float, pi_max: float) -> np.ndarray:
    return np.clip(pi, pi_min, pi_max)


def step_growth(pi: np.ndarray, gross: np.ndarray, r: float, dt: float) -> np.ndarray:
    """Portfolio gross return over one step."""
    return (1.0 - pi) * np.exp(r * dt) + pi * gross


def log_utility(w: np.ndarray) -> np.ndarray:
    return np.log(w)


@dataclass(frozen=True)
class Rollout:
    name: str
    pi_raw: np.ndarray   # (P, T) action as proposed
    pi: np.ndarray       # (P, T) action as executed (after clipping)
    wealth: np.ndarray   # (P, T+1)

    @property
    def log_wealth(self) -> np.ndarray:
        return np.log(self.wealth)

    @property
    def terminal_utility(self) -> np.ndarray:
        return log_utility(self.wealth[:, -1])

    @property
    def step_log_growth(self) -> np.ndarray:
        return np.diff(self.log_wealth, axis=1)


def _run(market: MarketPaths, name: str, decide: Callable[[int], np.ndarray]) -> Rollout:
    cfg = market.cfg
    P, T = market.n_paths, market.n_steps
    r, dt = cfg.market.r, cfg.market.dt
    lo, hi = cfg.portfolio.pi_min, cfg.portfolio.pi_max
    gross = market.gross_ret

    pi_raw = np.empty((P, T))
    pi = np.empty((P, T))
    w = np.empty((P, T + 1))
    w[:, 0] = cfg.portfolio.w0
    for t in range(T):
        a = np.asarray(decide(t), dtype=float)
        a = np.broadcast_to(a, (P,)) if a.ndim == 0 else a
        if a.shape != (P,):
            raise ValueError(f"{name}: action at t={t} has shape {a.shape}, expected ({P},)")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name}: non-finite action at t={t}")
        pi_raw[:, t] = a
        pi[:, t] = clip(a, lo, hi)
        w[:, t + 1] = w[:, t] * step_growth(pi[:, t], gross[:, t], r, dt)
        if np.any(w[:, t + 1] <= 0):
            raise RuinError(f"{name}: wealth <= 0 at t={t + 1}")
    for a in (pi_raw, pi, w):
        a.setflags(write=False)
    return Rollout(name=name, pi_raw=pi_raw, pi=pi, wealth=w)


def run_agent(market: MarketPaths, agent: Agent) -> Rollout:
    """Roll an agent forward. At step t it sees a MarketView over prices 0..t,
    built from a buffer in which later prices have not been revealed yet.
    Stateful agents (Phase 2) may define reset(n_paths); it is called once before t = 0."""
    history = PriceHistory(market)
    if hasattr(agent, "reset"):
        agent.reset(market.n_paths)

    def decide(t: int) -> np.ndarray:
        history.reveal(t)
        return agent.decide(MarketView.from_history(history, t))

    return _run(market, agent.name, decide)


def run_oracle(market: MarketPaths, oracle: Oracle) -> Rollout:
    """Roll an oracle forward. At each step it sees only OracleView(market, t)."""
    return _run(market, oracle.name, lambda t: oracle.decide(OracleView(market, t)))


class FixedMix:
    """Constant allocation pi, rebalanced every step. Used here as the comparison
    set for the oracle-dominance test; it becomes the first Phase 2 baseline."""

    def __init__(self, pi: float):
        self.pi = float(pi)
        self.name = f"fixed_{self.pi:.3f}"

    def decide(self, view: MarketView) -> np.ndarray:
        return np.full(view.n_paths, self.pi)
