"""Information-matched oracle for the hidden-regime environment E2 (D-021).

It sees exactly what an agent sees (observed prices up to t) plus the true model:
regime parameters (mu_i, sigma_i), transition matrix P and initial distribution p0.
It never sees the regime path.

With log utility the problem stays myopic under partial information: the
allocation does not affect what is observed, so maximising the conditional
expected log growth of each step separately maximises E[log W_T]. Given prices up
to t, the next return is a mixture of the regime lognormals with weights
q_t(i) = P(s_t = i | r_0..r_{t-1}), so

    pi*_t = argmax_{pi in [pi_min, pi_max]}  sum_i q_t(i) g(pi; mu_i, sigma_i),

computed with the same exact Gauss-Hermite objective as the full-information
oracle (bench.optimize.mixture_optimum). It is the best any price-only policy can
do; the full-information oracle (which also knows s_t) is an upper bound on it.

The continuous-time "Merton at the filtered drift" (E[mu | prices] - r) / sigma^2
is logged next to it as merton_filtered_ref. It is exact only when the regimes
share sigma and only in the dt -> 0 limit; it is never the oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.config import Config
from bench.env.gbm import MarketPaths
from bench.filters import predictive_log
from bench.optimize import mixture_merton, mixture_optimum
from bench.portfolio import Rollout, _run


@dataclass(frozen=True)
class RegimeModel:
    """True model parameters of an E2 config. Contains no realised data."""

    mu: np.ndarray      # (K,)
    sigma: np.ndarray   # (K,)
    P: np.ndarray       # (K, K)
    p0: np.ndarray      # (K,)

    @classmethod
    def from_config(cls, cfg: Config) -> "RegimeModel":
        if cfg.regime is None:
            raise ValueError("the regime model exists only for E2 configs")
        g = cfg.regime
        arrs = [np.array(g.mu, float), np.array(g.sigma, float), g.transition, np.array(g.p0, float)]
        for a in arrs:
            a.setflags(write=False)
        return cls(*arrs)


class InfoMatchedOracle:
    """Best price-only policy given the true regime model."""

    name = "oracle_matched"

    def __init__(self, cfg: Config):
        self.model = RegimeModel.from_config(cfg)
        self.r, self.dt = cfg.market.r, cfg.market.dt
        self.lo, self.hi = cfg.portfolio.pi_min, cfg.portfolio.pi_max
        self.n, self.xtol = cfg.oracle.gh_nodes, cfg.oracle.xtol

    def beliefs(self, prices: np.ndarray) -> np.ndarray:
        """(P, T, K) predictive regime probabilities from a (P, T+1) price array.
        Column t uses prices 0..t only."""
        lr = np.diff(np.log(np.asarray(prices, float)), axis=1)
        md = self.model
        return predictive_log(lr, md.mu, md.sigma, md.P, md.p0, self.dt)

    def policy_from_beliefs(self, q: np.ndarray) -> np.ndarray:
        P, T, K = q.shape
        md = self.model
        pi = mixture_optimum(q.reshape(-1, K), md.mu, md.sigma, self.r, self.dt, self.lo, self.hi, self.n,
                             self.xtol)
        return pi.reshape(P, T)

    def policy(self, prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = self.beliefs(prices)
        return self.policy_from_beliefs(q), q


class FilteredMertonReference:
    """Continuous-time Merton fraction at the filtered parameters, clipped. Reference only."""

    name = "merton_filtered_ref"

    def __init__(self, cfg: Config):
        self.model = RegimeModel.from_config(cfg)
        self.r = cfg.market.r
        self.lo, self.hi = cfg.portfolio.pi_min, cfg.portfolio.pi_max

    def policy_from_beliefs(self, q: np.ndarray) -> np.ndarray:
        P, T, K = q.shape
        md = self.model
        return mixture_merton(q.reshape(-1, K), md.mu, md.sigma, self.r, self.lo, self.hi).reshape(P, T)


@dataclass(frozen=True)
class MatchedRollout:
    rollout: Rollout
    q: np.ndarray        # (P, T, K) beliefs behind each decision; evaluator-only


def run_matched_oracle(market: MarketPaths, oracle: InfoMatchedOracle) -> MatchedRollout:
    """Roll the information-matched oracle forward. Its decisions are computed from the
    whole price array in one pass, but decision t only uses prices 0..t (tested)."""
    pi, q = oracle.policy(market.prices)
    q.setflags(write=False)
    return MatchedRollout(rollout=_run(market, oracle.name, lambda t: pi[:, t]), q=q)


def run_reference(market: MarketPaths, ref: FilteredMertonReference, q: np.ndarray) -> Rollout:
    pi = ref.policy_from_beliefs(q)
    return _run(market, ref.name, lambda t: pi[:, t])
