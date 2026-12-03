"""Full-information oracle for log utility, single risky asset, daily rebalancing.

With log utility the optimal policy is myopic: at each step it maximises the
one-step expected log growth of wealth under the parameters governing the next
return. With discrete rebalancing that objective is

    g(pi; mu, sigma) = E[ log((1 - pi) e^{r dt} + pi e^{X}) ],
    X ~ N((mu - sigma^2/2) dt, sigma^2 dt),

which we evaluate with Gauss-Hermite quadrature and maximise over [pi_min, pi_max].
g is strictly concave in pi, so the constrained maximiser is the unconstrained one
clipped to the bounds, and it is found by root-finding on g'(pi).

The continuous-time Merton fraction (mu - r) / sigma^2 maximises the limit
r + pi (mu - r) - pi^2 sigma^2 / 2 and differs from the discrete optimum by O(dt).
It is computed and logged alongside, never used as the oracle (DECISIONS.md D-001).

Formal caveat: for pi > 1 the integrand is undefined on the far lower tail of X
(wealth would turn negative), at a probability far below 1e-30 for these
parameters. Quadrature integrates a truncated Gaussian (|Z| < ~11 at 64 nodes);
see DECISIONS.md D-002.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import brentq

from bench.config import Config
from bench.views import OracleView


@lru_cache(maxsize=None)
def gh_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights such that E[f(Z)] ~= sum(w * f(x)) for Z ~ N(0, 1)."""
    x, w = hermegauss(n)
    w = w / w.sum()  # exact normalisation: E[const] is then exact (raw sum is off by ~1e-13)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _log_return_nodes(mu, sigma, dt, log_jump, n):
    x, _ = gh_rule(n)
    mu, sigma, log_jump = (np.asarray(a, dtype=float)[..., None] for a in (mu, sigma, log_jump))
    return (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * x + log_jump


def expected_log_growth(pi, mu, sigma, r, dt, log_jump=0.0, n: int = 64) -> np.ndarray:
    """Exact (to quadrature precision) one-step E[log portfolio gross return].
    All array arguments broadcast together."""
    _, w = gh_rule(n)
    X = _log_return_nodes(mu, sigma, dt, log_jump, n)
    pi = np.asarray(pi, dtype=float)[..., None]
    # net portfolio return, formed with expm1 so daily-sized returns keep full precision
    net = (1.0 - pi) * np.expm1(r * dt) + pi * np.expm1(X)
    if np.any(net <= -1):
        raise ValueError("portfolio gross return non-positive at a quadrature node")
    return np.sum(w * np.log1p(net), axis=-1)


def d_expected_log_growth(pi, mu, sigma, r, dt, n: int = 64) -> np.ndarray:
    """g'(pi). Strictly decreasing in pi."""
    _, w = gh_rule(n)
    X = _log_return_nodes(mu, sigma, dt, 0.0, n)
    pi = np.asarray(pi, dtype=float)[..., None]
    num = np.expm1(X) - np.expm1(r * dt)
    den = 1.0 + (1.0 - pi) * np.expm1(r * dt) + pi * np.expm1(X)
    if np.any(den <= 0):
        raise ValueError("portfolio gross return non-positive at a quadrature node")
    return np.sum(w * num / den, axis=-1)


def continuous_growth(pi, mu, sigma, r) -> np.ndarray:
    """Annualised log growth under continuous rebalancing: r + pi(mu - r) - pi^2 sigma^2 / 2."""
    pi = np.asarray(pi, dtype=float)
    return r + pi * (mu - r) - 0.5 * pi**2 * sigma**2


def merton_fraction(mu, sigma, r, pi_min=-np.inf, pi_max=np.inf) -> np.ndarray:
    return np.clip((np.asarray(mu) - r) / np.asarray(sigma) ** 2, pi_min, pi_max)


def discrete_optimum(mu: float, sigma: float, r: float, dt: float, pi_min: float, pi_max: float,
                     n: int = 64, xtol: float = 1e-12) -> float:
    """argmax over [pi_min, pi_max] of g(pi; mu, sigma) for a single parameter pair."""
    d = lambda p: float(d_expected_log_growth(p, mu, sigma, r, dt, n))
    if d(pi_min) <= 0.0:
        return float(pi_min)
    if d(pi_max) >= 0.0:
        return float(pi_max)
    return float(brentq(d, pi_min, pi_max, xtol=xtol, rtol=4 * np.finfo(float).eps, maxiter=200))


class FullInfoOracle:
    """Knows the true (mu_t, sigma_t) governing the next return. Does not know
    future parameters, shock times, jump sizes or realised returns."""

    name = "oracle_full"

    def __init__(self, cfg: Config):
        self.r = cfg.market.r
        self.dt = cfg.market.dt
        self.lo = cfg.portfolio.pi_min
        self.hi = cfg.portfolio.pi_max
        self.n = cfg.oracle.gh_nodes
        self.xtol = cfg.oracle.xtol
        self._cache: dict[tuple[float, float], float] = {}

    def policy(self, mu: float, sigma: float) -> float:
        key = (float(mu), float(sigma))
        if key not in self._cache:
            self._cache[key] = discrete_optimum(*key, self.r, self.dt, self.lo, self.hi, self.n, self.xtol)
        return self._cache[key]

    def decide(self, view: OracleView) -> np.ndarray:
        pairs, inv = np.unique(np.stack([view.mu, view.sigma], axis=1), axis=0, return_inverse=True)
        vals = np.array([self.policy(m, s) for m, s in pairs])
        return vals[np.asarray(inv).reshape(-1)]


class MertonReference:
    """Continuous-time Merton fraction at the true current parameters, clipped.
    Logged next to the oracle for reference; not the oracle."""

    name = "merton_ref"

    def __init__(self, cfg: Config):
        self.r = cfg.market.r
        self.lo = cfg.portfolio.pi_min
        self.hi = cfg.portfolio.pi_max

    def decide(self, view: OracleView) -> np.ndarray:
        return merton_fraction(view.mu, view.sigma, self.r, self.lo, self.hi)


def expected_terminal_log_wealth(pi: np.ndarray, mu: np.ndarray, sigma: np.ndarray, log_jump: np.ndarray,
                                 cfg: Config) -> np.ndarray:
    """E[log W_T] - log W_0 for a policy that is a deterministic function of the
    parameter schedule (true for fixed mixes and the oracle). Shapes (P, T) -> (P,)."""
    # Piecewise-constant schedules repeat the same (pi, mu, sigma, jump) many times,
    # so evaluate each distinct combination once.
    keys = np.ascontiguousarray(np.stack(np.broadcast_arrays(pi, mu, sigma, log_jump), axis=-1).reshape(-1, 4),
                                dtype=float)
    # byte-wise row dedup is ~10x faster than np.unique(axis=0); -0.0 vs 0.0 only adds a duplicate row
    _, first, inv = np.unique(keys.view(np.dtype((np.void, 32))).ravel(), return_index=True, return_inverse=True)
    uniq = keys[first]
    g_u = expected_log_growth(uniq[:, 0], uniq[:, 1], uniq[:, 2], cfg.market.r, cfg.market.dt, uniq[:, 3],
                              cfg.oracle.gh_nodes)
    g = g_u[np.asarray(inv).reshape(-1)].reshape(np.shape(pi))
    return g.sum(axis=-1)
