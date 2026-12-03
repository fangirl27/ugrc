"""Vectorised log-optimal fraction under a mixture of lognormal one-step returns.

For weights q_k >= 0 (summing to 1) over states with parameters (mu_k, sigma_k),
the one-step expected log growth is

    G(pi) = sum_k q_k g(pi; mu_k, sigma_k),   g as in bench.oracle (exact, Gauss-Hermite),

and the log-optimal fraction is argmax over [pi_min, pi_max] of G. This is exactly
the objective of the information-matched oracle (q = filtered regime probabilities,
D-021) and, with a single state, of the full-information oracle and of every
plug-in agent (q = 1 at estimated parameters). G is strictly concave, so the
constrained optimum is the unconstrained one clipped to the bounds.

Solver: safeguarded Newton on G'(pi), vectorised over cells. A cell is at pi_min if
G'(pi_min) <= 0 and at pi_max if G'(pi_max) >= 0 (the same rule as
oracle.discrete_optimum); otherwise the root is bracketed and every Newton step that
leaves the current bracket is replaced by bisection. Converged to |step| < xtol.
Agreement with the scalar Brent solver of the full-information oracle is tested to
1e-10 (tests/test_optimize.py).

Leverage domain (D-027, extends D-002). Under the quadrature convention, an
allocation that makes the portfolio gross return non-positive at some node of a
state with q_k > 0 has expected log growth -infinity. With pi > 1 that happens once
1 + a + pi (b_min - a) <= 0 at the worst node return b_min, i.e. for
pi >= pi_dom = (1 + a) / (a - b_min). For the true parameters of every config
pi_dom > pi_max, so the oracles are unaffected; a plug-in agent whose estimated
volatility is very large can have pi_dom < pi_max. Then G -> -infinity as
pi -> pi_dom, and the solver searches [pi_min, pi_dom (1 - 1e-12)] instead of
raising (if G is still rising at that upper end, the upper end is returned).
"""

from __future__ import annotations

import numpy as np

from bench.oracle import gh_rule


def _nodes(mu, sigma, dt, n):
    """expm1 of the Gauss-Hermite log-return nodes, shape (..., K, n)."""
    x, _ = gh_rule(n)
    mu = np.asarray(mu, float)[..., None]
    sigma = np.asarray(sigma, float)[..., None]
    return np.expm1((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * x)


def _derivs(pi, q, b, a, w):
    """G'(pi) and G''(pi). pi (N,), q (N, K), b (N or 1, K, n), a = expm1(r dt).
    States with q_k = 0 contribute nothing (their nodes are never evaluated)."""
    num = b - a                                            # (., K, n)
    den = 1.0 + a + pi[:, None, None] * num                # (N, K, n) portfolio gross return
    live = (q > 0)[:, :, None]
    if np.any((den <= 0) & live):
        raise ValueError("portfolio gross return non-positive at a quadrature node")
    f = np.where(live, num / np.where(live, den, 1.0), 0.0)
    # plain reductions over the trailing axes, never einsum: each cell's result must not
    # depend on how many other cells share the batch (exact non-anticipation, tested)
    d1 = ((f * w).sum(axis=2) * q).sum(axis=1)
    d2 = -((f * f * w).sum(axis=2) * q).sum(axis=1)
    return d1, d2


def mixture_log_growth(pi, q, mu, sigma, r: float, dt: float, n: int = 64) -> np.ndarray:
    """G(pi) for cells: pi (N,), q (N, K), mu/sigma (K,) or (N, K). Returns (N,)."""
    _, w = gh_rule(n)
    pi = np.asarray(pi, float).reshape(-1)
    q = np.asarray(q, float).reshape(pi.size, -1)
    b = _nodes(mu, sigma, dt, n)
    if b.ndim == 2:
        b = b[None]
    a = np.expm1(r * dt)
    net = (1.0 - pi[:, None, None]) * a + pi[:, None, None] * b
    if np.any(net <= -1):
        raise ValueError("portfolio gross return non-positive at a quadrature node")
    return ((np.log1p(net) * w).sum(axis=2) * q).sum(axis=1)


def mixture_optimum(q, mu, sigma, r: float, dt: float, pi_min: float, pi_max: float, n: int = 64,
                    xtol: float = 1e-12, max_iter: int = 100, chunk: int = 8192) -> np.ndarray:
    """argmax over [pi_min, pi_max] of G for each cell.

    q     : (N, K) state weights (rows sum to 1), or (N,) for a single state
    mu    : (K,) shared by all cells, or (N, K) per cell
    sigma : like mu
    Returns (N,).
    """
    q = np.asarray(q, float)
    if q.ndim == 1:
        q = q[:, None]
    N, K = q.shape
    mu = np.asarray(mu, float)
    sigma = np.asarray(sigma, float)
    per_cell = mu.ndim == 2
    if per_cell and (mu.shape != (N, K) or sigma.shape != (N, K)):
        raise ValueError(f"per-cell mu/sigma must have shape {(N, K)}")
    if not per_cell and (mu.shape != (K,) or sigma.shape != (K,)):
        raise ValueError(f"shared mu/sigma must have shape {(K,)}")
    if np.any(q < 0) or np.any(np.abs(q.sum(axis=1) - 1.0) > 1e-9):
        raise ValueError("state weights must be non-negative and sum to one")
    _, w = gh_rule(n)
    a = np.expm1(r * dt)
    out = np.empty(N)
    b_shared = None if per_cell else _nodes(mu, sigma, dt, n)[None]
    for s in range(0, N, chunk):
        sl = slice(s, min(s + chunk, N))
        qs = q[sl]
        b = _nodes(mu[sl], sigma[sl], dt, n) if per_cell else b_shared
        m = qs.shape[0]
        lo = np.full(m, float(pi_min))
        # leverage domain: largest pi keeping wealth positive at every live node (D-027)
        b_min = np.where(qs[:, :, None] > 0, np.broadcast_to(b, (m,) + b.shape[1:]), np.inf).min(axis=(1, 2))
        with np.errstate(divide="ignore"):
            pi_dom = np.where(b_min < a, (1.0 + a) / (a - b_min), np.inf)
        capped = pi_dom * (1.0 - 1e-12) < pi_max
        hi = np.where(capped, pi_dom * (1.0 - 1e-12), float(pi_max))
        d_lo, _ = _derivs(lo, qs, b, a, w)
        d_hi, _ = _derivs(hi, qs, b, a, w)
        res = np.where(d_lo <= 0.0, lo, np.where(d_hi >= 0.0, hi, np.nan))
        inner = np.isnan(res)
        if inner.any():
            qi = qs[inner]
            bi = b[inner] if per_cell else b
            a_br, b_br = lo[inner], hi[inner]
            # start from the continuous-time mixture Merton fraction, clipped into the bracket
            mu_i = mu[sl][inner] if per_cell else mu[None, :]
            sg_i = sigma[sl][inner] if per_cell else sigma[None, :]
            x = np.clip((qi * (mu_i - r)).sum(axis=1) / (qi * sg_i**2).sum(axis=1), a_br, b_br)
            done = np.zeros(x.size, bool)
            for _ in range(max_iter):
                act = ~done
                d1, d2 = _derivs(x[act], qi[act], bi[act] if per_cell else bi, a, w)
                xa, la, ha = x[act], a_br[act], b_br[act]
                la = np.where(d1 > 0, xa, la)                # root lies above x
                ha = np.where(d1 < 0, xa, ha)                # root lies below x
                with np.errstate(divide="ignore", invalid="ignore"):
                    step = d1 / d2
                xn = xa - step
                bad = ~np.isfinite(xn) | (xn <= la) | (xn >= ha)
                xn = np.where(bad, 0.5 * (la + ha), xn)
                conv = (np.abs(xn - xa) < xtol) | (d1 == 0.0) | (ha - la < xtol)
                xn = np.where(d1 == 0.0, xa, xn)
                x[act], a_br[act], b_br[act] = xn, la, ha
                done[np.flatnonzero(act)[conv]] = True
                if done.all():
                    break
            else:  # pragma: no cover - quadratic convergence makes this unreachable in practice
                raise RuntimeError("mixture_optimum did not converge")
            res[inner] = x
        out[sl] = res
    return out


def mixture_merton(q, mu, sigma, r: float, pi_min: float = -np.inf, pi_max: float = np.inf) -> np.ndarray:
    """Continuous-time reference: argmax of sum_k q_k [pi (mu_k - r) - pi^2 sigma_k^2 / 2], clipped.
    Equals (E[mu | info] - r) / sigma^2 when all states share sigma. Logged, never the oracle."""
    q = np.asarray(q, float)
    q = q[:, None] if q.ndim == 1 else q
    mu = np.broadcast_to(np.asarray(mu, float), q.shape)
    sigma = np.broadcast_to(np.asarray(sigma, float), q.shape)
    return np.clip((q * (mu - r)).sum(axis=1) / (q * sigma**2).sum(axis=1), pi_min, pi_max)
