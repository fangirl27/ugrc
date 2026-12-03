"""Phase 3 allocators (D-036). Each maps what it may observe about the agents
(D-034) to one combined allocation per (path, step).

Inputs, all (P, T, N) unless stated, column t built from information up to t only:
    pi    executed allocations of the N agents
    u     agent uncertainty (D-075; NaN = none, kept for safety)
    lw    (P, T+1, N) agents' log wealth; the allocator at t uses lw[:, :t+1] only
    D     (P, T) disagreement signal (D-039), gated allocator only

The functions are vectorised over t but causal: column t of every output depends
only on columns <= t of the inputs (and lw up to t). tests/test_allocators.py checks
this with a perturbation test, on top of the end-to-end no-lookahead test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.env.gbm import MarketPaths
from bench.portfolio import Rollout, _run


@dataclass(frozen=True)
class Combined:
    name: str
    pi: np.ndarray        # (P, T)
    weights: np.ndarray   # (P, T, N) weights on the agents (gated: before the gate factor)
    gate: np.ndarray      # (P, T) exposure factor in [0, 1]; ones for the ungated allocators


def _ones(pi) -> np.ndarray:
    return np.ones(pi.shape[:2])


def equal_weight(pi: np.ndarray) -> Combined:
    pi = np.asarray(pi, float)
    N = pi.shape[2]
    w = np.full(pi.shape, 1.0 / N)
    return Combined("alloc_ew", pi.mean(axis=2), w, _ones(pi))


def iu_weights(u: np.ndarray, kappa: float, floor: float) -> np.ndarray:
    """Agents without u keep 1/N each; the rest of the mass goes to agents with u,
    proportional to max(u, floor)^(-kappa). All NaN -> equal weights."""
    u = np.asarray(u, float)
    N = u.shape[2]
    has = np.isfinite(u)
    n_has = has.sum(axis=2, keepdims=True)
    raw = np.where(has, np.maximum(np.where(has, u, 1.0), floor) ** (-kappa), 0.0)
    share = n_has / N                                      # mass for agents with u
    w = np.where(has, share * raw / np.maximum(raw.sum(axis=2, keepdims=True), 1e-300), 1.0 / N)
    return w


def inverse_uncertainty(pi: np.ndarray, u: np.ndarray, kappa: float, floor: float) -> Combined:
    w = iu_weights(u, kappa, floor)
    return Combined(f"alloc_iu_{kappa:g}", (w * np.asarray(pi, float)).sum(axis=2), w, _ones(pi))


def exp_scores(lw: np.ndarray, half_life: float) -> np.ndarray:
    """(P, T, N) S_t = sum_{s<t} lam^(t-1-s) g_s, g_s = lw[s+1] - lw[s]; S_0 = 0."""
    lw = np.asarray(lw, float)
    g = np.diff(lw, axis=1)                                # (P, T, N), g[:, s] known at s+1
    lam = 2.0 ** (-1.0 / half_life)
    S = np.zeros_like(g)
    for t in range(1, g.shape[1]):
        S[:, t] = lam * S[:, t - 1] + g[:, t - 1]
    return S


def exp_weights(pi: np.ndarray, lw: np.ndarray, eta: float, half_life: float) -> Combined:
    S = exp_scores(lw, half_life)
    z = eta * (S - S.max(axis=2, keepdims=True))
    w = np.exp(z)
    w /= w.sum(axis=2, keepdims=True)
    return Combined(f"alloc_exp_{eta:g}", (w * np.asarray(pi, float)).sum(axis=2), w, _ones(pi))


def disagreement_gated(pi: np.ndarray, D: np.ndarray, c: float) -> Combined:
    ew = equal_weight(pi)
    D = np.asarray(D, float)
    gate = np.where(np.isfinite(D), np.clip(1.0 - D / c, 0.0, 1.0), 1.0)
    return Combined(f"alloc_gate_{c:g}", ew.pi * gate, ew.weights, gate)


def combine(family: str, value, pi, u, lw, D, floor: float, half_life: float) -> Combined:
    if family == "equal_weight":
        return equal_weight(pi)
    if family == "inverse_uncertainty":
        return inverse_uncertainty(pi, u, float(value), floor)
    if family == "exp_weights":
        return exp_weights(pi, lw, float(value), half_life)
    if family == "disagreement_gated":
        return disagreement_gated(pi, D, float(value))
    raise ValueError(f"unknown allocator family {family!r}")


def run_combined(market: MarketPaths, comb: Combined) -> Rollout:
    """Execute a combined allocation on its own wealth, with the same clipping and
    wealth update as every agent (D-034)."""
    pi = np.asarray(comb.pi, float)
    if pi.shape != (market.n_paths, market.n_steps):
        raise ValueError("combined allocation has the wrong shape")
    return _run(market, comb.name, lambda t: pi[:, t])
