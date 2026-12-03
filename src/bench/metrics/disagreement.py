"""Inter-agent disagreement D_t, computed from agents' executed allocations only.

D_t is an input to the Phase 3 allocator and early-warning analysis, so it must be
built from what agents decide, never from the oracle or true parameters.

kind = "std"    population standard deviation across agents (ddof = 0)
       "range"  max - min across agents
       "mad"    mean absolute pairwise difference, sum_{i<j} |pi_i - pi_j| / C(n, 2)

Agents with a NaN decision at t are left out at t. Fewer than two valid agents
gives NaN (disagreement is undefined for one opinion). If every valid agent chose
exactly the same allocation, D_t is exactly 0 for every kind.
"""

from __future__ import annotations

import numpy as np

from bench.metrics._shape import as_agents

KINDS = ("std", "range", "mad")


def disagreement(pi, kind: str = "std") -> np.ndarray:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    x = as_agents(pi, "pi")
    fin = np.isfinite(x)
    n = fin.sum(axis=2)
    hi = np.where(fin, x, -np.inf).max(axis=2)
    lo = np.where(fin, x, np.inf).min(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "range":
            d = hi - lo
        elif kind == "std":
            mean = np.where(fin, x, 0).sum(axis=2) / np.maximum(n, 1)
            d = np.sqrt(np.where(fin, (x - mean[:, :, None]) ** 2, 0).sum(axis=2) / np.maximum(n, 1))
        else:
            A = x.shape[2]
            tot = np.zeros(x.shape[:2])
            for i in range(A):
                for j in range(i + 1, A):
                    both = fin[:, :, i] & fin[:, :, j]
                    tot += np.where(both, np.abs(x[:, :, i] - x[:, :, j]), 0.0)
            d = tot / np.maximum(n * (n - 1) / 2, 1)
    d = np.where(n >= 2, d, np.nan)
    d[(n >= 2) & (hi == lo)] = 0.0
    return d
