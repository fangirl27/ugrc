"""Paired bootstrap over paths.

Every agent is scored on the same market paths, so paths are resampled once per
bootstrap replicate and the same resample is applied to every agent and to the
oracle. That keeps the comparison paired, as the Project instructions require.
Intervals are percentile intervals.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np


def nanmean0(x: np.ndarray) -> np.ndarray:
    """Mean over axis 0 ignoring NaN; NaN where a column has no finite value."""
    fin = np.isfinite(x)
    n = fin.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.where(fin, x, 0).sum(axis=0) / np.maximum(n, 1), np.nan)


def bootstrap(stat: Callable[..., np.ndarray], *arrays: np.ndarray, n_boot: int = 2000, ci: float = 0.95,
              seed: int = 0, chunk: int = 250) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (estimate, lo, hi) of stat(*arrays), resampling axis 0 jointly.

    stat maps arrays with the same leading length n to an array (or scalar).
    """
    arrays = tuple(np.asarray(a) for a in arrays)
    n = arrays[0].shape[0]
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("all arrays must share the path axis")
    est = np.asarray(stat(*arrays), float)
    if n < 2:
        nan = np.full_like(est, np.nan)
        return est, nan, nan
    rng = np.random.default_rng(seed)
    reps = np.empty((n_boot,) + est.shape)
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        for i in range(m):
            reps[s + i] = stat(*(a[idx[i]] for a in arrays))
    q = (1 - ci) / 2
    # +inf replicates (e.g. a KM median that is never reached) are legitimate and kept
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns -> NaN bounds
        lo = np.nanquantile(reps, q, axis=0, method="inverted_cdf")
        hi = np.nanquantile(reps, 1 - q, axis=0, method="inverted_cdf")
    return est, np.asarray(lo, float), np.asarray(hi, float)


def mean_ci(x: np.ndarray, n_boot: int = 2000, ci: float = 0.95, seed: int = 0):
    """Bootstrap CI of the NaN-skipping mean over paths. x: (P,) or (P, A)."""
    return bootstrap(nanmean0, np.asarray(x, float), n_boot=n_boot, ci=ci, seed=seed)
