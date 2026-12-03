"""Validation probes: deliberately simple path-dependent policies used only to test
the metrics. They are not baselines and are never reported as agents.

Fixed mixes are deterministic functions of the shock schedule, so for them the
exact expected-regret estimator has zero variance and its agreement with paired
Monte Carlo regret is a weak check. TrendProbe reacts to observed prices, so its
allocation is random and correlated with past returns: the case where
E[sum_t r_t] = E[R] actually has to be earned.
"""

from __future__ import annotations

import numpy as np

from bench.views import MarketView


class TrendProbe:
    """pi_t = clip(base + slope * (log S_t - log S_{t-lookback})). Sees only MarketView."""

    def __init__(self, base: float = 1.0, slope: float = 8.0, lookback: int = 20):
        self.base, self.slope, self.lookback = base, slope, lookback
        self.name = f"probe_trend_{lookback}"

    def decide(self, view: MarketView) -> np.ndarray:
        p = view.prices
        if view.t < self.lookback:
            return np.full(view.n_paths, self.base)
        mom = np.log(p[:, view.t]) - np.log(p[:, view.t - self.lookback])
        return np.clip(self.base + self.slope * mom, view.pi_min, view.pi_max)
