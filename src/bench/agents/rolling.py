"""Rolling plug-in Merton agent (D-022).

At decision t, with W returns available (t >= W), estimate from the last W log
returns r_{t-W}, ..., r_{t-1}:

    sigma_hat^2 = s^2 / dt                      (s^2: sample variance, ddof = 1)
    mu_hat      = rbar / dt + sigma_hat^2 / 2   (rbar: sample mean)

which inverts the exact GBM log-return moments, and plug them into the same exact
discrete log-optimal objective the oracle maximises (bench.optimize, single state).
Before W returns exist it holds a fixed warm-up allocation (agents.yaml).

At sigma = 0.20 a one-year drift estimate has standard error ~0.20 against an
excess return of 0.05, so this agent is noisy and often at the bounds. That is
the honest behaviour of the estimator, reported as such, not tuned away (D-022).
"""

from __future__ import annotations

import numpy as np

from bench.optimize import mixture_optimum
from bench.views import MarketView


def rolling_estimates(log_ret: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """(mu_hat, sigma_hat) per path from a (P, W) block of log returns, W >= 2."""
    log_ret = np.asarray(log_ret, float)
    if log_ret.shape[1] < 2:
        raise ValueError("need at least two returns")
    rbar = log_ret.mean(axis=1)
    s2 = log_ret.var(axis=1, ddof=1)
    sig2 = s2 / dt
    return rbar / dt + 0.5 * sig2, np.sqrt(sig2)


class RollingMerton:
    def __init__(self, window: int, warmup_pi: float, gh_nodes: int = 64, xtol: float = 1e-12):
        if window < 2:
            raise ValueError("window must be at least 2 returns")
        self.window = int(window)
        self.warmup_pi = float(warmup_pi)
        self.n, self.xtol = gh_nodes, xtol
        self.name = f"rolling_merton_{self.window}"
        self.belief = None

    def decide(self, view: MarketView) -> np.ndarray:
        t, W = view.t, self.window
        if t < W:
            self.belief = None
            return np.full(view.n_paths, self.warmup_pi)
        lr = np.diff(np.log(view.prices[:, t - W: t + 1]), axis=1)    # r_{t-W} .. r_{t-1}
        mu_hat, sig_hat = rolling_estimates(lr, view.dt)
        # the agent's own belief about the next step, read by the Phase 3 allocator (D-035):
        # drift ~ N(mu_hat, sig_hat^2 / (W dt)), volatility sig_hat
        self.belief = ("gaussian", mu_hat, sig_hat / np.sqrt(W * view.dt), sig_hat)
        return mixture_optimum(np.ones((view.n_paths, 1)), mu_hat[:, None], sig_hat[:, None], view.r, view.dt,
                               view.pi_min, view.pi_max, self.n, self.xtol)
