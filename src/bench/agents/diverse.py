"""Three agents with decision rules unlike the Phase 2 ones (D-081).

    VolTarget       pi = v / sigma_hat, no drift estimate
    TrendFollower   pi = pi_max * share of three moving averages the price is above
    BOCPDAgent      Bayesian online change-point detection (Adams and MacKay, 2007) on log
                    returns, then the same exact optimiser as rolling Merton

All read a MarketView only. Column t of every rule uses prices up to S_t, so returns up
to r_{t-1}. During warm-up they hold the common warm-up allocation. VolTarget and
TrendFollower have no belief about the drift, so their uncertainty is the no-data value (D-075).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

from bench.optimize import mixture_optimum
from bench.views import MarketView


class VolTarget:
    """pi_t = clip(v / sigma_hat_t), sigma_hat_t the annualised std (ddof 1) of the last `window` log returns."""

    def __init__(self, target: float, window: int, warmup_pi: float):
        if target <= 0 or window < 2:
            raise ValueError("need target > 0 and window >= 2")
        self.target, self.window, self.warmup_pi = float(target), int(window), float(warmup_pi)
        self.name = f"vol_target_{self.target:g}"
        self.belief = None

    def decide(self, view: MarketView) -> np.ndarray:
        t, W = view.t, self.window
        if t < W:
            return np.full(view.n_paths, self.warmup_pi)
        lr = np.diff(np.log(view.prices[:, t - W: t + 1]), axis=1)
        sig = lr.std(axis=1, ddof=1) / np.sqrt(view.dt)
        with np.errstate(divide="ignore"):
            return np.clip(self.target / sig, view.pi_min, view.pi_max)      # sigma 0 -> pi_max


class TrendFollower:
    """pi_t = pi_max * share of the averages over the last L/3, 2L/3 and L prices (S_t included) below S_t."""

    def __init__(self, length: int, warmup_pi: float):
        if length < 6 or length % 3:
            raise ValueError("length must be a multiple of 3 and at least 6")
        self.length, self.warmup_pi = int(length), float(warmup_pi)
        self.windows = (self.length // 3, 2 * self.length // 3, self.length)
        self.name = f"trend_{self.length}"
        self.belief = None

    def decide(self, view: MarketView) -> np.ndarray:
        t = view.t
        if t < self.length:
            return np.full(view.n_paths, self.warmup_pi)
        S = view.prices[:, t]
        above = sum((S > view.prices[:, t + 1 - h: t + 1].mean(axis=1)).astype(float) for h in self.windows)
        return np.clip(view.pi_max * above / 3.0, view.pi_min, view.pi_max)


class BOCPDAgent:
    """Segments of i.i.d. normal log returns with unknown mean and variance; a new segment starts
    after each return with probability 1/H. Every segment has the same normal-inverse-gamma prior:

        m | s2 ~ N(r dt, s2 / kappa0),   s2 ~ InvGamma(alpha0, (alpha0 - 1) s0^2),

    s0^2 being the sample variance of the first `init` returns, which are used for nothing else. The
    prior mean r dt is the log drift at which the Merton fraction is 1/2.

    Run length R = number of returns in the current segment. The posterior over R is exact (never
    truncated). Conditional on R the posterior has kappa = kappa0 + R, alpha = alpha0 + R/2.
    """

    def __init__(self, expected_run: float, init: int, kappa0: float, alpha0: float, recent: int, warmup_pi: float,
                 gh_nodes: int = 64, xtol: float = 1e-12):
        if expected_run <= 1 or init < 2 or kappa0 <= 0 or alpha0 <= 1 or recent < 1:
            raise ValueError("need expected_run > 1, init >= 2, kappa0 > 0, alpha0 > 1 and recent >= 1")
        self.H, self.init, self.kappa0, self.alpha0 = float(expected_run), int(init), float(kappa0), float(alpha0)
        self.recent, self.warmup_pi = int(recent), float(warmup_pi)
        self.n, self.xtol = gh_nodes, xtol
        self.name = f"bocpd_{self.H:g}"
        self.reset(0)

    def reset(self, n_paths: int) -> None:
        self.seen = 0                     # returns processed so far
        self.belief = None
        self.p_recent = None              # (P,) P(current run length < recent), the bocpd_recent signal
        self.logw = self.m = self.beta = None

    def _start(self, first: np.ndarray, r_dt: float) -> None:
        s2 = np.maximum(first.var(axis=1, ddof=1), 1e-16)
        self.m0, self.beta0 = r_dt, (self.alpha0 - 1.0) * s2
        P = first.shape[0]
        self.logw = np.zeros((P, 1))      # log P(R = j | returns), j = 0 .. number filtered
        self.m = np.full((P, 1), self.m0)
        self.beta = self.beta0[:, None].copy()
        self.seen = self.init

    def _update(self, x: np.ndarray) -> None:
        R = np.arange(self.logw.shape[1])
        k, a = self.kappa0 + R, self.alpha0 + 0.5 * R
        d = x[:, None] - self.m
        # Student-t predictive: 2a degrees of freedom, squared scale beta (k + 1) / (a k)
        c = self.beta * (k + 1.0) / k
        logp = (gammaln(a + 0.5) - gammaln(a) - 0.5 * np.log(2.0 * np.pi * c)
                - (a + 0.5) * np.log1p(d * d / (2.0 * c)))
        j = self.logw + logp
        total = logsumexp(j, axis=1, keepdims=True)
        new = np.full_like(total, -np.log(self.H))
        self.logw = np.concatenate([new, j - total + np.log1p(-1.0 / self.H)], axis=1)
        P = x.shape[0]
        self.beta = np.concatenate([self.beta0[:, None], self.beta + 0.5 * k * d * d / (k + 1.0)], axis=1)
        self.m = np.concatenate([np.full((P, 1), self.m0), self.m + d / (k + 1.0)], axis=1)
        self.seen += 1

    def decide(self, view: MarketView) -> np.ndarray:
        t = view.t
        if t < self.seen:
            raise ValueError("steps must be visited in order; call reset() before a new rollout")
        if t < self.init:
            return np.full(view.n_paths, self.warmup_pi)
        if self.logw is None:
            self._start(np.diff(np.log(view.prices[:, : self.init + 1]), axis=1), view.r * view.dt)
        for i in range(self.seen, t):
            self._update(np.log(view.prices[:, i + 1]) - np.log(view.prices[:, i]))
        R = np.arange(self.logw.shape[1])
        w = np.exp(self.logw)
        w /= w.sum(axis=1, keepdims=True)
        s2 = self.beta / (self.alpha0 + 0.5 * R - 1.0)                       # E[s2 | R], per step
        m_hat = (w * self.m).sum(axis=1)
        s2_hat = (w * s2).sum(axis=1)
        var_m = (w * (s2 / (self.kappa0 + R) + (self.m - m_hat[:, None]) ** 2)).sum(axis=1)
        sig = np.sqrt(s2_hat / view.dt)
        mu = m_hat / view.dt + 0.5 * sig**2
        self.belief = ("gaussian", mu, np.sqrt(var_m) / view.dt, sig)
        self.p_recent = w[:, : self.recent].sum(axis=1)
        return mixture_optimum(np.ones((view.n_paths, 1)), mu[:, None], sig[:, None], view.r, view.dt,
                               view.pi_min, view.pi_max, self.n, self.xtol)
