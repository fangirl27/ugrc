"""Regime-filter agents. Both see only MarketView.

FilterAgent (true-parameter mode, "hmm_true")
    Knows the true regime model (mu_i, sigma_i, P, p0) but never the regime path.
    Runs the online probability-space filter (bench.filters.OnlineFilter) one
    return at a time and picks pi_t = argmax sum_i q_t(i) g(pi; mu_i, sigma_i).
    By construction it should reproduce the information-matched oracle, which
    reaches the same beliefs through an independent offline log-space filter.
    This is the Phase 2 correctness check (D-021).

OnlineHMMAgent (online-estimated mode, "hmm_online_<W>")
    Knows nothing about the model. Before W returns exist it holds the warm-up
    allocation. At t = W, W + R, W + 2R, ... it re-fits a 2-state Gaussian HMM by
    Baum-Welch to every return seen so far on that path (expanding window), keeping
    per path the best of three starts by EM objective: the previous fit (warm start)
    and two fixed data-scaled starts. Between re-fits it filters online with the
    current estimates. Its allocation uses the same mixture objective as the oracle,
    at the estimated parameters (D-023).

After every decision both agents expose `belief = ("mixture", q, mu, sigma, se_mu)`:
their regime probabilities for the next return, the state parameters they use, and
the standard error of each state's drift estimate (0 for the true-parameter agent;
sigma_i / sqrt(n_i dt) for the online agent, n_i the expected number of returns the
fit assigns to state i), or None during warm-up. The Phase 3 allocator and signals
read only this (D-035, D-040, D-075).

Both agents keep state across steps for speed but give the same decision whatever
the call pattern: if they are not called at consecutive steps they rebuild their
state from the prices in the view (tested against standalone views).
"""

from __future__ import annotations

import numpy as np

from bench.config import Config
from bench.filters import HMMFit, OnlineFilter, baum_welch, to_annual
from bench.optimize import mixture_optimum
from bench.oracle_matched import RegimeModel
from bench.views import MarketView


def _ret(prices: np.ndarray, k: int) -> np.ndarray:
    """Log return r_k over (k, k+1] from a price array."""
    return np.log(prices[:, k + 1] / prices[:, k])


class FilterAgent:
    def __init__(self, model: RegimeModel, gh_nodes: int = 64, xtol: float = 1e-12, name: str = "hmm_true"):
        self.model = model
        self.n, self.xtol = gh_nodes, xtol
        self.name = name
        self._filt = None
        self._t = -1
        self.belief = None

    @classmethod
    def from_config(cls, cfg: Config, name: str = "hmm_true") -> "FilterAgent":
        return cls(RegimeModel.from_config(cfg), cfg.oracle.gh_nodes, cfg.oracle.xtol, name)

    def reset(self, n_paths: int) -> None:
        self._filt, self._t = None, -1

    def _start(self, n_paths: int, dt: float) -> None:
        md = self.model
        self._filt = OnlineFilter(md.mu, md.sigma, md.P, np.tile(md.p0, (n_paths, 1)), dt)

    def decide(self, view: MarketView) -> np.ndarray:
        t, p = view.t, view.prices
        if self._filt is None or t != self._t + 1 or self._filt.q.shape[0] != view.n_paths:
            self._start(view.n_paths, view.dt)                 # rebuild from the history in the view
            for k in range(t):
                self._filt.update(_ret(p, k))
        elif t > 0:
            self._filt.update(_ret(p, t - 1))
        self._t = t
        md = self.model
        self.belief = ("mixture", self._filt.q.copy(), md.mu, md.sigma, np.zeros(len(md.mu)))
        return mixture_optimum(self._filt.q, md.mu, md.sigma, view.r, view.dt, view.pi_min, view.pi_max, self.n,
                               self.xtol)


class OnlineHMMAgent:
    def __init__(self, warmup: int, refit_every: int, warmup_pi: float, n_iter: int, init_switch: float,
                 kappa: float, var_floor_frac: float, p0=(0.5, 0.5), tol: float = 1e-8, gh_nodes: int = 64,
                 xtol: float = 1e-12):
        if warmup < 2 or refit_every < 1:
            raise ValueError("need warmup >= 2 and refit_every >= 1")
        self.warmup, self.refit_every = int(warmup), int(refit_every)
        self.warmup_pi = float(warmup_pi)
        self.n_iter, self.init_switch, self.kappa = int(n_iter), float(init_switch), float(kappa)
        self.var_floor_frac = float(var_floor_frac)
        self.tol = float(tol)
        self.p0 = np.asarray(p0, float)
        self.n, self.xtol = gh_nodes, xtol
        self.name = f"hmm_online_{self.warmup}"
        self.reset(0)

    def reset(self, n_paths: int) -> None:
        self._fit: HMMFit | None = None
        self._filt: OnlineFilter | None = None
        self._mu = self._sigma = self._se_mu = None
        self._t = -1
        self.belief = None
        self.fits: list[tuple[int, HMMFit]] = []   # (t, fit) at every re-fit, for diagnostics

    def is_refit_step(self, t: int) -> bool:
        return t >= self.warmup and (t - self.warmup) % self.refit_every == 0

    # -------------------------------------------------------------- fitting
    def _fit_returns(self, lr: np.ndarray, prev: HMMFit | None) -> HMMFit:
        P, n = lr.shape
        mbar = lr.mean(axis=1)
        vbar = lr.var(axis=1)
        sd = np.sqrt(vbar)
        s = self.init_switch
        A0 = np.broadcast_to(np.array([[1 - s, s], [s, 1 - s]]), (P, 2, 2))
        starts = [
            (np.stack([mbar + 0.25 * sd, mbar - 0.25 * sd], 1), np.stack([vbar, vbar], 1), A0),            # drift split
            (np.stack([mbar + 0.05 * sd, mbar - 0.05 * sd], 1), np.stack([0.5 * vbar, 2 * vbar], 1), A0),  # vol split
        ]
        if prev is not None:
            starts.append((prev.m, prev.v, prev.A))
        c = len(starts)
        # all starts in one vectorised EM run, stacked along the path axis
        fit = baum_welch(np.tile(lr, (c, 1)), np.concatenate([x[0] for x in starts]),
                         np.concatenate([x[1] for x in starts]), np.concatenate([x[2] for x in starts]),
                         self.p0, self.n_iter, np.tile(self.var_floor_frac * vbar, c), self.kappa, self.dt,
                         self.tol)
        best = np.argmax(fit.logpost.reshape(c, P), axis=0)
        idx = best * P + np.arange(P)
        return HMMFit(m=fit.m[idx], v=fit.v[idx], A=fit.A[idx], loglik=fit.loglik[idx], logpost=fit.logpost[idx],
                      filt=fit.filt[idx], occ=fit.occ[idx])

    def _step(self, prices: np.ndarray, t: int, n_paths: int) -> np.ndarray:
        if t < self.warmup:
            self.belief = None
            return np.full(n_paths, self.warmup_pi)
        if self.is_refit_step(t):
            lr = np.diff(np.log(prices[:, : t + 1]), axis=1)         # r_0 .. r_{t-1}
            self._fit = self._fit_returns(lr, self._fit)
            self.fits.append((t, self._fit))
            self._mu, self._sigma = to_annual(self._fit.m, self._fit.v, self.dt)
            # drift standard error per state from the data the fit assigns to it (D-075)
            n_state = np.maximum(self._fit.occ, 1.0)
            self._se_mu = self._sigma / np.sqrt(n_state * self.dt)
            self._filt = OnlineFilter(self._mu, self._sigma, self._fit.A, self._fit.predictive(), self.dt)
        else:
            self._filt.update(_ret(prices, t - 1))
        self.belief = ("mixture", self._filt.q.copy(), self._mu, self._sigma, self._se_mu)
        return mixture_optimum(self._filt.q, self._mu, self._sigma, self.r, self.dt, self.lo, self.hi, self.n,
                               self.xtol)

    def decide(self, view: MarketView) -> np.ndarray:
        self.r, self.dt, self.lo, self.hi = view.r, view.dt, view.pi_min, view.pi_max
        t, p = view.t, view.prices
        if t != self._t + 1:                                          # rebuild from the history in the view
            self.reset(view.n_paths)
            for k in range(t):
                self._step(p[:, : k + 1], k, view.n_paths)
        self._t = t
        return self._step(p, t, view.n_paths)
