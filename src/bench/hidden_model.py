"""True model, oracles and score for the hidden-state markets E2, E3 and E4 (D-089).

Each market is written as a hidden Markov chain x_k over "expanded" states, each with a normal log return
(annual mu_x, sigma_x, as everywhere else in the code):

    E2  x = regime                                          (2 states)
    E3  x = (regime i, jump today j), index 2 i + j          (4 states); no-jump states have the normal part's
        drift d_i (diffusion_drift, below mu_i by the jump compensation), and a jump state the moments of
        diffusion + jump:  sigma'^2 = sigma_i^2 + s_i^2 / dt,  mu' = d_i + m_i / dt + s_i^2 / (2 dt)
    E4  x = variance state                                   (K states)

W[s, x] is the distribution of x_k given the full-information state s_k (schedule.regime): the identity in E2
and E4; in E3 row i puts 1 - p_i on (i, 0) and p_i on (i, 1). Then
    full-information oracle   pi_t = argmax_pi  sum_x W[s_t, x] g(pi; mu_x, sigma_x)
    information-matched       pi_t = argmax_pi  sum_x q_t(x) g(pi; mu_x, sigma_x),  q_t = exact forward filter
    score of any policy       G_t = sum_x W[s_t, x] g(pi_t; mu_x, sigma_x)  (exact expected log growth given s_t)
with g the 64-node Gauss-Hermite expected log growth of bench.oracle. The filter and the optimiser are the
existing ones (bench.filters.predictive_log, bench.optimize.mixture_optimum), so nothing here is new numerics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.config import Config
from bench.env.gbm import MarketPaths
from bench.env.hidden import diffusion_drift, vol_chain
from bench.filters import predictive_log
from bench.optimize import mixture_log_growth, mixture_optimum
from bench.oracle_matched import RegimeModel


@dataclass(frozen=True)
class HiddenModel:
    mu: np.ndarray      # (X,) per expanded state
    sigma: np.ndarray   # (X,)
    P: np.ndarray       # (X, X)
    p0: np.ndarray      # (X,)
    W: np.ndarray       # (S, X) expanded-state law given the full-information state

    @classmethod
    def from_config(cls, cfg: Config) -> "HiddenModel":
        dt = cfg.market.dt
        if cfg.environment == "E4":
            v, P, p0 = vol_chain(cfg)
            K = len(v)
            arrs = [np.full(K, cfg.market.mu), np.sqrt(v), np.array(P), np.array(p0), np.eye(K)]
        elif cfg.environment in ("E2", "E3"):
            rm = RegimeModel.from_config(cfg)
            if cfg.environment == "E2":
                arrs = [rm.mu.copy(), rm.sigma.copy(), rm.P.copy(), rm.p0.copy(), np.eye(len(rm.mu))]
            else:
                j = cfg.jumps
                p, m, s = (np.asarray(x, float) for x in (np.asarray(j.rate) * dt, j.mean, j.sd))
                d = diffusion_drift(cfg)
                sig_j = np.sqrt(rm.sigma**2 + s**2 / dt)
                mu_j = d + m / dt + s**2 / (2 * dt)
                mu = np.stack([d, mu_j], axis=1).ravel()                 # index 2 i + j
                sigma = np.stack([rm.sigma, sig_j], axis=1).ravel()
                B = np.stack([1 - p, p], axis=1)                          # (2, 2): law of j given regime
                # (i, j) -> (k, l) with probability P[i, k] B[k, l], whatever j: the same row for j = 0 and 1
                P = np.repeat((rm.P[:, :, None] * B[None]).reshape(2, 4), 2, axis=0)
                p0 = (rm.p0[:, None] * B).ravel()
                W = np.zeros((2, 4))
                W[0, :2], W[1, 2:] = B[0], B[1]
                arrs = [mu, sigma, P, p0, W]
        else:
            raise ValueError("HiddenModel exists for E2, E3 and E4 configs only")
        arrs = [np.ascontiguousarray(a, dtype=float) for a in arrs]
        for a in arrs:
            a.setflags(write=False)
        return cls(*arrs)

    def regime_model(self) -> RegimeModel:
        """The same chain as a RegimeModel, for bench.agents.FilterAgent (hmm_true)."""
        return RegimeModel(self.mu, self.sigma, self.P, self.p0)


def score(pi: np.ndarray, state: np.ndarray, md: HiddenModel, cfg: Config) -> np.ndarray:
    """(P, T) exact expected one-step log growth of allocations pi given the full-information states."""
    pi, state = np.asarray(pi, float), np.asarray(state)
    out = np.empty(pi.shape)
    c = cfg.market
    for s in np.unique(state):
        idx = state == s
        live = md.W[s] > 0
        q = np.broadcast_to(md.W[s, live], (int(idx.sum()), int(live.sum())))
        out[idx] = mixture_log_growth(pi[idx], q, md.mu[live], md.sigma[live], c.r, c.dt, cfg.oracle.gh_nodes)
    return out


def full_info_policy(md: HiddenModel, cfg: Config) -> np.ndarray:
    """(S,) the full-information allocation for each full-information state."""
    c, p = cfg.market, cfg.portfolio
    return mixture_optimum(md.W, md.mu, md.sigma, c.r, c.dt, p.pi_min, p.pi_max, cfg.oracle.gh_nodes, cfg.oracle.xtol)


def run_full_info(m: MarketPaths, md: HiddenModel) -> np.ndarray:
    """(P, T) allocations of the full-information oracle."""
    return full_info_policy(md, m.cfg)[np.asarray(m.schedule.regime, dtype=np.int64)]


def run_matched(m: MarketPaths, md: HiddenModel) -> tuple[np.ndarray, np.ndarray]:
    """(P, T) allocations of the information-matched oracle and (P, T, X) its beliefs. Column t uses prices 0..t."""
    c, p, cfg = m.cfg.market, m.cfg.portfolio, m.cfg
    q = predictive_log(m.log_ret, md.mu, md.sigma, md.P, md.p0, c.dt)
    P_, T, X = q.shape
    pi = mixture_optimum(q.reshape(-1, X), md.mu, md.sigma, c.r, c.dt, p.pi_min, p.pi_max, cfg.oracle.gh_nodes,
                         cfg.oracle.xtol)
    return pi.reshape(P_, T), q
