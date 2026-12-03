"""What the Phase 3 allocator and signals may see about each agent (D-034, D-035).

run_observed() rolls an agent forward exactly like portfolio.run_agent and, after
every decision, reads the belief the agent exposes about the next step:

    None                                          no belief (fixed mix, or warm-up)
    ("gaussian", mu_hat, se_mu, sigma)            drift ~ N(mu_hat, se_mu^2), volatility sigma   (P,) each
    ("mixture", q, mu, sigma, se_mu)              regime probabilities q (P, K), state drifts, vols and
                                                  drift standard errors, (K,) or (P, K) each

Uncertainty u_t, one definition for every agent (D-075): the standard deviation of
the clipped continuous-time Merton allocation clip((M - r) / S^2, pi_min, pi_max),
where M ~ N(m_hat, se^2) is the agent's estimate of next-step drift and S^2 its
volatility estimate. It measures parameter (estimation) uncertainty only:
  gaussian   m_hat = mu_hat, se = se_mu, S = sigma (rolling Merton, se = sigma / sqrt(W dt))
  mixture    m_hat = sum_i q_i mu_i, S^2 = sum_i q_i sigma_i^2,
             se^2 = sum_i q_i^2 se_i^2 (online HMM: se_i = sigma_i / sqrt(n_i dt);
             true-parameter HMM: se_i = 0, so u = 0, like the checkpoint member)
  None       no data-based estimate at all, the limit se -> inf: half the mass at each
             bound, u = (pi_max - pi_min) / 2. This is the fixed mix always, and every
             learner during its warm-up, so all of them are on the same scale.
Before D-075 the mixture u was the spread of the per-state allocations over q (regime
uncertainty, not parameter uncertainty) and agents without a belief had u = NaN.

For two-state mixtures P(bear) is also recorded: the agent's probability of its
higher-volatility state (lower drift if the volatilities are equal), the hmm_p_bear
signal (D-040, D-068). That is not necessarily state 1: the online fit orders its
states by drift only (filters._order), and its drift estimates are noisy, so when the
fit mostly separates volatility the higher-drift state can be the riskier one.

Nothing here touches the oracle or the true parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from bench.env.gbm import MarketPaths
from bench.portfolio import Rollout, _run
from bench.views import MarketView, PriceHistory


def clipped_normal_std(m, s, a: float, b: float) -> np.ndarray:
    """Std of clip(Y, a, b) with Y ~ N(m, s^2), elementwise. s = 0 gives 0."""
    m, s = np.broadcast_arrays(np.asarray(m, float), np.asarray(s, float))
    out = np.zeros(m.shape)
    pos = s > 0
    mm, ss = m[pos], s[pos]
    al, be = (a - mm) / ss, (b - mm) / ss
    Pa, Pb = norm.cdf(al), norm.cdf(be)
    fa, fb = norm.pdf(al), norm.pdf(be)
    dP = Pb - Pa
    e1 = a * Pa + b * (1 - Pb) + mm * dP + ss * (fa - fb)
    # fa*al and fb*be tend to 0 as |z| -> inf, but inf * 0 = nan: guard
    ta = np.where(np.isfinite(al), al * fa, 0.0)
    tb = np.where(np.isfinite(be), be * fb, 0.0)
    e2 = a * a * Pa + b * b * (1 - Pb) + mm * mm * dP + 2 * mm * ss * (fa - fb) + ss * ss * (dP + ta - tb)
    out[pos] = np.sqrt(np.maximum(e2 - e1 * e1, 0.0))
    return out


def merton_clip(mu, sigma, r: float, lo: float, hi: float) -> np.ndarray:
    return np.clip((np.asarray(mu, float) - r) / np.asarray(sigma, float) ** 2, lo, hi)


def belief_uncertainty(belief, n_paths: int, r: float, lo: float, hi: float) -> np.ndarray:
    """(P,) u_t from an agent's belief (D-075); (hi - lo) / 2 when there is none."""
    if belief is None:
        return np.full(n_paths, 0.5 * (hi - lo))
    kind = belief[0]
    if kind == "gaussian":
        _, mu_hat, se_mu, sig = belief
        sig2 = np.asarray(sig, float) ** 2
        return clipped_normal_std((np.asarray(mu_hat, float) - r) / sig2, np.asarray(se_mu, float) / sig2, lo, hi)
    if kind == "mixture":
        _, q, mu, sig, se = belief
        q = np.asarray(q, float)
        mu = np.broadcast_to(np.asarray(mu, float), q.shape)
        sig2 = np.broadcast_to(np.asarray(sig, float), q.shape) ** 2
        se = np.broadcast_to(np.asarray(se, float), q.shape)
        m = (q * mu).sum(axis=1)
        s2 = (q * sig2).sum(axis=1)
        se_m = np.sqrt((q * q * se * se).sum(axis=1))
        return clipped_normal_std((m - r) / s2, se_m / s2, lo, hi)
    raise ValueError(f"unknown belief kind {kind!r}")


def bear_probability(q, mu, sigma, r: float) -> np.ndarray:
    """(P,) probability of the higher-volatility state, for a two-state belief (D-068).
    Where both states have the same volatility, the lower-drift state (lower Merton
    ratio) is used. The online fit's drift estimates are too noisy to identify the
    bear state; its volatilities are not."""
    q = np.asarray(q, float)
    mu = np.broadcast_to(np.asarray(mu, float), q.shape)
    sig = np.broadcast_to(np.asarray(sigma, float), q.shape)
    by_drift = np.where((mu[:, 1] - r) / sig[:, 1] ** 2 <= (mu[:, 0] - r) / sig[:, 0] ** 2, 1, 0)
    bear = np.where(sig[:, 1] > sig[:, 0], 1, np.where(sig[:, 0] > sig[:, 1], 0, by_drift))
    return q[np.arange(q.shape[0]), bear]


@dataclass(frozen=True)
class AgentRecord:
    """One agent's rollout plus what the allocator may read about it."""

    rollout: Rollout
    u: np.ndarray        # (P, T) uncertainty (D-075), (pi_max - pi_min) / 2 without a belief
    p_bear: np.ndarray   # (P, T) P(higher-volatility state) for 2-state mixture beliefs, else NaN
    has_belief: np.ndarray | None = None   # (P, T) bool: u came from a belief (False = no-data value)

    def u_with_no_data(self, value: float) -> np.ndarray:
        """u with the no-data cells set to `value` (sensitivity check of D-077)."""
        if self.has_belief is None:
            return self.u
        return np.where(self.has_belief, self.u, float(value))

    @property
    def name(self) -> str:
        return self.rollout.name


def run_observed(market: MarketPaths, agent) -> AgentRecord:
    """Same rollout as portfolio.run_agent (identical decisions), plus u and p_bear."""
    cfg = market.cfg
    P, T = market.n_paths, market.n_steps
    r, lo, hi = cfg.market.r, cfg.portfolio.pi_min, cfg.portfolio.pi_max
    u = np.full((P, T), np.nan)
    pb = np.full((P, T), np.nan)
    hb = np.zeros((P, T), bool)
    history = PriceHistory(market)
    if hasattr(agent, "reset"):
        agent.reset(market.n_paths)

    def decide(t: int) -> np.ndarray:
        history.reveal(t)
        a = agent.decide(MarketView.from_history(history, t))
        b = getattr(agent, "belief", None)
        u[:, t] = belief_uncertainty(b, P, r, lo, hi)
        hb[:, t] = b is not None
        if b is not None and b[0] == "mixture" and np.asarray(b[1]).shape[1] == 2:
            pb[:, t] = bear_probability(b[1], b[2], b[3], r)
        return a

    ro = _run(market, agent.name, decide)
    for x in (u, pb, hb):
        x.setflags(write=False)
    return AgentRecord(rollout=ro, u=u, p_bear=pb, has_belief=hb)


def record_from_rollout(ro: Rollout, u: float | np.ndarray) -> AgentRecord:
    """A record for a member whose policy was computed elsewhere (the full-information
    member of the checkpoint, D-038), with a given uncertainty."""
    P, T = ro.pi.shape
    uu = np.broadcast_to(np.asarray(u, float), (P, T)).copy()
    pb = np.full((P, T), np.nan)
    hb = np.ones((P, T), bool)
    for x in (uu, pb, hb):
        x.setflags(write=False)
    return AgentRecord(rollout=ro, u=uu, p_bear=pb, has_belief=hb)
