"""Phase 3 building blocks with known answers: uncertainty, allocators, signals (D-035, D-036, D-040)."""

import numpy as np
import pytest

from bench.agents import FilterAgent, load_agents_config, make_agent
from bench.ensemble.allocators import (
    disagreement_gated, equal_weight, exp_scores, exp_weights, inverse_uncertainty, iu_weights,
)
from bench.ensemble.observe import bear_probability, belief_uncertainty, clipped_normal_std, run_observed
from bench.ensemble.signals import (
    agent_disagreement, cusum_mean, cusum_var, rolling_vol, standardized_returns,
)
from bench.env import simulate
from bench.portfolio import FixedMix, run_agent
from conftest import CONFIG_DIR, SPLIT, cfg_of

ACFG = load_agents_config(CONFIG_DIR / "agents.yaml")


# ------------------------------------------------------------------ uncertainty
@pytest.mark.parametrize("m, s", [(0.5, 0.3), (1.2, 0.8), (-0.4, 0.5), (2.5, 0.4), (0.7, 5.0), (0.0, 1e-3)])
def test_clipped_normal_std_matches_monte_carlo(m, s):
    rng = np.random.default_rng(1)
    y = np.clip(rng.normal(m, s, 2_000_000), 0.0, 1.5)
    assert clipped_normal_std(m, s, 0.0, 1.5) == pytest.approx(y.std(), abs=2e-3)


def test_clipped_normal_std_limits():
    assert clipped_normal_std(0.7, 0.0, 0.0, 1.5) == 0.0
    assert clipped_normal_std(0.75, 1e-4, 0.0, 1.5) == pytest.approx(1e-4, rel=1e-6)   # far inside: s
    assert clipped_normal_std(-50.0, 1.0, 0.0, 1.5) == pytest.approx(0.0, abs=1e-12)   # far below: pinned at 0
    big = clipped_normal_std(0.75, 1e6, 0.0, 1.5)
    assert big == pytest.approx(0.75, abs=1e-3)              # half the mass at each bound


def test_mixture_uncertainty_is_parameter_uncertainty():
    """D-075: u measures drift-estimate uncertainty only, the same way for every agent."""
    q = np.array([[0.5, 0.5], [1.0, 0.0], [0.2, 0.8]])
    mu, sig = np.array([0.03 + 0.04, 0.03]), np.array([0.2, 0.2])   # Merton (1.0, 0.0)
    # known parameters: no estimation uncertainty, whatever the regime uncertainty
    u0 = belief_uncertainty(("mixture", q, mu, sig, np.zeros(2)), 3, 0.03, 0.0, 1.5)
    np.testing.assert_allclose(u0, 0.0, atol=1e-15)
    # a single-state mixture equals the Gaussian belief with the same drift standard error
    se = np.array([0.05, 0.9])
    um = belief_uncertainty(("mixture", q[1:2], mu, sig, se), 1, 0.03, 0.0, 1.5)
    ug = belief_uncertainty(("gaussian", mu[:1], se[:1], sig[:1]), 1, 0.03, 0.0, 1.5)
    np.testing.assert_allclose(um, ug, rtol=1e-12)
    # mixed: drift q.mu, variance q.sigma^2, se^2 = sum q^2 se^2
    qq = q[2:3]
    ref = clipped_normal_std((qq @ mu - 0.03) / (qq @ sig**2), np.sqrt(qq**2 @ se**2) / (qq @ sig**2), 0.0, 1.5)
    np.testing.assert_allclose(belief_uncertainty(("mixture", qq, mu, sig, se), 1, 0.03, 0.0, 1.5), ref, rtol=1e-12)
    # no belief = no data: the se -> inf limit, half the mass at each bound
    np.testing.assert_allclose(belief_uncertainty(None, 4, 0.03, 0.0, 1.5), 0.75)


def test_bear_probability_is_the_higher_volatility_state():
    """D-068: state 0 has the higher drift (filters._order), but P(bear) is the
    probability of the more volatile state, whatever its index or drift."""
    q = np.array([[0.9, 0.1], [0.3, 0.7]])
    pb = bear_probability(q, np.array([0.10, 0.08]), np.array([0.40, 0.12]), 0.03)
    np.testing.assert_allclose(pb, [0.9, 0.3])
    # high-vol state with a much higher (noisy) drift estimate is still the bear state
    pb = bear_probability(q, np.array([0.60, 0.05]), np.array([0.30, 0.15]), 0.03)
    np.testing.assert_allclose(pb, [0.9, 0.3])
    # ordinary case
    pb = bear_probability(q, np.array([0.08, -0.10]), np.array([0.15, 0.30]), 0.03)
    np.testing.assert_allclose(pb, [0.1, 0.7])
    # equal volatilities: the lower-drift state
    pb = bear_probability(q, np.array([-0.10, 0.08]), np.array([0.20, 0.20]), 0.03)
    np.testing.assert_allclose(pb, [0.9, 0.3])
    # per-path parameters
    mu = np.array([[0.10, 0.08], [0.08, -0.10]])
    sg = np.array([[0.40, 0.12], [0.15, 0.30]])
    np.testing.assert_allclose(bear_probability(q, mu, sg, 0.03), [0.9, 0.7])


@pytest.fixture(scope="module")
def e2b_records():
    c = cfg_of("e2b_regime")
    m = simulate(c, SPLIT, 30)
    agents = [make_agent(ACFG, "fixed_mix", 0.25, c), make_agent(ACFG, "rolling_merton", 63, c),
              make_agent(ACFG, "hmm_online", 63, c), FilterAgent.from_config(c)]
    return m, agents, [run_observed(m, a) for a in agents]


def test_observed_rollout_is_identical_to_plain_rollout(e2b_records):
    m, agents, recs = e2b_records
    c = m.cfg
    plain = [run_agent(m, a) for a in [make_agent(ACFG, "fixed_mix", 0.25, c), make_agent(ACFG, "rolling_merton", 63, c),
                                       make_agent(ACFG, "hmm_online", 63, c), FilterAgent.from_config(c)]]
    for rec, ro in zip(recs, plain):
        np.testing.assert_array_equal(rec.rollout.pi, ro.pi)
        np.testing.assert_array_equal(rec.rollout.wealth, ro.wealth)


def test_observables_follow_the_beliefs(e2b_records):
    m, agents, (fx, roll, hmm, true) = e2b_records
    # D-075: one measure for every agent; no data-based estimate -> (pi_max - pi_min) / 2
    assert np.all(fx.u == 0.75) and np.all(np.isnan(fx.p_bear))
    assert np.all(roll.u[:, :63] == 0.75) and np.all(np.isfinite(roll.u[:, 63:]))
    assert np.all(np.isnan(roll.p_bear))
    assert np.all(hmm.u[:, :63] == 0.75) and np.all(np.isfinite(hmm.u[:, 63:]))
    assert np.all((hmm.p_bear[:, 63:] >= 0) & (hmm.p_bear[:, 63:] <= 1))
    assert np.all(true.u == 0.0) and np.all(np.isfinite(true.p_bear))     # known parameters
    for rec in (fx, roll, hmm, true):
        assert np.all((rec.u >= 0) & (rec.u <= 0.75 + 1e-12))   # std of a variable in [0, 1.5]
    # the online HMM's u reflects estimation error: with more data it shrinks on average
    assert np.nanmean(hmm.u[:, -50:]) < 0.75
    # the no-data cells are marked, so the sensitivity check (D-077) can move only them
    assert not fx.has_belief.any() and true.has_belief.all()
    assert not hmm.has_belief[:, :63].any() and hmm.has_belief[:, 63:].all()
    np.testing.assert_array_equal(fx.u_with_no_data(0.0), 0.0)
    np.testing.assert_array_equal(hmm.u_with_no_data(0.375)[:, 63:], hmm.u[:, 63:])
    np.testing.assert_array_equal(hmm.u_with_no_data(0.375)[:, :63], 0.375)


def test_rolling_belief_is_the_sampling_distribution_of_the_drift_estimate():
    c = cfg_of("e0_base")
    m = simulate(c, SPLIT, 5)
    a = make_agent(ACFG, "rolling_merton", 63, c)
    rec = run_observed(m, a)
    t = 200
    lr = m.log_ret[:, t - 63:t]
    sig = np.sqrt(lr.var(axis=1, ddof=1) / c.market.dt)
    mu = lr.mean(axis=1) / c.market.dt + 0.5 * sig ** 2
    want = clipped_normal_std((mu - 0.03) / sig ** 2, sig / np.sqrt(63 * c.market.dt) / sig ** 2, 0.0, 1.5)
    np.testing.assert_allclose(rec.u[:, t], want, rtol=1e-10)


# ------------------------------------------------------------------ allocators
def test_equal_weight_is_the_mean():
    pi = np.random.default_rng(0).uniform(0, 1.5, (4, 7, 3))
    c = equal_weight(pi)
    np.testing.assert_allclose(c.pi, pi.mean(axis=2))
    np.testing.assert_allclose(c.weights.sum(axis=2), 1.0)


def test_inverse_uncertainty_known_answer():
    u = np.array([np.nan, 0.1, 0.2])[None, None, :]
    w = iu_weights(u, 2.0, 0.01)
    np.testing.assert_allclose(w[0, 0], [1 / 3, 2 / 3 * 0.8, 2 / 3 * 0.2])
    w_all_nan = iu_weights(np.full((1, 1, 3), np.nan), 2.0, 0.01)
    np.testing.assert_allclose(w_all_nan[0, 0], [1 / 3] * 3)
    w_floor = iu_weights(np.array([[[0.0, 0.01, np.nan]]]), 1.0, 0.01)   # u = 0 is floored to 0.01
    np.testing.assert_allclose(w_floor[0, 0], [1 / 3, 1 / 3, 1 / 3])
    pi = np.array([[[0.25, 1.0, 0.0]]])
    assert inverse_uncertainty(pi, u, 2.0, 0.01).pi[0, 0] == pytest.approx(0.25 / 3 + 1.0 * 2 / 3 * 0.8)


def test_exp_scores_match_brute_force():
    rng = np.random.default_rng(3)
    lw = np.cumsum(np.concatenate([np.zeros((2, 1, 3)), rng.normal(0, 0.01, (2, 20, 3))], axis=1), axis=1)
    S = exp_scores(lw, 5.0)
    lam = 2 ** (-1 / 5)
    g = np.diff(lw, axis=1)
    for t in (0, 1, 7, 19):
        want = sum(lam ** (t - 1 - s) * g[:, s] for s in range(t)) if t else np.zeros((2, 3))
        np.testing.assert_allclose(S[:, t], want, atol=1e-15)


def test_exp_weights_known_answer():
    # agent 1 earned 0.01 log wealth more at step 0; at t = 1 its weight is e^(eta*0.01)/(1+e^(eta*0.01))
    lw = np.zeros((1, 3, 2))
    lw[0, 1:, 1] = 0.01
    pi = np.tile(np.array([0.0, 1.0]), (1, 2, 1))
    c = exp_weights(pi, lw, 100.0, 63.0)
    assert c.pi[0, 0] == pytest.approx(0.5)
    assert c.pi[0, 1] == pytest.approx(np.exp(1.0) / (1 + np.exp(1.0)))


def test_gate():
    pi = np.tile(np.array([0.0, 1.0, 0.5]), (1, 4, 1))
    D = np.array([[0.0, 0.1, 0.5, np.nan]])
    c = disagreement_gated(pi, D, 0.2)
    np.testing.assert_allclose(c.gate[0], [1.0, 0.5, 0.0, 1.0])
    np.testing.assert_allclose(c.pi[0], 0.5 * c.gate[0])


@pytest.mark.parametrize("t0", [0, 5, 18])
def test_allocators_are_causal(t0):
    rng = np.random.default_rng(t0)
    P, T, N = 3, 20, 3
    pi = rng.uniform(0, 1.5, (P, T, N))
    u = rng.uniform(0, 0.5, (P, T, N))
    u[:, :, 0] = np.nan
    lw = np.cumsum(np.concatenate([np.zeros((P, 1, N)), rng.normal(0, 0.01, (P, T, N))], axis=1), axis=1)
    D = rng.uniform(0, 0.4, (P, T))
    pi2, u2, lw2, D2 = pi.copy(), u.copy(), lw.copy(), D.copy()
    pi2[:, t0 + 1:] += 0.3
    u2[:, t0 + 1:, 1:] *= 3
    lw2[:, t0 + 1:] += rng.normal(0, 0.05, lw2[:, t0 + 1:].shape)
    D2[:, t0 + 1:] += 0.2
    for f in (lambda p, uu, l, d: equal_weight(p), lambda p, uu, l, d: inverse_uncertainty(p, uu, 2.0, 0.01),
              lambda p, uu, l, d: exp_weights(p, l, 30.0, 63.0), lambda p, uu, l, d: disagreement_gated(p, d, 0.3)):
        a, b = f(pi, u, lw, D), f(pi2, u2, lw2, D2)
        np.testing.assert_array_equal(a.pi[:, :t0 + 1], b.pi[:, :t0 + 1])


# ------------------------------------------------------------------ signals
@pytest.fixture(scope="module")
def lr():
    return simulate(cfg_of("e1_crash"), SPLIT, 6).log_ret


def test_rolling_vol_matches_naive(lr):
    v = rolling_vol(lr, 21, 1 / 252)
    assert np.all(np.isnan(v[:, :21]))
    for t in (21, 100, 300, 503):
        np.testing.assert_allclose(v[:, t], lr[:, t - 21:t].std(axis=1, ddof=1) * np.sqrt(252), rtol=1e-9)


def test_standardized_returns_match_naive(lr):
    z = standardized_returns(lr, 189, 21)
    assert np.all(np.isnan(z[:, :21]))
    for s in (21, 50, 189, 190, 400):
        ref = lr[:, max(0, s - 189):s]
        np.testing.assert_allclose(z[:, s], (lr[:, s] - ref.mean(1)) / ref.std(1, ddof=1), rtol=1e-8)


def test_cusums_match_naive_recursion(lr):
    z = standardized_returns(lr, 189, 21)
    cm, cv = cusum_mean(lr, 189, 21, 0.5), cusum_var(lr, 189, 21, 0.5)
    for p in range(lr.shape[0]):
        a = b = 0.0
        for t in range(22, lr.shape[1]):
            a = max(0.0, a - z[p, t - 1] - 0.5)
            b = max(0.0, b + z[p, t - 1] ** 2 - 1.5)
            assert cm[p, t] == pytest.approx(a, abs=1e-9) and cv[p, t] == pytest.approx(b, abs=1e-9)
    assert np.all(np.isnan(cm[:, :22]))
    assert np.all(cv[:, 253:258].max(axis=1) > 20)          # the -10% jump at 252 is seen at t = 253


@pytest.mark.parametrize("t0", [30, 200, 400])
def test_signals_use_only_past_returns(lr, t0):
    lr2 = lr.copy()
    lr2[:, t0:] += np.random.default_rng(t0).normal(0, 0.05, lr2[:, t0:].shape)   # changes r_k, k >= t0
    for f in (lambda x: rolling_vol(x, 21, 1 / 252), lambda x: cusum_mean(x, 189, 21, 0.5),
              lambda x: cusum_var(x, 189, 21, 0.5)):
        np.testing.assert_array_equal(f(lr)[:, :t0 + 1], f(lr2)[:, :t0 + 1])   # r_{t0} first seen at t0 + 1
        assert not np.allclose(f(lr)[:, t0 + 1:], f(lr2)[:, t0 + 1:], equal_nan=True)


def test_two_agent_disagreement_is_half_the_gap():
    a, b = np.array([[0.2, 1.5, 0.7]]), np.array([[1.0, 0.0, 0.7]])
    d = agent_disagreement({"x": a, "y": b, "z": np.zeros_like(a)}, ["x", "y"])
    np.testing.assert_allclose(d, np.abs(a - b) / 2)
    assert d[0, 2] == 0.0
