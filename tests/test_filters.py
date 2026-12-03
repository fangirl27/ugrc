"""Regime filters: both implementations against brute-force enumeration over every
regime path, limiting cases, and the Baum-Welch E/M steps."""

import itertools

import numpy as np
import pytest

from bench.env import simulate
from bench.filters import (
    HMMFit, OnlineFilter, _e_step, baum_welch, emission_logpdf, emission_moments, predictive_log, to_annual,
)
from bench.oracle_matched import RegimeModel
from conftest import E2_CONFIGS, SPLIT, cfg_of

DT = 1 / 252


def brute_force_predictive(r, mu, sigma, P, p0, dt):
    """P(s_t = i | r_0..r_{t-1}) by summing over all 2^(t+1) regime sequences. r (T,)."""
    dens = np.exp(emission_logpdf(r, mu, sigma, dt))       # (T, K)
    T = r.size
    out = np.empty((T, 2))
    for t in range(T):
        num = np.zeros(2)
        for seq in itertools.product((0, 1), repeat=t + 1):
            w = p0[seq[0]]
            for k in range(1, t + 1):
                w *= P[seq[k - 1], seq[k]]
            for k in range(t):
                w *= dens[k, seq[k]]
            num[seq[t]] += w
        out[t] = num / num.sum()
    return out


def online_predictive(r, mu, sigma, P, p0, dt):
    """Drive OnlineFilter over returns (n_paths, T); returns (n_paths, T, K)."""
    f = OnlineFilter(mu, sigma, P, np.tile(p0, (r.shape[0], 1)), dt)
    out = [f.q.copy()]
    for t in range(r.shape[1] - 1):
        out.append(f.update(r[:, t]).copy())
    return np.stack(out, axis=1)


@pytest.mark.parametrize("name", E2_CONFIGS)
@pytest.mark.parametrize("p0", [(1.0, 0.0), (0.3, 0.7)])
def test_both_filters_match_brute_force(name, p0):
    cfg = cfg_of(name)
    md = RegimeModel.from_config(cfg)
    m = simulate(cfg, SPLIT, 4)
    p0 = np.array(p0)
    # enlarge returns so that the evidence actually moves the beliefs within 10 steps
    r = m.log_ret[:, :10] * 3.0
    off = predictive_log(r, md.mu, md.sigma, md.P, p0, DT)
    on = online_predictive(r, md.mu, md.sigma, md.P, p0, DT)
    for i in range(r.shape[0]):
        bf = brute_force_predictive(r[i], md.mu, md.sigma, md.P, p0, DT)
        np.testing.assert_allclose(off[i], bf, rtol=0, atol=1e-13)
        np.testing.assert_allclose(on[i], bf, rtol=0, atol=1e-13)


def test_brute_force_with_a_fast_switching_chain():
    """A chain that switches often makes every enumeration term matter."""
    mu, sigma = np.array([0.5, -0.5]), np.array([0.15, 0.4])
    P = np.array([[0.6, 0.4], [0.3, 0.7]])
    r = np.random.default_rng(3).normal(0, 0.02, size=(2, 11))
    off = predictive_log(r, mu, sigma, P, np.array([0.5, 0.5]), DT)
    for i in range(2):
        np.testing.assert_allclose(off[i], brute_force_predictive(r[i], mu, sigma, P, np.array([0.5, 0.5]), DT),
                                   atol=1e-13)


@pytest.mark.parametrize("name", E2_CONFIGS)
def test_beliefs_are_probabilities_and_online_matches_offline_on_full_paths(name):
    cfg = cfg_of(name)
    md = RegimeModel.from_config(cfg)
    m = simulate(cfg, SPLIT, 200)
    off = predictive_log(m.log_ret, md.mu, md.sigma, md.P, md.p0, DT)
    on = online_predictive(m.log_ret, md.mu, md.sigma, md.P, md.p0, DT)
    assert np.all(off >= 0) and np.all(off <= 1)
    np.testing.assert_allclose(off.sum(axis=2), 1.0, atol=1e-14)
    np.testing.assert_allclose(on, off, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(off[:, 0], np.tile(md.p0, (200, 1)))


def test_identical_regimes_give_the_prior_propagation():
    """If both states emit the same distribution, the data carry no information:
    q_t = p0 P^t exactly."""
    P = np.array([[0.99, 0.01], [0.05, 0.95]])
    p0 = np.array([1.0, 0.0])
    r = np.random.default_rng(0).normal(0, 0.0126, (5, 300))
    q = predictive_log(r, [0.08, 0.08], [0.2, 0.2], P, p0, DT)
    expect = np.array([p0 @ np.linalg.matrix_power(P, t) for t in range(300)])
    for i in range(5):
        np.testing.assert_allclose(q[i], expect, atol=1e-13)
    np.testing.assert_allclose(online_predictive(r, [0.08, 0.08], [0.2, 0.2], P, p0, DT)[0], expect, atol=1e-13)


def test_well_separated_regimes_are_tracked():
    """With sigma 0.05 vs 0.60 a day of data nearly reveals the state. Misses happen
    only on days where a bear return happens to look calm (or right after a switch)."""
    cfg = cfg_of("e2b_regime")
    m = simulate(cfg, SPLIT, 100)
    s = m.schedule.regime
    sig = np.array([0.05, 0.60])
    lr = (np.array([0.08, -0.10])[s] - 0.5 * sig[s] ** 2) * DT + sig[s] * np.sqrt(DT) * m.z
    q = predictive_log(lr, [0.08, -0.10], sig, cfg.regime.transition, [1, 0], DT)
    guess = (q[:, :, 1] > 0.5).astype(int)
    stable = np.zeros(s.shape, bool)                    # state unchanged over the last 5 steps
    for t in range(5, s.shape[1]):
        stable[:, t] = np.all(s[:, t - 5: t + 1] == s[:, t: t + 1], axis=1)
    assert (guess == s).mean() > 0.98
    assert (guess[stable] == s[stable]).mean() > 0.995


@pytest.mark.parametrize("name", E2_CONFIGS)
def test_true_model_beliefs_are_calibrated(name):
    """Under the true model E[(1{s_t = bear} - q_t) f(q_t)] = 0 for any f of the
    beliefs. Per-path sums are independent across paths, so each f gives a z-test."""
    cfg = cfg_of(name)
    md = RegimeModel.from_config(cfg)
    m = simulate(cfg, SPLIT, 2000)
    q = predictive_log(m.log_ret, md.mu, md.sigma, md.P, md.p0, DT)[:, :, 1]
    bear = (m.schedule.regime == 1).astype(float)
    hi, lo = np.quantile(q, 0.9), np.quantile(q, 0.5)
    for f in (np.ones_like(q), q, (q > hi).astype(float), ((q > lo) & (q <= hi)).astype(float)):
        d = ((bear - q) * f).sum(axis=1)
        z = d.mean() / (d.std(ddof=1) / np.sqrt(d.size))
        assert abs(z) < 4, z


def test_emission_moments_round_trip():
    m, v = emission_moments([0.08, -0.1], [0.15, 0.3], DT)
    mu, sg = to_annual(m, v, DT)
    np.testing.assert_allclose(mu, [0.08, -0.1], atol=1e-15)
    np.testing.assert_allclose(sg, [0.15, 0.3], atol=1e-15)


# ------------------------------------------------------------------ Baum-Welch
def _brute_posteriors(r, m, v, A, p0):
    """Smoothed state posteriors, transition counts and likelihood by enumeration."""
    n = r.size
    dens = np.exp(-0.5 * (np.log(2 * np.pi * v) + (r[:, None] - m) ** 2 / v))
    gamma = np.zeros((n, 2))
    xi = np.zeros((2, 2))
    total = 0.0
    for seq in itertools.product((0, 1), repeat=n):
        w = p0[seq[0]] * dens[0, seq[0]]
        for k in range(1, n):
            w *= A[seq[k - 1], seq[k]] * dens[k, seq[k]]
        total += w
        for k in range(n):
            gamma[k, seq[k]] += w
        for k in range(n - 1):
            xi[seq[k], seq[k + 1]] += w
    return gamma / total, xi / total, np.log(total)


def _random_params(rng, n_paths):
    m = rng.normal(0, 4e-4, (n_paths, 2))
    v = rng.uniform(0.5e-4, 4e-4, (n_paths, 2))
    s = rng.uniform(0.02, 0.4, (n_paths, 2))
    A = np.stack([np.stack([1 - s[:, 0], s[:, 0]], 1), np.stack([s[:, 1], 1 - s[:, 1]], 1)], 1)
    return m, v, A


def test_e_step_matches_enumeration():
    rng = np.random.default_rng(7)
    r = rng.normal(0, 0.015, (3, 9))
    m, v, A = _random_params(rng, 3)
    p0 = np.array([0.4, 0.6])
    e = _e_step(r, m, v, A, p0)
    for i in range(3):
        g, xi, ll = _brute_posteriors(r[i], m[i], v[i], A[i], p0)
        np.testing.assert_allclose(e.gamma[i], g, atol=1e-13)
        np.testing.assert_allclose(e.xi[i], xi, atol=1e-12)
        assert e.loglik[i] == pytest.approx(ll, abs=1e-10)
        # filtered last state = smoothed last state
        np.testing.assert_allclose(e.filt[i], g[-1], atol=1e-13)


def test_e_step_loglik_matches_the_predictive_decomposition():
    rng = np.random.default_rng(1)
    r = rng.normal(2e-4, 0.0126, (4, 400))
    m, v, A = _random_params(rng, 4)
    p0 = np.array([0.5, 0.5])
    e = _e_step(r, m, v, A, p0)
    from scipy.special import logsumexp
    for i in range(4):
        mu, sg = to_annual(m[i], v[i], DT)
        q = predictive_log(r[i:i + 1], mu, sg, A[i], p0, DT)
        ref = logsumexp(np.log(q) + emission_logpdf(r[i:i + 1], mu, sg, DT), axis=2).sum()
        assert e.loglik[i] == pytest.approx(ref, rel=1e-13)


def test_em_objective_never_decreases_and_parameters_are_recovered():
    """Long series from a known, well-separated HMM: EM climbs monotonically (floor
    inactive) and its estimates agree with the complete-data estimates computed from
    the true state path, to well within their sampling error."""
    rng = np.random.default_rng(11)
    n_paths, n = 6, 4000
    true_m, true_v = np.array([1e-3, -1e-3]), np.array([0.6e-4, 4e-4])
    A_true = np.array([[0.99, 0.01], [0.03, 0.97]])
    s = np.zeros((n_paths, n), int)
    for t in range(1, n):
        u = rng.random(n_paths)
        s[:, t] = np.where(u < A_true[s[:, t - 1], 1 - s[:, t - 1]], 1 - s[:, t - 1], s[:, t - 1])
    r = true_m[s] + np.sqrt(true_v[s]) * rng.standard_normal((n_paths, n))
    m0 = np.tile([2e-4, -2e-4], (n_paths, 1))
    v0 = np.tile([1e-4, 3e-4], (n_paths, 1))
    A0 = np.tile([[0.95, 0.05], [0.05, 0.95]], (n_paths, 1, 1))
    objs = []
    fit = HMMFit(m0, v0, A0, None, None, None)
    for _ in range(10):
        fit = baum_welch(r, fit.m, fit.v, fit.A, [0.5, 0.5], 5, np.full(n_paths, 1e-12), 1.0, DT, tol=-np.inf)
        objs.append(fit.logpost)
    objs = np.array(objs)
    assert np.all(np.diff(objs, axis=0) > -1e-7)
    for p in range(n_paths):
        for i in (0, 1):
            x = r[p, s[p] == i]
            se_m = np.sqrt(true_v[i] / x.size)
            assert abs(fit.m[p, i] - x.mean()) < 0.5 * se_m + 1e-5, (p, i)
            assert abs(fit.v[p, i] / x.var() - 1) < 0.1, (p, i)
        trans = np.array([[((s[p, :-1] == a) & (s[p, 1:] == b)).sum() for b in (0, 1)] for a in (0, 1)])
        np.testing.assert_allclose(fit.A[p], (trans + 1) / (trans.sum(1, keepdims=True) + 2), atol=0.01)


def test_baum_welch_orders_states_floors_variance_and_is_batch_independent():
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.012, (8, 120))
    m, v, A = _random_params(rng, 8)
    floor = np.full(8, 1.2e-4)
    fit = baum_welch(r, m, v, A, [0.5, 0.5], 15, floor, 1.0, DT)
    mu, _ = to_annual(fit.m, fit.v, DT)
    assert np.all(mu[:, 0] >= mu[:, 1])
    assert np.all(fit.v >= 1.2e-4 - 1e-18)
    np.testing.assert_allclose(fit.A.sum(axis=2), 1.0, atol=1e-14)
    assert np.all(fit.A > 0)
    one = baum_welch(r[3:4], m[3:4], v[3:4], A[3:4], [0.5, 0.5], 15, floor[3:4], 1.0, DT)
    np.testing.assert_allclose(one.m, fit.m[3:4], rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(one.A, fit.A[3:4], rtol=1e-12)
    np.testing.assert_allclose(fit.predictive().sum(axis=1), 1.0, atol=1e-14)
