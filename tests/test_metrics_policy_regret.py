"""Policy error, CDE and regret: zero for identical policies, known values otherwise,
and agreement between the exact and the paired Monte Carlo regret estimators."""

import numpy as np
import pytest
from conftest import ALL_CONFIGS, N_MC, SPLIT, cfg_of

from bench.env import simulate
from bench.metrics import (
    cumulative_decision_error, expected_step_regret, mean_policy_error, policy_error, terminal_regret, window_regret,
)
from bench.metrics._shape import window_mask
from bench.metrics.probes import TrendProbe
from bench.oracle import FullInfoOracle, expected_terminal_log_wealth
from bench.portfolio import FixedMix, run_agent, run_oracle


# ------------------------------------------------------------------ policy error / CDE
def test_policy_error_broadcasts_oracle_over_agents():
    pi_o = np.array([[1.0, 0.5]])
    pi_a = np.array([[[1.0, 0.0, 1.5], [0.5, 0.5, 0.0]]])   # (1, 2, 3)
    np.testing.assert_array_equal(policy_error(pi_a, pi_o), [[[0, 1, 0.5], [0, 0, 0.5]]])
    with pytest.raises(ValueError):
        policy_error(pi_a, np.ones((1, 3)))


def test_cde_known_values():
    err = np.full((2, 100, 1), 0.3)
    mask = np.zeros((2, 100), bool)
    mask[0, 10:30] = True
    out = cumulative_decision_error(err, mask)
    assert out[0, 0] == pytest.approx(0.3 * 20)
    assert np.isnan(out[1, 0])                                # empty window
    err[0, 15, 0] = np.nan
    assert np.isnan(cumulative_decision_error(err, mask)[0, 0])  # gap inside
    err[0, 50, 0] = np.nan
    mask[0, 15] = False
    assert cumulative_decision_error(err, mask)[0, 0] == pytest.approx(0.3 * 19)  # gap outside ignored


def test_mean_policy_error_skips_and_counts_missing():
    err = np.array([[0.2, np.nan, 0.4, 0.6]])
    mean, n = mean_policy_error(err)
    assert mean[0, 0] == pytest.approx(0.4) and n[0, 0] == 3
    mean, n = mean_policy_error(np.full((1, 3), np.nan))
    assert np.isnan(mean[0, 0]) and n[0, 0] == 0


# ------------------------------------------------------------------ regret
def test_terminal_and_window_regret_hand_example():
    lo = np.log([[1.0, 1.1, 1.2, 1.3]])
    la = np.log([[[1.0, 1.0], [1.05, 1.1], [1.0, 1.2], [1.1, 1.3]]])   # (1, 4, 2)
    np.testing.assert_allclose(terminal_regret(lo, la), [[np.log(1.3 / 1.1), 0.0]])
    # window [1, 3) of decisions -> wealth index 1 to 3
    expect = np.log(1.3 / 1.1) - np.log(1.1 / 1.05)
    np.testing.assert_allclose(window_regret(lo, la, np.array([0]), 1, 3), [[expect, 0.0]])
    assert np.isnan(window_regret(lo, la, np.array([2]), 0, 3)[0, 0])


@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_identical_policies_have_exactly_zero_error_and_regret(name):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, 50)
    o = run_oracle(m, FullInfoOracle(cfg))
    o2 = run_oracle(m, FullInfoOracle(cfg))
    pi = o2.pi[:, :, None]
    assert np.all(policy_error(pi, o.pi) == 0.0)
    assert np.all(cumulative_decision_error(policy_error(pi, o.pi)) == 0.0)
    assert np.all(terminal_regret(o.log_wealth, o2.log_wealth[:, :, None]) == 0.0)
    s = m.schedule
    r = expected_step_regret(pi, o.pi, s.mu, s.sigma, s.log_jump, cfg.market.r, cfg.market.dt)
    assert np.all(r == 0.0)


@pytest.mark.parametrize("name", ["e0_base", "e1_drift", "e1_vol", "e1_drift_random"])
def test_expected_step_regret_nonnegative_without_jumps(name):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, 20)
    o = run_oracle(m, FullInfoOracle(cfg))
    grid = np.linspace(0, 1.5, 7)
    pi = np.broadcast_to(grid, o.pi.shape + (7,))
    s = m.schedule
    r = expected_step_regret(pi, o.pi, s.mu, s.sigma, s.log_jump, cfg.market.r, cfg.market.dt)
    assert r.min() >= -1e-15


def test_expected_step_regret_matches_quadratic_approximation():
    # g(pi*) - g(pi) ~ sigma^2 dt (pi - pi*)^2 / 2 for daily steps
    cfg = cfg_of("e0_base")
    m = simulate(cfg, SPLIT, 2)
    o = run_oracle(m, FullInfoOracle(cfg))
    s = m.schedule
    pis = np.array([0.0, 0.5, 1.0, 1.5])
    r = expected_step_regret(np.broadcast_to(pis, o.pi.shape + (4,)), o.pi, s.mu, s.sigma, s.log_jump,
                             cfg.market.r, cfg.market.dt)
    approx = 0.5 * 0.2**2 * cfg.market.dt * (pis - o.pi[0, 0]) ** 2
    np.testing.assert_allclose(r[0, 0], approx, rtol=2e-3)


def test_jump_step_regret_can_be_negative():
    """D-004: the oracle ignores the jump, so a lower allocation beats it on that step."""
    cfg = cfg_of("e1_jump")
    m = simulate(cfg, SPLIT, 3)
    o = run_oracle(m, FullInfoOracle(cfg))
    s = m.schedule
    r = expected_step_regret(np.zeros(o.pi.shape + (1,)), o.pi, s.mu, s.sigma, s.log_jump, cfg.market.r,
                             cfg.market.dt)
    assert np.all(r[:, 252, 0] < 0)
    r[:, 252, 0] = 0
    assert r.min() >= 0


@pytest.mark.slow
@pytest.mark.parametrize("name", ["e0_base", "e1_drift", "e1_vol", "e1_jump"])
def test_expected_regret_agrees_with_paired_mc_regret(name):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, N_MC)
    o = run_oracle(m, FullInfoOracle(cfg))
    fixed = [run_agent(m, FixedMix(p)) for p in (0.0, 0.6, 1.5)]
    probe = run_agent(m, TrendProbe())          # path-dependent: the non-trivial case
    ros = fixed + [probe]
    pi = np.stack([f.pi for f in ros], axis=2)
    lw = np.stack([f.log_wealth for f in ros], axis=2)
    s = m.schedule
    exp_r = expected_step_regret(pi, o.pi, s.mu, s.sigma, s.log_jump, cfg.market.r, cfg.market.dt).sum(axis=1)
    mc_r = terminal_regret(o.log_wealth, lw)
    d = mc_r - exp_r
    z = d.mean(axis=0) / (d.std(axis=0, ddof=1) / np.sqrt(N_MC))
    assert np.all(np.abs(z) < 4), z
    # the probe's allocation really varies across paths, and the exact estimator is still far less noisy
    assert probe.pi.std(axis=0).max() > 0.1
    assert exp_r[:, -1].std() <= 0.5 * mc_r[:, -1].std()
    # and for deterministic policies equals the Phase 0 exact expectation
    for j, f in enumerate(fixed):
        e_o = expected_terminal_log_wealth(o.pi, s.mu, s.sigma, s.log_jump, cfg)
        e_f = expected_terminal_log_wealth(f.pi, s.mu, s.sigma, s.log_jump, cfg)
        np.testing.assert_allclose(exp_r[:, j], e_o - e_f, atol=1e-12)


def test_post_shock_window_regret_matches_exact_value():
    """Fixed pi = 0.5 after the drift crash: expected shortfall over 126 steps vs the
    oracle (which holds 0) is 126 * (g(0) - g(0.5)) at mu = -0.10."""
    from bench.oracle import expected_log_growth
    cfg = cfg_of("e1_drift")
    m = simulate(cfg, SPLIT, 10)
    o = run_oracle(m, FullInfoOracle(cfg))
    f = run_agent(m, FixedMix(0.5))
    s = m.schedule
    r = expected_step_regret(f.pi[:, :, None], o.pi, s.mu, s.sigma, s.log_jump, cfg.market.r, cfg.market.dt)
    post = window_mask(m.schedule.tau[:, 0], m.n_steps, 0, 126)
    got = cumulative_decision_error(r, post)[:, 0]
    g = lambda p: float(expected_log_growth(p, -0.10, 0.2, cfg.market.r, cfg.market.dt))
    np.testing.assert_allclose(got, 126 * (g(0.0) - g(0.5)), rtol=1e-10)
