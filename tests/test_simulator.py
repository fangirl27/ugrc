"""E0/E1 simulator: exact GBM increments, reproducibility, and shock behaviour."""

import numpy as np
import pytest
from scipy import stats

from bench.env import simulate
from conftest import N_MC, SPLIT, cfg_of


# ----------------------------------------------------------------- basics
def test_shapes_and_positivity(any_cfg):
    m = simulate(any_cfg, SPLIT, 20)
    T = any_cfg.market.n_steps
    assert m.prices.shape == (20, T + 1) and m.log_ret.shape == (20, T)
    assert np.all(m.prices > 0)
    np.testing.assert_allclose(m.prices[:, 0], any_cfg.market.s0)


def test_log_returns_follow_exact_gbm_increment(any_cfg):
    m = simulate(any_cfg, SPLIT, 20)
    s, dt = m.schedule, any_cfg.market.dt
    expected = (s.mu - 0.5 * s.sigma**2) * dt + s.sigma * np.sqrt(dt) * m.z + s.log_jump
    np.testing.assert_allclose(m.log_ret, expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.diff(np.log(m.prices), axis=1), m.log_ret, rtol=0, atol=1e-12)


def test_arrays_are_read_only(e0):
    m = simulate(e0, SPLIT, 3)
    for a in (m.prices, m.log_ret, m.z, m.schedule.mu, m.schedule.sigma):
        with pytest.raises(ValueError):
            a[0, 0] = 1.0


# ----------------------------------------------------------------- reproducibility
def test_same_seed_and_config_is_bit_identical(any_cfg):
    a, b = simulate(any_cfg, SPLIT, 30), simulate(any_cfg, SPLIT, 30)
    for x, y in [(a.prices, b.prices), (a.z, b.z), (a.schedule.tau, b.schedule.tau),
                 (a.schedule.mu, b.schedule.mu), (a.schedule.sigma, b.schedule.sigma)]:
        assert np.array_equal(x, y)


def test_different_master_seed_changes_paths(e0):
    from dataclasses import replace
    other = replace(e0, seeds=replace(e0.seeds, master=e0.seeds.master + 1))
    assert not np.array_equal(simulate(e0, SPLIT, 5).z, simulate(other, SPLIT, 5).z)


# ----------------------------------------------------------------- E0 distribution
def test_e0_standard_normals_are_standard_normal(e0):
    z = simulate(e0, SPLIT, N_MC).z.ravel()
    assert abs(z.mean()) < 4 / np.sqrt(z.size)
    assert abs(z.var() - 1) < 4 * np.sqrt(2 / z.size)
    assert stats.kstest(z[:200_000], "norm").pvalue > 1e-3


def test_e0_log_return_moments(e0):
    m = simulate(e0, SPLIT, N_MC)
    mk, dt = e0.market, e0.market.dt
    x = m.log_ret.ravel()
    mean_true, var_true = (mk.mu - 0.5 * mk.sigma**2) * dt, mk.sigma**2 * dt
    assert abs(x.mean() - mean_true) < 4 * np.sqrt(var_true / x.size)
    assert abs(x.var() / var_true - 1) < 4 * np.sqrt(2 / x.size)


# ----------------------------------------------------------------- shocks
def test_shock_free_config_reproduces_e0_exactly(e0):
    stripped = cfg_of("e1_drift").with_shocks([], name="e0_base")
    assert np.array_equal(simulate(stripped, SPLIT, 20).prices, simulate(e0, SPLIT, 20).prices)


@pytest.mark.parametrize("name", ["e1_drift", "e1_vol", "e1_jump", "e1_drift_random"])
def test_shocks_do_not_touch_diffusion_draws_or_pre_shock_path(name, e0):
    cfg = cfg_of(name)
    m, base = simulate(cfg, SPLIT, 50), simulate(e0, SPLIT, 50)
    assert np.array_equal(m.z, base.z), "shock times must come from their own random stream"
    for i in range(50):
        tau = m.schedule.tau[i].min()
        assert np.array_equal(m.prices[i, : tau + 1], base.prices[i, : tau + 1])
        assert not np.allclose(m.prices[i, tau + 1 :], base.prices[i, tau + 1 :])


def test_schedule_switches_exactly_at_tau():
    for name, field, new in [("e1_drift", "mu", -0.10), ("e1_vol", "sigma", 0.40)]:
        cfg = cfg_of(name)
        m = simulate(cfg, SPLIT, 10)
        arr = getattr(m.schedule, field)
        base = getattr(cfg.market, field)
        for i in range(10):
            tau = m.schedule.tau[i, 0]
            assert np.all(arr[i, :tau] == base) and np.all(arr[i, tau:] == new)


def test_jump_moves_log_price_by_exactly_the_configured_amount():
    cfg = cfg_of("e1_jump")
    m = simulate(cfg, SPLIT, 50)
    s, dt = m.schedule, cfg.market.dt
    diffusion = (s.mu - 0.5 * s.sigma**2) * dt + s.sigma * np.sqrt(dt) * m.z
    jump_part = m.log_ret - diffusion
    tau = cfg.shocks[0].tau
    np.testing.assert_allclose(jump_part[:, tau], np.log(0.9), rtol=0, atol=1e-14)
    assert np.all(np.abs(np.delete(jump_part, tau, axis=1)) < 1e-14)
    # the mu/sigma schedule is untouched by a jump
    assert np.all(s.mu == cfg.market.mu) and np.all(s.sigma == cfg.market.sigma)


def test_random_tau_is_in_range_varied_and_reproducible():
    cfg = cfg_of("e1_drift_random")
    tau = simulate(cfg, SPLIT, 500).schedule.tau[:, 0]
    lo, hi = cfg.shocks[0].tau_range
    assert tau.min() >= lo and tau.max() <= hi
    assert len(np.unique(tau)) > 100
    # roughly uniform on [lo, hi]
    assert stats.kstest((tau - lo + 0.5) / (hi - lo + 1), "uniform").pvalue > 1e-3
    assert np.array_equal(tau, simulate(cfg, SPLIT, 500).schedule.tau[:, 0])


@pytest.mark.parametrize("name, which", [("e1_drift", "mu"), ("e1_vol", "sigma")])
def test_realised_pre_and_post_shock_moments_match_config(name, which):
    cfg = cfg_of(name)
    m, dt = simulate(cfg, SPLIT, N_MC), cfg.market.dt
    tau = cfg.shocks[0].tau
    for seg, sl in [("pre", slice(0, tau)), ("post", slice(tau, None))]:
        mu = m.schedule.mu[0, sl][0]
        sig = m.schedule.sigma[0, sl][0]
        x = m.log_ret[:, sl].ravel()
        mean_true, var_true = (mu - 0.5 * sig**2) * dt, sig**2 * dt
        assert abs(x.mean() - mean_true) < 4 * np.sqrt(var_true / x.size), (seg, x.mean(), mean_true)
        assert abs(x.var() / var_true - 1) < 4 * np.sqrt(2 / x.size), (seg, x.var(), var_true)


def test_later_persistent_shock_overrides_earlier_one(e0):
    cfg = e0.with_shocks([
        {"type": "drift", "value": 0.20, "tau": 100},
        {"type": "drift", "value": -0.05, "tau": 200},
        {"type": "vol", "value": 0.30, "tau": 150},
    ])
    s = simulate(cfg, SPLIT, 3).schedule
    assert np.all(s.mu[:, :100] == 0.08) and np.all(s.mu[:, 100:200] == 0.20) and np.all(s.mu[:, 200:] == -0.05)
    assert np.all(s.sigma[:, :150] == 0.20) and np.all(s.sigma[:, 150:] == 0.30)


def test_overlapping_random_drift_shocks_most_recent_wins(e0):
    cfg = e0.with_shocks([
        {"type": "drift", "value": 0.20, "tau_range": [100, 300]},
        {"type": "drift", "value": -0.05, "tau_range": [100, 300]},
    ])
    m = simulate(cfg, SPLIT, 200)
    s = m.schedule
    for i in range(200):
        t1, t2 = s.tau[i]
        first, last = sorted([(t1, 0.20), (t2, -0.05)])
        assert np.all(s.mu[i, : first[0]] == 0.08)
        if t1 != t2:
            assert np.all(s.mu[i, first[0] : last[0]] == first[1])
        assert np.all(s.mu[i, last[0] :] == (last[1] if t1 != t2 else -0.05))
