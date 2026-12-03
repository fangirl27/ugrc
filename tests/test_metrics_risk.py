"""Drawdown, CVaR, window returns, exposure and turnover against hand calculations."""

import numpy as np
import pytest

from bench.metrics import cvar, gross_exposure, max_drawdown, turnover, window_return


def lw(*w):
    return np.log(np.array(w, float))[None, :]


# ------------------------------------------------------------------ drawdown
def test_max_drawdown_hand_example():
    # peak 1.2, trough 0.6 after it -> 50%
    assert max_drawdown(lw(1, 1.2, 0.9, 1.1, 0.6, 0.8))[0, 0] == pytest.approx(0.5)


def test_max_drawdown_earlier_deeper_trough_counts():
    # 1 -> 0.5 (50%) then 2 -> 1.5 (25%)
    assert max_drawdown(lw(1, 0.5, 2, 1.5))[0, 0] == pytest.approx(0.5)


def test_max_drawdown_monotone_and_single_point():
    assert max_drawdown(lw(1, 1.1, 1.2, 1.3))[0, 0] == 0.0
    assert max_drawdown(lw(1))[0, 0] == 0.0


def test_max_drawdown_window_and_nan():
    x = lw(1, 2, 1, 3, 2.7)
    assert max_drawdown(x, start=2)[0, 0] == pytest.approx(0.1)   # peak 3 -> 2.7 only
    assert max_drawdown(x, start=0, end=2)[0, 0] == pytest.approx(0.5)
    y = x.copy()
    y[0, 2] = np.nan
    assert np.isnan(max_drawdown(y)[0, 0])
    assert max_drawdown(y, start=3)[0, 0] == pytest.approx(0.1)   # NaN outside window is fine


def test_max_drawdown_multi_agent_shape():
    x = np.log(np.array([[[1, 1], [0.8, 1.2], [1.0, 0.6]]]))     # (1, 3, 2)
    np.testing.assert_allclose(max_drawdown(x), [[0.2, 0.5]])


# ------------------------------------------------------------------ CVaR
def test_cvar_whole_observations_in_tail():
    L = np.arange(1, 21.0)
    assert cvar(L, 0.95).value[0] == 20.0            # 20 * 0.05 = 1 path
    assert cvar(L, 0.90).value[0] == pytest.approx(19.5)  # mean of 20, 19
    assert cvar(L, 0.95).var[0] == 20.0


def test_cvar_fractional_tail():
    L = np.arange(1, 31.0)                           # tail mass 1.5 paths
    assert cvar(L, 0.95).value[0] == pytest.approx((30 + 0.5 * 29) / 1.5)
    assert cvar(L, 0.95).var[0] == 29.0


def test_cvar_matches_quantile_integral_definition():
    # CVaR_a = 1/(1-a) * integral_a^1 VaR_u du for the empirical distribution
    rng = np.random.default_rng(1)
    for n in (37, 200, 1001):
        L = rng.standard_t(3, n)
        for a in (0.9, 0.95, 0.99):
            u = (np.arange(200_000) + 0.5) / 200_000 * (1 - a) + a
            ref = np.quantile(L, u, method="inverted_cdf").mean()
            assert cvar(L, a).value[0] == pytest.approx(ref, rel=1e-4, abs=1e-6)


def test_cvar_small_sample_is_flagged_unstable():
    L = np.arange(10.0)
    res = cvar(L, 0.95, min_tail_obs=10)
    assert res.value[0] == 9.0 and res.unstable[0] and res.tail_obs[0] == pytest.approx(0.5)
    assert not cvar(np.arange(400.0), 0.95, min_tail_obs=10).unstable[0]


def test_cvar_constant_nan_and_columns():
    assert cvar(np.full(50, 0.3)).value[0] == pytest.approx(0.3)
    L = np.column_stack([np.arange(1, 21.0), np.r_[np.arange(1, 20.0), np.nan], np.full(20, np.nan)])
    res = cvar(L, 0.95)
    assert res.value[0] == 20.0 and res.n[1] == 19 and res.value[1] == 19.0
    assert np.isnan(res.value[2]) and res.n[2] == 0


def test_cvar_is_at_least_the_mean_loss():
    rng = np.random.default_rng(2)
    L = rng.normal(size=(500, 3))
    assert np.all(cvar(L, 0.95).value >= L.mean(axis=0))


# ------------------------------------------------------------------ windows, exposure, turnover
def test_window_return():
    w = np.array([1.0, 1.0, 1.1, 0.99, 1.2, 1.2])
    out = window_return(np.log(w)[None, :], np.array([1]), 0, 2)    # wealth index 1 -> 3
    assert out[0, 0] == pytest.approx(0.99 - 1.0)
    assert np.isnan(window_return(np.log(w)[None, :], np.array([4]), 0, 2)[0, 0])   # runs past T
    assert np.isnan(window_return(np.log(w)[None, :], np.array([-1]), 0, 2)[0, 0])  # no shock


def test_exposure_and_turnover():
    pi = np.array([[0.0, 1.0, 1.5, 0.5]])
    mean, mx = gross_exposure(pi)
    assert mean[0, 0] == pytest.approx(0.75) and mx[0, 0] == 1.5
    assert turnover(pi)[0, 0] == pytest.approx((1 + 0.5 + 1) / 3)
    assert turnover(np.full((2, 50), 1.25)).tolist() == [[0.0], [0.0]]
    m2, x2 = gross_exposure(np.array([[np.nan, -2.0]]))
    assert m2[0, 0] == 2.0 and x2[0, 0] == 2.0
    m3, x3 = gross_exposure(np.full((1, 3), np.nan))
    assert np.isnan(m3[0, 0]) and np.isnan(x3[0, 0])
