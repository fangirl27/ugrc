"""Wealth update, constraints and rollout mechanics."""

import numpy as np
import pytest

from bench.env import simulate
from bench.portfolio import FixedMix, run_agent, step_growth
from conftest import SPLIT


def test_single_step_wealth_matches_hand_calculation():
    r, dt = 0.03, 1 / 252
    g = step_growth(np.array([0.0, 1.0, 1.5]), np.array([1.01, 1.01, 0.99]), r, dt)
    np.testing.assert_allclose(g, [np.exp(r * dt), 1.01, -0.5 * np.exp(r * dt) + 1.5 * 0.99])


def test_all_cash_grows_at_risk_free_rate(e0):
    m = simulate(e0, SPLIT, 5)
    w = run_agent(m, FixedMix(0.0)).wealth
    np.testing.assert_allclose(w[:, -1], e0.portfolio.w0 * np.exp(e0.market.r * e0.market.dt * e0.market.n_steps))


def test_all_stock_tracks_price(any_cfg):
    m = simulate(any_cfg, SPLIT, 5)
    w = run_agent(m, FixedMix(1.0)).wealth
    np.testing.assert_allclose(w, any_cfg.portfolio.w0 * m.prices / m.prices[:, :1], rtol=1e-12)


def test_rollout_wealth_equals_product_of_step_growths(any_cfg):
    m = simulate(any_cfg, SPLIT, 5)
    ro = run_agent(m, FixedMix(1.3))
    g = step_growth(ro.pi, m.gross_ret, any_cfg.market.r, any_cfg.market.dt)
    np.testing.assert_allclose(ro.wealth[:, 1:], any_cfg.portfolio.w0 * np.cumprod(g, axis=1), rtol=1e-12)


def test_actions_are_clipped_and_raw_actions_kept(e0):
    m = simulate(e0, SPLIT, 4)
    for raw, executed in [(3.0, e0.portfolio.pi_max), (-2.0, e0.portfolio.pi_min)]:
        ro = run_agent(m, FixedMix(raw))
        assert np.all(ro.pi_raw == raw) and np.all(ro.pi == executed)
        np.testing.assert_array_equal(ro.wealth, run_agent(m, FixedMix(executed)).wealth)


class _BadShape:
    name = "bad_shape"

    def decide(self, view):
        return np.ones(view.n_paths + 1)


class _NaN:
    name = "nan"

    def decide(self, view):
        return np.full(view.n_paths, np.nan)


@pytest.mark.parametrize("agent, msg", [(_BadShape(), "shape"), (_NaN(), "non-finite")])
def test_malformed_actions_are_rejected(e0, agent, msg):
    with pytest.raises(ValueError, match=msg):
        run_agent(simulate(e0, SPLIT, 3), agent)
