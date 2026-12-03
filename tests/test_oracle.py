"""The full-information oracle: numerics, optimality and its relation to Merton."""

import numpy as np
import pytest

from bench.env import simulate
from bench.metrics import policy_error
from bench.oracle import (
    FullInfoOracle, MertonReference, continuous_growth, d_expected_log_growth, discrete_optimum,
    expected_log_growth, merton_fraction,
)
from bench.portfolio import run_oracle
from conftest import SPLIT, cfg_of

R, DT = 0.03, 1 / 252
PARAM_GRID = [(0.08, 0.20), (-0.10, 0.20), (0.08, 0.40), (0.06, 0.25), (0.20, 0.15), (0.03, 0.20), (0.031, 0.5)]


# ----------------------------------------------------------------- quadrature
def test_quadrature_is_exact_where_closed_forms_exist():
    for mu, s in PARAM_GRID:
        assert expected_log_growth(0.0, mu, s, R, DT) == pytest.approx(R * DT, abs=1e-16)
        assert expected_log_growth(1.0, mu, s, R, DT) == pytest.approx((mu - 0.5 * s**2) * DT, abs=1e-16)
        # with a jump, all-stock growth shifts by exactly the log-jump
        assert expected_log_growth(1.0, mu, s, R, DT, np.log(0.9)) == pytest.approx(
            (mu - 0.5 * s**2) * DT + np.log(0.9), abs=1e-15)


def test_quadrature_has_converged():
    for mu, s in PARAM_GRID:
        for pi in (0.3, 1.25, 1.5):
            a = expected_log_growth(pi, mu, s, R, DT, n=64)
            b = expected_log_growth(pi, mu, s, R, DT, n=160)
            assert abs(a - b) < 1e-15


def test_derivative_matches_finite_difference():
    h = 1e-4
    for mu, s in PARAM_GRID:
        for pi in (0.2, 0.9, 1.4):
            fd = (expected_log_growth(pi + h, mu, s, R, DT) - expected_log_growth(pi - h, mu, s, R, DT)) / (2 * h)
            assert d_expected_log_growth(pi, mu, s, R, DT) == pytest.approx(fd, rel=1e-7, abs=1e-13)


def test_objective_is_strictly_concave_on_the_allowed_range():
    grid = np.linspace(0, 1.5, 301)
    for mu, s in PARAM_GRID:
        g = expected_log_growth(grid, mu, s, R, DT)
        assert np.all(np.diff(g, 2) < 0)


# ----------------------------------------------------------------- optimality
@pytest.mark.parametrize("mu, s", PARAM_GRID)
def test_discrete_optimum_beats_every_allocation_on_a_fine_grid(mu, s):
    pi_star = discrete_optimum(mu, s, R, DT, 0.0, 1.5)
    grid = np.linspace(0, 1.5, 3001)
    g_grid = expected_log_growth(grid, mu, s, R, DT)
    g_star = expected_log_growth(pi_star, mu, s, R, DT)
    assert np.all(g_star >= g_grid - 1e-17)


@pytest.mark.parametrize("mu, s", PARAM_GRID)
def test_first_order_conditions(mu, s):
    pi_star = discrete_optimum(mu, s, R, DT, 0.0, 1.5)
    d = d_expected_log_growth(pi_star, mu, s, R, DT)
    if pi_star == 0.0:
        assert d <= 1e-15  # analytically exactly 0 when mu == r
    elif pi_star == 1.5:
        assert d >= -1e-15
    else:
        assert abs(d) < 1e-12


def test_known_regimes():
    assert discrete_optimum(-0.10, 0.20, R, DT, 0, 1.5) == 0.0          # drift crash -> all cash
    assert discrete_optimum(0.20, 0.15, R, DT, 0, 1.5) == 1.5           # strong drift -> max leverage
    assert discrete_optimum(0.08, 0.40, R, DT, 0, 1.5) == pytest.approx(0.3125, abs=1e-4)
    assert discrete_optimum(R, 0.20, R, DT, 0, 1.5) == pytest.approx(0.0, abs=1e-12)


# ----------------------------------------------------------------- Merton relation
@pytest.mark.parametrize("mu, s", PARAM_GRID)
def test_discrete_optimum_is_within_O_dt_of_clipped_merton(mu, s):
    gaps = []
    for k in (1, 2, 4):
        dt = DT / k
        gaps.append(discrete_optimum(mu, s, R, dt, 0.0, 1.5) - merton_fraction(mu, s, R, 0.0, 1.5))
    gaps = np.array(gaps)
    assert np.all(np.abs(gaps) < 2e-4)
    if np.all(np.abs(gaps) > 1e-9):  # interior: gap must halve when dt halves
        np.testing.assert_allclose(gaps[:-1] / gaps[1:], 2.0, rtol=0.01)


def test_annualised_growth_gap_to_continuous_formula_is_O_dt():
    for pi in (0.5, 1.25, 1.5):
        gaps = [expected_log_growth(pi, 0.08, 0.2, R, DT / k) / (DT / k) - continuous_growth(pi, 0.08, 0.2, R)
                for k in (1, 2, 4)]
        np.testing.assert_allclose(np.array(gaps[:-1]) / np.array(gaps[1:]), 2.0, rtol=0.01)
        assert abs(gaps[0]) < 1e-5


# ----------------------------------------------------------------- oracle object
def test_oracle_self_policy_error_is_exactly_zero(any_cfg):
    m = simulate(any_cfg, SPLIT, 50)
    a = run_oracle(m, FullInfoOracle(any_cfg))
    b = run_oracle(m, FullInfoOracle(any_cfg))
    assert np.all(policy_error(a.pi, a.pi) == 0.0)
    assert np.array_equal(a.pi, b.pi) and np.array_equal(a.wealth, b.wealth)


def test_oracle_policy_matches_schedule(any_cfg):
    m = simulate(any_cfg, SPLIT, 50)
    o = FullInfoOracle(any_cfg)
    pi = run_oracle(m, o).pi
    expected = np.vectorize(o.policy)(m.schedule.mu, m.schedule.sigma)
    np.testing.assert_array_equal(pi, expected)
    assert np.all((pi >= any_cfg.portfolio.pi_min) & (pi <= any_cfg.portfolio.pi_max))


def test_merton_reference_is_logged_but_close(any_cfg):
    m = simulate(any_cfg, SPLIT, 20)
    gap = run_oracle(m, MertonReference(any_cfg)).pi - run_oracle(m, FullInfoOracle(any_cfg)).pi
    assert np.max(np.abs(gap)) < 1e-4
