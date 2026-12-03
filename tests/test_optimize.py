"""Vectorised mixture optimiser: agrees with the scalar oracle solver, with a brute
grid search, and with the boundary rules."""

import numpy as np
import pytest

from bench.optimize import mixture_log_growth, mixture_merton, mixture_optimum
from bench.oracle import discrete_optimum, expected_log_growth

R, DT = 0.03, 1 / 252


def test_single_state_matches_the_full_information_solver():
    mus = np.linspace(-0.3, 0.4, 15)
    sigmas = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
    M, S = np.meshgrid(mus, sigmas, indexing="ij")
    vec = mixture_optimum(np.ones((M.size, 1)), M.reshape(-1, 1), S.reshape(-1, 1), R, DT, 0.0, 1.5)
    ref = np.array([discrete_optimum(m, s, R, DT, 0.0, 1.5) for m, s in zip(M.ravel(), S.ravel())])
    np.testing.assert_allclose(vec, ref, rtol=0, atol=1e-10)
    assert np.any(ref == 0.0) and np.any(ref == 1.5) and np.any((ref > 0) & (ref < 1.5))


def test_one_hot_mixture_equals_single_state():
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    got = mixture_optimum(q, np.array([0.08, 0.0]), np.array([0.2, 0.2]), R, DT, 0.0, 1.5)
    assert got[0] == pytest.approx(discrete_optimum(0.08, 0.2, R, DT, 0.0, 1.5), abs=1e-10)
    assert got[1] == 0.0


@pytest.mark.parametrize("mu, sigma", [((0.08, 0.0), (0.2, 0.2)), ((0.08, -0.10), (0.15, 0.30)),
                                       ((0.20, -0.05), (0.25, 0.10))])
def test_mixture_optimum_beats_a_fine_grid(mu, sigma):
    rng = np.random.default_rng(0)
    qb = np.concatenate([rng.random(40), [0.0, 1.0, 0.5]])
    q = np.stack([qb, 1 - qb], 1)
    pi = mixture_optimum(q, np.array(mu), np.array(sigma), R, DT, 0.0, 1.5)
    grid = np.linspace(0, 1.5, 3001)
    for i in range(q.shape[0]):
        G = mixture_log_growth(grid, np.repeat(q[i:i + 1], grid.size, 0), np.array(mu), np.array(sigma), R, DT)
        g_star = mixture_log_growth(pi[i:i + 1], q[i:i + 1], np.array(mu), np.array(sigma), R, DT)[0]
        assert g_star >= G.max() - 1e-16                          # never worse than any grid point
        assert abs(pi[i] - grid[G.argmax()]) <= 0.5 * (grid[1] - grid[0]) + 1e-9


def test_mixture_growth_is_the_weighted_average_of_state_growths():
    pi = np.array([0.0, 0.7, 1.5])
    q = np.array([[0.3, 0.7]] * 3)
    g = mixture_log_growth(pi, q, np.array([0.08, -0.1]), np.array([0.15, 0.3]), R, DT)
    ref = 0.3 * expected_log_growth(pi, 0.08, 0.15, R, DT) + 0.7 * expected_log_growth(pi, -0.1, 0.3, R, DT)
    np.testing.assert_allclose(g, ref, rtol=1e-14)


def test_optimum_is_monotone_in_the_bull_weight():
    qb = np.linspace(0, 1, 101)
    pi = mixture_optimum(np.stack([qb, 1 - qb], 1), np.array([0.08, -0.1]), np.array([0.15, 0.3]), R, DT, 0, 1.5)
    assert np.all(np.diff(pi) >= -1e-12)
    assert pi[0] == 0.0 and pi[-1] == 1.5


def test_per_cell_parameters_and_chunking():
    rng = np.random.default_rng(2)
    n = 50
    mu = rng.uniform(-0.2, 0.3, (n, 2))
    sg = rng.uniform(0.1, 0.4, (n, 2))
    qb = rng.random(n)
    q = np.stack([qb, 1 - qb], 1)
    a = mixture_optimum(q, mu, sg, R, DT, 0, 1.5)
    b = mixture_optimum(q, mu, sg, R, DT, 0, 1.5, chunk=7)
    np.testing.assert_array_equal(a, b)
    for i in range(0, n, 10):
        ref = mixture_optimum(q[i:i + 1], mu[i], sg[i], R, DT, 0, 1.5)
        assert a[i] == pytest.approx(ref[0], abs=1e-12)


def test_input_validation():
    with pytest.raises(ValueError, match="sum to one"):
        mixture_optimum(np.array([[0.6, 0.6]]), np.array([0.1, 0.0]), np.array([0.2, 0.2]), R, DT, 0, 1.5)
    with pytest.raises(ValueError, match="shared mu"):
        mixture_optimum(np.array([[0.5, 0.5]]), np.array([0.1]), np.array([0.2]), R, DT, 0, 1.5)


def test_mixture_merton_reference():
    q = np.array([[0.25, 0.75]])
    got = mixture_merton(q, np.array([0.08, 0.0]), np.array([0.2, 0.2]), R)
    assert got[0] == pytest.approx((0.25 * 0.08 - R) / 0.04)            # (E[mu] - r) / sigma^2
    got = mixture_merton(q, np.array([0.08, -0.1]), np.array([0.15, 0.3]), R, 0, 1.5)
    assert got[0] == pytest.approx(max(0.0, (0.25 * 0.05 + 0.75 * -0.13) / (0.25 * 0.0225 + 0.75 * 0.09)))


def test_huge_estimated_volatility_stays_inside_the_leverage_domain():
    """A plug-in estimate with sigma = 3 puts wealth <= 0 at some node for pi near 1.5;
    the optimiser must then search only allocations that keep wealth positive (D-027)."""
    from bench.optimize import _nodes
    mu, sg = np.array([[9.0], [0.5], [0.08]]), np.array([[3.0], [3.0], [0.2]])
    pi = mixture_optimum(np.ones((3, 1)), mu, sg, R, DT, 0.0, 1.5)
    a = np.expm1(R * DT)
    b_min = _nodes(mu, sg, DT, 64).min(axis=(1, 2))
    pi_dom = (1 + a) / (a - b_min)
    assert pi_dom[0] < 1.5 and pi_dom[2] > 1.5
    assert np.all(pi < np.minimum(pi_dom, 1.5) + 1e-15) and np.all(np.isfinite(pi))
    for i in range(3):
        top = min(1.5, pi_dom[i] * (1 - 1e-9))
        grid = np.linspace(0, top, 4001)
        G = mixture_log_growth(grid, np.ones((grid.size, 1)), mu[i], sg[i], R, DT)
        g_star = mixture_log_growth(pi[i:i + 1], np.ones((1, 1)), mu[i], sg[i], R, DT)[0]
        assert g_star >= G.max() - 1e-15
    assert pi[2] == pytest.approx(discrete_optimum(0.08, 0.2, R, DT, 0.0, 1.5), abs=1e-10)


def test_zero_weight_states_are_ignored():
    """A state with q = 0 may have nodes outside the domain; it must not matter."""
    q = np.array([[1.0, 0.0]])
    got = mixture_optimum(q, np.array([0.08, 0.5]), np.array([0.2, 50.0]), R, DT, 0.0, 1.5)
    assert got[0] == pytest.approx(discrete_optimum(0.08, 0.2, R, DT, 0.0, 1.5), abs=1e-10)
