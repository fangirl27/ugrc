"""Phase 0 checkpoint: the oracle beats every fixed allocation, and simulated
growth matches theory.

Two independent routes:
  exact - per-path expected terminal log wealth, summed one-step expectations
          (no Monte Carlo noise; valid because both policies are deterministic
          functions of the parameter schedule);
  MC    - paired comparison of realised terminal log wealth on identical paths.
"""

import numpy as np
import pytest

from bench.env import simulate
from bench.oracle import FullInfoOracle, continuous_growth, expected_log_growth, expected_terminal_log_wealth
from bench.portfolio import FixedMix, run_agent, run_oracle
from conftest import N_MC, SPLIT, cfg_of

FIXED_GRID = np.round(np.linspace(0.0, 1.5, 31), 3)
DOMINANCE_CONFIGS = ["e0_base", "e1_drift", "e1_vol", "e1_drift_random"]


def _setup(name, n):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, n)
    return cfg, m, run_oracle(m, FullInfoOracle(cfg))


@pytest.mark.parametrize("name", DOMINANCE_CONFIGS)
def test_exact_oracle_dominance(name):
    cfg, m, o = _setup(name, 60)
    s = m.schedule
    e_or = expected_terminal_log_wealth(o.pi, s.mu, s.sigma, s.log_jump, cfg)
    for pi in FIXED_GRID:
        e_fx = expected_terminal_log_wealth(np.full_like(o.pi, pi), s.mu, s.sigma, s.log_jump, cfg)
        assert np.all(e_or >= e_fx - 1e-14), f"fixed {pi} beats oracle on some path"


@pytest.mark.slow
@pytest.mark.parametrize("name", DOMINANCE_CONFIGS)
def test_paired_mc_oracle_dominance_and_agreement_with_exact(name):
    cfg, m, o = _setup(name, N_MC)
    s = m.schedule
    e_or = expected_terminal_log_wealth(o.pi, s.mu, s.sigma, s.log_jump, cfg)
    for pi in FIXED_GRID[::3]:
        f = run_agent(m, FixedMix(pi))
        diff = o.terminal_utility - f.terminal_utility
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        assert diff.mean() >= -3.5 * se, f"fixed {pi}: mean diff {diff.mean():.3g}, se {se:.3g}"
        e_fx = expected_terminal_log_wealth(f.pi, s.mu, s.sigma, s.log_jump, cfg)
        exact = (e_or - e_fx).mean()
        assert abs(diff.mean() - exact) < 4 * se + 1e-12, f"MC {diff.mean():.4g} vs exact {exact:.4g}"


def test_jump_shock_breaks_dominance_as_expected():
    """The oracle does not anticipate jumps (D-004), so a fixed mix that happens
    to hold less stock through the jump can beat it. Dominance must still hold on
    every step except the jump step."""
    cfg, m, o = _setup("e1_jump", 50)
    s = m.schedule
    no_jump = np.zeros_like(s.log_jump)
    e_or = expected_terminal_log_wealth(o.pi, s.mu, s.sigma, no_jump, cfg)
    for pi in FIXED_GRID:
        e_fx = expected_terminal_log_wealth(np.full_like(o.pi, pi), s.mu, s.sigma, no_jump, cfg)
        assert np.all(e_or >= e_fx - 1e-14)
    with_jump = expected_terminal_log_wealth(o.pi, s.mu, s.sigma, s.log_jump, cfg)
    cash = expected_terminal_log_wealth(np.zeros_like(o.pi), s.mu, s.sigma, s.log_jump, cfg)
    assert np.all(cash > with_jump), "documented: all-cash beats the non-anticipating oracle here"
    assert np.array_equal(o.pi, run_oracle(simulate(cfg_of("e0_base"), SPLIT, 50), FullInfoOracle(cfg)).pi)


GROWTH_CASES = [(0.08, 0.20, 1.25), (0.08, 0.20, 0.5), (0.08, 0.20, 1.5), (0.12, 0.30, 1.0), (-0.05, 0.25, 0.8),
                (0.05, 0.10, 1.5)]


@pytest.mark.slow
@pytest.mark.parametrize("mu, sigma, pi", GROWTH_CASES)
def test_simulated_log_growth_matches_theory(e0, mu, sigma, pi):
    cfg = e0.replace_market(mu=mu, sigma=sigma)
    m = simulate(cfg, SPLIT, N_MC)
    g_sim = run_agent(m, FixedMix(pi)).step_log_growth.ravel()  # i.i.d. across paths and steps under E0
    se = g_sim.std(ddof=1) / np.sqrt(g_sim.size)
    dt, r = cfg.market.dt, cfg.market.r

    g_exact = float(expected_log_growth(pi, mu, sigma, r, dt))
    assert abs(g_sim.mean() - g_exact) < 4 * se, (g_sim.mean(), g_exact, se)

    cont = float(continuous_growth(pi, mu, sigma, r))
    gap = g_exact / dt - cont
    assert abs(g_sim.mean() / dt - cont) < 4 * se / dt + abs(gap)


def test_terminal_log_wealth_matches_exact_expectation_e0(e0):
    m = simulate(e0, SPLIT, N_MC)
    for pi in (0.5, 1.25):
        u = run_agent(m, FixedMix(pi)).terminal_utility
        exact = e0.market.n_steps * float(expected_log_growth(pi, e0.market.mu, e0.market.sigma, e0.market.r,
                                                                e0.market.dt))
        assert abs(u.mean() - exact) < 4 * u.std(ddof=1) / np.sqrt(len(u))
