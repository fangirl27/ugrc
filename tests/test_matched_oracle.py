"""Information-matched oracle: sees prices only, ignores the hidden state, reduces to
the full-information oracle when regimes coincide, never anticipates, and sits
between the full-information oracle and every price-only policy."""

from dataclasses import replace

import numpy as np
import pytest

from bench.agents import FilterAgent, RollingMerton
from bench.config import RegimeConfig
from bench.env import simulate
from bench.metrics.regret import expected_step_regret_mixture
from bench.oracle import FullInfoOracle, expected_terminal_log_wealth
from bench.oracle_matched import (
    FilteredMertonReference, InfoMatchedOracle, RegimeModel, run_matched_oracle, run_reference,
)
from bench.portfolio import FixedMix, run_agent, run_oracle
from conftest import E2_CONFIGS, N_MC, SPLIT, cfg_of

FIXED_GRID = np.round(np.linspace(0.0, 1.5, 16), 3)


@pytest.fixture(scope="module", params=E2_CONFIGS)
def setup(request):
    cfg = cfg_of(request.param)
    m = simulate(cfg, SPLIT, 300)
    return cfg, m, run_matched_oracle(m, InfoMatchedOracle(cfg))


def test_output_ignores_the_hidden_state_given_the_returns(setup):
    cfg, m, mr = setup
    s = m.schedule
    flipped = (1 - s.regime).astype(np.int8)
    m2 = replace(m, schedule=replace(s, regime=flipped, mu=np.full_like(s.mu, 0.5), sigma=np.full_like(s.sigma, 0.9)))
    np.testing.assert_array_equal(run_matched_oracle(m2, InfoMatchedOracle(cfg)).rollout.pi, mr.rollout.pi)


@pytest.mark.parametrize("t", [0, 1, 100, 300, 502])
def test_never_uses_prices_after_t(setup, t):
    cfg, m, mr = setup
    p2 = np.array(m.prices)
    p2[:, t + 1:] *= np.exp(np.random.default_rng(t).normal(0, 0.05, p2[:, t + 1:].shape))
    pi2 = run_matched_oracle(replace(m, prices=p2), InfoMatchedOracle(cfg)).rollout.pi
    assert np.array_equal(pi2[:, : t + 1], mr.rollout.pi[:, : t + 1])
    if t < 502:
        assert not np.array_equal(pi2[:, t + 1:], mr.rollout.pi[:, t + 1:])


def test_starts_at_the_bull_optimum_and_stays_in_bounds(setup):
    cfg, m, mr = setup
    o = FullInfoOracle(cfg)
    np.testing.assert_allclose(mr.rollout.pi[:, 0], o.policy(cfg.regime.mu[0], cfg.regime.sigma[0]), atol=1e-10)
    assert np.all((mr.rollout.pi >= 0) & (mr.rollout.pi <= 1.5))
    np.testing.assert_allclose(mr.q.sum(axis=2), 1.0, atol=1e-14)


def test_identical_regimes_reduce_to_the_full_information_oracle():
    cfg = cfg_of("e2a_regime")
    same = replace(cfg, regime=RegimeConfig(mu=(0.08, 0.08 - 1e-15), sigma=(0.2, 0.2),
                                            expected_duration=(252, 63), p0=(1.0, 0.0)))
    m = simulate(same, SPLIT, 50)
    mr = run_matched_oracle(m, InfoMatchedOracle(same))
    full = run_oracle(m, FullInfoOracle(same))
    np.testing.assert_allclose(mr.rollout.pi, full.pi, rtol=0, atol=1e-10)


def test_filtered_merton_reference_is_close_but_not_the_oracle(setup):
    cfg, m, mr = setup
    ref = run_reference(m, FilteredMertonReference(cfg), mr.q)
    gap = np.abs(ref.pi - mr.rollout.pi)
    assert gap.max() < 1e-3                                      # O(dt) gap, like merton_ref in D-001
    md = RegimeModel.from_config(cfg)
    if md.sigma[0] == md.sigma[1]:
        ebar = (mr.q * md.mu).sum(axis=2)
        np.testing.assert_allclose(ref.pi, np.clip((ebar - cfg.market.r) / md.sigma[0] ** 2, 0, 1.5), atol=1e-14)


# ------------------------------------------------------------------ dominance
def test_exact_dominance_chain_per_path(setup):
    """Full >= matched >= any price-only policy, each in exact expectation:
    full-info dominance holds step by step under the true regime (sum of g at theta_t),
    matched dominance holds step by step under the beliefs (mixture regret >= 0)."""
    cfg, m, mr = setup
    s = m.schedule
    full = run_oracle(m, FullInfoOracle(cfg))
    e_full = expected_terminal_log_wealth(full.pi, s.mu, s.sigma, s.log_jump, cfg)
    pols = {"matched": mr.rollout.pi, "rolling": run_agent(m, RollingMerton(63, 0.5)).pi}
    pols |= {f"fixed_{c}": np.full_like(full.pi, c) for c in FIXED_GRID}
    md = RegimeModel.from_config(cfg)
    for name, pi in pols.items():
        e_pi = expected_terminal_log_wealth(pi, s.mu, s.sigma, s.log_jump, cfg)
        assert np.all(e_full >= e_pi - 1e-14), name
        if name != "matched":
            reg = expected_step_regret_mixture(pi, mr.rollout.pi, mr.q, md.mu, md.sigma, cfg.market.r, cfg.market.dt)
            assert reg.min() >= -1e-15, name


@pytest.mark.slow
@pytest.mark.parametrize("name", E2_CONFIGS)
def test_paired_mc_dominance_chain(name):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, N_MC)
    full = run_oracle(m, FullInfoOracle(cfg)).terminal_utility
    matched = run_matched_oracle(m, InfoMatchedOracle(cfg)).rollout.terminal_utility
    d = full - matched
    assert d.mean() > 0 and d.mean() >= -3.5 * d.std(ddof=1) / np.sqrt(d.size)
    for pol in [FixedMix(c) for c in FIXED_GRID[::3]] + [RollingMerton(63, 0.5)]:
        u = run_agent(m, pol).terminal_utility
        d = matched - u
        assert d.mean() >= -3.5 * d.std(ddof=1) / np.sqrt(d.size), pol.name


@pytest.mark.slow
@pytest.mark.parametrize("name", E2_CONFIGS)
def test_mixture_regret_and_paired_regret_agree(name):
    """Both estimate E[log W_T(matched) - log W_T(agent)]: the per-path difference of the
    two estimators has mean zero."""
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, N_MC)
    mr = run_matched_oracle(m, InfoMatchedOracle(cfg))
    md = RegimeModel.from_config(cfg)
    for agent in (RollingMerton(42, 0.5), FixedMix(0.5)):
        ro = run_agent(m, agent)
        paired = mr.rollout.terminal_utility - ro.terminal_utility
        exact = expected_step_regret_mixture(ro.pi, mr.rollout.pi, mr.q, md.mu, md.sigma, cfg.market.r,
                                             cfg.market.dt)[:, :, 0].sum(axis=1)
        diff = paired - exact
        z = diff.mean() / (diff.std(ddof=1) / np.sqrt(diff.size))
        assert abs(z) < 4, (agent.name, z)
        assert exact.var() < paired.var()


def test_true_parameter_filter_agent_reproduces_the_matched_oracle(setup):
    """The Phase 2 correctness check, on dev paths here; the validation report repeats
    it on every test path."""
    cfg, m, mr = setup
    a = run_agent(m, FilterAgent.from_config(cfg))
    assert np.max(np.abs(a.pi - mr.rollout.pi)) < 1e-8
    assert np.max(np.abs(a.log_wealth - mr.rollout.log_wealth)) < 1e-8
