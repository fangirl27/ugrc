"""Phase 2 agents: known answers, information boundary, call-pattern invariance, and
the agent / tuning protocol config."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bench.agents import (
    FAMILIES, FilterAgent, FixedMix, OnlineHMMAgent, RollingMerton, grid, load_agents_config, make_agent,
    rolling_estimates, warmup_of,
)
from bench.agents.config import from_dict as agents_from_dict
from bench.env import simulate
from bench.experiment import burn_in, select, tuning_runs
from bench.metrics.policy import policy_error
from bench.oracle import FullInfoOracle, discrete_optimum
from bench.portfolio import run_agent, run_oracle
from bench.views import MarketView
from conftest import SPLIT, cfg_of

ACFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "agents.yaml"


@pytest.fixture(scope="module")
def acfg():
    return load_agents_config(ACFG_PATH)


def small_hmm(warmup=21, refit=21):
    return OnlineHMMAgent(warmup, refit, 0.5, n_iter=8, init_switch=0.02, kappa=1.0, var_floor_frac=0.1)


# ------------------------------------------------------------------ known answers
def test_fixed_mix_at_the_optimum_has_zero_error_in_e0(e0):
    m = simulate(e0, SPLIT, 20)
    o = run_oracle(m, FullInfoOracle(e0))
    f = run_agent(m, FixedMix(o.pi[0, 0]))
    assert np.all(policy_error(f.pi, o.pi) == 0.0)


def test_rolling_estimates_on_a_hand_built_series():
    dt = 1 / 252
    r = np.array([[0.01, -0.01, 0.02, 0.0], [0.003, 0.003, 0.003, 0.004]])
    mu, sg = rolling_estimates(r, dt)
    rbar = r.mean(axis=1)
    s2 = np.array([np.sum((x - x.mean()) ** 2) / 3 for x in r])          # ddof = 1 by hand
    np.testing.assert_allclose(sg, np.sqrt(s2 / dt), rtol=1e-14)
    np.testing.assert_allclose(mu, rbar / dt + 0.5 * s2 / dt, rtol=1e-14)
    assert mu[0] == pytest.approx(0.005 * 252 + 0.5 * (0.0005 / 3) * 252)


def _market_from_returns(cfg, lr):
    """A MarketPaths whose prices follow the given log returns (P, T)."""
    m = simulate(cfg, SPLIT, lr.shape[0])
    prices = cfg.market.s0 * np.exp(np.concatenate([np.zeros((lr.shape[0], 1)), np.cumsum(lr, axis=1)], axis=1))
    prices.setflags(write=False)
    return replace(m, prices=prices, log_ret=lr)


def test_rolling_merton_uses_exactly_the_last_w_returns_and_the_oracle_objective(e0):
    rng = np.random.default_rng(4)
    T, W, t = e0.market.n_steps, 42, 300
    lr = rng.normal(0.0003, 0.0126, (3, T))
    m = _market_from_returns(e0, lr)
    a = RollingMerton(W, 0.5)
    got = a.decide(MarketView(m, t))
    for i in range(3):
        mu, sg = rolling_estimates(lr[i:i + 1, t - W: t], e0.market.dt)
        assert got[i] == pytest.approx(discrete_optimum(mu[0], sg[0], e0.market.r, e0.market.dt, 0.0, 1.5), abs=1e-10)
    lr2 = lr.copy()
    lr2[:, : t - W] += 0.05                                              # data outside the window
    lr2[:, t:] -= 0.05                                                   # and data in the future
    assert np.array_equal(RollingMerton(W, 0.5).decide(MarketView(_market_from_returns(e0, lr2), t)), got)


def test_warm_up_allocation_until_w_returns_exist(e0):
    m = simulate(e0, SPLIT, 10)
    for agent in (RollingMerton(63, 0.5), small_hmm(warmup=63)):
        ro = run_agent(m, agent)
        assert np.all(ro.pi[:, :63] == 0.5)
        assert not np.all(ro.pi[:, 63] == 0.5)


@pytest.mark.slow
def test_rolling_merton_error_shrinks_toward_the_oracle_as_w_grows(e0):
    """Monthly steps, so that windows of many years fit in one run and drift becomes
    learnable. pi_max = 1 keeps every plug-in estimate inside the quadrature domain."""
    cfg = e0.replace_market(mu=0.075, sigma=0.3, steps_per_year=12, n_steps=1500)
    cfg = replace(cfg, portfolio=replace(cfg.portfolio, pi_max=1.0))
    m = simulate(cfg, SPLIT, 300)
    o = run_oracle(m, FullInfoOracle(cfg))
    errs = []
    for W in (12, 120, 1200):
        e = policy_error(run_agent(m, RollingMerton(W, 0.5)).pi, o.pi)[:, 1200:].mean(axis=1)
        errs.append(e)
    errs = np.array(errs)
    for a, b in ((0, 1), (1, 2)):
        d = errs[a] - errs[b]                                              # paired across paths
        assert d.mean() > 4 * d.std(ddof=1) / np.sqrt(d.size), (a, b, errs.mean(axis=1))
    assert errs[2].mean() < 0.3


# ------------------------------------------------------------------ information boundary
def _agents_for(cfg):
    out = [FixedMix(0.7), RollingMerton(21, 0.5), small_hmm()]
    if cfg.regime is not None:
        out.append(FilterAgent.from_config(cfg))
    return out


@pytest.mark.parametrize("name", ["e1_crash", "e2b_regime"])
@pytest.mark.parametrize("t", [25, 251])
def test_no_agent_uses_prices_after_t(name, t):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, 12)
    p2 = np.array(m.prices)
    p2[:, t + 1:] *= np.exp(np.random.default_rng(t).normal(0, 0.1, p2[:, t + 1:].shape))
    p2.setflags(write=False)
    m2 = replace(m, prices=p2)
    for make in _agents_for(cfg):
        a = run_agent(m, make).pi_raw
        b = run_agent(m2, make).pi_raw                                    # run_agent resets stateful agents
        assert np.array_equal(a[:, : t + 1], b[:, : t + 1]), make.name
        if not isinstance(make, FixedMix):
            assert not np.array_equal(a[:, t + 1:], b[:, t + 1:]), make.name


def test_agents_cannot_see_the_regime_path():
    """Same prices, a different hidden regime and parameter schedule: identical decisions."""
    cfg = cfg_of("e2a_regime")
    m = simulate(cfg, SPLIT, 10)
    s = m.schedule
    m2 = replace(m, schedule=replace(s, regime=(1 - s.regime).astype(np.int8), mu=np.zeros_like(s.mu),
                                     sigma=np.full_like(s.sigma, 0.5), tau=np.full_like(s.tau, 7)))
    for agent in _agents_for(cfg):
        assert np.array_equal(run_agent(m, agent).pi_raw, run_agent(m2, agent).pi_raw), agent.name
    for agent in _agents_for(cfg):
        assert not any(isinstance(v, np.ndarray) and v.shape == s.regime.shape for v in vars(agent).values())


@pytest.mark.parametrize("t", [0, 21, 40, 300, 503])
def test_decisions_do_not_depend_on_the_call_pattern(t):
    """A fresh agent handed a standalone view at t rebuilds its state from the prices in
    the view and decides exactly as it did inside the rollout."""
    cfg = cfg_of("e2b_regime")
    m = simulate(cfg, SPLIT, 6)
    for make in (lambda: RollingMerton(21, 0.5), small_hmm, lambda: FilterAgent.from_config(cfg)):
        ro = run_agent(m, make())
        fresh = make()
        assert np.array_equal(fresh.decide(MarketView(m, t)), ro.pi_raw[:, t]), (fresh.name, t)


def test_online_hmm_refits_on_schedule_and_keeps_valid_parameters():
    cfg = cfg_of("e2b_regime")
    m = simulate(cfg, SPLIT, 8)
    a = small_hmm(warmup=42, refit=63)
    run_agent(m, a)
    assert [t for t, _ in a.fits] == list(range(42, 504, 63))
    for _, f in a.fits:
        np.testing.assert_allclose(f.A.sum(axis=2), 1.0, atol=1e-14)
        assert np.all(f.A > 0) and np.all(f.v > 0)
        np.testing.assert_allclose(f.predictive().sum(axis=1), 1.0, atol=1e-14)


def test_true_parameter_filter_agent_only_exists_in_e2():
    with pytest.raises(ValueError, match="E2"):
        FilterAgent.from_config(cfg_of("e1_drift"))


# ------------------------------------------------------------------ protocol config
def test_agents_config_is_frozen_and_budgets_are_equal(acfg):
    assert load_agents_config(ACFG_PATH).hash == acfg.hash
    sizes = {fam: len(grid(acfg, fam)) for fam in FAMILIES}
    assert set(sizes.values()) == {6}
    assert acfg.rolling_grid == acfg.hmm.grid == (21, 42, 63, 126, 189, 252)
    assert acfg.warmup_pi == 0.5 and acfg.hmm.refit_every == 21
    assert len(acfg.scenarios) == 8 and acfg.n_test == 2000
    raw = yaml.safe_load(ACFG_PATH.read_text())
    raw["fixed_mix"]["grid"] = raw["fixed_mix"]["grid"][:-1]
    with pytest.raises(ValueError, match="same number"):
        agents_from_dict(raw)
    raw = yaml.safe_load(ACFG_PATH.read_text())
    raw["evaluation"]["burn_in"] = 100
    with pytest.raises(ValueError, match="burn_in"):
        agents_from_dict(raw)


def test_make_agent_and_warmups(acfg):
    cfg = cfg_of("e0_base")
    assert make_agent(acfg, "fixed_mix", 0.5, cfg).name == "fixed_0.500"
    assert make_agent(acfg, "rolling_merton", 63, cfg).name == "rolling_merton_63"
    h = make_agent(acfg, "hmm_online", 126, cfg)
    assert h.name == "hmm_online_126" and h.refit_every == 21 and h.n_iter == 20 and h.kappa == 1.0
    assert warmup_of("fixed_mix", 1.25) == 0 and warmup_of("hmm_online", 126) == 126
    assert burn_in({"fixed_mix": 1.0, "rolling_merton": 63, "hmm_online": 189}) == 189


def test_selection_rule_and_test_seed_guard(acfg):
    scores = pd.DataFrame({"split": "train", "family": ["fixed_mix"] * 3 + ["rolling_merton"] * 2 + ["hmm_online"],
                           "value": [0.5, 1.0, 1.5, 63, 21, 42], "agent": list("abcdef"),
                           "score": [0.1, 0.3, 0.3, 0.2, 0.2, 0.0]})
    assert select(scores) == {"fixed_mix": 1.0, "rolling_merton": 21.0, "hmm_online": 42.0}   # ties -> smaller
    with pytest.raises(ValueError, match="never tune on test"):
        tuning_runs(acfg, cfg_of("e0_base"), "test", 2)
