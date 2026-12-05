"""E3 (jumps inside hidden regimes) and E4 (stochastic volatility), D-089: configs, simulators, both oracles, score."""

from __future__ import annotations

import numpy as np
import pytest

from bench.agents import FilterAgent
from bench.config import from_dict, _read_yaml
from bench.env import simulate
from bench.env.hidden import diffusion_drift, sample_chain, vol_chain
from bench.hidden_model import HiddenModel, full_info_policy, run_full_info, run_matched, score
from bench.oracle import discrete_optimum, expected_log_growth, gh_rule
from bench.oracle_matched import RegimeModel
from bench.portfolio import run_agent
from bench.rng import SPLITS, TEST_SPLITS, Stream
from conftest import CONFIG_DIR, cfg_of

E3, E4 = "e3_regime_jump", "e4_stochvol"


def raw(name):
    return _read_yaml(CONFIG_DIR / f"{name}.yaml")


def short(name, n_steps=300):
    r = raw(name)
    r["market"]["n_steps"] = n_steps
    return from_dict(r)


# ---------------------------------------------------------------- configs and seeds
def test_configs_are_the_registered_ones():
    c3, c4 = cfg_of(E3), cfg_of(E4)
    assert (c3.environment, c4.environment) == ("E3", "E4")
    assert c3.regime == cfg_of("e2b_regime").regime
    assert c3.jumps.rate == (1.0, 6.0) and c3.jumps.mean == (-0.03, -0.03) and c3.jumps.sd == (0.02, 0.03)
    sv = c4.stochvol
    assert (sv.theta, sv.kappa, sv.xi, sv.n_states) == (0.04, 4.0, 0.4, 15) and c4.market.mu == 0.08
    assert c3.market.n_steps == c4.market.n_steps == 2016
    assert "jumps" in c3.to_dict() and "stochvol" in c4.to_dict()
    for name in ("e0_base", "e1_jump", "e2a_regime", "e2b_regime"):
        d = cfg_of(name).to_dict()
        assert "jumps" not in d and "stochvol" not in d          # old canonical JSON, so old hashes, unchanged


def test_old_hashes_are_unchanged():
    # recorded before D-089 (configs of Phases 0-2)
    assert cfg_of("e0_base").short_hash == "2c279dc2a7" and cfg_of("e2b_regime").short_hash == "7f3ae0c31d"


@pytest.mark.parametrize("change, msg", [
    (lambda r: r.pop("jumps"), "E3 needs a jumps"),
    (lambda r: r.update(environment="E2"), "only E3 may"),
    (lambda r: r["jumps"].update(rate=[1.0, 40.0]), "rate"),
    (lambda r: r["jumps"].update(sd=[0.0, 0.03]), "sds"),
])
def test_e3_validation(change, msg):
    r = raw(E3)
    change(r)
    with pytest.raises(ValueError, match=msg):
        from_dict(r)


@pytest.mark.parametrize("change, msg", [
    (lambda r: r["stochvol"].update(xi=1.0), "Feller"),
    (lambda r: r["market"].update(sigma=0.25), "sqrt"),
    (lambda r: r["stochvol"].update(n_states=2), "n_states"),
    (lambda r: r.update(regime=raw("e2b_regime")["regime"]), "only they may"),
    (lambda r: r.update(environment="E0"), "E4 needs"),
])
def test_e4_validation(change, msg):
    r = raw(E4)
    change(r)
    with pytest.raises(ValueError, match=msg):
        from_dict(r)


def test_test4_split_and_jump_stream_are_new():
    assert SPLITS["test4"] == 6 and "test4" in TEST_SPLITS
    assert int(Stream.JUMPS) == 64 and int(Stream.JUMPS) not in (0, 1, 2, 3)


# ---------------------------------------------------------------- E3 simulator
def test_e3_shares_z_and_regimes_with_e2b_and_adds_jumps():
    c3 = short(E3)
    r2 = raw("e2b_regime")
    r2["market"]["n_steps"] = 300
    m2, m3 = simulate(from_dict(r2), "dev", 40), simulate(c3, "dev", 40)
    np.testing.assert_array_equal(m3.z, m2.z)
    np.testing.assert_array_equal(m3.schedule.regime, m2.schedule.regime)
    s, dt = m3.schedule.regime, c3.market.dt
    np.testing.assert_allclose(m3.schedule.mu, diffusion_drift(c3)[s])
    expect = (m3.schedule.mu - 0.5 * m3.schedule.sigma**2) * dt + m3.schedule.sigma * np.sqrt(dt) * m3.z
    np.testing.assert_allclose(m3.log_ret, expect + m3.schedule.log_jump, atol=1e-15)


def test_e3_jump_frequency_and_size_follow_the_regime():
    c3 = cfg_of(E3)
    m = simulate(c3, "dev", 400)
    s, J, dt = m.schedule.regime, m.schedule.log_jump, c3.market.dt
    for i in (0, 1):
        n, k = (s == i).sum(), ((J != 0) & (s == i)).sum()
        p = c3.jumps.rate[i] * dt
        assert abs(k - n * p) < 4 * np.sqrt(n * p * (1 - p))
        x = J[(J != 0) & (s == i)]
        assert abs(x.mean() - c3.jumps.mean[i]) < 4 * c3.jumps.sd[i] / np.sqrt(len(x))


def test_e3_compensation_keeps_each_regimes_mean_return():
    c3 = cfg_of(E3)
    md, dt = HiddenModel.from_config(c3), c3.market.dt
    x, w = gh_rule(64)
    for i in (0, 1):
        g = sum(md.W[i, k] * (w * np.exp((md.mu[k] - md.sigma[k]**2 / 2) * dt + md.sigma[k] * np.sqrt(dt) * x)).sum()
                for k in range(4))
        assert g == pytest.approx(np.exp(c3.regime.mu[i] * dt), rel=1e-13)


# ---------------------------------------------------------------- E4 simulator
def test_vol_chain_is_cir_like():
    c4 = cfg_of(E4)
    v, P, p0 = vol_chain(c4)
    sv, dt = c4.stochvol, c4.market.dt
    K = sv.n_states
    np.testing.assert_allclose(P.sum(axis=1), 1, atol=1e-14)
    assert P.min() >= 0 and np.all(np.diff(v) > 0)
    np.testing.assert_allclose(p0, 1 / K)
    np.testing.assert_allclose(p0 @ P, p0, atol=1e-14)
    assert (p0 * v).sum() == pytest.approx(sv.theta, rel=1e-10)
    var = (p0 * (v - sv.theta) ** 2).sum()
    for lag in (1, 21, 63, 252):
        Pl = np.linalg.matrix_power(P, lag)
        acf = (p0[:, None] * Pl * np.outer(v - sv.theta, v - sv.theta)).sum() / var
        assert acf == pytest.approx(np.exp(-sv.kappa * lag * dt), abs=2e-3)


def test_sample_chain_follows_its_matrix():
    P = np.array([[0.9, 0.1, 0.0], [0.2, 0.5, 0.3], [0.0, 0.4, 0.6]])
    p0 = np.array([0.2, 0.3, 0.5])
    u = np.random.default_rng(1).random((2000, 200))
    s = sample_chain(u, P, p0)
    np.testing.assert_allclose(np.bincount(s[:, 0], minlength=3) / 2000, p0, atol=0.04)
    a, b = s[:, :-1].ravel(), s[:, 1:].ravel()
    emp = np.array([[((a == i) & (b == j)).sum() / (a == i).sum() for j in range(3)] for i in range(3)])
    np.testing.assert_allclose(emp, P, atol=0.01)
    assert not ((a == 0) & (b == 2)).any()


def test_e4_volatility_follows_the_state():
    c4 = short(E4)
    m = simulate(c4, "dev", 60)
    v, _, _ = vol_chain(c4)
    np.testing.assert_array_equal(m.schedule.sigma, np.sqrt(v)[m.schedule.regime])
    assert np.all(m.schedule.mu == 0.08) and np.all(m.schedule.log_jump == 0) and m.schedule.tau.shape == (60, 0)


# ---------------------------------------------------------------- model, oracles, score
def test_hidden_model_shapes_and_e3_regime_marginal():
    for name in (E3, E4, "e2b_regime"):
        md = HiddenModel.from_config(cfg_of(name))
        np.testing.assert_allclose(md.P.sum(axis=1), 1, atol=1e-14)
        np.testing.assert_allclose(md.W.sum(axis=1), 1, atol=1e-14)
        assert md.p0.sum() == pytest.approx(1)
    md, rm = HiddenModel.from_config(cfg_of(E3)), RegimeModel.from_config(cfg_of(E3))
    for i in (0, 1):                                   # summing over the jump flag gives back the regime chain
        for j in (0, 1):
            np.testing.assert_allclose(md.P[2 * i + j].reshape(2, 2).sum(axis=1), rm.P[i], atol=1e-15)
    md2 = HiddenModel.from_config(cfg_of("e2b_regime"))
    np.testing.assert_array_equal(md2.P, RegimeModel.from_config(cfg_of("e2b_regime")).P)


def test_full_info_policy_is_the_argmax_of_the_score():
    c4 = cfg_of(E4)
    md = HiddenModel.from_config(c4)
    pol = full_info_policy(md, c4)
    m, p = c4.market, c4.portfolio
    for k in range(len(pol)):
        assert pol[k] == pytest.approx(discrete_optimum(m.mu, md.sigma[k], m.r, m.dt, p.pi_min, p.pi_max, 64, 1e-12),
                                       abs=1e-9)
    c3 = cfg_of(E3)
    md3 = HiddenModel.from_config(c3)
    grid = np.linspace(c3.portfolio.pi_min, c3.portfolio.pi_max, 3001)
    for s, best in enumerate(full_info_policy(md3, c3)):
        g = score(grid[None], np.full((1, grid.size), s), md3, c3)[0]
        assert abs(grid[np.argmax(g)] - best) <= 1e-3


@pytest.mark.parametrize("name", [E3, E4])
def test_k1_full_info_beats_every_policy_on_every_step(name):
    cfg = short(name)
    md = HiddenModel.from_config(cfg)
    m = simulate(cfg, "dev", 20)
    st = m.schedule.regime
    full = score(run_full_info(m, md), st, md, cfg)
    rng = np.random.default_rng(0)
    for pi in (run_matched(m, md)[0], rng.uniform(0, 1.5, st.shape), np.full(st.shape, 1.0)):
        assert np.all(full - score(pi, st, md, cfg) >= -1e-15)


@pytest.mark.parametrize("name", [E3, E4])
def test_k2_hmm_true_reproduces_the_matched_oracle(name):
    cfg = short(name, 200)
    md = HiddenModel.from_config(cfg)
    m = simulate(cfg, "dev", 15)
    pm, q = run_matched(m, md)
    ph = run_agent(m, FilterAgent(md.regime_model(), cfg.oracle.gh_nodes, cfg.oracle.xtol)).pi
    assert np.abs(ph - pm).max() < 1e-8
    assert q.shape == (15, 200, len(md.mu)) and np.allclose(q.sum(axis=2), 1)


def test_matched_oracle_does_not_look_ahead():
    cfg = short(E3, 120)
    md = HiddenModel.from_config(cfg)
    m = simulate(cfg, "dev", 5)
    pm, _ = run_matched(m, md)
    t = 60
    lr = np.array(m.log_ret)
    lr[:, t:] = np.random.default_rng(3).normal(0, 0.05, lr[:, t:].shape)
    fake = type("M", (), {"cfg": cfg, "log_ret": lr})()
    pf, _ = run_matched(fake, md)
    np.testing.assert_array_equal(pf[:, : t + 1], pm[:, : t + 1])   # decision t uses returns before t only
    assert not np.array_equal(pf[:, t + 2:], pm[:, t + 2:])


def test_score_equals_the_single_state_growth_in_e4():
    c4 = short(E4)
    md = HiddenModel.from_config(c4)
    m = simulate(c4, "dev", 10)
    pi = np.random.default_rng(2).uniform(0, 1.5, m.log_ret.shape)
    g = expected_log_growth(pi, m.schedule.mu, m.schedule.sigma, c4.market.r, c4.market.dt, 0.0, 64)
    np.testing.assert_allclose(score(pi, m.schedule.regime, md, c4), g, rtol=1e-12, atol=1e-16)


def test_score_matches_realised_growth_in_e3_on_average():
    """Monte Carlo: the mean of realised one-step log growth equals the mean score, within sampling error."""
    c3 = short(E3, 1000)
    md = HiddenModel.from_config(c3)
    m = simulate(c3, "dev", 400)
    pi = np.where(m.schedule.regime == 0, 1.2, 0.4)
    a = np.expm1(c3.market.r * c3.market.dt)
    real = np.log1p(a + pi * (np.expm1(m.log_ret) - a))
    exp = score(pi, m.schedule.regime, md, c3)
    d = (real - exp).mean(axis=1)
    assert abs(d.mean()) < 4 * d.std() / np.sqrt(len(d))
