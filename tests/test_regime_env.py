"""E2 hidden-regime simulator: transition law, sojourn times, within-regime return
moments, reproducibility, and config validation."""

import numpy as np
import pytest
import yaml
from scipy import stats

from bench.config import from_dict
from bench.env import first_switch, sample_regimes, simulate
from bench.io import load_run, write_run
from bench.oracle import FullInfoOracle
from bench.portfolio import run_oracle
from bench.views import MarketView
from conftest import CONFIG_DIR, E2_CONFIGS, N_MC, SPLIT, cfg_of


@pytest.fixture(scope="module", params=E2_CONFIGS)
def e2(request):
    cfg = cfg_of(request.param)
    return cfg, simulate(cfg, SPLIT, N_MC)


def test_regime_configs_and_phase0_hashes():
    a, b = cfg_of("e2a_regime"), cfg_of("e2b_regime")
    assert a.regime.mu == (0.08, 0.0) and a.regime.sigma == (0.20, 0.20)
    assert b.regime.mu == (0.08, -0.10) and b.regime.sigma == (0.15, 0.30)
    for c in (a, b):
        assert c.regime.expected_duration == (252.0, 63.0) and c.regime.p0 == (1.0, 0.0)
        np.testing.assert_allclose(c.regime.transition, [[251 / 252, 1 / 252], [1 / 63, 62 / 63]])
        assert "regime" in c.to_dict() and c.hash != cfg_of("e0_base").hash
    assert "regime" not in cfg_of("e0_base").to_dict()


def test_starts_in_bull_and_parameters_follow_the_regime(e2):
    cfg, m = e2
    s = m.schedule.regime
    assert s.dtype == np.int8 and set(np.unique(s)) <= {0, 1}
    assert np.all(s[:, 0] == 0)
    np.testing.assert_array_equal(m.schedule.mu, np.asarray(cfg.regime.mu)[s])
    np.testing.assert_array_equal(m.schedule.sigma, np.asarray(cfg.regime.sigma)[s])
    assert np.all(m.schedule.log_jump == 0)


def test_transition_frequencies_match_P(e2):
    cfg, m = e2
    s = m.schedule.regime
    prev, nxt = s[:, :-1].ravel(), s[:, 1:].ravel()
    P = cfg.regime.transition
    for i in (0, 1):
        n_i = int((prev == i).sum())
        k = int(((prev == i) & (nxt != i)).sum())
        p = P[i, 1 - i]
        assert abs(k / n_i - p) < 4 * np.sqrt(p * (1 - p) / n_i), (i, k / n_i, p)


def test_sojourn_times_are_geometric(e2):
    """Geometric sojourns <=> constant hazard: the chance of leaving state i next step
    does not depend on how long the chain has already been in i. Checked by age bin,
    which is unbiased under the censoring at both ends of the run."""
    cfg, m = e2
    s = m.schedule.regime.astype(int)
    P, T = s.shape
    age = np.zeros((P, T), int)                  # steps already spent in the current state
    for t in range(1, T):
        age[:, t] = np.where(s[:, t] == s[:, t - 1], age[:, t - 1] + 1, 0)
    leave = s[:, 1:] != s[:, :-1]
    a = age[:, :-1]
    for i in (0, 1):
        p = cfg.regime.switch_prob[i]
        in_i = s[:, :-1] == i
        for lo, hi in ((0, 10), (10, 40), (40, 120), (120, 10_000)):
            sel = in_i & (a >= lo) & (a < hi)
            n = int(sel.sum())
            if n < 2000:
                continue
            k = int(leave[sel].sum())
            assert abs(k / n - p) < 4 * np.sqrt(p * (1 - p) / n), (i, lo, hi, k / n, p, n)


def test_within_regime_return_moments(e2):
    cfg, m = e2
    dt = cfg.market.dt
    s = m.schedule.regime
    for i in (0, 1):
        x = m.log_ret[s == i]
        mean = (cfg.regime.mu[i] - 0.5 * cfg.regime.sigma[i] ** 2) * dt
        var = cfg.regime.sigma[i] ** 2 * dt
        assert abs(x.mean() - mean) < 4 * np.sqrt(var / x.size)
        assert abs(x.var() / var - 1) < 4 * np.sqrt(2 / x.size)
        z = (x - mean) / np.sqrt(var)
        assert stats.kstest(z[:100_000], "norm").pvalue > 1e-3


def test_e2_uses_the_same_diffusion_draws_as_e0(e2):
    cfg, m = e2
    m0 = simulate(cfg_of("e0_base"), SPLIT, 50)
    np.testing.assert_array_equal(m.z[:50], m0.z)


def test_same_seed_is_bit_identical_and_paths_independent_of_batch(e2):
    cfg, m = e2
    sub = simulate(cfg, SPLIT, paths=np.array([3, 1500, 77]))
    np.testing.assert_array_equal(sub.schedule.regime, m.schedule.regime[[3, 1500, 77]])
    np.testing.assert_array_equal(sub.prices, m.prices[[3, 1500, 77]])
    a = cfg_of("e2a_regime")
    b = cfg_of("e2b_regime")
    np.testing.assert_array_equal(sample_regimes(a, SPLIT, np.arange(40)), sample_regimes(b, SPLIT, np.arange(40)))
    assert not np.array_equal(sample_regimes(a, "train", np.arange(40)), sample_regimes(a, "test", np.arange(40)))


def test_first_switch_is_the_shock_time(e2):
    cfg, m = e2
    s = m.schedule.regime
    tau = m.schedule.tau[:, 0]
    assert m.schedule.tau.shape == (N_MC, 1)
    for i in range(200):
        if tau[i] == -1:
            assert np.all(s[i] == s[i, 0])
        else:
            assert tau[i] >= 1 and np.all(s[i, : tau[i]] == s[i, 0]) and s[i, tau[i]] != s[i, 0]
    np.testing.assert_array_equal(first_switch(np.array([[0, 0, 1, 0], [1, 1, 1, 1], [0, 1, 1, 1]])), [2, -1, 1])
    # P(no switch in T - 1 steps) = (1 - 1/252)^503
    p_none = (1 - 1 / 252) ** 503
    share = (tau == -1).mean()
    assert abs(share - p_none) < 4 * np.sqrt(p_none * (1 - p_none) / N_MC)


def test_regime_is_not_reachable_from_market_view(e2):
    cfg, m = e2
    v = MarketView(m, 300)
    assert not any(hasattr(v, f) for f in ("regime", "schedule", "mu", "sigma", "tau", "cfg", "market"))


def test_full_info_oracle_switches_with_the_regime(e2):
    cfg, m = e2
    sub = simulate(cfg, SPLIT, 30)
    o = FullInfoOracle(cfg)
    pi = run_oracle(sub, o).pi
    for i in (0, 1):
        expected = o.policy(cfg.regime.mu[i], cfg.regime.sigma[i])
        assert np.all(pi[sub.schedule.regime == i] == expected)


def test_run_logging_keeps_the_regime(tmp_path):
    cfg = cfg_of("e2b_regime")
    m = simulate(cfg, SPLIT, 3)
    d = load_run(write_run(m, [run_oracle(m, FullInfoOracle(cfg))], root=tmp_path))
    reg = d["market"].pivot(index="path", columns="t", values="regime").to_numpy()[:, :-1]
    np.testing.assert_array_equal(reg, m.schedule.regime)
    assert (d["shocks"].type == "regime_switch").all()
    np.testing.assert_array_equal(d["shocks"].tau.to_numpy(), m.schedule.tau[:, 0])
    assert d["meta"]["config"]["regime"]["mu"] == [0.08, -0.1]


def _raw(**regime):
    raw = yaml.safe_load((CONFIG_DIR / "_base.yaml").read_text())
    base = {"mu": [0.08, 0.0], "sigma": [0.2, 0.2], "expected_duration": [252, 63], "p0": [1.0, 0.0]}
    raw |= {"name": "x", "environment": "E2", "regime": base | regime}
    return raw


@pytest.mark.parametrize("change, msg", [
    ({"sigma": [0.2, -0.1]}, "sigmas must be positive"),
    ({"expected_duration": [252, 1]}, "exceed one step"),
    ({"p0": [0.5, 0.6]}, "probability vector"),
    ({"mu": [0.0, 0.08]}, "bull state"),
    ({"mu": [0.09, 0.0]}, "starting state"),
    ({"mu": [0.08]}, "two numbers"),
    ({"extra": 1}, "unknown regime keys"),
])
def test_invalid_regimes_rejected(change, msg):
    with pytest.raises(ValueError, match=msg):
        from_dict(_raw(**change))


def test_regime_and_environment_must_agree():
    raw = _raw()
    from_dict(raw)
    with pytest.raises(ValueError, match="E2 and E3 need a regime"):
        from_dict(raw | {"environment": "E1"})
    with pytest.raises(ValueError, match="no scheduled shocks"):
        from_dict(raw | {"shocks": [{"type": "drift", "value": 0.0, "tau": 10}]})
    no_regime = dict(raw)
    del no_regime["regime"]
    with pytest.raises(ValueError, match="E2 and E3 need a regime"):
        from_dict(no_regime)
    with pytest.raises(ValueError, match="E0/E1"):
        cfg_of("e2a_regime").with_shocks([])
