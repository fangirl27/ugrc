"""Ramp shocks and the precursor scenario family (D-032, D-033)."""

import numpy as np
import pytest
import yaml

from bench.config import from_dict
from bench.env import simulate
from bench.metrics.evaluate import shock_times
from bench.metrics.regret import expected_step_regret
from bench.oracle import FullInfoOracle, discrete_optimum
from bench.portfolio import FixedMix, run_agent, run_oracle
from conftest import CONFIG_DIR, SPLIT, cfg_of

# short hashes of every Phase 0-2 config, as recorded in the Phase 2 run directories
PHASE2_HASHES = {"e0_base": "2c279dc2a7", "e1_drift": "61ffb5bbac", "e1_vol": "0a92dba1df", "e1_jump": "7c03e27209",
                 "e1_crash": "97f87962ab", "e1_drift_random": "3226aa501b", "e2a_regime": "4ef3c8b44b",
                 "e2b_regime": "7f3ae0c31d"}


@pytest.mark.parametrize("name", list(PHASE2_HASHES))
def test_ramp_support_leaves_every_earlier_config_hash_unchanged(name):
    assert cfg_of(name).short_hash == PHASE2_HASHES[name]


def test_drift_ramp_schedule_matches_formula():
    c = cfg_of("e1p_drift")
    s = simulate(c, SPLIT, 4).schedule
    k = np.arange(c.market.n_steps)
    want = np.full(k.shape, 0.08)
    ramp = (k >= 252) & (k < 315)
    want[ramp] = 0.08 + (-0.40 - 0.08) * (k[ramp] - 252 + 1) / 63
    want[k >= 315] = 0.08                                   # drift shock back to base at the crash
    np.testing.assert_allclose(s.mu, np.broadcast_to(want, s.mu.shape), rtol=0, atol=1e-15)
    assert s.mu[0, 314] == pytest.approx(-0.40, abs=1e-15)  # last ramp step reaches the end value
    assert np.all(s.sigma[:, :315] == 0.20) and np.all(s.sigma[:, 315:] == 0.40)


def test_vol_ramp_schedule_matches_formula_and_holds():
    c = cfg_of("e1p_vol")
    s = simulate(c, SPLIT, 3).schedule
    k = np.arange(c.market.n_steps)
    want = np.where(k < 252, 0.20, np.where(k < 315, 0.20 + 0.10 * (k - 251) / 63, 0.40))
    np.testing.assert_allclose(s.sigma, np.broadcast_to(want, s.sigma.shape), rtol=0, atol=1e-15)
    assert np.all(s.mu == 0.08)


def test_ramp_that_is_not_overridden_holds_its_end_value():
    raw = yaml.safe_load((CONFIG_DIR / "_base.yaml").read_text())
    raw |= {"name": "x", "environment": "E1",
            "shocks": [{"type": "drift_ramp", "value": 0.0, "tau": 100, "length": 10}]}
    s = simulate(from_dict(raw), SPLIT, 2).schedule
    assert np.all(s.mu[:, :100] == 0.08) and np.all(s.mu[:, 109:] == 0.0)
    np.testing.assert_allclose(s.mu[0, 100:109], 0.08 * (1 - np.arange(1, 10) / 10), atol=1e-15)


def _raw(shocks):
    raw = yaml.safe_load((CONFIG_DIR / "_base.yaml").read_text())
    return raw | {"name": "x", "environment": "E1", "shocks": shocks}


@pytest.mark.parametrize("shocks, msg", [
    ([{"type": "drift_ramp", "value": 0.0, "tau_range": [10, 20], "length": 5}], "fixed tau"),
    ([{"type": "drift_ramp", "value": 0.0, "tau": 10}], "take a length"),
    ([{"type": "drift", "value": 0.0, "tau": 10, "length": 5}], "take a length"),
    ([{"type": "vol_ramp", "value": 0.3, "tau": 500, "length": 10}], "end within"),
    ([{"type": "vol_ramp", "value": -0.3, "tau": 10, "length": 10}], "positive"),
    ([{"type": "drift", "value": 0.0, "tau": 10}, {"type": "drift_ramp", "value": 0.0, "tau": 50, "length": 5}],
     "base value"),
    ([{"type": "vol_ramp", "value": 0.3, "tau": 10, "length": 5}, {"type": "vol_ramp", "value": 0.4, "tau": 10,
                                                                     "length": 5}], "base value"),
])
def test_invalid_ramps_are_rejected(shocks, msg):
    with pytest.raises(ValueError, match=msg):
        from_dict(_raw(shocks))


def test_precursor_family_shares_draws_and_differs_only_in_the_lead_in():
    ms = {n: simulate(cfg_of(n), SPLIT, 50) for n in ("e1p_ctrl", "e1p_drift", "e1p_vol")}
    z = ms["e1p_ctrl"].z
    for n, m in ms.items():
        np.testing.assert_array_equal(m.z, z)                      # same Brownian draws per path
        np.testing.assert_array_equal(shock_times(m), np.full(50, 315))  # crash = shock index 0
        np.testing.assert_array_equal(m.prices[:, :253], ms["e1p_ctrl"].prices[:, :253])  # identical up to 252
        for a in ("mu", "sigma", "log_jump"):                      # identical from the crash on
            np.testing.assert_array_equal(getattr(m.schedule, a)[:, 315:], getattr(ms["e1p_ctrl"].schedule, a)[:, 315:])
    # the post-crash prices differ only by the lead-in's effect on the level
    for n in ("e1p_drift", "e1p_vol"):
        d = np.diff(np.log(ms[n].prices[:, 316:]), axis=1) - np.diff(np.log(ms["e1p_ctrl"].prices[:, 316:]), axis=1)
        np.testing.assert_allclose(d, 0, atol=1e-12)


@pytest.mark.parametrize("name", ["e1p_drift", "e1p_vol"])
def test_full_oracle_tracks_the_ramp_step_by_step(name):
    c = cfg_of(name)
    m = simulate(c, SPLIT, 3)
    pi = run_oracle(m, FullInfoOracle(c)).pi
    for t in (251, 252, 280, 314, 315):
        want = discrete_optimum(m.schedule.mu[0, t], m.schedule.sigma[0, t], c.market.r, c.market.dt,
                                c.portfolio.pi_min, c.portfolio.pi_max)
        assert pi[0, t] == pytest.approx(want, abs=1e-12)
    if name == "e1p_drift":
        assert pi[0, 314] == 0.0 and pi[0, 251] > 1.2              # gets out during the slide


@pytest.mark.parametrize("name", ["e1p_drift", "e1p_vol"])
def test_full_oracle_dominates_fixed_mixes_on_every_non_jump_step(name):
    c = cfg_of(name)
    m = simulate(c, SPLIT, 20)
    o = run_oracle(m, FullInfoOracle(c)).pi
    pis = np.stack([run_agent(m, FixedMix(x)).pi for x in (0.0, 0.5, 1.0, 1.5)], axis=2)
    s = m.schedule
    reg = expected_step_regret(pis, o, s.mu, s.sigma, s.log_jump, c.market.r, c.market.dt, c.oracle.gh_nodes)
    nonjump = s.log_jump == 0
    assert np.all(reg[nonjump] >= -1e-13)
