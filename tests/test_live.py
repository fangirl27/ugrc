"""O1 live simulator (D-091): with no live shock it equals the batch run; live shocks equal scheduled ones."""

from __future__ import annotations

import numpy as np
import pytest

from bench.diverse import ACFG, DCFG
from bench.env import simulate
from bench.hidden_model import HiddenModel, run_full_info, run_matched
from bench.live import LIVE, LiveMarket, load_market
from bench.oracle import FullInfoOracle
from bench.portfolio import run_agent, run_oracle
from bench.agents import make_agent
from bench.agents.diverse_config import make_diverse_agent

N = 260
MARKETS = ["e0_base", "e1_drift", "e1_jump", "e2b_regime", "e3_regime_jump", "e4_stochvol"]


def live(name, path=3, n=N, **kw):
    lm = LiveMarket(load_market(name, n), path, **kw)
    lm.run(n)
    return lm


@pytest.mark.parametrize("name", MARKETS)
def test_no_live_shock_equals_the_batch_run(name):
    lm = live(name)
    cfg = lm.cfg
    m = simulate(cfg, "dev", paths=np.array([3]))
    np.testing.assert_allclose(lm.log_returns(), m.log_ret[0], rtol=0, atol=1e-12)
    if cfg.environment in ("E0", "E1"):
        full = run_oracle(m, FullInfoOracle(cfg)).pi[0]
    else:
        md = HiddenModel.from_config(cfg)
        full = run_full_info(m, md)[0]
        np.testing.assert_allclose(lm.rec.pi["oracle_matched"], run_matched(m, md)[0][0], atol=1e-8)
    np.testing.assert_allclose(lm.rec.pi["oracle_full"], full, atol=1e-9)


@pytest.mark.parametrize("name", ["e1_drift", "e3_regime_jump"])
def test_agents_equal_their_batch_rollout(name):
    lm = live(name)
    m = simulate(lm.cfg, "dev", paths=np.array([3]))
    for fam, v in LIVE["agents"].items():
        a = make_diverse_agent(DCFG, fam, v, lm.cfg) if fam in ("trend", "bocpd") else make_agent(ACFG, fam, v, lm.cfg)
        ro = run_agent(m, a)
        np.testing.assert_allclose(lm.rec.pi[fam], ro.pi[0], atol=1e-12)
        np.testing.assert_allclose(lm.rec.wealth[fam], ro.wealth[0], rtol=1e-12)
    ens = np.mean([lm.rec.pi[f] for f in LIVE["ensemble"]], axis=0)
    np.testing.assert_allclose(lm.rec.pi["EW"], ens, atol=1e-15)


@pytest.mark.parametrize("kind, value, field", [("drift", -0.10, "mu"), ("vol", 0.40, "sigma")])
def test_live_shock_on_e0_equals_the_scheduled_e1_shock(kind, value, field):
    tau = 120
    base = load_market("e0_base", N)
    sched = base.with_shocks([{"type": kind, "value": value, "tau": tau}], name="sched")
    m = simulate(sched, "dev", paths=np.array([5]))
    live_value = value - base.market.mu if kind == "drift" else value / base.market.sigma
    lm = LiveMarket.replay(base, 5, [(tau, kind, live_value)], N)
    np.testing.assert_allclose(lm.log_returns(), m.log_ret[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(lm.rec.pi["oracle_full"], run_oracle(m, FullInfoOracle(sched)).pi[0], atol=1e-9)
    # the information-matched oracle knows the configured model only: it never moves in E0
    assert len(set(np.round(lm.rec.pi["oracle_matched"], 12))) == 1


def test_live_jump_hits_the_next_return_only():
    a = live("e0_base", n=50)
    b = LiveMarket.replay(load_market("e0_base", 50), 3, [(20, "jump", -0.15)], 50)
    d = b.log_returns() - a.log_returns()
    assert d[20] == pytest.approx(np.log(0.85)) and np.allclose(np.delete(d, 20), 0, atol=1e-12)
    assert b.rec.pi["oracle_full"] == a.rec.pi["oracle_full"]           # nobody knows a jump in advance


def test_full_information_knows_live_shocks_in_hidden_markets():
    a = live("e4_stochvol", n=40)
    b = LiveMarket.replay(load_market("e4_stochvol", 40), 3, [(10, "vol", 2.0)], 40)
    assert b.rec.pi["oracle_full"][:10] == a.rec.pi["oracle_full"][:10]
    assert all(x <= y for x, y in zip(b.rec.pi["oracle_full"][10:], a.rec.pi["oracle_full"][10:]))
    assert b.rec.pi["oracle_full"][10] < a.rec.pi["oracle_full"][10]
    assert b.rec.scale[9:11] == [1.0, 2.0]


def test_replay_rebuilds_a_session():
    cfg = load_market("e3_regime_jump", 120)
    lm = LiveMarket(cfg, 7)
    lm.run(30); lm.shock("drift", -0.2); lm.run(40); lm.shock("jump", -0.1); lm.shock("vol", 1.5); lm.run(50)
    rp = LiveMarket.replay(cfg, 7, lm.rec.shocks, 120)
    assert rp.rec.price == lm.rec.price and rp.rec.pi == lm.rec.pi and rp.rec.shocks == lm.rec.shocks


def test_bad_shocks_and_finished_sessions_are_refused():
    lm = LiveMarket(load_market("e0_base", 5), 0)
    for kind, v in (("vol", 0.0), ("jump", -1.0), ("tsunami", 1.0)):
        with pytest.raises(ValueError):
            lm.shock(kind, v)
    lm.run(10)
    assert lm.done and lm.t == 5
    with pytest.raises(RuntimeError):
        lm.step()


def test_live_uses_dev_and_the_registered_demo_settings():
    assert LIVE["split"] == "dev" and LIVE["n_steps"] == 2016
    assert LIVE["ensemble"] == ["rolling_merton", "trend", "bocpd", "hmm_online"]
