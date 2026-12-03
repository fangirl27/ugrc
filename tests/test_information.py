"""Information boundaries: agents see prices up to t only; the oracle sees the
current parameters only and never anticipates a shock."""

from dataclasses import replace

import numpy as np
import pytest

from bench.env import simulate
from bench.oracle import FullInfoOracle
from bench.portfolio import run_agent, run_oracle
from bench.views import MarketView, OracleView
from conftest import SPLIT, cfg_of

AGENT_FIELDS = {"t", "prices", "r", "dt", "pi_min", "pi_max", "n_paths"}
FORBIDDEN = {"mu", "sigma", "schedule", "tau", "z", "log_jump", "shocks", "cfg", "market"}


class GreedyProbe:
    """Uses every number it can reach, so any leak of future data changes its output."""

    name = "probe"

    def decide(self, view):
        x = np.log(view.prices)
        return 0.5 + 0.1 * np.sin(1e3 * x.sum(axis=1))


def test_market_view_exposes_only_permitted_fields(any_cfg):
    m = simulate(any_cfg, SPLIT, 3)
    v = MarketView(m, 10)
    assert set(MarketView.__slots__) == AGENT_FIELDS
    assert not any(hasattr(v, f) for f in FORBIDDEN)
    assert not hasattr(v, "__dict__"), "no way to attach extra data to a view"
    assert v.prices.shape == (3, 11)


def test_market_view_holds_a_copy_not_a_window_into_the_full_path(e0):
    m = simulate(e0, SPLIT, 3)
    v = MarketView(m, 10)
    assert not np.shares_memory(v.prices, m.prices)
    assert v.prices.base is None or v.prices.base.shape[1] <= 11


class BaseSnoop:
    """Digs into the array behind view.prices and records what it finds after t."""

    name = "snoop"

    def __init__(self):
        self.leaked = []

    def decide(self, view):
        base = view.prices
        while base.base is not None:
            base = base.base
        if base.ndim == 2 and base.shape[1] > view.t + 1:
            future = base[:, view.t + 1 :]
            self.leaked.append(np.isfinite(future).any())
        return np.full(view.n_paths, 0.5)


def test_rollout_views_expose_no_future_prices_even_through_array_bases(any_cfg):
    m = simulate(any_cfg, SPLIT, 5)
    snoop = BaseSnoop()
    run_agent(m, snoop)
    assert snoop.leaked, "snoop should have found the rollout buffer"
    assert not any(snoop.leaked), "future prices reachable from a rollout view"


def test_rollout_view_matches_standalone_view(any_cfg):
    m = simulate(any_cfg, SPLIT, 5)
    seen = {}

    class Recorder:
        name = "rec"

        def decide(self, view):
            if view.t in (0, 77, 503):
                seen[view.t] = np.array(view.prices)
            return np.zeros(view.n_paths)

    run_agent(m, Recorder())
    for t, p in seen.items():
        np.testing.assert_array_equal(p, MarketView(m, t).prices)


def test_views_are_read_only(e0):
    m = simulate(e0, SPLIT, 3)
    v, ov = MarketView(m, 5), OracleView(m, 5)
    with pytest.raises(ValueError):
        v.prices[0, 0] = 0.0
    with pytest.raises(AttributeError):
        v.t = 99
    with pytest.raises(ValueError):
        ov.mu[0] = 1.0


def test_views_reject_out_of_range_steps(e0):
    m = simulate(e0, SPLIT, 2)
    for bad in (-1, e0.market.n_steps):
        with pytest.raises(IndexError):
            MarketView(m, bad)
        with pytest.raises(IndexError):
            OracleView(m, bad)


@pytest.mark.parametrize("t", [0, 100, 251, 400])
def test_agent_perturbation_after_t_leaves_decisions_up_to_t_unchanged(t, any_cfg):
    m = simulate(any_cfg, SPLIT, 20)
    rng = np.random.default_rng(0)
    p2 = np.array(m.prices)
    p2[:, t + 1 :] *= np.exp(rng.normal(0, 0.2, size=p2[:, t + 1 :].shape))
    p2.setflags(write=False)
    m2 = replace(m, prices=p2)
    a, b = run_agent(m, GreedyProbe()).pi_raw, run_agent(m2, GreedyProbe()).pi_raw
    assert np.array_equal(a[:, : t + 1], b[:, : t + 1])
    assert not np.array_equal(a[:, t + 1 :], b[:, t + 1 :]), "probe must be sensitive to data it is allowed to see"


@pytest.mark.parametrize("t", [0, 100, 251, 400])
def test_oracle_perturbation_after_t_leaves_decisions_up_to_t_unchanged(t, e0):
    m = simulate(e0, SPLIT, 10)
    mu2 = np.array(m.schedule.mu)
    sig2 = np.array(m.schedule.sigma)
    mu2[:, t + 1 :] = -0.2
    sig2[:, t + 1 :] = 0.5
    m2 = replace(m, schedule=replace(m.schedule, mu=mu2, sigma=sig2))
    a = run_oracle(m, FullInfoOracle(e0)).pi
    b = run_oracle(m2, FullInfoOracle(e0)).pi
    assert np.array_equal(a[:, : t + 1], b[:, : t + 1])
    assert not np.array_equal(a[:, t + 1 :], b[:, t + 1 :])


@pytest.mark.parametrize("name", ["e1_drift", "e1_vol", "e1_drift_random"])
def test_oracle_never_anticipates_a_shock(name, e0):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, 100)
    o = FullInfoOracle(cfg)
    pi = run_oracle(m, o).pi
    pre = o.policy(e0.market.mu, e0.market.sigma)
    for i in range(100):
        tau = m.schedule.tau[i, 0]
        assert np.all(pi[i, :tau] == pre), "oracle changed allocation before the shock"
        assert pi[i, tau] != pre, "oracle must react at tau, when it is told the new parameters"


def test_oracle_view_has_no_future_parameters(any_cfg):
    m = simulate(any_cfg, SPLIT, 4)
    ov = OracleView(m, 7)
    assert ov.mu.shape == (4,) and ov.sigma.shape == (4,)
    assert not any(hasattr(ov, f) for f in ("prices", "schedule", "tau", "log_jump", "z"))
