"""Tools: correctness against the existing estimators and information boundary."""

import numpy as np
import pytest

from bench.agents import OnlineHMMAgent, RollingMerton, rolling_estimates
from bench.env import simulate
from bench.llm.tools import ToolBox, final_allocation
from bench.optimize import mixture_log_growth, mixture_optimum
from bench.views import MarketView
from conftest import SPLIT, cfg_of
from llm_helpers import HMM, P5

R, DT = 0.03, 1 / 252


def box(prices, settings=P5.agent):
    return ToolBox(prices, R, DT, 0.0, 1.5, settings, HMM)


@pytest.fixture(scope="module")
def market():
    return simulate(cfg_of("e2b_regime"), SPLIT, 6)


def test_estimate_returns_matches_the_rolling_estimator(market):
    t = 300
    tb = box(market.prices[0, : t + 1])
    for w in (10, 63, 189, 300):
        out = tb.call("estimate_returns", {"window": w})
        mu, sg = rolling_estimates(np.diff(np.log(market.prices[:1, t - w: t + 1]), axis=1), DT)
        assert out["mu_hat"] == pytest.approx(mu[0], abs=1e-12) and out["sigma_hat"] == pytest.approx(sg[0], abs=1e-12)
        assert out["mu_hat_std_error"] == pytest.approx(sg[0] / np.sqrt(w * DT), abs=1e-12)


def test_estimate_volatility_is_the_sample_std(market):
    t = 200
    tb = box(market.prices[1, : t + 1])
    lr = np.diff(np.log(market.prices[1, t - 63: t + 1]))
    out = tb.call("estimate_volatility", {"window": 63})
    assert out["daily_std"] == pytest.approx(lr.std(ddof=1), abs=1e-14)
    assert out["sigma_hat"] == pytest.approx(lr.std(ddof=1) / np.sqrt(DT), abs=1e-12)
    assert out["sigma_hat_std_error"] == pytest.approx(out["sigma_hat"] / np.sqrt(2 * 62), abs=1e-12)


def test_uncertainty_ablation_removes_standard_errors(market):
    tb = box(market.prices[0, :301], P5.agent.__class__(**{**P5.agent.__dict__, "use_uncertainty": False}))
    assert not any("std_error" in k for tool in ("estimate_returns", "estimate_volatility")
                   for k in tb.call(tool, {"window": 63}))


def test_window_longer_than_history_is_an_error_result_not_future_data(market):
    tb = box(market.prices[0, :101])                                 # 100 returns
    for tool in ("estimate_returns", "estimate_volatility"):
        assert "error" in tb.call(tool, {"window": 101}) and "error" not in tb.call(tool, {"window": 100})


def test_optimiser_tool_reproduces_the_rolling_merton_agent(market):
    t, W = 300, 63
    tb = box(market.prices[2, : t + 1])
    est = tb.call("estimate_returns", {"window": W})
    out = tb.call("optimise_allocation", {"mu": est["mu_hat"], "sigma": est["sigma_hat"]})
    ref = RollingMerton(W, 0.5).decide(MarketView(market, t))[2]
    assert out["allocation"] == pytest.approx(ref, abs=1e-12)


def test_optimiser_mixture_forms(market):
    tb = box(market.prices[0, :301])
    args = {"probs": [0.7, 0.3], "mus": [0.08, -0.1], "sigmas": [0.15, 0.3]}
    out = tb.call("optimise_allocation", args)
    ref = mixture_optimum(np.array([[0.7, 0.3]]), np.array([0.08, -0.1]), np.array([0.15, 0.3]), R, DT, 0.0, 1.5)
    assert out["allocation"] == pytest.approx(ref[0], abs=1e-12)
    one = tb.call("optimise_allocation", {"probs": [1.0, 0.0], "mus": [0.08, -0.1], "sigmas": [0.2, 0.3]})
    assert one["allocation"] == pytest.approx(tb.call("optimise_allocation", {"mu": 0.08, "sigma": 0.2})["allocation"],
                                              abs=1e-12)


def test_evaluate_position_is_consistent_with_the_optimiser(market):
    tb = box(market.prices[0, :301])
    best = tb.call("optimise_allocation", {"mu": 0.08, "sigma": 0.2})
    grid = np.linspace(0.0, 1.5, 31)
    growth = [tb.call("evaluate_position", {"allocation": float(a), "mu": 0.08, "sigma": 0.2}) for a in grid]
    assert all(g["best_allocation"] == best["allocation"] for g in growth)
    assert max(g["expected_growth_per_year"] for g in growth) <= best["expected_growth_per_year"] + 1e-12
    assert growth[0]["expected_growth_per_year"] == pytest.approx(R, abs=1e-9)         # all cash earns r
    # continuous-time limit r + pi (mu - r) - pi^2 sigma^2 / 2, within the daily-discretisation error
    cont = R + 1.0 * (0.08 - R) - 0.5 * 0.2 ** 2
    assert tb.call("evaluate_position", {"allocation": 1.0, "mu": 0.08, "sigma": 0.2})[
        "expected_growth_per_year"] == pytest.approx(cont, abs=1e-3)
    ref = mixture_log_growth(np.array([1.0]), np.ones((1, 1)), np.array([0.08]), np.array([0.2]), R, DT)[0] / DT
    assert growth[20]["expected_growth_per_year"] == pytest.approx(
        mixture_log_growth(np.array([grid[20]]), np.ones((1, 1)), np.array([0.08]), np.array([0.2]), R, DT)[0] / DT)
    assert tb.call("evaluate_position", {"allocation": 1.0, "mu": 0.08, "sigma": 0.2})[
        "expected_growth_per_year"] == pytest.approx(ref)


def test_regime_tool_equals_a_single_hmm_fit_and_is_ordered(market):
    t = 252
    tb = box(market.prices[3, : t + 1])
    out = tb.call("estimate_regime_probabilities", {})
    agent = OnlineHMMAgent(t, 21, 0.5, HMM.n_iter, HMM.init_switch, HMM.kappa, HMM.var_floor_frac, HMM.p0, HMM.tol)
    agent.decide(MarketView(market, t))              # first fit exactly at t, no earlier fit to warm-start from
    _, q, mu, sg, _ = agent.belief
    assert out["prob_state0"] == pytest.approx(q[3, 0], abs=1e-12) and out["prob_state1"] == pytest.approx(q[3, 1], abs=1e-12)
    assert out["state_mu"] == pytest.approx(list(mu[3]), abs=1e-12) and out["state_sigma"] == pytest.approx(list(sg[3]))
    assert out["prob_state0"] + out["prob_state1"] == pytest.approx(1.0, abs=1e-12)
    assert out["state_mu"][0] > out["state_mu"][1]                    # state 0 is the higher-drift state
    assert all(d >= 1.0 for d in out["expected_duration_days"])


def test_regime_tool_needs_enough_returns(market):
    out = box(market.prices[0, : P5.agent.regime_min_returns]).call("estimate_regime_probabilities", {})   # 125 returns
    assert "error" in out
    assert "error" not in box(market.prices[0, : P5.agent.regime_min_returns + 1]).call(
        "estimate_regime_probabilities", {})


def test_tool_errors_do_not_raise(market):
    tb = box(market.prices[0, :301])
    for name, args in [("optimise_allocation", {"mu": 0.1, "sigma": 1.5}), ("evaluate_position",
                       {"allocation": 1.5, "mu": -1.5, "sigma": 1.5})]:
        out = tb.call(name, args)
        assert isinstance(out, dict)                                  # a result or an {"error": ...}, never an exception


@pytest.mark.parametrize("name", ["execute_trade", "submit_view", "window", "__init__", "_window", "", "nope"])
def test_only_the_five_tools_can_be_called(market, name):
    assert "error" in box(market.prices[0, :301]).call(name, {"window": 20})


def test_toolbox_holds_only_observed_prices_and_public_constants(market):
    prices = market.prices[0, :301].copy()
    tb = box(prices)
    prices[:] = 1.0                                                   # later changes to the caller's array do not reach it
    assert tb.prices[0] != 1.0 and not tb.prices.flags.writeable
    allowed = (np.ndarray, float, int, type(P5.agent), type(HMM))
    assert all(isinstance(v, allowed) for v in vars(tb).values()), {k: type(v) for k, v in vars(tb).items()}
    assert tb.log_returns.size == 300


@pytest.mark.parametrize("bad", [np.array([100.0]), np.array([100.0, np.nan, 101.0]), np.array([100.0, 0.0, 101.0]),
                                 np.array([100.0, -1.0, 101.0]), np.ones((2, 3))])
def test_toolbox_refuses_bad_price_arrays(bad):
    with pytest.raises(ValueError):
        box(bad)


def test_hybrid_final_allocation_clips_to_the_allowed_range():
    base = dict(mu=0.30, sigma=0.20, min_allocation=0.0, max_allocation=1.5)
    free = final_allocation(base, R, DT, 0.0, 1.5)
    assert free == pytest.approx(1.5)
    assert final_allocation({**base, "max_allocation": 0.4}, R, DT, 0.0, 1.5) == 0.4
    assert final_allocation({**base, "mu": -0.5, "min_allocation": 0.2}, R, DT, 0.0, 1.5) == 0.2
    mid = final_allocation({**base, "mu": 0.08}, R, DT, 0.0, 1.5)
    assert mid == pytest.approx(1.25, abs=1e-3)
