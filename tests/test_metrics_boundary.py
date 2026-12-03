"""Boundary cases: every metric returns the documented shape, is finite wherever the
documentation says it is defined, and is NaN (never an exception or inf) otherwise."""

import numpy as np
import pytest

from bench.metrics import (
    adaptation_latency, cumulative_decision_error, cvar, disagreement, gross_exposure, max_drawdown,
    max_post_shock_deviation, mean_ci, mean_policy_error, policy_error, recovery_quality, terminal_regret, turnover,
    window_regret, window_return,
)

SHAPES = [(1, 2, 1), (1, 30, 1), (3, 30, 1), (5, 40, 4)]


def make(P, T, A, kind):
    rng = np.random.default_rng(P * 100 + T + A)
    if kind == "zero":
        err = np.zeros((P, T, A))
    elif kind == "large":
        err = np.full((P, T, A), 1e6)
    else:
        err = rng.uniform(0, 1.5, (P, T, A))
    lw = np.cumsum(np.concatenate([np.zeros((P, 1, A)), rng.normal(0, 0.01, (P, T, A))], axis=1), axis=1)
    return err, lw


@pytest.mark.parametrize("P,T,A", SHAPES)
@pytest.mark.parametrize("kind", ["zero", "random", "large"])
@pytest.mark.parametrize("tau_kind", ["mid", "none", "last"])
def test_shapes_and_finiteness(P, T, A, kind, tau_kind):
    err, lw = make(P, T, A, kind)
    tau = {"mid": np.full(P, T // 2), "none": np.full(P, -1), "last": np.full(P, T - 1)}[tau_kind]
    shock = tau_kind != "none"

    for out in (cumulative_decision_error(err), mean_policy_error(err)[0], *gross_exposure(err),
                terminal_regret(lw[:, :, 0], lw), max_drawdown(lw)):
        assert out.shape == (P, A) and np.all(np.isfinite(out))
    assert turnover(err).shape == (P, A) and np.all(np.isfinite(turnover(err)))

    mpd = max_post_shock_deviation(err, tau, 5)
    assert mpd.shape == (P, A)
    assert np.all(np.isfinite(mpd)) == shock and (shock or np.all(np.isnan(mpd)))

    lat = adaptation_latency(err, tau, 0.1, 1)
    assert lat.time.shape == lat.censored.shape == (P, A)
    assert np.array_equal(np.isfinite(lat.time), lat.applicable)
    assert not np.any(np.isinf(lat.time))
    assert np.all(lat.time[lat.applicable] >= 0)

    rec = recovery_quality(err, tau, (0, 1), (1, 2))
    assert rec.rq.shape == (P, A) and not np.any(np.isinf(rec.rq))
    fin = np.isfinite(rec.rq)
    assert np.all(rec.rq[fin] <= 1.0)

    for out in (window_regret(lw[:, :, 0], lw, tau, 0, 1), window_return(lw, tau, 0, 1)):
        assert out.shape == (P, A) and not np.any(np.isinf(out))
        assert np.all(np.isfinite(out)) == shock

    d = disagreement(err)
    assert d.shape == (P, T) and (np.all(np.isnan(d)) if A == 1 else np.all(np.isfinite(d)))

    cv = cvar(lw[:, -1, :])
    assert cv.value.shape == (A,) and np.all(np.isfinite(cv.value))

    est, lo, hi = mean_ci(lw[:, -1, :], n_boot=200)
    assert est.shape == lo.shape == hi.shape == (A,)
    if P >= 2:
        assert np.all(lo <= est + 1e-15) and np.all(est <= hi + 1e-15)


def test_zero_error_gives_zero_metrics():
    err = np.zeros((4, 50, 2))
    tau = np.full(4, 20)
    assert np.all(cumulative_decision_error(err) == 0)
    assert np.all(max_post_shock_deviation(err, tau, 10) == 0)
    lat = adaptation_latency(err, tau, 0.1, 5)
    assert np.all(lat.time == 0) and not lat.censored.any()
    rec = recovery_quality(err, tau, (0, 5), (10, 15))
    assert np.all(np.isnan(rec.rq)) and np.all(rec.late == 0)   # documented: no_initial_error


def test_all_missing_decisions():
    err = np.full((2, 30, 1), np.nan)
    tau = np.full(2, 10)
    assert np.all(np.isnan(cumulative_decision_error(err)))
    assert np.all(np.isnan(max_post_shock_deviation(err, tau, 5)))
    lat = adaptation_latency(err, tau, 0.1, 3)
    assert lat.censored.all() and np.all(np.isfinite(lat.time))   # never confirmed recovered
    assert np.all(np.isnan(recovery_quality(err, tau, (0, 2), (5, 7)).rq))
    assert np.all(np.isnan(disagreement(np.full((2, 30, 3), np.nan))))


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        policy_error(np.ones((2, 3, 1)), np.ones((2, 4)))
    with pytest.raises(ValueError):
        max_post_shock_deviation(np.ones((2, 5)), np.array([1, 7]), 2)   # tau outside run
    with pytest.raises(ValueError):
        adaptation_latency(np.ones((1, 5)), np.array([1]), 0.1, 6)        # k > T
    with pytest.raises(ValueError):
        cvar(np.ones(5), alpha=1.0)


def test_bootstrap_is_paired_and_reproducible():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 1))
    two = np.hstack([x, x])
    est, lo, hi = mean_ci(two, n_boot=500, seed=7)
    assert lo[0] == lo[1] and hi[0] == hi[1]                       # same resample for every agent
    assert np.array_equal(mean_ci(x, n_boot=500, seed=7)[1], mean_ci(x, n_boot=500, seed=7)[1])
    const = np.full((50, 1), 0.25)
    assert tuple(float(v[0]) for v in mean_ci(const, n_boot=200)) == (0.25, 0.25, 0.25)
    one = mean_ci(np.ones((1, 1)), n_boot=200)
    assert one[0][0] == 1.0 and np.isnan(one[1][0])
