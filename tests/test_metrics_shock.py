"""Post-shock metrics on synthetic error curves with known answers."""

import math

import numpy as np
import pytest

from bench.metrics import adaptation_latency, kaplan_meier, km_median, max_post_shock_deviation, recovery_quality
from bench.metrics.shock import MISSING, NO_INITIAL_ERROR, NO_SHOCK_STATUS, OK, WINDOW_INCOMPLETE

T = 504


def exp_curve(amp, theta, tau, T=T, pre=0.0):
    """e_t = pre before tau, amp * exp(-(t - tau) / theta) from tau on."""
    t = np.arange(T, dtype=float)
    return np.where(t < tau, pre, amp * np.exp(-(t - tau) / theta))


# Latency of a monotone exponential decay is ceil(theta * ln(amp / eps)), whatever k is,
# provided the run of k steps fits before T. Cases avoid exact integer boundaries.
CASES = [(1.25, 10.0, 0.10, 252), (1.25, 25.0, 0.10, 252), (0.94, 7.3, 0.05, 100), (2.0, 40.0, 0.10, 300),
         (0.5, 3.0, 0.10, 0), (1.25, 1.0, 0.10, 400)]


@pytest.mark.parametrize("amp,theta,eps,tau", CASES)
@pytest.mark.parametrize("k", [1, 10, 21])
def test_latency_of_exponential_decay(amp, theta, eps, tau, k):
    exact = theta * math.log(amp / eps)
    assert abs(exact - round(exact)) > 1e-6  # not on a boundary
    lat = adaptation_latency(exp_curve(amp, theta, tau)[None, :], np.array([tau]), eps, k)
    assert not lat.censored[0, 0]
    assert lat.time[0, 0] == math.ceil(exact)


def test_latency_recovers_time_constant_across_thetas():
    thetas = np.array([2.0, 5.5, 13.0, 31.0, 60.0])
    err = np.stack([exp_curve(1.25, th, 252) for th in thetas])
    lat = adaptation_latency(err, np.full(5, 252), 0.1, 10)
    np.testing.assert_array_equal(lat.time[:, 0], np.ceil(thetas * np.log(12.5)))
    # implied time constant within one step / ln(amp/eps)
    np.testing.assert_allclose(lat.time[:, 0] / np.log(12.5), thetas, atol=1 / np.log(12.5) + 1e-12)


def test_latency_zero_when_already_within_epsilon():
    lat = adaptation_latency(np.full((1, T), 0.05), np.array([252]), 0.1, 10)
    assert lat.time[0, 0] == 0 and not lat.censored[0, 0]


def test_latency_requires_k_consecutive_steps():
    e = np.full(T, 1.0)
    e[260:265] = 0.0          # 5 good steps: not enough for k = 10
    e[300:] = 0.0             # permanent recovery at 300
    lat = adaptation_latency(e[None, :], np.array([252]), 0.1, 10)
    assert lat.time[0, 0] == 300 - 252
    assert adaptation_latency(e[None, :], np.array([252]), 0.1, 5).time[0, 0] == 260 - 252


def test_latency_ignores_recovery_before_the_shock():
    e = np.zeros(T)
    e[252:280] = 1.0
    assert adaptation_latency(e[None, :], np.array([252]), 0.1, 10).time[0, 0] == 28


def test_missing_step_breaks_a_run():
    e = np.zeros(T)
    e[252:260] = 1.0
    e[265] = np.nan           # run starting at 260 is broken by the gap
    lat = adaptation_latency(e[None, :], np.array([252]), 0.1, 10)
    assert lat.time[0, 0] == 266 - 252


def test_never_recovering_is_censored_not_dropped():
    tau = np.array([252, 300, 100, 252])
    err = np.ones((4, T))
    err[2] = exp_curve(1.25, 10.0, 100)   # recovers
    lat = adaptation_latency(err, tau, 0.1, 10)
    np.testing.assert_array_equal(lat.censored[:, 0], [True, True, False, True])
    np.testing.assert_array_equal(lat.time[[0, 1, 3], 0], [T - 10 - 252, T - 10 - 300, T - 10 - 252])
    assert lat.censoring_rate()[0] == pytest.approx(0.75)
    assert np.all(np.isfinite(lat.time))


def test_latency_not_applicable_without_shock_or_room():
    tau = np.array([-1, T - 5, T - 10])
    lat = adaptation_latency(np.zeros((3, T)), tau, 0.1, 10)
    np.testing.assert_array_equal(lat.applicable[:, 0], [False, False, True])
    assert np.isnan(lat.time[0, 0]) and np.isnan(lat.time[1, 0]) and lat.time[2, 0] == 0
    assert not lat.censored[:2, 0].any()


def test_kaplan_meier_hand_example():
    # times 1, 2+, 3, 4, 5+  (+ = censored)
    t = np.array([1, 2, 3, 4, 5.0])
    c = np.array([False, True, False, False, True])
    times, s = kaplan_meier(t, c)
    np.testing.assert_array_equal(times, [1, 3, 4])
    np.testing.assert_allclose(s, [0.8, 0.8 * 2 / 3, 0.8 * 2 / 3 * 1 / 2])
    assert km_median(t, c) == 4


def test_km_median_edge_cases():
    assert km_median(np.array([1, 2, 3, 4.0]), np.zeros(4, bool)) == 2
    assert km_median(np.array([5, 5, 5.0]), np.ones(3, bool)) == math.inf
    assert math.isnan(km_median(np.array([np.nan, np.nan]), np.zeros(2, bool)))
    # no censoring: KM median equals the lower empirical median
    rng = np.random.default_rng(0)
    x = rng.integers(0, 50, 101).astype(float)
    assert km_median(x, np.zeros(101, bool)) == np.sort(x)[50]


# ------------------------------------------------------------------ max deviation
def test_max_post_shock_deviation_of_decay_is_its_amplitude():
    e = exp_curve(1.25, 10, 252, pre=3.0)   # big pre-shock error must not count
    assert max_post_shock_deviation(e[None, :], np.array([252]), 126)[0, 0] == pytest.approx(1.25)


def test_max_post_shock_deviation_window_and_edges():
    e = np.zeros((3, T))
    e[0, 252 + 125] = 0.7      # last step inside [tau, tau+126)
    e[0, 252 + 126] = 9.0      # first step outside
    e[1, :] = np.nan
    out = max_post_shock_deviation(e, np.array([252, 252, -1]), 126)
    assert out[0, 0] == 0.7 and np.isnan(out[1, 0]) and np.isnan(out[2, 0])
    # window running past T is clipped, not an error
    assert max_post_shock_deviation(np.ones((1, T)), np.array([T - 3]), 126)[0, 0] == 1.0


# ------------------------------------------------------------------ recovery quality
@pytest.mark.parametrize("theta", [5.0, 21.0, 40.0, 120.0])
def test_recovery_quality_of_decay_equal_windows(theta):
    # equal-length windows: RQ = 1 - exp(-(late_start - early_start) / theta), independent of amplitude
    for amp in (0.3, 1.25):
        rec = recovery_quality(exp_curve(amp, theta, 252)[None, :], np.array([252]), (0, 21), (105, 126))
        assert rec.status[0, 0] == OK
        assert rec.rq[0, 0] == pytest.approx(1 - math.exp(-105 / theta), rel=1e-12)
        # time constant can be read back from RQ
        # (via late/early: 1 - RQ itself loses digits when it is ~1e-9)
        assert -105 / math.log(rec.late[0, 0] / rec.early[0, 0]) == pytest.approx(theta, rel=1e-9)


def test_recovery_quality_of_decay_unequal_windows():
    amp, theta, early, late = 1.25, 17.0, (0, 10), (50, 90)
    q = math.exp(-1 / theta)
    wmean = lambda a, b: amp * q**a * (1 - q ** (b - a)) / ((b - a) * (1 - q))
    rec = recovery_quality(exp_curve(amp, theta, 200)[None, :], np.array([200]), early, late)
    assert rec.early[0, 0] == pytest.approx(wmean(*early), rel=1e-12)
    assert rec.late[0, 0] == pytest.approx(wmean(*late), rel=1e-12)
    assert rec.rq[0, 0] == pytest.approx(1 - wmean(*late) / wmean(*early), rel=1e-12)


def test_recovery_quality_hand_example():
    e = np.zeros(10)
    e[2:4] = [0.4, 0.2]       # early window [0, 2) from tau = 2
    e[6:8] = [0.1, 0.1]       # late window [4, 6)
    rec = recovery_quality(e[None, :], np.array([2]), (0, 2), (4, 6))
    assert rec.rq[0, 0] == pytest.approx(1 - 0.1 / 0.3)


def test_recovery_quality_reference_values_and_statuses():
    P = 6
    err = np.ones((P, T))
    err[1] = 0.0                                  # tracked the oracle: nothing to recover
    err[2, 252:] = np.linspace(0.1, 1.0, T - 252)  # gets worse: negative RQ
    err[3, 260] = np.nan                          # gap inside early window
    tau = np.array([252, 252, 252, 252, 450, -1])  # path 4: late window runs past T
    rec = recovery_quality(err, tau, (0, 21), (105, 126))
    assert rec.rq[0, 0] == 0.0 and rec.status[0, 0] == OK
    assert np.isnan(rec.rq[1, 0]) and rec.status[1, 0] == NO_INITIAL_ERROR and rec.late[1, 0] == 0.0
    assert rec.rq[2, 0] < 0 and rec.status[2, 0] == OK
    assert np.isnan(rec.rq[3, 0]) and rec.status[3, 0] == MISSING
    assert np.isnan(rec.rq[4, 0]) and rec.status[4, 0] == WINDOW_INCOMPLETE
    assert np.isnan(rec.rq[5, 0]) and rec.status[5, 0] == NO_SHOCK_STATUS
    assert np.all(rec.rq[np.isfinite(rec.rq)] <= 1.0)


def test_recovery_rejects_overlapping_windows():
    with pytest.raises(ValueError):
        recovery_quality(np.ones((1, T)), np.array([252]), (0, 30), (20, 40))
