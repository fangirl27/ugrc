"""Disagreement and early-warning metrics."""

import numpy as np
import pytest

from bench.metrics import auroc, detection_delay, disagreement, false_alarm, labels, lead_time


# ------------------------------------------------------------------ disagreement
@pytest.mark.parametrize("kind", ["std", "range", "mad"])
def test_identical_agents_have_exactly_zero_disagreement(kind):
    pi = np.broadcast_to(np.array([0.1, 1.25, 0.3])[None, :, None], (4, 3, 5))
    d = disagreement(pi, kind)
    assert d.shape == (4, 3) and np.all(d == 0.0)


def test_disagreement_two_and_three_agents_by_hand():
    pi = np.array([[[0.2, 1.0]]])
    assert disagreement(pi, "std")[0, 0] == pytest.approx(0.4)
    assert disagreement(pi, "range")[0, 0] == pytest.approx(0.8)
    assert disagreement(pi, "mad")[0, 0] == pytest.approx(0.8)
    pi3 = np.array([[[0.0, 0.5, 1.5]]])
    assert disagreement(pi3, "std")[0, 0] == pytest.approx(np.std([0, 0.5, 1.5]))
    assert disagreement(pi3, "mad")[0, 0] == pytest.approx((0.5 + 1.5 + 1.0) / 3)


def test_disagreement_missing_agents():
    pi = np.array([[[0.2, np.nan, 1.0], [np.nan, np.nan, 0.7], [0.5, 0.5, np.nan]]])
    d = disagreement(pi, "std")
    assert d[0, 0] == pytest.approx(0.4)          # NaN agent left out
    assert np.isnan(d[0, 1])                      # one opinion: undefined
    assert d[0, 2] == 0.0


# ------------------------------------------------------------------ labels
def test_labels_by_hand():
    np.testing.assert_array_equal(labels(np.array([5]), 10, 2, "precursor")[0],
                                  [0, 0, 0, 1, 1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(labels(np.array([5]), 10, 2, "detection")[0],
                                  [0, 0, 0, 0, 0, 1, 1, -1, -1, -1])
    assert np.all(labels(np.array([-1]), 10, 2, "detection") == 0)


def test_detection_labels_with_observation_lag():
    """D-071: a change at tau is first seen in r_tau, observed at tau + 1."""
    np.testing.assert_array_equal(labels(np.array([5]), 10, 2, "detection", lag=1)[0],
                                  [0, 0, 0, 0, 0, 0, 1, 1, -1, -1])
    assert np.all(labels(np.array([-1]), 10, 2, "detection", lag=1) == 0)
    with pytest.raises(ValueError):
        labels(np.array([5]), 10, 2, "precursor", lag=1)


def test_detection_delay_counts_from_the_first_observable_step():
    T = 20
    s = np.zeros((3, T))
    s[0, 5:] = 1.0             # alarm exactly at tau: not informed by the change
    s[1, 6:] = 1.0             # first possible informed alarm: delay 0
    s[2, 9:] = 1.0
    res = detection_delay(s, np.array([5, 5, 5]), 0.5, lag=1)
    np.testing.assert_array_equal(res.time[:, 0], [0, 0, 3])
    # with lag 0 the alarm at tau would count as a detection with delay 0
    assert detection_delay(s, np.array([5, 5, 5]), 0.5).time[0, 0] == 0
    # change at the last step: never observable inside the run
    last = detection_delay(np.ones((1, T)), np.array([T - 1]), 0.5, lag=1)
    assert not last.applicable[0, 0]


# ------------------------------------------------------------------ AUROC
def test_auroc_reference_values():
    y = np.array([0, 0, 0, 1, 1])
    assert auroc(np.array([0.1, 0.2, 0.3, 0.8, 0.9]), y) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.7, 0.1, 0.2]), y) == 0.0
    assert auroc(np.full(5, 0.4), y) == 0.5


def test_auroc_matches_pairwise_count_with_ties_and_ignored_cells():
    rng = np.random.default_rng(3)
    s = rng.integers(0, 6, 300).astype(float)     # many ties
    y = rng.integers(-1, 2, 300)
    s[::17] = np.nan
    ok = (y >= 0) & np.isfinite(s)
    pos, neg = s[ok & (y == 1)], s[ok & (y == 0)]
    ref = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    assert auroc(s, y) == pytest.approx(ref)


def test_auroc_single_class_is_nan():
    assert np.isnan(auroc(np.arange(4.0), np.array([1, 1, -1, 1])))


# ------------------------------------------------------------------ detection delay, lead time, false alarms
def step_signal(T, at, P=1):
    s = np.zeros((P, T))
    s[:, at:] = 1.0
    return s


def test_detection_delay_known_and_censored():
    T, tau = 100, np.array([40, 40, 40])
    s = np.zeros((3, T))
    s[0, 47:] = 1.0            # delay 7
    s[1, 10:12] = 1.0          # alarms only before the change: censored
    res = detection_delay(s, tau, 0.5)
    assert res.time[0, 0] == 7 and not res.censored[0, 0]
    assert res.censored[1, 0] and res.time[1, 0] == T - 1 - 40
    assert res.censored[2, 0]
    assert res.censoring_rate()[0] == pytest.approx(2 / 3)


def test_lead_time_and_false_alarms():
    T, tau, h = 100, np.array([50, 50, 50, -1]), 10
    s = np.zeros((4, T))
    s[0, 47:] = 1.0            # warns 3 steps ahead
    s[1, 20] = 1.0             # early blip only: false alarm, no warning
    s[3, 5] = 1.0              # alarm on a path with no change
    lt = lead_time(s, tau, 0.5, h)
    assert lt[0] == 3 and np.isnan(lt[1]) and np.isnan(lt[2]) and np.isnan(lt[3])
    fa = false_alarm(s, tau, 0.5, h, "precursor")
    np.testing.assert_array_equal(fa, [False, True, False, True])
