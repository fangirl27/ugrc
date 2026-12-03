"""Path-bootstrapped AUROC and the logistic fit (D-041)."""

import numpy as np
import pytest

from bench.ensemble.ewstats import (
    alarm_threshold, auroc_boot, auroc_boot_stratified, auroc_from_pairs, fit_logit, pair_matrix, path_counts,
    resample_counts,
)
from bench.metrics.early_warning import auroc


def _cells(seed=0, P=40, T=30, ties=False):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(P, T))
    y = (rng.random((P, T)) < 0.2).astype(int)
    s = s + 0.8 * y
    if ties:
        s = np.round(s, 1)
    path = np.repeat(np.arange(P), T)
    return s.ravel(), y.ravel(), path, P


@pytest.mark.parametrize("ties", [False, True])
def test_full_sample_auroc_equals_mann_whitney(ties):
    s, y, path, P = _cells(ties=ties)
    M = pair_matrix(s, y, path, P)
    n1, n0 = path_counts(y, path, P)
    assert auroc_from_pairs(M, n1, n0)[0] == pytest.approx(auroc(s, y), abs=1e-13)


def test_each_replicate_equals_auroc_of_the_resampled_cells():
    s, y, path, P = _cells(1, ties=True)
    C = resample_counts(P, 5, seed=7)
    rep = auroc_boot(s, y, path, P, C).reps
    T = len(s) // P
    for b in range(5):
        idx = np.concatenate([np.repeat(np.arange(p * T, (p + 1) * T)[None], int(C[b, p]), axis=0).ravel()
                              for p in range(P)])
        assert rep[b] == pytest.approx(auroc(s[idx], y[idx]), abs=1e-12)


def test_ignored_and_nonfinite_cells_are_dropped():
    s, y, path, P = _cells(2)
    y2 = y.copy()
    y2[::7] = -1
    s2 = s.copy()
    s2[::11] = np.nan
    keep = (y2 >= 0) & np.isfinite(s2)
    est = auroc_boot(s2, y2, path, P, resample_counts(P, 3, 0)).estimate
    assert est == pytest.approx(auroc(s2[keep], y2[keep]), abs=1e-13)


def test_auroc_of_a_perfect_and_a_constant_score():
    s, y, path, P = _cells(3)
    assert auroc_boot(y.astype(float), y, path, P, resample_counts(P, 3, 0)).estimate == 1.0
    assert auroc_boot(np.zeros_like(s), y, path, P, resample_counts(P, 3, 0)).estimate == 0.5


def test_logit_recovers_known_coefficients():
    rng = np.random.default_rng(4)
    n = 200_000
    X = rng.normal(size=(n, 2)) * [2.0, 0.5] + [1.0, -3.0]
    eta = -5.2 + 0.7 * X[:, 0] - 1.5 * X[:, 1]          # balanced classes: mean eta = 0
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    m = fit_logit(X, y, ["a", "b"], ridge=1e-6)
    # back-transform from standardised coefficients
    slope = m.coef[1:] / m.std
    icpt = m.coef[0] - np.sum(m.coef[1:] * m.mean / m.std)
    np.testing.assert_allclose(slope, [0.7, -1.5], atol=0.03)
    assert icpt == pytest.approx(-5.2, abs=0.1)
    np.testing.assert_allclose(m.score(X), m.coef[0] + ((X - m.mean) / m.std) @ m.coef[1:])


def test_logit_survives_near_separation():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 1))
    y = (X[:, 0] > 0).astype(float)
    m = fit_logit(X, y, ["a"], ridge=1e-6)
    assert np.all(np.isfinite(m.coef)) and m.coef[1] > 5


# ------------------------------------------------------------------ time-matched AUROC (D-073)
def _brute_stratified(s, y, st):
    num = den = 0.0
    for t in np.unique(st):
        m = st == t
        pos, neg = s[m & (y == 1)], s[m & (y == 0)]
        num += (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
        den += len(pos) * len(neg)
    return num / den


@pytest.mark.parametrize("ties", [False, True])
def test_stratified_auroc_equals_pairs_within_strata(ties):
    s, y, path, P = _cells(2, ties=ties)
    T = len(s) // P
    st = np.tile(np.arange(T), P)
    C = resample_counts(P, 3, seed=1)
    r = auroc_boot_stratified(s, y, st, path, P, C)
    assert r.estimate == pytest.approx(_brute_stratified(s, y, st), abs=1e-12)
    # one stratum: the ordinary path-bootstrapped AUROC, replicate by replicate
    one = auroc_boot_stratified(s, y, np.zeros_like(st), path, P, C)
    plain = auroc_boot(s, y, path, P, C)
    assert one.estimate == pytest.approx(plain.estimate, abs=1e-12)
    np.testing.assert_allclose(one.reps, plain.reps, atol=1e-12)


def test_stratified_auroc_ignores_a_pure_time_trend():
    """A score that only rises with t, and positives that sit late in the run, give a
    pooled AUROC far above 0.5 but a time-matched AUROC of exactly 0.5."""
    P, T = 60, 40
    rng = np.random.default_rng(0)
    t = np.tile(np.arange(T), (P, 1))
    score = t.astype(float)                                   # pure calendar time
    y = np.where(t < 30, 0, -1)
    y[rng.random(P) < 0.5, 30:35] = 1                         # half the paths change at 30
    y[(y == -1)] = 0
    path = np.repeat(np.arange(P), T)
    C = resample_counts(P, 50, seed=0)
    assert auroc(score.ravel(), y.ravel()) > 0.8
    r = auroc_boot_stratified(score.ravel(), y.ravel(), t.ravel(), path, P, C)
    assert r.estimate == pytest.approx(0.5)
    np.testing.assert_allclose(r.reps, 0.5)


def test_stratified_auroc_each_replicate_equals_resampled_cells():
    s, y, path, P = _cells(4, ties=True)
    T = len(s) // P
    st = np.tile(np.arange(T), P)
    C = resample_counts(P, 4, seed=3)
    reps = auroc_boot_stratified(s, y, st, path, P, C).reps
    for b in range(4):
        idx = np.concatenate([np.repeat(np.arange(p * T, (p + 1) * T)[None], int(C[b, p]), axis=0).ravel()
                              for p in range(P)])
        assert reps[b] == pytest.approx(_brute_stratified(s[idx], y[idx], st[idx]), abs=1e-12)


# ------------------------------------------------------------------ alarm thresholds (D-070)
def test_alarm_threshold_refuses_a_threshold_that_cannot_fire():
    rate = 1 / 252
    v = np.r_[np.linspace(0, 0.7, 900), np.full(100, 0.75)]       # 10% of the mass at the maximum
    thr, realised, q = alarm_threshold(v, rate)
    assert thr is None and realised == 0.0 and q == 0.75
    w = np.random.default_rng(0).normal(size=100_000)
    thr, realised, _ = alarm_threshold(np.r_[w, np.nan], rate)
    assert thr is not None and 0 < realised <= rate + 1e-12


def test_cross_path_only_drops_same_path_pairs():
    s, y, path, P = _cells(5)
    T = len(s) // P
    st = np.tile(np.arange(T), P)
    # a control on the same paths: negatives at the same (path, t) as each positive
    pos = y == 1
    sc = np.r_[s[pos], s[pos] - 1.0]                     # each positive beats its own control
    lab = np.r_[np.ones(pos.sum(), int), np.zeros(pos.sum(), int)]
    stt, pth = np.r_[st[pos], st[pos]], np.r_[path[pos], path[pos]]
    C = resample_counts(P, 3, seed=0)
    r = auroc_boot_stratified(sc, lab, stt, pth, P, C, cross_path_only=True)
    num = den = 0.0
    for t in np.unique(stt):
        m = stt == t
        a, b = sc[m & (lab == 1)], sc[m & (lab == 0)]
        pa, pb = pth[m & (lab == 1)], pth[m & (lab == 0)]
        other = pa[:, None] != pb[None, :]
        num += (((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])) * other).sum()
        den += other.sum()
    assert r.estimate == pytest.approx(num / den, abs=1e-12)
