"""Phase 3 detection labels and selection rules fixed on 2026-12-02 (D-071 to D-076)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bench.env import simulate
from bench.metrics._shape import NO_SHOCK
from bench.ensemble import SIGNALS
from bench.ensemble.ewstats import auroc_boot_stratified, resample_counts
from bench.phase3 import (
    best_agent, detection_events, detection_labels, grid_edge_hits, load_configs, phase2_selection, population,
    signals,
)
from conftest import SPLIT, cfg_of


def _regime_market(s):
    s = np.asarray(s, np.int8)
    P, T = s.shape
    sched = SimpleNamespace(regime=s, tau=np.full((P, 1), NO_SHOCK))
    return SimpleNamespace(n_paths=P, n_steps=T, schedule=sched)


def test_e2_event_is_first_switch_at_or_after_burn_in():
    T, B, h = 30, 10, 3
    s = np.zeros((4, T), int)
    s[0, 4:] = 1                 # one switch at 4, inside the burn-in: no usable change
    s[1, 4:20] = 1               # switches at 4 (burn-in) and back at 20: event 20, not dropped
    s[2, 15:] = 1                # one switch at 15
    # path 3 never switches
    m = _regime_market(s)
    event, ignore, dropped = detection_events(m, B, h, lag=1, direction="any")
    np.testing.assert_array_equal(event, [NO_SHOCK, 20, 15, NO_SHOCK])
    assert dropped == 1
    lab, ev, _ = detection_labels(m, B, h, lag=1, direction="any")
    np.testing.assert_array_equal(ev, event)
    assert np.all(lab[:, :B] == -1)
    # path 1: negatives [B, 21), positives [21, 24), then ignored
    np.testing.assert_array_equal(lab[1, B:21], 0)
    np.testing.assert_array_equal(lab[1, 21:24], 1)
    np.testing.assert_array_equal(lab[1, 24:], -1)
    # path 2: change at 15 is first observed at 16
    np.testing.assert_array_equal(lab[2, 15], 0)
    np.testing.assert_array_equal(lab[2, 16:19], 1)
    np.testing.assert_array_equal(lab[3, B:], 0)


def test_e2_cells_right_after_a_burn_in_switch_are_not_negatives():
    T, B, h = 30, 10, 4
    s = np.zeros((1, T), int)
    s[0, 8:] = 1                 # switch at 8, observable at 9, window [9, 13) reaches past B
    lab, ev, dropped = detection_labels(_regime_market(s), B, h, lag=1, direction="any")
    assert ev[0] == NO_SHOCK and dropped == 1
    np.testing.assert_array_equal(lab[0, B:13], -1)
    np.testing.assert_array_equal(lab[0, 13:], 0)


def test_e1_labels_use_the_lag_and_drop_burn_in_shocks():
    m = simulate(cfg_of("e1_drift_random"), SPLIT, 40)
    B, h = 189, 21
    lab, ev, dropped = detection_labels(m, B, h, lag=1)
    tau = m.schedule.tau[:, 0]
    assert dropped == int((tau < B).sum()) and dropped > 0
    for p in range(m.n_paths):
        if tau[p] < B:
            assert ev[p] == NO_SHOCK and np.all(lab[p] == -1)
        else:
            assert ev[p] == tau[p]
            assert lab[p, tau[p]] == 0 and lab[p, tau[p] + 1] == 1 and lab[p, tau[p] + h] == 1
            assert lab[p, tau[p] + h + 1] == -1


def test_real_e2_market_keeps_paths_that_switch_after_the_burn_in():
    m = simulate(cfg_of("e2b_regime"), SPLIT, 200)
    B = 189
    first = m.schedule.tau[:, 0]
    early = (first != NO_SHOCK) & (first < B)
    ev, _, _ = detection_events(m, B, 21, lag=1, direction="any")
    assert early.any()
    assert ((ev != NO_SHOCK) & early).any()          # previously every one of these was dropped
    assert np.all((ev == NO_SHOCK) | (ev >= B))


def test_best_agent_is_chosen_on_train_only():
    sc = pd.DataFrame({"split": ["train"] * 3 + ["val"] * 3,
                       "family": ["fixed_mix", "rolling_merton", "hmm_online"] * 2,
                       "score": [0.06, 0.05, 0.061, 0.07, 0.01, 0.02]})
    assert best_agent(sc, "train") == "hmm_online"
    assert best_agent(sc, "val") == "fixed_mix"
    tie = sc.assign(score=0.05)
    assert best_agent(tie, "train") == "fixed_mix"      # ties go to the first family


def test_grid_edge_guard_flags_the_non_equal_weight_end():
    al, _ = load_configs()
    g = {f: list(al.grid(f)) for f in ("inverse_uncertainty", "exp_weights", "disagreement_gated")}
    lo_all = {f: v[0] for f, v in g.items()}
    hi_all = {f: v[-1] for f, v in g.items()}
    # smallest kappa / eta are the equal-weight end: fine; smallest c gates hardest: flagged
    assert grid_edge_hits(lo_all, al) == {"inverse_uncertainty": False, "exp_weights": False,
                                          "disagreement_gated": True}
    assert grid_edge_hits(hi_all, al) == {"inverse_uncertainty": True, "exp_weights": True,
                                          "disagreement_gated": False}
    # the widened gate grid now covers the old selection c = 0.1 from both sides
    assert g["disagreement_gated"][0] < 0.1 < g["disagreement_gated"][-1]


def test_early_warning_config_carries_the_detection_rules():
    _, ew = load_configs()
    assert ew.detection_lag == 1 and ew.detection_control == "e0_base"
    assert ew.detection_control in ew.phase2_scenarios


@pytest.mark.parametrize("name", ["e1_drift", "e1_vol", "e1_jump", "e1_crash", "e1p_drift"])
def test_shock_scenarios_share_paths_with_the_control(name):
    """Time-matched negatives (D-073) need the control on the same paths with the same Z."""
    a = simulate(cfg_of(name), SPLIT, 5)
    c = simulate(cfg_of("e0_base"), SPLIT, 5)
    np.testing.assert_array_equal(a.paths, c.paths)
    tau = int(a.schedule.tau.min())                  # earliest shock of any kind (e1p_drift's ramp)
    np.testing.assert_allclose(a.log_ret[:, :tau], c.log_ret[:, :tau])


def test_e2_primary_event_is_bull_to_bear_and_recovery_is_separate():
    """D-078: deterioration (into state 1, bear) is the primary event; bear to bull is
    scored on its own, and each one's switches of the other kind are left unscored."""
    T, B, h = 40, 10, 3
    s = np.zeros((3, T), int)
    s[0, 4:25] = 1               # into bear at 4 (burn-in), back to bull at 25
    s[1, 15:30] = 1              # into bear at 15, back to bull at 30
    s[2, 12:] = 1                # into bear at 12
    m = _regime_market(s)
    ev_b, ign_b, drop_b = detection_events(m, B, h, lag=1)
    np.testing.assert_array_equal(ev_b, [NO_SHOCK, 15, 12])
    assert drop_b == 1                                   # path 0's only deterioration was in the burn-in
    ev_r, ign_r, drop_r = detection_events(m, B, h, lag=1, direction="bear_to_bull")
    np.testing.assert_array_equal(ev_r, [25, 30, NO_SHOCK])
    lab_r, _, _ = detection_labels(m, B, h, lag=1, direction="bear_to_bull")
    np.testing.assert_array_equal(lab_r[1, 16:19], -1)  # right after the deterioration at 15: unscored
    np.testing.assert_array_equal(lab_r[1, 31:34], 1)
    lab_b, _, _ = detection_labels(m, B, h, lag=1)
    np.testing.assert_array_equal(lab_b[0, 26:29], -1)  # right after path 0's recovery: unscored
    np.testing.assert_array_equal(lab_b[0, 29:], 0)
    with pytest.raises(ValueError):
        detection_events(m, B, h, direction="up")


def test_placebo_fake_change_scores_half_on_every_signal():
    """Check 8: e0_base has no change. Label it as if it had the e1_drift shock (tau =
    252, positives from 253) and run the E1 design with e0_base as its own control:
    fake positives against the control's cells at the same t on other paths
    (cross_path_only, D-073). Every signal must score about 0.5. A signal that trends
    with calendar time fails this unless the time matching works."""
    _, ew = load_configs()
    sel2, B = phase2_selection()
    m = simulate(cfg_of("e0_base"), SPLIT, 240)
    sig = signals(m, population(m, sel2, ew), ew)
    P = 120                                   # paths 0..119 carry the fake shock, 120..239 are the control
    shock = {k: v[:P] for k, v in sig.items()}
    ctrl = {k: v[P:] for k, v in sig.items()}
    from bench.metrics.early_warning import labels
    lab = labels(np.full(P, 252), m.n_steps, 21, "detection", 1)
    p_, t_ = np.nonzero(lab == 1)
    C = resample_counts(P, 300, 0)
    n = len(p_)
    y = np.r_[np.ones(n, int), np.zeros(n, int)]
    for k in SIGNALS:
        sc = np.r_[shock[k][p_, t_], ctrl[k][p_, t_]]
        r = auroc_boot_stratified(sc, y, np.r_[t_, t_], np.r_[p_, p_], P, C, cross_path_only=True)
        lo, hi = np.quantile(r.reps, [0.005, 0.995])
        assert abs(r.estimate - 0.5) < 0.1, (k, r.estimate)
        assert lo <= 0.5 <= hi, (k, r.estimate, lo, hi)
    lab = np.concatenate([lab, np.zeros_like(lab)])   # for the naive check below: all 240 paths
    # and the naive within-path design does NOT pass for a trending signal: this is the
    # confound the placebo guards against (the pre-shock cells are earlier in time)
    from bench.metrics.early_warning import auroc
    lab0 = lab.copy()
    lab0[:, :B] = -1
    naive = {k: auroc(sig[k], lab0) for k in SIGNALS}
    assert max(abs(v - 0.5) for v in naive.values()) > 0.02, naive
