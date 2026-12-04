"""The D-081 protocol: populations, signals, selection rules, verdicts and the test2 guard.
Dev split only, with placeholder settings (nothing here is a selection)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench import diverse as dv
from bench.ensemble import ALLOCATOR_FAMILIES
from bench.ensemble.ewstats import matmul, resample_counts
from bench.env import simulate
from bench.metrics.risk import cvar
from bench.phase3 import load_configs, load_phase3_selection, phase2_selection, population, run_allocator, signals
from conftest import SPLIT, cfg_of

AL, EW = load_configs()
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
AGENTS = {"vol_target": 0.10, "trend": 63.0, "bocpd": 126.0}


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def e2b():
    m = simulate(cfg_of("e2b_regime"), SPLIT, 8)
    return m, dv.run_pool(m, AGENTS)


# ---------------------------------------------------------------- populations and signals
def test_populations_are_the_registered_ones():
    assert dv.POPULATIONS["P2"] == dv.P1 + ("vol_target", "trend", "bocpd")
    assert len(dv.POPULATIONS["P3"]) == len(dv.POPULATIONS["P2"]) == 6
    assert dv.P3_EXTRA == {"rolling_63": ("rolling_merton", 63), "rolling_126": ("rolling_merton", 126),
                           "hmm_126": ("hmm_online", 126)}


def test_p1_reproduces_the_frozen_phase3_pipeline_exactly(e2b):
    m, pool = e2b
    old = population(m, phase2_selection()[0], EW)
    new = dv.build(pool, "P1")
    for x in ("pi", "u", "lw", "D"):
        np.testing.assert_array_equal(getattr(old, x), getattr(new, x))
    sel = load_phase3_selection()
    for fam, _, ro in dv.run_allocators(m, new, "P1", AL, sel):
        _, ref = run_allocator(m, old, AL, fam, sel.get(fam))
        np.testing.assert_array_equal(ro.pi, ref.pi)
    a, b = signals(m, old, EW), dv.all_signals(m, pool, EW)
    for k in ("rolling_vol", "cusum_mean", "cusum_var", "hmm_p_bear"):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ("disagreement", "disagreement_volnorm"):
        np.testing.assert_array_equal(a[k], b[f"{k}:P1"])


def test_disagreement_leaves_out_the_fixed_mix_and_names_are_unique(e2b):
    m, pool = e2b
    pi = np.stack([pool.records[k].rollout.pi for k in dv.POPULATIONS["P2"][1:]], axis=2)
    np.testing.assert_allclose(dv.build(pool, "P2").D, pi.std(axis=2), atol=1e-14)
    assert len({r.name for r in pool.records.values()}) == len(dv.MEMBERS) == 9
    assert np.isnan(pool.bocpd_recent[:, :21]).all() and np.isfinite(pool.bocpd_recent[:, 21:]).all()


def test_fast_matrix_product_is_bit_identical():
    rng = np.random.default_rng(0)
    C = resample_counts(60, 40, 1)
    M = np.round(rng.random((60, 60)) * 100) / 2
    np.testing.assert_array_equal(matmul(C, M), C @ M)


# ---------------------------------------------------------------- selection rules
def test_selection_takes_the_first_of_tied_values_and_only_members():
    s = pd.DataFrame({"split": "train", "family": "trend", "value": [63.0, 21.0, 42.0], "score": [1.0, 0.5, 1.0]})
    assert dv.argmax_first(s, "trend", (21, 42, 63), "train") == 42
    m = pd.DataFrame({"split": "train", "member": dv.MEMBERS, "score": [0.1, 0, 0, 0.3, 0, 0, 0.2, 0, 0]})
    assert [dv.best_member(m, p) for p in ("P1", "P2", "P3")] == ["fixed_mix", "vol_target", "rolling_63"]


def test_scripts_refuse_test_splits():
    for split in ("test", "test2", "test3"):
        with pytest.raises(ValueError, match="never"):
            script("tune_diverse").agent_job(("e0_base", split, 2))
        with pytest.raises(ValueError, match="never"):
            script("calibrate_diverse").job(("e0_base", split, 2, AGENTS))


def test_threshold_guards_and_frozen_thresholds():
    n = 100_000
    neg = {k: np.random.default_rng(1).random(n) for k in dv.new_threshold_signals()}
    neg["disagreement:P2"] = np.where(np.arange(n) < n // 2, 0.75, 0.1)           # atom at the maximum
    thr, real, why = dv.thresholds(neg, 1 / 252)
    assert thr["disagreement:P2"] is None and "D-070" in why["disagreement:P2"]
    assert 0 < real["bocpd_recent"] <= 1 / 252
    frozen = dv.frozen_calibration()["thresholds"]
    assert thr["rolling_vol"] == frozen["rolling_vol"] and thr["disagreement_volnorm:P1"] == frozen["disagreement_volnorm"]


# ---------------------------------------------------------------- comparisons
def test_compare_signs_and_cvar():
    rng = np.random.default_rng(2)
    P = 400
    ret = {"a": rng.normal(0, 0.05, P), "b": rng.normal(0, 0.10, P)}
    pp = pd.concat([pd.DataFrame({"agent": k, "path": np.arange(P)[::s], "policy_error_steady": v,
                                  "crash_return": ret[k][::s]}) for k, v, s in (("a", 0.2, 1), ("b", 0.5, -1))])
    r = dv.compare(pp, "a", "b", "policy_error_steady", 0.95, 50)
    assert r["diff"] == pytest.approx(-0.3) and r["hi"] < 0
    c = dv.compare(pp, "a", "b", "cvar_crash", 0.975, 200)
    want = [cvar(-ret[k]).value[0] for k in "ab"]
    assert c["diff"] == pytest.approx(want[0] - want[1]) and c["hi"] < 0 and c["level"] == 0.975


# ---------------------------------------------------------------- verdicts
def h2_frame(pe=-0.05, cv=-0.02, ew=-0.05, fam="inverse_uncertainty", scenarios=dv.E2):
    """Both allocators fail everything, except `fam` in `scenarios`, which gets the given differences."""
    rows = []
    for f in dv.H2_ALLOCATORS:
        for sc in dv.E2:
            good = f == fam and sc in scenarios
            for against, metric, d in (("comparator", "policy_error_steady", pe), ("comparator", "cvar_crash", cv),
                                       ("EW", "policy_error_steady", ew)):
                d = d if good else 0.1
                rows.append({"scenario": sc, "population": "P2", "allocator": f, "against": against, "metric": metric,
                             "diff": d, "lo": d - 0.001, "hi": d + 0.001, "level": 0.975})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("kw, want", [
    ({}, "supported"), ({"fam": "disagreement_gated"}, "supported"),
    ({"ew": 0.0}, "combining helps, the signals do not"),
    ({"ew": -0.015}, "combining helps, the signals do not"),       # CI below 0, effect too small
    ({"cv": -0.004}, "not supported"), ({"pe": -0.019}, "not supported"),
    ({"scenarios": ("e2b_regime",)}, "not supported"),
])
def test_h2_verdict(kw, want):
    assert dv.h2_verdict(h2_frame(**kw))["verdict"] == want


def test_h2_needs_one_allocator_to_do_everything_and_the_right_ci_level():
    a, b = h2_frame(scenarios=("e2a_regime",)), h2_frame(fam="disagreement_gated", scenarios=("e2b_regime",))
    mixed = a.copy()
    mixed[["diff", "lo", "hi"]] = np.minimum(a[["diff", "lo", "hi"]], b[["diff", "lo", "hi"]])
    assert dv.h2_verdict(mixed)["verdict"] == "not supported"
    wide = h2_frame().assign(hi=0.001)
    assert dv.h2_verdict(wide)["verdict"] == "not supported"
    with pytest.raises(ValueError, match="97.5"):
        dv.h2_verdict(h2_frame().assign(level=0.95))


def h3_frames(det=(0.02, 0.02), early=(0.02, 0.02, 0.02)):
    a = pd.DataFrame([{"scenario": sc, "event": ev, "score": "model:base5+disagreement:P2", "vs": "model:base5",
                       "diff": d if ev == "primary" else 0.5, "lo": d - 0.005, "hi": d + 0.005}
                      for sc, d in zip(dv.E2, det) for ev in ("primary", "bear_to_bull")])
    p = pd.DataFrame([{"scenario": "e1p_drift", "score": "disagreement:P2", "vs": s, "diff": d, "lo": d - 0.005,
                       "hi": d + 0.005} for s, d in zip(dv.PRECURSOR_BASELINES, early)])
    return a, p


@pytest.mark.parametrize("det, early, want", [
    ((0.02, 0.02), (0.02, 0.02, 0.02), "supported"), ((0.02, 0.02), (0.02, 0.0, 0.02), "partly supported"),
    ((0.02, 0.009), (0.02, 0.02, 0.02), "partly supported"), ((0.02, 0.0), (0.0, 0.02, 0.02), "not supported"),
])
def test_h3_verdict(det, early, want):
    assert dv.h3_verdict(*h3_frames(det, early))["verdict"] == want


def test_verdicts_refuse_missing_or_duplicate_rows():
    with pytest.raises(ValueError, match="expected one row"):
        dv.h2_verdict(h2_frame().iloc[1:])
    a, p = h3_frames()
    with pytest.raises(ValueError, match="expected one row"):
        dv.h3_verdict(pd.concat([a, a]), p)


# ---------------------------------------------------------------- test2 is used once
def test_test2_guard():
    s = {"clean": True, "commit": "x", "trees": {"src": "1"}}
    ok = {"finished": False, "trees": {"src": "1"}}
    dv.test2_guard(s, True, [], False)
    dv.test2_guard(s, True, [ok], True)
    for args, msg in (((s | {"clean": False}, True, [], False), "commit"), ((s, False, [], False), "dev"),
                      ((s, True, [ok | {"finished": True}], True), "once"), ((s, True, [ok], False), "--restart"),
                      ((s, True, [{"finished": False, "trees": {"src": "2"}}], True), "unchanged")):
        with pytest.raises(RuntimeError, match=msg):
            dv.test2_guard(*args)


# ---------------------------------------------------------------- the whole pipeline, tiny
@pytest.mark.slow
def test_pipeline_end_to_end_on_a_few_dev_paths(tmp_path):
    """Placeholder settings, dev paths in place of train and val. Checks plumbing, not results."""
    cal_s, run_s = script("calibrate_diverse"), script("run_diverse")
    n = 24
    res = [cal_s.job((s, SPLIT, n, AGENTS)) for s in EW.phase2_scenarios]
    cal = cal_s.calibrate([r | {"split": sp} for sp in ("train", "val") for r in res], EW)
    assert set(cal["models"]) == set(dv.model_specs())
    g = {"inverse_uncertainty": 1.0, "exp_weights": 1.0, "disagreement_gated": 0.5}
    f = dv.frozen_p1()
    sel = {"agents": AGENTS, "allocators": {"P1": f["allocators"], "P2": g, "P3": g},
           "comparator": {"P1": f["comparator"], "P2": "vol_target", "P3": "fixed_mix"}}
    out = []
    for s in AL.eval_scenarios:
        out.append(run_s.scenario_job((s, SPLIT, n, sel, cal, str(tmp_path), False)))
    auc = pd.concat([run_s.auroc_job((s, str(tmp_path), EW.detection_control)) for s in AL.eval_scenarios])
    prec = pd.concat([run_s.precursor_job((s, str(tmp_path), EW.precursor_control, EW.precursor_window))
                      for s in EW.precursor_scenarios])
    h2 = pd.concat([r["h2"] for r in out])
    assert set(h2.allocator) == set(ALLOCATOR_FAMILIES) and set(h2.population) == {"P1", "P2", "P3"}
    for v in (dv.h2_verdict(h2), dv.h3_verdict(auc, prec), dv.diversity_verdict(h2, auc)):
        assert v["parts"]
    assert auc.auroc.between(0, 1).all() and set(auc.event) == {"primary", "bear_to_bull"}
    assert all(len(r["sensitivity"]) == 9 for r in out)
