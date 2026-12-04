"""H4 measures, pass rules and the stage runner (D-086). No real model is called."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench import h4
from bench.llm.backends import FileExchangeBackend, MockBackend
from bench.llm.cache import LLMCache
from bench.llm.config import load_phase5_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase5 as rp  # noqa: E402

P5 = load_phase5_config()
MIN = dict(P5.experiment.min_effect)


# ------------------------------------------------------------------ measures
def test_measures_by_hand():
    m = np.array([[[9.0, 0.2, 0.2]], [[9.0, 0.6, 0.6]], [[9.0, 1.0, 1.0]]])       # one path, step 0 is burn-in
    ref = np.array([[0.0, 0.6, 2.0]])
    out = h4.measures(m, ref, 1)
    assert out["disagreement"][0] == pytest.approx(np.std([0.2, 0.6, 1.0]))
    # step 1: members err by .4, 0, .4 around the optimum, the average is exact; step 2: all on one side, no gain
    assert out["benefit"][0] == pytest.approx((0.8 / 3 + 0.0) / 2)
    assert out["ew_policy_error"][0] == pytest.approx((0.0 + 1.4) / 2)


def test_benefit_is_never_negative_and_squared_error_would_repeat_disagreement():
    rng = np.random.default_rng(0)
    m, ref = rng.uniform(0, 1.5, (3, 20, 50)), rng.uniform(0, 1.5, (20, 50))
    assert (h4.measures(m, ref, 0)["benefit"] >= -1e-12).all()
    sq = ((m - ref) ** 2).mean(0) - (m.mean(0) - ref) ** 2
    np.testing.assert_allclose(sq, m.std(0) ** 2, atol=1e-12)                       # why D-086 uses absolute error


def test_hold_acts_only_on_decision_days():
    pi = np.arange(50.0)[None]
    h = h4.hold(pi, 21, 21)[0]
    assert (h[:21] == 0).all() and (h[21:42] == 21).all() and (h[42:] == 42).all()


def test_schedule_control_changes_only_the_classical_agents():
    pi = {k: np.random.default_rng(i).uniform(size=(2, 60)) for i, k in enumerate((*h4.LLM_AGENTS, *h4.CLASSICAL))}
    x = h4.on_schedule(pi, "held", 21, 21)
    assert all(x[k] is pi[k] for k in h4.LLM_AGENTS) and all(not np.array_equal(x[k], pi[k]) for k in h4.CLASSICAL)
    with pytest.raises(ValueError):
        h4.on_schedule(pi, "weekly", 21, 21)


def test_groups_are_the_registered_ones():
    assert h4.GROUPS == {"Same": ("llm", "llm_notools", "llm_hybrid"), "Mixed": ("llm", "rolling_merton", "hmm_online"),
                         "Mixed2": ("llm", "trend", "bocpd")}


# ------------------------------------------------------------------ verdict
def tab(A=(0.05, 0.02, 0.08), B=(0.05, 0.02, 0.08), **override):
    rows = []
    for sc in ("e2a_regime", "e2b_regime"):
        for sch in h4.SCHEDULES:
            for g in ("Mixed", "Mixed2"):
                for m in h4.MEASURES:
                    d = A if m == "disagreement" else B
                    d = override.get(f"{g}_{sc[:3]}_{sch}_{m}", d)
                    rows.append({"scenario": sc, "schedule": sch, "group": g, "measure": m, "diff": d[0], "lo": d[1], "hi": d[2]})
    return pd.DataFrame(rows)


UNCLEAR, SMALL, BAD = (0.01, -0.02, 0.04), (0.005, 0.001, 0.015), (-0.05, -0.08, -0.02)


@pytest.mark.parametrize("table, expected", [
    (tab(), "supported"),
    (tab(B=UNCLEAR), "partly supported"), (tab(A=BAD), "partly supported"),
    (tab(A=UNCLEAR, B=UNCLEAR), "inconclusive"), (tab(A=SMALL, B=UNCLEAR), "inconclusive"),
    (tab(A=SMALL, B=BAD), "not supported"),
    (tab(A=(0.015, 0.005, 0.03), B=BAD), "inconclusive"),                 # clear of 0 but below the minimum effect
    (tab(Mixed_e2b_held_disagreement=UNCLEAR), "partly supported"),       # both scenarios and both schedules are needed
    (tab(Mixed_e2a_held_benefit=UNCLEAR), "partly supported"),
    (tab(Mixed_e2b_daily_benefit=BAD, Mixed_e2b_held_benefit=BAD), "supported"),      # e2b benefit never decides
    (tab(A=UNCLEAR, B=UNCLEAR, Mixed_e2b_held_disagreement=SMALL, Mixed_e2a_daily_benefit=SMALL), "not supported"),
])
def test_verdict_rules(table, expected):
    assert h4.verdict(table, MIN)["verdict"] == expected


def test_mixed2_never_enters_the_verdict():
    t = tab()
    u = t.copy()
    u.loc[u.group == "Mixed2", ["diff", "lo", "hi"]] = BAD
    assert h4.verdict(t, MIN) == h4.verdict(u, MIN) == h4.verdict(t[t.group == "Mixed"], MIN)


def test_verdict_refuses_missing_or_undefined_rows():
    t = tab()
    with pytest.raises(ValueError):
        h4.verdict(t[t.schedule == "daily"], MIN)
    t.loc[(t.group == "Mixed") & (t.measure == "benefit"), "lo"] = np.nan
    with pytest.raises(ValueError):
        h4.verdict(t, MIN)


def test_comparison_is_mixed_minus_same_paired_on_paths():
    rng = np.random.default_rng(1)
    base = rng.normal(size=30)
    f = [pd.DataFrame({"scenario": "s", "schedule": "daily", "group": g, "path": np.arange(30)} | {m: base + d for m in h4.MEASURES})
         for g, d in (("Same", 0.0), ("Mixed", 0.3), ("Mixed2", -0.1))]
    f[1] = f[1].sample(frac=1, random_state=0)                            # row order must not matter
    t = h4.comparison_table(pd.concat(f))
    for g, d in (("Mixed", 0.3), ("Mixed2", -0.1)):
        np.testing.assert_allclose(t[t.group == g][["diff", "lo", "hi"]].to_numpy(), d, atol=1e-12)
    f[1] = f[1][f[1].path > 0]
    with pytest.raises(ValueError):
        h4.comparison_table(pd.concat(f))


# ------------------------------------------------------------------ stages and guards
def test_plan():
    assert rp.plan("pilot1", P5) == ("dev", 5, [("e2b_regime", "llm", 0)])
    assert rp.plan("repeats", P5) == ("dev", 10, [("e2b_regime", "llm", 0), ("e2b_regime", "llm", 1)])
    split, n, jobs = rp.plan("final", P5)
    assert (split, n) == ("test3", 40) and len(jobs) == 6 and rp.plan("pilot2", P5) == ("dev", 5, jobs)


def mark(evals, stage, cfg=P5, rate=0.0):
    d = rp.stage_dir(evals, stage, cfg)
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"max_fallback_rate": rate}))


def test_stage_order(tmp_path):
    rp.check_order("pilot1", P5, tmp_path)
    for s in ("pilot2", "repeats", "final"):
        with pytest.raises(RuntimeError, match="needs a finished pilot1"):
            rp.check_order(s, P5, tmp_path)
    mark(tmp_path, "pilot1")
    with pytest.raises(RuntimeError, match="already finished"):
        rp.check_order("pilot1", P5, tmp_path)
    mark(tmp_path, "pilot2")
    with pytest.raises(RuntimeError, match="repeats"):
        rp.check_order("final", P5, tmp_path)
    mark(tmp_path, "repeats")
    rp.check_order("final", P5, tmp_path)
    other = replace(P5, llm=replace(P5.llm, model="another-model"))       # a new model starts the experiment again
    with pytest.raises(RuntimeError, match="needs a finished pilot1"):
        rp.check_order("final", other, tmp_path)
    mark(tmp_path, "final")
    for cfg in (P5, other):
        with pytest.raises(RuntimeError, match="used once"):
            rp.check_order("final", cfg, tmp_path)


@pytest.mark.parametrize("rate, ok", [(0.05, True), (0.06, False), (float("nan"), False)])
def test_pilot_gate(tmp_path, rate, ok):
    mark(tmp_path, "pilot1", rate=rate)
    if ok:
        rp.check_order("pilot2", P5, tmp_path)
    else:
        with pytest.raises(RuntimeError, match="fell back"):
            rp.check_order("pilot2", P5, tmp_path)


def test_final_guard():
    st = {"clean": True, "trees": {"src": "a"}}
    at = {"tag": rp.tag(P5), "n_paths": 40, "code": {"trees": {"src": "a"}}}
    rp.final_guard(P5, st, None)
    rp.final_guard(P5, st, at)
    with pytest.raises(RuntimeError, match="commit"):
        rp.final_guard(P5, st | {"clean": False}, None)
    for bad in (at | {"tag": "x"}, at | {"n_paths": 20}, at | {"code": {"trees": {"src": "b"}}}):
        with pytest.raises(RuntimeError, match="unchanged"):
            rp.final_guard(P5, st, bad)


# ------------------------------------------------------------------ whole stages, fake answers
def small(n=3):
    e = P5.experiment
    cfg = P5.with_agent(decision_interval=126, first_decision=126)
    return replace(cfg, experiment=replace(e, pilot=replace(e.pilot, n_paths=n), repeat_paths=n))


def test_rounds_through_files_equal_one_direct_run(tmp_path):
    cfg = small()
    rp.run_stage("pilot2", cfg, "dev", tmp_path / "e1", tmp_path / "r1", lambda k: MockBackend(
        rp.MOCK_POLICY[k], cfg.llm.model, cfg.llm.model_version), LLMCache(tmp_path / "c1"), {})

    reqs = {}

    class Files(FileExchangeBackend):
        """The real exchange; also remembers each request so the test can answer it like a model would."""
        def __init__(self, name):
            super().__init__(tmp_path / "ex", cfg.llm.model, cfg.llm.model_version)
            self.agent = name

        def complete(self, req):
            reqs[req.key] = (self.agent, req)
            return super().complete(req)

    rounds = 0
    while True:
        pending = rp.run_stage("pilot2", cfg, "dev", tmp_path / "e2", tmp_path / "r2", Files, LLMCache(tmp_path / "c2"), {})
        if not pending:
            break
        rounds += 1
        assert rounds < 20 and not (tmp_path / "e2").exists() and not (tmp_path / "r2").exists()   # nothing written early
        for k in pending:
            a, req = reqs[k]
            (tmp_path / "ex" / "responses" / f"{k}.txt").write_text(rp.MOCK_POLICY[a](req), encoding="utf-8")
    assert rounds > 4
    d1, d2 = (rp.stage_dir(tmp_path / e, "pilot2", cfg) for e in ("e1", "e2"))
    for t in ("per_path", "comparisons", "agents", "correlations", "detection", "failures"):
        pd.testing.assert_frame_equal(pd.read_parquet(d1 / f"{t}.parquet"), pd.read_parquet(d2 / f"{t}.parquet"))
    assert rp.finished(d2)["model_calls"] == rp.finished(d1)["model_calls"] == len(LLMCache(tmp_path / "c2").keys())
    assert not (d2 / "verdict.json").exists()                              # a pilot never gets a verdict


def test_repeats_ask_the_same_question_again(tmp_path):
    cfg, be = small(), []

    def backend(k):
        pi = 0.3 + 0.2 * len(be)                                            # the second run answers differently
        be.append(MockBackend(lambda req: rp.mock.reply_execute(pi), cfg.llm.model, cfg.llm.model_version))
        return be[-1]
    rp.run_stage("repeats", cfg, "dev", tmp_path / "e", tmp_path / "r", backend, LLMCache(tmp_path / "c"), {})
    r = pd.read_parquet(rp.stage_dir(tmp_path / "e", "repeats", cfg) / "repeats.parquet").iloc[0]
    assert r.mean_abs_diff == pytest.approx(0.2) and r.share_identical == 0.0
    assert be[0].requests[0].wire() == be[1].requests[0].wire() and be[0].requests[0].key != be[1].requests[0].key
