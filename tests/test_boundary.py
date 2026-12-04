"""The H4 experiment of D-087: prediction, pieces, pass rules, guards and the resumable runner. dev and train seeds only."""

import json
import sys
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

from bench import boundary as bd
from bench.env import simulate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_boundary as rb  # noqa: E402
import run_phase5 as rp  # noqa: E402


# ------------------------------------------------------------------ prediction
@pytest.mark.parametrize("a", [0.02, 0.5, 2.0, 16.0])
def test_window_average_has_the_known_moments(a):
    x, w = bd.window_average(a)
    assert w.sum() == pytest.approx(1) and (w >= 0).all()
    b = 2 * a                                                  # autocorrelation exp(-2 |s| / tau)
    assert w @ x == pytest.approx((1 - np.exp(-b)) / b)
    assert w @ x**2 == pytest.approx(2 * (b - 1 + np.exp(-b)) / b**2)


def test_clipped_moments_against_quadrature():
    z, w = np.polynomial.legendre.leggauss(4000)
    z, w = 12 * z, 12 * w * np.exp(-72 * z**2) / np.sqrt(2 * np.pi)
    for m, s, hi in ((0.1, 0.5, 0.3), (-2.0, 1.0, 0.3), (0.25, 3.0, 1.0)):
        y = np.clip(m + s * z, 0, hi)
        assert bd.clipped_moments(m, s, hi) == pytest.approx((w @ y, w @ y**2), abs=2e-3)


def test_threshold_without_limits_is_the_closed_form():
    f = minimize_scalar(lambda a: -((1 - np.exp(-a)) / a - np.exp(-a)), bounds=(0.1, 10), method="bounded")
    S = 4 / -f.fun
    assert S == pytest.approx(13.4037, abs=1e-3)
    for d in (0.5, 2.0):                                       # the same d^2 tau for every d
        tau = S / d**2
        assert bd.predicted_gain(d, tau, f.x * tau / 2, hi=np.inf) == pytest.approx(0, abs=1e-9)
        assert bd.predicted_gain(d, 1.1 * tau, f.x * 1.1 * tau / 2, hi=np.inf) > 0


def test_code_reproduces_the_registered_prediction():
    for c in bd.CELLS:
        assert bd.predict(c)[0] == pytest.approx(bd.PREDICTION[c], abs=2e-4)


def test_deciding_markets_are_the_registered_ones():
    assert [len(bd.deciding(s)) for s in ("win", "lose", "strong")] == [12, 5, 10]
    used = set(bd.deciding("win")) | set(bd.deciding("lose"))
    assert len(bd.CELLS) == 25 and not used & {tuple(c) for c in bd.CFG["seen_on_dev"]}
    assert not used & {(1.0, 1.0), (1.5, 0.25)}


# ------------------------------------------------------------------ markets and pieces
def test_market_parameters():
    cfg = bd.market_config((2.0, 0.5))
    assert cfg.regime.mu == pytest.approx((0.28, -0.12)) and cfg.regime.expected_duration == (126, 126)
    sr = (np.array(cfg.regime.mu) - cfg.market.r) / np.array(cfg.regime.sigma)
    assert sr[0] - sr[1] == pytest.approx(2) and sr.mean() == pytest.approx(0.25)


def test_growth_by_hand():
    m = simulate(bd.market_config((1.0, 1.0)), "dev", 2)
    want = [np.mean([0.03 + 0.5 * (mu - 0.03) - 0.5 * 0.25 * 0.04 for mu in m.schedule.mu[i, bd.B:]]) for i in range(2)]
    assert bd.growth(np.full(m.log_ret.shape, 0.5), m) == pytest.approx(want)


def small_market(paths):
    cfg = bd.market_config((2.0, 0.25)).replace_market(n_steps=620)
    return simulate(cfg, "dev", paths=np.asarray(paths))


@pytest.mark.parametrize("fam", ["rolling_merton", "trend", "bocpd", "hmm_online", "oracle"])
def test_blocks_give_the_result_of_one_long_run(fam):
    v = 126 if fam != "hmm_online" else 252
    whole = bd.compute(small_market(range(6)), fam, v)
    parts = [bd.compute(small_market(p), fam, v) for p in (range(0, 2), range(2, 6))]
    for k in whole:
        np.testing.assert_allclose(np.concatenate([p[k] for p in parts]), whole[k], atol=1e-6, err_msg=k)


def test_pieces_cover_every_setting_and_path_once():
    p = bd.pieces("train", None)
    assert len(set(p)) == len(p) == 25 * (6 + 6 + 6 + 1) * 4
    sel = {bd.cell_name(c): dict(rolling_merton=21, trend=21, bocpd=42, hmm_online=252) for c in bd.CELLS}
    f = bd.pieces("test3", sel)
    assert len(set(f)) == len(f) == 25 * 5 * 8
    assert np.array_equal(np.concatenate(bd.blocks(1000)), np.arange(1000))


def test_choose_takes_the_best_value_and_the_first_on_ties():
    s = {f: {v: 0.0 for v in g} for f, g in bd.GRID.items()}
    s["trend"][126], s["bocpd"][252] = 0.2, 0.1
    sel = bd.choose(s)
    assert sel["trend"] == 126 and sel["bocpd"] == 252 and sel["rolling_merton"] == 21 and sel["best_single"] == "trend"


# ------------------------------------------------------------------ pass rules
def table(wrong=(), ew_diff=-0.01):
    """Every agent exactly right, except (policy, cell) in `wrong`."""
    rows = []
    for c in bd.CELLS:
        s = np.sign(bd.PREDICTION[c])
        for a, b in bd.PAIRS:
            d = ew_diff if b == "best_single" else (-s if (a, c) in wrong else s) * 0.01
            rows.append({"gap": c[0], "tau": c[1], "policy": a, "against": b, "diff": d, "lo": d - 0.001, "hi": d + 0.001})
    return pd.DataFrame(rows)


def names(t):
    v = bd.verdicts(t)
    return [v[h]["verdict"] for h in ("H4a", "H4b", "H4c")]


def test_all_correct_is_supported():
    assert names(table()) == ["supported"] * 3


def test_limits_of_the_rules():
    win, lose = bd.deciding("win"), bd.deciding("lose")

    def w(f, n_win, n_lose):
        return [(f, c) for c in win[:n_win] + lose[:n_lose]]
    assert names(table(w("rolling_merton", 1, 0)))[0] == "supported"
    assert names(table(w("rolling_merton", 2, 0)))[0] == names(table(w("rolling_merton", 0, 1)))[0] == "not supported"
    assert names(table(w("trend", 2, 1)))[1] == "supported"
    assert names(table(w("trend", 3, 0)))[1] == names(table(w("bocpd", 0, 2)))[1] == "partly supported"
    assert names(table(w("trend", 3, 0) + w("bocpd", 0, 2)))[1] == "not supported"
    assert names(table(w("hmm_online", 12, 5))) == ["supported"] * 3               # the HMM never enters a verdict


def test_always_answering_win_is_not_enough():
    t = table([(f, c) for f in ("rolling_merton", "trend", "bocpd") for c in bd.deciding("lose")])
    assert names(t)[:2] == ["not supported"] * 2


def test_an_interval_that_includes_zero_is_not_correct():
    t = table()
    t.loc[t.policy == "trend", ["lo", "hi"]] = [-0.1, 0.1]
    assert names(t)[1] == "partly supported"


def test_ensemble_rule_needs_the_minimum_effect():
    assert names(table(ew_diff=-0.0019))[2] == names(table(ew_diff=0.01))[2] == "not supported"


def test_markets_outside_the_verdict_do_not_matter():
    out = [c for c in bd.CELLS if c not in bd.deciding("win") + bd.deciding("lose")]
    assert len(out) == 8 and names(table([(f, c) for f in bd.ADAPTIVE for c in out])) == ["supported"] * 3


# ------------------------------------------------------------------ guards
STATE = {"commit": "x", "clean": True, "trees": {"src": "1", "configs": "1", "scripts": "1"}}


def test_guard():
    sel, dev = {"a": 1}, {"settings": {"a": 1}}
    rb.guard("tune", STATE, None, None, None, False)
    rb.guard("final", STATE, STATE, sel, dev, False)
    bad = [("final", STATE, None, sel, dev, True), ("final", STATE | {"clean": False}, None, sel, dev, False),
           ("final", STATE, STATE | {"trees": {"src": "2"}}, sel, dev, False), ("final", STATE, None, sel, None, False),
           ("final", STATE, None, sel, {"settings": {"a": 2}}, False), ("dev", STATE, None, None, None, False),
           ("tune", STATE, None, sel, None, True)]
    for b in bad:
        with pytest.raises(RuntimeError):
            rb.guard(*b)


def test_the_withdrawn_llm_experiment_cannot_use_test3(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["run_phase5.py", "--stage", "final", "--exchange", str(tmp_path)])
    with pytest.raises(SystemExit, match="D-087"):
        rp.main()


# ------------------------------------------------------------------ the whole chain, tiny, stopped and continued
class Inline:
    """Runs each job at once in this process, so the small test settings apply. Ctrl+C after `stop` jobs."""
    stop, jobs, _processes = None, 0, None

    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def shutdown(self, *a, **k): pass
    def map(self, f, xs): return [f(x) for x in xs]

    def submit(self, f, x):
        if Inline.stop is not None and Inline.jobs >= Inline.stop:
            raise KeyboardInterrupt
        Inline.jobs += 1
        r = Future()
        r.set_result(f(x))
        return r


def test_stopped_and_continued_run_equals_one_run(monkeypatch, tmp_path, capsys):
    cells = [(3.0, 0.25), (2.0, 0.25)]
    monkeypatch.setattr(bd, "CELLS", cells)
    monkeypatch.setattr(bd, "BLOCK", 6)
    monkeypatch.setattr(bd, "GRID", {"fixed_mix": [0.5, 1.25], "rolling_merton": [63, 126], "trend": [63], "bocpd": [42],
                                     "hmm_online": [252]})
    monkeypatch.setitem(bd.CFG, "markets", bd.CFG["markets"] | {"n_steps": 900})
    monkeypatch.setitem(bd.CFG, "splits", {"train": 12, "dev": 12, "test3": 12})
    monkeypatch.setattr(rb, "ProcessPoolExecutor", Inline)
    monkeypatch.setattr(Inline, "jobs", 0)
    monkeypatch.setattr(Inline, "stop", None)

    def stage(name, where, minutes=None):
        d = tmp_path / where
        d.mkdir(exist_ok=True)
        return rb.run_stage(name, d / "runs", d / "evals", d / "sel.yaml", 2, minutes, STATE)

    def both(where):
        return [pd.read_parquet(tmp_path / where / "evals" / "boundary_dev" / f"{k}.parquet") for k in ("gains", "detection")]

    assert stage("tune", "one") == 0 and stage("dev", "one") == 0
    # the same work, interrupted in both stages
    assert stage("tune", "cut", minutes=0) == 3 and not (tmp_path / "cut" / "sel.yaml").exists()
    monkeypatch.setattr(Inline, "stop", Inline.jobs + 5)
    assert stage("tune", "cut") == 3 and len(list((tmp_path / "cut").rglob("*.npz"))) == 5
    monkeypatch.setattr(Inline, "stop", None)
    assert stage("tune", "cut") == 0
    monkeypatch.setattr(Inline, "stop", Inline.jobs + 3)
    capsys.readouterr()
    assert stage("dev", "cut") == 3
    assert "verdict" not in capsys.readouterr().out and not (tmp_path / "cut" / "evals").exists()      # nothing shown early
    monkeypatch.setattr(Inline, "stop", None)
    assert stage("dev", "cut") == 0
    assert (tmp_path / "one" / "sel.yaml").read_text() == (tmp_path / "cut" / "sel.yaml").read_text()
    for a, b in zip(both("one"), both("cut")):
        pd.testing.assert_frame_equal(a, b)
    assert not list(tmp_path.rglob("*.tmp"))
    assert json.loads((tmp_path / "cut/evals/boundary_dev/verdicts.json").read_text())["markets"]["win"] == 2
    with pytest.raises(RuntimeError, match="already"):
        stage("tune", "cut")
    with pytest.raises(RuntimeError, match="already"):
        stage("dev", "cut")
