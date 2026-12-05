"""The E3/E4 agent run of D-089: pieces, guards, selection, tables and checks, on a tiny version."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_boundary as rb  # noqa: E402
import run_hidden as rh  # noqa: E402
from bench import hidden_run as hr  # noqa: E402
from bench.config import _read_yaml, from_dict  # noqa: E402
from test_boundary import Inline  # noqa: E402

STATE = {"commit": "abc", "clean": True, "trees": {"src": "1", "configs": "2", "scripts": "3"}}


def test_run_config_is_the_registered_one():
    assert hr.MARKETS == ["e3_regime_jump", "e4_stochvol"] and hr.B == 504 and hr.BLOCK == 125
    assert hr.CFG["splits"] == {"train": 500, "test4": 1000}
    b = _read_yaml(hr.ROOT / "configs" / "boundary.yaml")["agents"]
    assert hr.GRID == b                                                  # the H4 grids
    assert hr.CFG["checks"] == {"k1_tol": 1e-12, "k2_tol": 1e-8}


def test_pieces_cover_the_grid_on_train_and_the_choice_plus_oracles_on_test4():
    tr = hr.pieces("train", None)
    assert len(tr) == 2 * 4 * (6 + 6 + 6 + 1) and tr[0][2] == "hmm_online"
    sel = {mk: {"rolling_merton": 63, "trend": 126, "bocpd": 42, "hmm_online": 252} for mk in hr.MARKETS}
    te = hr.pieces("test4", sel)
    assert len(te) == 2 * 8 * 5 and {p[2] for p in te} == {"hmm_online", "bocpd", "rolling_merton", "trend", "oracles"}


def test_choose_takes_the_first_best_value_and_the_best_adaptive_agent():
    s = {"fixed_mix": {0.5: 0.04, 1.0: 0.05, 1.5: 0.05}, "rolling_merton": {21: 0.01, 63: 0.06},
         "trend": {21: 0.07}, "bocpd": {42: 0.02}, "hmm_online": {252: 0.0}}
    c = hr.choose(s)
    assert c["fixed_mix"] == 1.0 and c["rolling_merton"] == 63 and c["best_single"] == "trend"


@pytest.mark.parametrize("stage, kw, msg", [
    ("tune", dict(done=True), "already chosen"),
    ("final", dict(done=True), "used once"),
    ("final", dict(state=STATE | {"clean": False}), "commit"),
    ("final", dict(attempt={"trees": {"src": "x"}}), "changed"),
    ("final", dict(selection=None), "tune first"),
])
def test_guard_refuses(stage, kw, msg):
    a = dict(state=STATE, attempt=None, selection={"x": 1}, done=False) | kw
    with pytest.raises(RuntimeError, match=msg):
        rh.guard(stage, a["state"], a["attempt"], a["selection"], a["done"])


def test_tiny_run_end_to_end(monkeypatch, tmp_path):
    """Both stages on 6 paths of 700 days, with a stop in the middle; the K checks pass and the tables are sane."""
    def short(name):
        r = _read_yaml(hr.ROOT / "configs" / f"{name}.yaml")
        r["market"]["n_steps"] = 700
        return from_dict(r)
    monkeypatch.setattr(hr, "market_config", short)
    monkeypatch.setattr(hr, "BLOCK", 3)
    monkeypatch.setattr(hr, "GRID", {"fixed_mix": [0.5, 1.0], "rolling_merton": [63], "trend": [63, 126],
                                     "bocpd": [42], "hmm_online": [252]})
    monkeypatch.setitem(hr.CFG, "splits", {"train": 6, "test4": 6})
    monkeypatch.setattr(rh, "SPLIT", {"tune": "train", "final": "dev"})
    monkeypatch.setitem(hr.CFG["splits"], "dev", 6)
    monkeypatch.setattr(rb, "ProcessPoolExecutor", Inline)
    monkeypatch.setattr(Inline, "jobs", 0)
    monkeypatch.setattr(Inline, "stop", None)
    runs, evals, sel = tmp_path / "runs", tmp_path / "evals", tmp_path / "sel.yaml"
    assert rh.run_stage("tune", runs, evals, sel, 2, None, STATE) == 0
    with pytest.raises(RuntimeError, match="already chosen"):
        rh.run_stage("tune", runs, evals, sel, 2, None, STATE)
    monkeypatch.setattr(Inline, "stop", Inline.jobs + 3)
    assert rh.run_stage("final", runs, evals, sel, 2, None, STATE) == 3 and not (evals / "hidden_final").exists()
    monkeypatch.setattr(Inline, "stop", None)
    assert rh.run_stage("final", runs, evals, sel, 2, None, STATE) == 0
    with pytest.raises(RuntimeError, match="used once"):
        rh.run_stage("final", runs, evals, sel, 2, None, STATE)
    chk = json.loads((evals / "hidden_final" / "checks.json").read_text())
    assert all(chk[mk]["K1"]["passed"] and chk[mk]["K2"]["passed"] for mk in hr.MARKETS)
    t = pd.read_parquet(evals / "hidden_final" / "results.parquet")
    r = t.set_index(["market", "policy"])
    for mk in hr.MARKETS:
        assert r.loc[(mk, "oracle_matched"), "share_of_matched_gain"] == pytest.approx(1)
        assert r.loc[(mk, "fixed_mix"), "vs_fixed"] == 0
        assert r.loc[(mk, "hmm_true"), "vs_matched"] == pytest.approx(0, abs=1e-9)
        assert r.loc[(mk, "oracle_full"), "score"] >= r.loc[(mk, "oracle_matched"), "score"]
    assert not list(tmp_path.rglob("*.tmp"))
    import report_hidden
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert report_hidden.main(evals / "hidden_final") == 0
    text = buf.getvalue()
    assert text.count("| pass") == 4 and "FAIL" not in text and "## e4_stochvol" in text and "(b) E3" in text
