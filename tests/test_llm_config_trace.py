"""Phase 5 config validation and hashes, trace tables, write-once run directories."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bench.agents import load_agents_config
from bench.config import load_config
from bench.env import simulate
from bench.llm import mock
from bench.llm import trace as trace_mod
from bench.llm.config import ROOT, from_dict, load_phase5_config
from bench.llm.trace import TraceBuffer, failure_summary, load_llm_run, write_llm_run
from conftest import SPLIT, cfg_of
from llm_helpers import P5, make_agent, run

RAW = yaml.safe_load((ROOT / "configs" / "phase5.yaml").read_text(encoding="utf-8"))


def raw(**sections):
    out = json.loads(json.dumps(RAW))
    for path, v in sections.items():
        a, b = path.split("__")
        out[a][b] = v
    return out


def test_default_config_loads_and_is_consistent_with_earlier_phases():
    agents = load_agents_config(ROOT / "configs" / "agents.yaml")
    assert P5.agent.warmup_pi == agents.warmup_pi                   # same warm-up allocation as every Phase 2 agent
    for s in P5.experiment.scenarios:
        load_config(ROOT / "configs" / f"{s}.yaml")
    assert P5.experiment.pilot.split == "dev" and P5.experiment.final.split == "test3"      # D-086
    assert P5.agent.first_decision % P5.agent.decision_interval == 0
    assert dict(P5.experiment.min_effect)["auroc"] == 0.01          # D-066


def test_round_trip_through_to_dict_keeps_the_hash():
    again = from_dict(P5.to_dict())
    assert again == P5 and again.hash == P5.hash and again.agent_hash == P5.agent_hash


def test_agent_hash_covers_prompt_settings_only():
    exp = replace(P5.experiment, final=replace(P5.experiment.final, n_paths=30), repeat_paths=5)
    other = replace(P5, experiment=exp)
    assert other.hash != P5.hash and other.agent_hash == P5.agent_hash       # run size never invalidates the cache
    llm = replace(P5, llm=replace(P5.llm, model_version="other"))
    assert llm.hash != P5.hash and llm.agent_hash == P5.agent_hash          # model identity is in the request instead
    for change in ({"use_tools": False}, {"use_memory": False}, {"use_uncertainty": False}, {"mode": "hybrid"},
                   {"history_window": 42}, {"decision_interval": 42, "first_decision": 42}):
        assert P5.with_agent(**change).agent_hash != P5.agent_hash, change


@pytest.mark.parametrize("path, value", [
    ("agent__mode", "ensemble"), ("agent__decision_interval", 0), ("agent__first_decision", 30),
    ("agent__first_decision", 0), ("agent__warmup_pi", 2.0), ("agent__history_window", 1),
    ("agent__max_turns", 1), ("agent__max_retries", -1), ("agent__max_calls_per_turn", 0),
    ("agent__memory_k", -1), ("agent__regime_min_returns", 5), ("agent__mu_bounds", [1.0, -1.0]),
    ("agent__sigma_bounds", [0.0, 1.0]), ("agent__sigma_bounds", [0.5]),
    ("llm__backend", "openai"), ("llm__temperature", -0.1),
    ("experiment__scenarios", []), ("experiment__scenarios", ["e0_base", "e0_base"]),
    ("experiment__pilot", {"split": "test", "n_paths": 5}), ("experiment__pilot", {"split": "test2", "n_paths": 5}),
    ("experiment__pilot", {"split": "test3", "n_paths": 5}),
    ("experiment__final", {"split": "val", "n_paths": 40}), ("experiment__final", {"split": "test", "n_paths": 40}),
    ("experiment__final", {"split": "test3", "n_paths": 19}), ("experiment__final", {"split": "test3", "n_paths": 41}),
    ("experiment__pilot", {"split": "dev", "n_paths": 1}), ("experiment__repeat_paths", 41),
])
def test_invalid_settings_are_rejected(path, value):
    with pytest.raises(ValueError):
        from_dict(raw(**{path: value}))


def test_unknown_or_missing_keys_are_rejected():
    r = raw()
    r["agent"]["surprise"] = 1
    with pytest.raises(ValueError, match="agent keys differ"):
        from_dict(r)
    r = raw()
    del r["llm"]["model"]
    with pytest.raises(ValueError, match="llm keys differ"):
        from_dict(r)
    r = raw()
    r["extra"] = 1
    with pytest.raises(ValueError, match="unknown top-level"):
        from_dict(r)
    r = raw()
    r["experiment"]["surprise"] = 1
    with pytest.raises(ValueError, match="unknown experiment"):
        from_dict(r)


def test_tools_on_need_room_for_a_tool_turn_and_a_submit_turn():
    assert P5.with_agent(use_tools=False, max_turns=1)               # allowed without tools
    with pytest.raises(ValueError):
        P5.with_agent(use_tools=True, max_turns=1)


@pytest.fixture()
def finished(tmp_path):
    m = simulate(cfg_of("e1_crash"), SPLIT, 3)
    agent, _ = make_agent(tmp_path, mock.flaky(mock.merton_via_tools(), 7))
    ro = run(m, agent)
    return m, ro, agent, tmp_path


def test_run_directory_round_trip(finished):
    m, ro, agent, tmp = finished
    d = write_llm_run(m, ro, agent.trace, P5, agent.name, "mock", root=tmp / "runs")
    got = load_llm_run(d)
    frames = agent.trace.frames()
    for name in ("decisions", "turns", "tool_calls"):
        pd.testing.assert_frame_equal(got[name], frames[name], check_dtype=False)
    meta = got["meta"]
    assert meta["agent_hash"] == P5.agent_hash and meta["phase5_config_hash"] == P5.hash
    assert meta["temperature"] == 0.0 and meta["temperature_controlled"] is False
    assert meta["scenario"] == "e1_crash" and meta["split"] == SPLIT and meta["backend"] == "mock"
    assert meta["paths"] == [int(p) for p in m.paths] and meta["failure_summary"] == failure_summary(frames)
    pol = got["policies"]
    assert len(pol) == m.n_paths * m.n_steps and np.allclose(pol.pi.to_numpy().reshape(m.n_paths, -1), ro.pi)


def test_runs_are_write_once(finished, monkeypatch):
    m, ro, agent, tmp = finished

    class Frozen:
        @staticmethod
        def now(tz=None):
            from datetime import datetime
            return datetime(2026, 11, 21, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(trace_mod, "datetime", Frozen)
    write_llm_run(m, ro, agent.trace, P5, agent.name, "mock", root=tmp / "runs")
    with pytest.raises(FileExistsError):
        write_llm_run(m, ro, agent.trace, P5, agent.name, "mock", root=tmp / "runs")


def test_failure_summary_counts_match_the_tables(finished):
    _, _, agent, _ = finished
    f = agent.trace.frames()
    s = failure_summary(f)
    d, t, c = f["decisions"], f["turns"], f["tool_calls"]
    assert s["n_decisions"] == len(d) and s["n_model_calls"] == len(t)
    assert s["fallback_rate"] == d.fallback.mean() and s["invalid_reply_rate"] == (~t.valid).mean()
    assert s["tool_error_rate"] == c.is_error.mean() and 0 < s["invalid_reply_rate"] < 1
    assert d.n_invalid.sum() == (~t.valid).sum()                     # every invalid reply is attributed to a decision
    assert d.n_tool_calls.sum() == len(c) and d.n_turns.sum() == len(t)
    assert (d.groupby(["path", "t"]).size() == 1).all()


def test_empty_trace_summarises_without_error():
    s = failure_summary(TraceBuffer().frames())
    assert s["n_decisions"] == 0 and np.isnan(s["fallback_rate"]) and np.isnan(s["invalid_reply_rate"])
