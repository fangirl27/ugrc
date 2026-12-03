"""LLM agent loop: timing, replay, failures, ablations, hybrid mode, and the pending-answers protocol."""

import json
import re

import numpy as np
import pytest

from bench.agents import RollingMerton, rolling_estimates
from bench.env import simulate
from bench.llm import mock
from bench.llm.agent import agent_name
from bench.llm.backends import FileExchangeBackend, MockBackend, PendingResponses
from bench.llm.mock import reply_calls, reply_execute
from bench.llm.prompts import FORBIDDEN_TERMS
from bench.llm.tools import final_allocation
from bench.portfolio import run_agent
from bench.views import MarketView
from conftest import SPLIT, cfg_of
from llm_helpers import FAST, HMM, P5, make_agent, run, turn_keys

STEPS = list(range(21, 504, 21))


@pytest.fixture(scope="module")
def e0():
    return simulate(cfg_of("e0_base"), SPLIT, 4)


@pytest.fixture(scope="module")
def e2b():
    return simulate(cfg_of("e2b_regime"), SPLIT, 3)


def decisions(agent):
    return agent.trace.frames()["decisions"]


def test_holds_warmup_then_decides_every_interval_and_holds_between(e0, tmp_path):
    agent, _ = make_agent(tmp_path, mock.merton_via_tools(63))
    ro = run(e0, agent)
    assert np.all(ro.pi_raw[:, :21] == 0.5)                        # warm-up allocation before the first decision
    for t in STEPS:
        block = ro.pi_raw[:, t: t + 21]
        assert np.all(block == block[:, :1]), t                    # constant until the next decision
    d = decisions(agent)
    assert sorted(d.t.unique()) == STEPS and len(d) == len(STEPS) * e0.n_paths
    assert not d.fallback.any()


def test_agrees_with_rolling_merton_when_it_only_uses_the_tools(e0, tmp_path):
    agent, _ = make_agent(tmp_path, mock.merton_via_tools(63))
    ro = run(e0, agent)
    ref = run_agent(e0, RollingMerton(63, 0.5))
    compared = 0
    for t in STEPS:
        if t < 63:
            continue
        mu, sg = rolling_estimates(np.diff(np.log(e0.prices[:, t - 63: t + 1]), axis=1), 1 / 252)
        ok = (np.abs(mu) <= 1.5) & (sg >= 0.02) & (sg <= 1.5)       # the mock must clip to the tool bounds otherwise
        # the tool result is rounded to 6 decimals, which moves the allocation by about 1e-6
        np.testing.assert_allclose(ro.pi_raw[ok, t], ref.pi_raw[ok, t], atol=2e-4)
        compared += ok.sum()
    assert compared > 60


def test_replay_from_the_cache_makes_no_backend_call_and_changes_nothing(e0, tmp_path):
    a1, be1 = make_agent(tmp_path, mock.merton_via_tools(63))
    r1 = run(e0, a1)
    assert len(be1.requests) > 0
    a2, be2 = make_agent(tmp_path, lambda req: pytest.fail("backend called on a replay"))
    r2 = run(e0, a2)
    assert len(be2.requests) == 0
    np.testing.assert_array_equal(r1.pi_raw, r2.pi_raw)
    assert turn_keys(a1) == turn_keys(a2)
    assert all(row["from_cache"] for row in a2.trace.turns) and not any(row["from_cache"] for row in a1.trace.turns)


def test_a_path_gets_the_same_decisions_whatever_runs_beside_it(tmp_path):
    cfg = cfg_of("e1_crash")
    small, big = simulate(cfg, SPLIT, 2), simulate(cfg, SPLIT, 5)
    a, _ = make_agent(tmp_path, mock.merton_via_tools(), sub="a")
    b, _ = make_agent(tmp_path, mock.merton_via_tools(), sub="b")
    ra, rb = run(small, a), run(big, b)
    np.testing.assert_array_equal(ra.pi_raw, rb.pi_raw[:2])
    assert [k for k in turn_keys(a)] == [k for k in turn_keys(b) if k[0] < 2]


def test_hostile_replies_fall_back_to_holding_the_allocation(e0, tmp_path):
    agent, be = make_agent(tmp_path, mock.hostile())
    ro = run(e0, agent)
    assert np.all(ro.pi_raw == 0.5)
    d = decisions(agent)
    assert d.fallback.all() and (d.n_turns == 2).all() and (d.n_invalid == 2).all()
    assert d.fallback_reason.str.contains("unknown or unavailable tool").all()
    assert (d.pi_decided == d.pi_prev).all()
    assert not agent.trace.tool_calls                                # nothing was ever executed


def test_invalid_reply_is_shown_back_once_and_a_valid_retry_is_used(e0, tmp_path):
    seen = []

    def fn(req):
        seen.append(req.messages[-1][1])
        return "no json at all" if req.messages[-1][1].startswith("Decision at day") else reply_execute(1.0)

    agent, _ = make_agent(tmp_path, fn)
    ro = run(e0, agent)
    d = decisions(agent)
    assert (d.n_invalid == 1).all() and (d.n_turns == 2).all() and not d.fallback.any()
    assert np.all(ro.pi_raw[:, 21:] == 1.0)
    retry = next(m for m in seen if m.startswith("Invalid reply"))
    assert "not a single valid JSON object" in retry
    turns = agent.trace.frames()["turns"]
    assert turns.valid.sum() == len(d) and (~turns.valid).sum() == len(d)


def test_without_retries_one_invalid_reply_means_fallback(e0, tmp_path):
    cfg = P5.with_agent(max_retries=0)
    agent, _ = make_agent(tmp_path, lambda r: "nope", cfg=cfg)
    run(e0, agent)
    d = decisions(agent)
    assert d.fallback.all() and (d.n_turns == 1).all()


def test_turn_budget_and_last_turn_notice(e0, tmp_path):
    reqs = []

    def fn(req):
        reqs.append(req)
        return reply_calls(("estimate_returns", {"window": 20}))

    agent, _ = make_agent(tmp_path, fn)
    ro = run(e0, agent)
    d = decisions(agent)
    assert d.fallback.all() and (d.n_turns == P5.agent.max_turns).all()
    assert d.fallback_reason.str.contains("turn budget").all()      # not a stale invalid-reply reason
    assert np.all(ro.pi_raw == 0.5)
    first_decision = [r for r in reqs if r.messages[0][1].startswith("Decision at day 21.")
                      and r.messages[0][1] == reqs[0].messages[0][1]]
    assert len(first_decision) == P5.agent.max_turns
    for i, r in enumerate(first_decision):
        assert ("last reply" in r.messages[-1][1]) == (i == P5.agent.max_turns - 1)


def test_no_tools_ablation_has_one_tool_and_one_turn(e0, tmp_path):
    cfg = P5.with_agent(use_tools=False, max_turns=1, max_retries=0)
    agent, be = make_agent(tmp_path, mock.constant(0.8), cfg=cfg)
    ro = run(e0, agent)
    assert np.all(ro.pi_raw[:, 21:] == 0.8) and (decisions(agent).n_turns == 1).all()
    system = be.requests[0].system
    assert "execute_trade(" in system and "estimate_returns(" not in system and "optimise_allocation(" not in system
    assert agent.name == "llm_direct_notools"
    assert "last reply" in be.requests[0].messages[0][1]            # a one-turn budget is the last turn from the start


def test_memory_ablation_and_memory_window(e0, tmp_path):
    notes = iter(f"note {i}\n  with   spaces" for i in range(10_000))
    prompts_seen = {}

    def fn(req):
        first = req.messages[0][1]
        day = int(re.search(r"Decision at day (\d+)", first).group(1))
        prompts_seen.setdefault(day, first)
        return reply_execute(1.0, note=next(notes))

    on, _ = make_agent(tmp_path, fn, cfg=P5.with_agent(max_turns=2), sub="on")
    run(e0, on)
    p21, p42, p105 = prompts_seen[21], prompts_seen[42], prompts_seen[105]
    assert "Your notes from earlier decisions" not in p21           # nothing to remember yet
    assert p42.count("\n- day ") == 1 and p105.count("\n- day ") == P5.agent.memory_k
    assert "- day 84" in p105 and "- day 63" in p105 and "- day 42" in p105 and "- day 21" not in p105
    assert "with spaces" in p105 and "\n  with" not in p105          # notes are collapsed onto one line
    prompts_seen.clear()
    off, _ = make_agent(tmp_path, fn, cfg=P5.with_agent(max_turns=2, use_memory=False), sub="off")
    run(e0, off)
    assert all("Your notes" not in p and "Your current allocation" in p for p in prompts_seen.values())
    assert off.name == "llm_direct_nomemory"


def test_uncertainty_ablation_reaches_the_tool_results(e0, tmp_path):
    results = []

    def fn(req):
        if req.messages[-1][1].startswith("Tool results"):
            results.append(req.messages[-1][1])
            return reply_execute(1.0)
        return reply_calls(("estimate_returns", {"window": 20}))

    run(e0, make_agent(tmp_path, fn, sub="on")[0])
    assert results and all("std_error" in r for r in results)
    results.clear()
    run(e0, make_agent(tmp_path, fn, cfg=P5.with_agent(use_uncertainty=False), sub="off")[0])
    assert results and not any("std_error" in r for r in results)


def test_hybrid_mode_uses_the_optimiser_not_the_model_number(e0, tmp_path):
    cfg = P5.with_agent(mode="hybrid")
    agent, be = make_agent(tmp_path, mock.hybrid_via_tools(63, 0.0, 0.9), cfg=cfg)
    ro = run(e0, agent)
    d = decisions(agent)
    assert agent.name == "llm_hybrid" and not d.fallback.any() and (d.terminal_tool == "submit_view").all()
    for _, row in d.iterrows():
        args = json.loads(row.final_args)
        assert row.pi_decided == final_allocation(args, 0.03, 1 / 252, 0.0, 1.5) <= 0.9 + 1e-12
        assert ro.pi_raw[row.path, row.t] == row.pi_decided
    assert (d.pi_decided < 0.9 - 1e-9).any() and (d.pi_decided >= 0.0).all()
    assert "execute_trade(" not in be.requests[0].system


def test_hybrid_view_with_bad_range_is_invalid(e0, tmp_path):
    bad = reply_calls(("submit_view", {"mu": 0.1, "sigma": 0.2, "min_allocation": 1.0, "max_allocation": 0.5,
                                       "rationale": "r"}))
    agent, _ = make_agent(tmp_path, lambda r: bad, cfg=P5.with_agent(mode="hybrid"))
    run(e0, agent)
    d = decisions(agent)
    assert d.fallback.all() and d.fallback_reason.str.contains("must not exceed").all()


def test_rollout_must_start_at_zero_and_move_one_step_at_a_time(e0, tmp_path):
    agent, _ = make_agent(tmp_path, mock.constant(1.0))
    with pytest.raises(ValueError, match="from t = 0"):
        agent.decide(MarketView(e0, 5))
    agent.decide(MarketView(e0, 0))
    with pytest.raises(ValueError, match="one step at a time"):
        agent.decide(MarketView(e0, 2))


def test_replicates_are_asked_afresh_and_named(e0, tmp_path):
    a0, b0 = make_agent(tmp_path, mock.constant(1.0))
    run(e0, a0)
    a1, b1 = make_agent(tmp_path, mock.constant(0.5), replicate=1)
    r1 = run(e0, a1)
    assert len(b1.requests) > 0 and np.all(r1.pi_raw[:, 21:] == 0.5)    # same prompts, new keys, new answers
    assert a1.name == "llm_direct_rep1" and agent_name(P5.agent, 2) == "llm_direct_rep2"
    k0, k1 = {k[3] for k in turn_keys(a0)}, {k[3] for k in turn_keys(a1)}
    assert not (k0 & k1)


def test_pending_answers_protocol_with_the_file_exchange(tmp_path):
    cfg = P5.with_agent(**FAST)
    m = simulate(cfg_of("e1_crash"), SPLIT, 2)
    fn = mock.merton_via_tools(63)
    be = FileExchangeBackend(tmp_path / "exchange", "claude-subagent", "test")
    agent, _ = make_agent(tmp_path, None, cfg=cfg, backend=be)
    rounds = 0
    while True:
        try:
            ro = run(m, agent)
            break
        except PendingResponses as p:
            rounds += 1
            assert len(p.keys) == m.n_paths                           # every path blocked at the same step, all reported
            assert sorted(p.keys) == sorted(be.pending())
            for key in p.keys:
                req = json.loads(be.request_path(key).read_text())
                assert set(req) == {"key", "system", "messages"}
                text = (req["system"] + json.dumps(req["messages"])).lower()
                assert not [w for w in FORBIDDEN_TERMS if w in text]
                from bench.llm.request import LLMRequest
                msgs = tuple((x["role"], x["content"]) for x in req["messages"])
                be.response_path(key).write_text(fn(LLMRequest(req["system"], msgs, "m", "v", 0.0, "p", "h", "d")))
            assert rounds < 200
    assert rounds == 3 * len(range(63, 504, 63))                      # three model turns per decision, one round each
    ref_agent, _ = make_agent(tmp_path, fn, cfg=cfg, sub="ref")
    ref = run(m, ref_agent)
    np.testing.assert_array_equal(ro.pi_raw, ref.pi_raw)              # same decisions as answering in-process
    assert be.pending() == []
    assert len(list((tmp_path / "exchange" / "responses").glob("*.txt"))) == len(be.pending()) + \
        len(list((tmp_path / "exchange" / "requests").glob("*.json")))


def test_turn_budget_reason_is_not_a_stale_invalid_reply(e0, tmp_path):
    def fn(req):
        if req.messages[-1][1].startswith("Decision at day"):
            return "garbage"                                          # first reply invalid ...
        return reply_calls(("estimate_returns", {"window": 20}))      # ... then tools forever, never a decision

    agent, _ = make_agent(tmp_path, fn)
    run(e0, agent)
    d = decisions(agent)
    assert d.fallback.all() and d.fallback_reason.str.contains("turn budget exhausted").all()
    assert (d.n_invalid == 1).all() and (d.n_turns == P5.agent.max_turns).all()


def test_prompt_shows_the_latest_observed_returns_in_order(e0, tmp_path):
    agent, _ = make_agent(tmp_path, mock.merton_via_tools(63))
    run(e0, agent)
    rows = [r for r in agent.trace.turns if r["turn"] == 0]
    assert len(rows) == len(STEPS) * e0.n_paths
    for r in rows:
        first = json.loads(r["request"])["messages"][0]["content"].split("\n")
        t, p = r["t"], int(r["path"])
        lr = np.diff(np.log(e0.prices[p, : t + 1]))
        window = lr[-P5.agent.history_window:]
        assert first[0] == f"Decision at day {t}. You have observed {t} daily log returns."
        assert first[2] == f"Last {window.size} daily log returns in percent, oldest first:"
        assert first[3] == ", ".join(f"{100 * x:.3f}" for x in window)       # includes r_{t-1}, the newest return
