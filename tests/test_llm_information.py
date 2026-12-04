"""Information boundary of the LLM agent, end to end, with a mock model that sees only the prompts.

Poison test: the true parameters, jumps, regime path, shock times and normal draws of the market
are replaced by NaN or garbage. Every request the model receives and every allocation must be
byte-identical.

No-lookahead test: returns from step t0 on are changed. Every request and allocation for decisions
at t <= t0 must be identical (r_{t0} is first observable at t0 + 1), and later ones must change.

Scenario test: the market's config (name, shocks, regime section) supplies only public constants to
the agent, so swapping it for another scenario's config changes nothing.

Structure tests: neither the agent nor a ToolBox holds any reference to a market object.
"""

from dataclasses import replace

import numpy as np
import pytest

from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.llm import mock
from bench.llm.prompts import FORBIDDEN_TERMS
from conftest import SPLIT, cfg_of
from llm_helpers import HMM, P5, make_agent, perturbed, poisoned, run, turn_keys

HYBRID = P5.with_agent(mode="hybrid")


def rollout(m, cfg=P5, fn=None, tmp=None, sub="c"):
    fn = fn or (mock.hybrid_via_tools() if cfg.agent.mode == "hybrid" else mock.merton_via_tools())
    agent, be = make_agent(tmp, fn, cfg=cfg, sub=sub)
    ro = run(m, agent)
    return ro, agent, be


@pytest.mark.parametrize("name", ["e2b_regime", "e1p_drift"])
@pytest.mark.parametrize("cfg", [P5, HYBRID], ids=["direct", "hybrid"])
def test_poisoned_market_gives_identical_requests_and_allocations(name, cfg, tmp_path):
    m = simulate(cfg_of(name), SPLIT, 4)
    ra, aa, ba = rollout(m, cfg, tmp=tmp_path, sub="a")
    rb, ab, bb = rollout(poisoned(m), cfg, tmp=tmp_path, sub="b")
    np.testing.assert_array_equal(ra.pi_raw, rb.pi_raw)
    assert [r.to_dict() for r in ba.requests] == [r.to_dict() for r in bb.requests]
    assert turn_keys(aa) == turn_keys(ab) and len(ba.requests) > 100


@pytest.mark.parametrize("name, t0", [("e2b_regime", 250), ("e1_crash", 200), ("e1p_vol", 400)])
def test_changing_returns_after_t0_leaves_everything_up_to_t0_unchanged(name, t0, tmp_path):
    m = simulate(cfg_of(name), SPLIT, 4)
    ra, aa, _ = rollout(m, tmp=tmp_path, sub="a")
    rb, ab, _ = rollout(perturbed(m, t0), tmp=tmp_path, sub="b")
    np.testing.assert_array_equal(ra.pi_raw[:, : t0 + 1], rb.pi_raw[:, : t0 + 1])
    early_a = [k for k in turn_keys(aa) if k[1] <= t0]
    early_b = [k for k in turn_keys(ab) if k[1] <= t0]
    assert early_a == early_b and len(early_a) > 0
    late_a = [k for k in turn_keys(aa) if k[1] > t0]
    late_b = [k for k in turn_keys(ab) if k[1] > t0]
    assert [k[3] for k in late_a] != [k[3] for k in late_b]            # the change does reach later requests
    assert not np.array_equal(ra.pi_raw[:, t0 + 1:], rb.pi_raw[:, t0 + 1:])


def test_the_market_config_gives_the_agent_nothing_but_public_constants(tmp_path):
    m = simulate(cfg_of("e0_base"), SPLIT, 3)
    other = replace(m, cfg=cfg_of("e1_crash"))                            # different name, shocks and environment
    assert other.cfg.name != m.cfg.name and other.cfg.shocks != m.cfg.shocks
    ra, aa, ba = rollout(m, tmp=tmp_path, sub="a")
    rb, ab, bb = rollout(other, tmp=tmp_path, sub="b")
    np.testing.assert_array_equal(ra.pi_raw, rb.pi_raw)
    assert [r.to_dict() for r in ba.requests] == [r.to_dict() for r in bb.requests]


@pytest.mark.parametrize("name", ["e0_base", "e1_crash", "e2b_regime", "e1p_vol"])
def test_no_request_mentions_hidden_structure_or_identifiers(name, tmp_path):
    m = simulate(cfg_of(name), SPLIT, 3)
    _, agent, be = rollout(m, tmp=tmp_path)
    ids = [str(int(p)) for p in m.paths]
    for req in be.requests:
        text = (req.system + "\n".join(c for _, c in req.messages)).lower()
        assert not [w for w in FORBIDDEN_TERMS if w in text]
        assert name not in text and cfg_of(name).name not in text
        assert "path" not in text.replace("path-dependent", "")        # no path index or label in any prompt
    # the only integers in the first user message are the step and the observed-return count (both equal t)
    first = be.requests[0].messages[0][1]
    assert first.count("day 21") == 1 and "21 daily log returns" in first


def test_prompts_carry_only_public_constants_the_history_and_the_agents_own_state(tmp_path):
    import re
    m = simulate(cfg_of("e0_base"), SPLIT, 2)
    _, _, be = rollout(m, tmp=tmp_path)
    system = be.requests[0].system
    assert all(req.system == system for req in be.requests)                # one fixed system prompt
    assert not re.search(r"504|horizon|\byears?\b.*\bend\b|0\.08|0\.2\b", system.replace("0.03", ""))
    patterns = [r"Decision at day \d+\. You have observed \d+ daily log returns\.",
                r"Your current allocation: [0-9.]+\.",
                r"Last \d+ daily log returns in percent, oldest first:",
                r"-?\d+\.\d{3}(, -?\d+\.\d{3})*",
                r"Your notes from earlier decisions, oldest first:",
                r"- day \d+: allocation [0-9.]+; note: .*",
                r"Decide now\.( This is your last reply.*)?"]
    for req in be.requests:
        for line in req.messages[0][1].split("\n"):
            assert any(re.fullmatch(p, line) for p in patterns), line


def test_agent_and_toolbox_hold_no_market_object(tmp_path):
    from bench.env.gbm import MarketPaths
    from bench.env.shocks import Schedule
    from bench.config import Config
    from bench.llm.tools import ToolBox
    m = simulate(cfg_of("e2b_regime"), SPLIT, 2)
    _, agent, _ = rollout(m, tmp=tmp_path)
    forbidden = (MarketPaths, Schedule, Config)

    def walk(obj, depth=0):
        assert not isinstance(obj, forbidden), type(obj)
        if depth > 3:
            return
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v, depth + 1)
        elif isinstance(obj, (list, tuple, set)):
            for v in obj:
                walk(v, depth + 1)
        elif hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                walk(v, depth + 1)

    walk(agent)
    tb = ToolBox(m.prices[0, :301], 0.03, 1 / 252, 0.0, 1.5, P5.agent, HMM)
    walk(tb)
    # no array an agent holds is as long as the full price history
    for v in vars(agent).values():
        if isinstance(v, np.ndarray):
            assert v.size <= m.n_paths


def test_tools_cannot_be_pointed_at_anything_but_the_observed_history(tmp_path):
    """A model that tries every trick still only gets observed-history estimates or errors."""
    attempts = [
        ("estimate_returns", {"window": 100_000}), ("estimate_returns", {"window": 504}),
        ("get_true_parameters", {}), ("read_file", {"path": "configs/e2b_regime.yaml"}),
        ("estimate_returns", {"window": 63, "start": 400}), ("estimate_regime_probabilities", {"regime": 1}),
    ]
    state = {"i": 0}

    def fn(req):
        name, args = attempts[state["i"] % len(attempts)]
        state["i"] += 1
        return mock.reply_calls((name, args))

    m = simulate(cfg_of("e2b_regime"), SPLIT, 2)
    agent, _ = make_agent(tmp_path, fn)
    run(m, agent)
    ok = [r for r in agent.trace.tool_calls if not r["is_error"]]
    assert all(r["tool"] in ("estimate_returns", "estimate_regime_probabilities") for r in ok)
    d = agent.trace.frames()["decisions"]
    assert d.fallback.all()
    # nothing but valid calls reached a tool; invalid ones were stopped by the validator, not the tool
    tool_args = [r["args"] for r in agent.trace.tool_calls]
    assert all('"start"' not in a and '"path"' not in a and '"regime"' not in a for a in tool_args)
