"""Strict reply validator and tool specs (bench.llm.protocol)."""

import json

import pytest

from bench.llm import prompts
from bench.llm.protocol import MAX_REPLY_CHARS, ProtocolError, build_tool_specs, parse_turn, turn_spec
from llm_helpers import P5

DIRECT = turn_spec(P5.agent, 0.0, 1.5)
HYBRID = turn_spec(P5.agent.__class__(**{**P5.agent.__dict__, "mode": "hybrid"}), 0.0, 1.5)
NOTOOLS = turn_spec(P5.agent.__class__(**{**P5.agent.__dict__, "use_tools": False}), 0.0, 1.5)


def call(name, **args):
    return json.dumps({"tool_calls": [{"name": name, "args": args}]})


def execute(**over):
    args = {"allocation": 0.7, "rationale": "r", **over}
    return call("execute_trade", **args)


def test_valid_replies_parse_to_normalised_calls():
    c, = parse_turn(call("estimate_returns", window=63), DIRECT)
    assert (c.name, c.args) == ("estimate_returns", {"window": 63})
    c, = parse_turn("  \n" + execute(allocation=1, note="n") + "\n ", DIRECT)
    assert c.args == {"allocation": 1.0, "rationale": "r", "note": "n"} and isinstance(c.args["allocation"], float)
    three = json.dumps({"tool_calls": [{"name": "estimate_returns", "args": {"window": 20}},
                                       {"name": "estimate_volatility", "args": {"window": 30}},
                                       {"name": "estimate_regime_probabilities", "args": {}}]})
    assert [x.name for x in parse_turn(three, DIRECT)] == ["estimate_returns", "estimate_volatility",
                                                           "estimate_regime_probabilities"]
    assert parse_turn(call("optimise_allocation", mu=0.1, sigma=0.2), DIRECT)
    assert parse_turn(call("optimise_allocation", probs=[0.5, 0.5], mus=[0.1, -0.1], sigmas=[0.1, 0.3]), DIRECT)
    assert parse_turn(call("evaluate_position", allocation=1.0, mu=0.1, sigma=0.2), DIRECT)


@pytest.mark.parametrize("a", [0.0, 1.5])
def test_allocation_bounds_are_inclusive(a):
    assert parse_turn(execute(allocation=a), DIRECT)


BAD = [
    ("", "empty"), ("   ", "empty"), ("buy it", "JSON"),
    (execute() + " thanks", "JSON"),
    ("```json\n" + execute() + "\n```", "JSON"),
    ('{"tool_calls":[],"tool_calls":[]}', "duplicate"),
    ('{"tool_calls":[{"name":"execute_trade","args":{"allocation":NaN,"rationale":"x"}}]}', "NaN"),
    ('{"tool_calls":[{"name":"execute_trade","args":{"allocation":Infinity,"rationale":"x"}}]}', "Infinity"),
    ('{"tool_calls":[{"name":"execute_trade","args":{"allocation":-Infinity,"rationale":"x"}}]}', "Infinity"),
    ('{"tool_calls":[{"name":"execute_trade","args":{"allocation":1e999,"rationale":"x"}}]}', "finite"),
    ("[]", "single key"),
    ('{"tool_calls":[],"final":{}}', "single key"),
    ('{"final":{"allocation":1}}', "single key"),
    ('{"tool_calls":[]}', "1 to 3"),
    (json.dumps({"tool_calls": [{"name": "estimate_regime_probabilities", "args": {}}] * 4}), "1 to 3"),
    ('{"tool_calls":["execute_trade"]}', "keys"),
    ('{"tool_calls":[{"name":"execute_trade"}]}', "keys"),
    ('{"tool_calls":[{"name":"execute_trade","args":{},"extra":1}]}', "keys"),
    (call("get_true_parameters"), "unknown or unavailable"),
    (call("read_file", path="/etc/passwd"), "unknown or unavailable"),
    ('{"tool_calls":[{"name":3,"args":{}}]}', "unknown or unavailable"),
    ('{"tool_calls":[{"name":"estimate_returns","args":[63]}]}', "object"),
    (call("estimate_returns", window="63"), "integer"),
    (call("estimate_returns", window=63.0), "integer"),
    (call("estimate_returns", window=True), "integer"),
    (call("estimate_returns", window=9), "outside"),
    (call("estimate_returns"), "signature"),
    (call("estimate_returns", window=63, path="x"), "signature"),
    (call("estimate_regime_probabilities", window=63), "signature"),
    (execute(allocation=1.6), "outside"), (execute(allocation=-0.01), "outside"),
    (execute(allocation="1.0"), "number"), (execute(allocation=True), "number"), (execute(allocation=None), "number"),
    (execute(rationale=""), "empty"), (execute(rationale="  "), "empty"), (execute(rationale="x" * 601), "longer"),
    (execute(rationale=5), "text"), (execute(note="x" * 401), "longer"), (execute(note=3), "text"),
    (call("execute_trade", allocation=0.5), "signature"),
    (call("execute_trade", allocation=0.5, rationale="r", leverage=2), "signature"),
    (call("optimise_allocation", mu=0.1), "signature"),
    (call("optimise_allocation", mu=0.1, sigma=0.2, probs=[0.5, 0.5]), "signature"),
    (call("optimise_allocation", mu=2.0, sigma=0.2), "outside"),
    (call("optimise_allocation", mu=0.1, sigma=0.0), "outside"),
    (call("optimise_allocation", mu=0.1, sigma=1.6), "outside"),
    (call("optimise_allocation", probs=[0.5, 0.4], mus=[0.1, 0.0], sigmas=[0.1, 0.2]), "sum"),
    (call("optimise_allocation", probs=[1.0], mus=[0.1, 0.0], sigmas=[0.1, 0.2]), "list of 2"),
    (call("optimise_allocation", probs=[0.5, 0.5, 0.0], mus=[0.1, 0.0], sigmas=[0.1, 0.2]), "list of 2"),
    (call("optimise_allocation", probs=[1.5, -0.5], mus=[0.1, 0.0], sigmas=[0.1, 0.2]), "outside"),
    (call("evaluate_position", allocation=2.0, mu=0.1, sigma=0.2), "outside"),
    (json.dumps({"tool_calls": [{"name": "estimate_returns", "args": {"window": 20}},
                                {"name": "execute_trade", "args": {"allocation": 1.0, "rationale": "r"}}]}),
     "only call"),
    ("[" * 15000, "JSON"),
    ("x" * (MAX_REPLY_CHARS + 1), "longer"),
]


@pytest.mark.parametrize("text, fragment", BAD)
def test_invalid_replies_are_rejected_with_a_reason(text, fragment):
    with pytest.raises(ProtocolError) as e:
        parse_turn(text, DIRECT)
    assert fragment in str(e.value), str(e.value)


def test_without_tools_only_the_submit_call_exists():
    assert set(NOTOOLS.tools) == {"execute_trade"}
    with pytest.raises(ProtocolError, match="unknown or unavailable"):
        parse_turn(call("estimate_returns", window=63), NOTOOLS)
    assert parse_turn(execute(), NOTOOLS)


def test_hybrid_has_submit_view_not_execute_trade():
    assert HYBRID.terminal == "submit_view" and "execute_trade" not in HYBRID.tools
    view = dict(mu=0.1, sigma=0.2, min_allocation=0.0, max_allocation=1.0, rationale="r")
    assert parse_turn(call("submit_view", **view), HYBRID)
    with pytest.raises(ProtocolError, match="must not exceed"):
        parse_turn(call("submit_view", **{**view, "min_allocation": 0.9, "max_allocation": 0.2}), HYBRID)
    with pytest.raises(ProtocolError, match="outside"):
        parse_turn(call("submit_view", **{**view, "max_allocation": 1.6}), HYBRID)
    with pytest.raises(ProtocolError, match="unknown or unavailable"):
        parse_turn(execute(), HYBRID)


def test_prompt_tool_list_is_generated_from_the_validator_specs():
    for spec in (DIRECT, HYBRID, NOTOOLS):
        text = prompts.system_prompt(P5.agent, spec, 0.03, 1 / 252, 0.0, 1.5)
        for t in spec.tools.values():
            assert t.signature() in text
            for arg_set in t.arg_sets:
                for a in arg_set:
                    assert a.name in t.signature()
        for name in set(build_tool_specs(P5.agent, 0.0, 1.5)) - set(spec.tools):
            assert f"- {name}(" not in text


def test_every_prompt_is_free_of_forbidden_terms():
    for spec in (DIRECT, HYBRID, NOTOOLS):
        text = prompts.system_prompt(P5.agent, spec, 0.03, 1 / 252, 0.0, 1.5).lower()
        assert not [w for w in prompts.FORBIDDEN_TERMS if w in text]
