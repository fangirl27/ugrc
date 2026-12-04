"""Request keys, the write-once cache and the file-exchange backend."""

import json
from dataclasses import replace

import pytest

from bench.llm.backends import FileExchangeBackend, MockBackend
from bench.llm.cache import CacheConflict, CacheCorruption, LLMCache
from bench.llm.request import LLMRequest

BASE = LLMRequest("sys", (("user", "hello"), ("assistant", "{}"), ("user", "again")), "claude-subagent", "v1", 0.0,
                  "p5_prompt_v1", "a" * 64, "b" * 64, 0)


def test_key_is_a_pinned_hash():
    # If this changes, every cached answer is orphaned: change it only on purpose, with a new prompt_version.
    assert BASE.key == "c5ce36ae03f245dfee4106522184c09d3f3e64ea85cb9a83c6ccc84f1ce9b036"


def test_same_request_same_key():
    assert replace(BASE).key == BASE.key


@pytest.mark.parametrize("change", [
    {"system": "sys2"}, {"messages": (("user", "hello"), ("assistant", "{}"), ("user", "again!"))},
    {"messages": (("user", "hello"),)}, {"model": "other"}, {"model_version": "v2"}, {"temperature": 0.7},
    {"prompt_version": "p5_prompt_v2"}, {"agent_hash": "c" * 64}, {"obs_digest": "d" * 64}, {"replicate": 1},
])
def test_every_component_changes_the_key(change):
    assert replace(BASE, **change).key != BASE.key


@pytest.mark.parametrize("messages", [
    (), (("assistant", "x"),), (("user", "a"), ("user", "b")), (("user", "a"), ("assistant", "b")),
])
def test_malformed_conversations_are_refused(messages):
    with pytest.raises(ValueError):
        replace(BASE, messages=messages)


def test_negative_replicate_is_refused():
    with pytest.raises(ValueError):
        replace(BASE, replicate=-1)


def test_wire_format_holds_only_the_conversation():
    w = BASE.wire()
    assert set(w) == {"system", "messages"}
    assert w["messages"][0] == {"role": "user", "content": "hello"}


def test_cache_round_trip_and_write_once(tmp_path):
    c = LLMCache(tmp_path)
    assert c.get(BASE.key) is None and c.keys() == []
    e = c.put(BASE, "reply", "mock", {"x": 1})
    got = c.get(BASE.key)
    assert got["response_text"] == "reply" and got["request"] == BASE.to_dict() and got["meta"] == {"x": 1}
    assert got["key"] == e["key"] == BASE.key and c.keys() == [BASE.key]
    before = c.path(BASE.key).read_text()
    c.put(BASE, "reply", "mock")                         # same answer again: no-op
    assert c.path(BASE.key).read_text() == before
    with pytest.raises(CacheConflict):
        c.put(BASE, "a different reply", "mock")
    assert c.get(BASE.key)["response_text"] == "reply"


def test_damaged_entries_raise_instead_of_being_skipped(tmp_path):
    c = LLMCache(tmp_path)
    c.put(BASE, "reply", "mock")
    p = c.path(BASE.key)
    good = p.read_text()
    p.write_text(good.replace('"reply"', '"altered"'))
    with pytest.raises(CacheCorruption):
        c.get(BASE.key)
    p.write_text(good[: len(good) // 2])
    with pytest.raises(CacheCorruption):
        c.get(BASE.key)
    p.write_text("{}")
    with pytest.raises(CacheCorruption):
        c.get(BASE.key)


def test_entry_must_sit_under_its_own_key(tmp_path):
    c = LLMCache(tmp_path)
    other = replace(BASE, replicate=1)
    c.put(BASE, "reply", "mock")
    dst = c.path(other.key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(c.path(BASE.key).read_text())
    with pytest.raises(CacheCorruption):
        c.get(other.key)


def test_cache_keys_must_be_hex_digests(tmp_path):
    for bad in ("", "../escape", "z" * 64, "a" * 63):
        with pytest.raises(ValueError):
            LLMCache(tmp_path).path(bad)


def test_file_exchange_request_and_response(tmp_path):
    be = FileExchangeBackend(tmp_path, "m", "v")
    assert be.complete(BASE) is None
    f = be.request_path(BASE.key)
    assert f.name == f"{BASE.key}.json"
    body = json.loads(f.read_text())
    assert set(body) == {"key", "system", "messages"}          # no scenario, path, step, config hash, digest
    text = f.read_text()
    assert "a" * 64 not in text and "b" * 64 not in text
    assert be.pending() == [BASE.key]
    assert be.complete(BASE) is None and f.read_text() == text    # asking again leaves the file alone
    be.response_path(BASE.key).write_text("the reply", encoding="utf-8")
    assert be.complete(BASE) == "the reply" and be.pending() == []


def test_mock_backend_records_requests():
    be = MockBackend(lambda r: "x")
    assert be.complete(BASE) == "x" and be.requests == [BASE]
