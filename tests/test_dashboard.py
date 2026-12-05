"""O5 dashboard (D-091): the server answers, drives the live market and refuses bad input."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dashboard as db  # noqa: E402


@pytest.fixture()
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), db.Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return r.status, r.read()


def test_page_script_and_session(server):
    assert "ugrc-bench · live market".encode() in call(server, "/")[1]
    assert len(call(server, "/plotly.min.js")[1]) > 1_000_000
    assert b"URLSearchParams" in call(server, "/?market=e3_regime_jump&days=10&shock=5:vol:2")[1]   # demo links
    cfg = json.loads(call(server, "/api/config")[1])
    assert cfg["markets"][0] == "e0_base" and set(cfg["shocks"]) == {"drift_drop", "vol_spike", "crash"}
    info = json.loads(call(server, "/api/reset", {"market": "e3_regime_jump", "path": 2})[1])
    assert info["environment"] == "E3" and info["states"] == ["bull", "bear"] and "EW" in info["policies"]
    r = json.loads(call(server, "/api/step", {"n": 30})[1])
    assert r["t"] == list(range(30)) and len(r["pi"]["oracle_full"]) == 30 and len(r["wealth"]["EW"]) == 30
    s = json.loads(call(server, "/api/shock", {"kind": "jump", "value": -0.15})[1])
    assert s == {"day": 30, "kind": "jump", "value": -0.15}
    r = json.loads(call(server, "/api/step", {"n": 1000})[1])
    assert len(r["t"]) == db.MAX_STEP and r["t"][0] == 30


@pytest.mark.parametrize("path, body", [("/api/reset", {"market": "nope"}), ("/api/shock", {"kind": "tsunami", "value": 1}),
                                        ("/api/shock", {"kind": "vol", "value": -1})])
def test_bad_requests_are_refused(server, path, body):
    call(server, "/api/reset", {"market": "e0_base"})
    with pytest.raises(urllib.error.HTTPError) as e:
        call(server, path, body)
    assert e.value.code == 400


def test_only_this_computer_can_connect():
    import inspect
    assert '("127.0.0.1", a.port)' in inspect.getsource(db.main)
