"""Where a request gets answered.

A backend has `complete(req) -> str | None`: the raw reply text, or None when the answer is not
available yet (an asynchronous backend). The agent asks the cache first, so a backend is only
called for a request nobody has answered before.

FileExchangeBackend: requests are written to <root>/requests/<key>.json and answered by putting
the raw reply text in <root>/responses/<key>.txt (the Claude sub-agent route). The request file
holds the conversation and nothing else; the file name is the hash. The exchange directory
should live outside the repository so whoever answers sees nothing but the requests (this is an
instruction to the answerer, not a technical barrier, and is listed as a limitation).

MockBackend: answers from a function, in-process. For tests and dry runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Protocol

from bench.llm.request import LLMRequest


class PendingResponses(Exception):
    """Some requests have no answer yet. `keys` lists every one of them for the current step."""

    def __init__(self, keys: list[str]):
        super().__init__(f"{len(keys)} request(s) await an answer")
        self.keys = list(keys)


class Backend(Protocol):
    model: str
    model_version: str
    kind: str

    def complete(self, req: LLMRequest) -> str | None: ...


class FileExchangeBackend:
    kind = "file_exchange"

    def __init__(self, root: str | Path, model: str, model_version: str):
        self.root = Path(root)
        self.model, self.model_version = model, model_version
        (self.root / "requests").mkdir(parents=True, exist_ok=True)
        (self.root / "responses").mkdir(parents=True, exist_ok=True)

    def request_path(self, key: str) -> Path:
        return self.root / "requests" / f"{key}.json"

    def response_path(self, key: str) -> Path:
        return self.root / "responses" / f"{key}.txt"

    def complete(self, req: LLMRequest) -> str | None:
        key = req.key
        resp = self.response_path(key)
        if resp.exists():
            return resp.read_text(encoding="utf-8")
        path = self.request_path(key)
        if not path.exists():
            with open(path, "x", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, **req.wire()}, indent=1))
        return None

    def pending(self) -> list[str]:
        """Keys with a request file and no response file yet."""
        done = {p.stem for p in (self.root / "responses").glob("*.txt")}
        return sorted(p.stem for p in (self.root / "requests").glob("*.json") if p.stem not in done)


class MockBackend:
    kind = "mock"

    def __init__(self, fn: Callable[[LLMRequest], str], model: str = "mock", model_version: str = "mock-1"):
        self.fn = fn
        self.model, self.model_version = model, model_version
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> str | None:
        self.requests.append(req)
        return self.fn(req)
