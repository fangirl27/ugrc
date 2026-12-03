"""Write-once on-disk cache of model answers.

One JSON file per request key, llm_cache/<key[:2]>/<key>.json, holding the full request, the raw
response text, a timestamp and an integrity hash. An entry is never changed: putting the same
answer again is a no-op, putting a different one raises. A damaged file raises on read instead of
being skipped, so a replay can never silently differ from the run it replays.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from bench.llm.request import LLMRequest

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "llm_cache"


class CacheConflict(RuntimeError):
    """A different answer was offered for a key that already has one."""


class CacheCorruption(RuntimeError):
    """A cache file does not match its own integrity hash."""


def _entry_hash(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class LLMCache:
    def __init__(self, root: str | Path = DEFAULT_ROOT):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache keys are 64-character hex digests")
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self.path(key)
        if not p.exists():
            return None
        try:
            entry = json.loads(p.read_text(encoding="utf-8"))
            claimed = entry.pop("entry_hash")
        except (ValueError, KeyError) as e:
            raise CacheCorruption(f"{p} is not a valid cache entry") from e
        if claimed != _entry_hash(entry) or entry.get("key") != key:
            raise CacheCorruption(f"{p} fails its integrity check")
        return entry

    def put(self, req: LLMRequest, response_text: str, backend: str, meta: dict | None = None) -> dict:
        key = req.key
        existing = self.get(key)
        if existing is not None:
            if existing["response_text"] != response_text:
                raise CacheConflict(f"key {key[:12]} already holds a different answer")
            return existing
        body = {
            "key": key,
            "request": req.to_dict(),
            "response_text": response_text,
            "backend": backend,
            "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
            "meta": meta or {},
        }
        out = dict(body, entry_hash=_entry_hash(body))
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "x", encoding="utf-8") as f:       # "x": refuse to overwrite
            f.write(json.dumps(out, sort_keys=True, indent=1))
        return body

    def keys(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("??/*.json")) if self.root.exists() else []
