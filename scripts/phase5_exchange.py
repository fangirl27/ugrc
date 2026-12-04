"""Inspect a Phase 5 file-exchange directory (requests waiting for answers).

    python scripts/phase5_exchange.py pending <exchange_dir>
    python scripts/phase5_exchange.py show <exchange_dir> <key>

An answer is the raw reply text in <exchange_dir>/responses/<key>.txt: one JSON object and nothing else.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench.llm.backends import FileExchangeBackend  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in ("pending", "show") or (argv[1] == "show" and len(argv) != 4):
        print(__doc__)
        return 2
    be = FileExchangeBackend(argv[2], "inspect", "inspect")
    if argv[1] == "pending":
        keys = be.pending()
        print(f"{len(keys)} request(s) without an answer")
        for k in keys[:20]:
            print(" ", k)
        return 0
    req = json.loads(be.request_path(argv[3]).read_text(encoding="utf-8"))
    print("SYSTEM:\n" + req["system"])
    for m in req["messages"]:
        print(f"\n{m['role'].upper()}:\n{m['content']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
