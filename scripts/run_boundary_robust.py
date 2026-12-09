"""Robustness test of the H4 boundary (D-092): fat-tailed noise and unequal regime lengths, on test5, run once.

    python scripts/run_boundary_robust.py [--workers 6] [--minutes 60]
    python scripts/run_boundary_robust.py --dev        practice run on 250 dev paths; never a result, needs no commit

Stop at any time and run the same command again: finished pieces are kept in runs/boundary_robust_test5/. The run needs
a clean, committed checkout, may only go on with unchanged src, configs and scripts, and is refused once finished.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench import boundary_robust as br
from bench.diverse import code_state
from bench.io import _versions
from run_boundary import run_pieces

RUNS, OUT = ROOT / "runs" / f"boundary_robust_{br.SPLIT}", ROOT / "evals" / "boundary_robust_final"
DEV_PATHS = 250


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--dev", action="store_true", help="practice run on dev paths")
    a = ap.parse_args()
    state = code_state()
    if a.dev:
        return practice(a.workers, a.minutes, state)
    att = RUNS / "attempt.json"
    if (OUT / "meta.json").exists():
        sys.exit("refused: test5 has already been run; it is used once")
    if not state["clean"]:
        sys.exit("refused: commit everything first")
    if att.exists() and json.loads(att.read_text(encoding="utf-8"))["trees"] != state["trees"]:
        sys.exit("refused: src, configs or scripts changed since this run was started")
    RUNS.mkdir(parents=True, exist_ok=True)
    if not att.exists():
        att.write_text(json.dumps(state, indent=2), encoding="utf-8")
    everything = br.pieces()
    todo = [p for p in everything if not br.piece_file(RUNS, p).exists()]
    if not run_pieces(RUNS, todo, a.workers, a.minutes, len(everything), work=br.run_piece):
        print("Not finished. Run the same command again to go on.")
        return 3
    g = br.gains(RUNS)
    v = br.verdicts(g)
    OUT.mkdir(parents=True, exist_ok=True)
    g.to_parquet(OUT / "gains.parquet", index=False)
    (OUT / "verdicts.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    meta = {"split": br.SPLIT, "config_hash": br.CFG_HASH, "code": state, "versions": _versions(),
            "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(v, indent=2))
    return 0


def practice(workers: int, minutes: float | None, state: dict) -> int:
    runs, out = ROOT / "runs" / "boundary_robust_dev", ROOT / "evals" / "boundary_robust_dev"
    everything = br.pieces("dev", DEV_PATHS)
    todo = [p for p in everything if not br.piece_file(runs, p).exists()]
    if not run_pieces(runs, todo, workers, minutes, len(everything), work=br.run_piece):
        print("Not finished. Run the same command again to go on.")
        return 3
    g = br.gains(runs, DEV_PATHS)
    v = br.verdicts(g)
    out.mkdir(parents=True, exist_ok=True)
    g.to_parquet(out / "gains.parquet", index=False)
    (out / "verdicts.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"split": "dev", "n_paths": DEV_PATHS, "config_hash": br.CFG_HASH,
                                               "code": state}, indent=2), encoding="utf-8")
    print(json.dumps(v, indent=2))
    print("This was the practice run on dev. These verdicts do not count.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
