"""Tuning for the diverse-agent follow-up, on train seeds with val as a check (D-081 section 4).

    python scripts/tune_diverse.py [--workers 2]

  1. the three new agents, six candidates each
  2. the IU, EXP and gated allocators of P2 and P3, on the Phase 3 grids
  3. each population's H2 comparator: its member with the best train score

Score: mean terminal log wealth, the eight Phase 2 scenarios weighted equally. Ties go to the
first grid value. A selection at a grid edge is kept and reported. P1 is not tuned. Writes
runs/diverse_tuning_<utc>/ and configs/diverse_selection.yaml, and refuses to overwrite it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import yaml

from bench.agents.diverse_config import DIVERSE_FAMILIES, make_diverse_agent
from bench.diverse import DCFG, MEMBERS, SELECTION, argmax_first, best_member, build, run_pool
from bench.ensemble import TUNABLE
from bench.env import simulate
from bench.experiment import load_scenario
from bench.io import _versions, git_state
from bench.phase3 import candidates, grid_edge_hits, load_configs, run_allocator
from bench.portfolio import run_agent
from bench.rng import TEST_SPLITS


def _market(name: str, split: str, n: int):
    if split in TEST_SPLITS:
        raise ValueError("never tune on test seeds")
    return simulate(load_scenario(name), split, n)


def agent_job(args) -> list[dict]:
    name, split, n = args
    t0 = time.time()
    m = _market(name, split, n)
    rows = [{"scenario": name, "split": split, "family": f, "value": float(v),
             "score": float(run_agent(m, make_diverse_agent(DCFG, f, v, m.cfg)).log_wealth[:, -1].mean())}
            for f in DIVERSE_FAMILIES for v in DCFG.grid(f)]
    print(f"  agents     {name:16s} {split:5s} in {time.time() - t0:6.1f}s", flush=True)
    return rows


def allocator_job(args) -> tuple[list[dict], list[dict]]:
    name, split, n, agent_sel = args
    t0 = time.time()
    al, _ = load_configs()
    m = _market(name, split, n)
    pool = run_pool(m, agent_sel)
    mem = [{"scenario": name, "split": split, "member": k, "score": float(pool.records[k].rollout.log_wealth[:, -1].mean())}
           for k in MEMBERS]
    rows = []
    for p in ("P2", "P3"):
        pop = build(pool, p)
        for fam, v in candidates(al):
            _, ro = run_allocator(m, pop, al, fam, v)
            rows.append({"scenario": name, "split": split, "population": p, "family": fam,
                         "value": -1.0 if v is None else float(v), "score": float(ro.log_wealth[:, -1].mean())})
    print(f"  allocators {name:16s} {split:5s} in {time.time() - t0:6.1f}s", flush=True)
    return mem, rows


def pooled(rows: list[dict], keys: list[str]) -> pd.DataFrame:
    """Mean over scenarios of the per-scenario mean, per split and candidate."""
    return pd.DataFrame(rows).groupby(["split"] + keys).score.mean().reset_index()


def select_all(agent_rows, member_rows, alloc_rows, al) -> dict:
    """Allocators and comparators on train, with the val choices beside them."""
    s = pooled(alloc_rows, ["population", "family", "value"])
    mem = pooled(member_rows, ["member"])
    ag = pooled(agent_rows, ["family", "value"])
    out = {"agents": {f: argmax_first(ag, f, DCFG.grid(f), "train") for f in DIVERSE_FAMILIES},
           "agents_best_on_val": {f: argmax_first(ag, f, DCFG.grid(f), "val") for f in DIVERSE_FAMILIES}}
    for key, split in (("allocators", "train"), ("allocators_best_on_val", "val")):
        out[key] = {p: {f: argmax_first(s[s.population == p], f, al.grid(f), split) for f in TUNABLE}
                    for p in ("P2", "P3")}
    out["allocators_at_grid_edge"] = {p: grid_edge_hits(out["allocators"][p], al) for p in ("P2", "P3")}
    out["comparator"] = {p: best_member(mem, p, "train") for p in ("P2", "P3")}
    out["comparator_best_on_val"] = {p: best_member(mem, p, "val") for p in ("P2", "P3")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if SELECTION.exists():
        sys.exit(f"{SELECTION.name} already exists; selection is made once (D-081).")
    al, _ = load_configs()
    t0, git = time.time(), git_state()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jobs = [(s, sp, n) for sp, n in (("train", al.n_train), ("val", al.n_val)) for s in al.tuning_scenarios]
    with ProcessPoolExecutor(args.workers) as ex:
        agent_rows = [r for x in ex.map(agent_job, jobs) for r in x]
        ag = pooled(agent_rows, ["family", "value"])
        agent_sel = {f: argmax_first(ag, f, DCFG.grid(f), "train") for f in DIVERSE_FAMILIES}
        print("agents selected:", agent_sel, flush=True)
        res = list(ex.map(allocator_job, [j + (agent_sel,) for j in jobs]))
    member_rows = [r for a, _ in res for r in a]
    alloc_rows = [r for _, b in res for r in b]
    sel = select_all(agent_rows, member_rows, alloc_rows, al)
    out = ROOT / "runs" / f"diverse_tuning_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    for nm, rows in (("agents", agent_rows), ("members", member_rows), ("allocators", alloc_rows)):
        pd.DataFrame(rows).to_parquet(out / f"{nm}.parquet", index=False)
    head = {"agents_diverse_config_hash": DCFG.hash, "allocator_config_hash": al.hash, "tuning_run": out.name,
            "git_commit": git["commit"]}
    meta = head | sel | {"git": git, "versions": _versions(), "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    SELECTION.write_text("# Generated by scripts/tune_diverse.py on train seeds (val as a check), D-081.\n"
                         "# Final once test2 has been run. P1 uses configs/phase3_selection.yaml.\n"
                         + yaml.safe_dump(head | sel, sort_keys=False), encoding="utf-8")
    print(yaml.safe_dump(sel, sort_keys=False), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
