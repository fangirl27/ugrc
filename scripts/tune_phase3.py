"""Phase 3 allocator tuning: every candidate of every tunable allocator on train seeds
(and val seeds as a check), then the pre-registered selection (configs/allocator.yaml,
D-037).

    python scripts/tune_phase3.py [--workers 2]

Writes runs/phase3_tuning_<utc>_<allocator hash>/ (tuning.parquet, scores.parquet,
meta.json; write-once) and configs/phase3_selection.yaml. Refuses to overwrite an
existing selection: re-tuning after test results exist would be tuning on test.

Also fixed here, on train seeds only:
  best_agent   the H2 comparator, the agent family with the highest train score
               (same criterion and scenario weighting as every other selection), D-074.
  grid edges   if a selection sits on the end of its grid away from equal weights
               (largest kappa or eta, smallest c), the optimum may lie outside the grid:
               the script refuses to write the selection unless --allow-edge is given,
               and records the flag either way (D-076).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bench.ensemble import TUNABLE
from bench.env import simulate
from bench.experiment import load_scenario
from bench.io import _versions, git_state
from bench.phase3 import best_agent, candidates, grid_edge_hits, load_configs, phase2_selection, population, \
    run_allocator, select, tuning_scores

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "configs" / "phase3_selection.yaml"


def _job(args):
    name, split, n = args
    al, ew = load_configs()
    sel2, _ = phase2_selection()
    t0 = time.time()
    m = simulate(load_scenario(name), split, n)
    pop = population(m, sel2, ew)
    rows = []
    for fam, v in candidates(al):
        c, ro = run_allocator(m, pop, al, fam, v)
        rows.append(pd.DataFrame({"scenario": name, "split": split, "family": fam,
                                  "value": float("nan") if v is None else float(v), "allocator": c.name,
                                  "path": m.paths, "terminal_log_wealth": ro.log_wealth[:, -1]}))
    for f, r in zip(pop.families, pop.records):          # agents too, for reference only
        rows.append(pd.DataFrame({"scenario": name, "split": split, "family": "agent:" + f, "value": float("nan"),
                                  "allocator": r.name, "path": m.paths,
                                  "terminal_log_wealth": r.rollout.log_wealth[:, -1]}))
    print(f"  done {name:16s} {split:5s} in {time.time() - t0:6.1f}s", flush=True)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--allow-edge", action="store_true",
                    help="write the selection even if it sits on the non-EW edge of its grid (D-076)")
    args = ap.parse_args()
    if SELECTION.exists():
        sys.exit(f"{SELECTION.name} already exists; selection is made once (D-037).")
    al, ew = load_configs()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"phase3_tuning_{stamp}_{al.hash[:10]}"
    out.mkdir(parents=True, exist_ok=False)
    git = git_state()
    jobs = [(s, split, n) for split, n in (("train", al.n_train), ("val", al.n_val)) for s in al.tuning_scenarios]
    print(f"tuning {len(jobs)} (scenario, split) jobs x {len(candidates(al))} allocators, {args.workers} worker(s)",
          flush=True)
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            frames = list(ex.map(_job, jobs))
    else:
        frames = [_job(j) for j in jobs]
    df = pd.concat(frames, ignore_index=True)
    alloc = df[~df.family.str.startswith("agent:")]
    alloc_eq = alloc.assign(value=alloc.value.fillna(-1.0))     # EW has no value; keep it in the groupby
    scores = tuning_scores(alloc_eq)
    sel = select(scores, al, "train")
    sel_val = select(scores, al, "val")
    ag = df[df.family.str.startswith("agent:")].assign(family=lambda d: d.family.str.removeprefix("agent:"))
    ag_scores = (ag.groupby(["split", "family", "scenario"]).terminal_log_wealth.mean()
                 .groupby(["split", "family"]).mean().rename("score").reset_index())
    best = best_agent(ag_scores, "train")
    best_val = best_agent(ag_scores, "val")
    edge = grid_edge_hits(sel, al)
    df.to_parquet(out / "tuning.parquet", index=False)
    scores.to_parquet(out / "scores.parquet", index=False)
    sel2, B = phase2_selection()
    meta = {"run_id": out.name, "created_utc": stamp, "allocator_config": al.to_dict(), "allocator_config_hash": al.hash,
            "early_warning_config_hash": ew.hash, "phase2_selection": sel2, "burn_in": B,
            "scenario_config_hashes": {s: load_scenario(s).hash for s in al.tuning_scenarios},
            "selection_train": sel, "best_on_val": sel_val, "at_grid_edge": edge,
            "best_agent_train": best, "best_agent_val": best_val,
            "agent_scores": ag_scores.to_dict(orient="records"), "git": git, "versions": _versions(),
            "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if any(edge.values()) and not args.allow_edge:
        sys.exit(f"selection on the non-EW edge of its grid: {[f for f, e in edge.items() if e]} "
                 f"(selection {sel}). Widen the grid in configs/allocator.yaml, or pass --allow-edge "
                 f"to accept it (D-076). Nothing written to {SELECTION.name}; tuning run kept in {out.name}.")
    doc = {"allocator_config_hash": al.hash, "tuning_run": out.name, "git_commit": git["commit"],
           "selection": {f: float(v) for f, v in sel.items()},
           "best_on_val": {f: float(v) for f, v in sel_val.items()},
           "val_agrees": {f: bool(sel[f] == sel_val[f]) for f in TUNABLE},
           "at_grid_edge": edge, "edge_allowed": bool(args.allow_edge),
           "best_agent": {"family": best, "rule": "max mean train terminal log wealth, scenarios equally weighted",
                          "train_score": float(ag_scores.query("split == 'train' and family == @best").score.iloc[0]),
                          "best_on_val": best_val, "val_agrees": bool(best == best_val)}}
    SELECTION.write_text("# Generated by scripts/tune_phase3.py on train seeds (val seeds as a check).\n"
                         "# Selection is final once test results exist (DECISIONS.md D-037).\n"
                         + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    print(scores.pivot_table(index=["family", "value"], columns="split", values="score").to_string(float_format="%.5f"))
    print(ag_scores.pivot_table(index="family", columns="split", values="score").to_string(float_format="%.5f"))
    print("selected:", sel, "| best on val:", sel_val, "| H2 best agent:", best, f"(val: {best_val})",
          "| at grid edge:", edge, f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
