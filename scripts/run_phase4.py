"""Phase 4, step 4: test-seed evaluation of the RL agent against every baseline (D-056 to D-058).

    python scripts/run_phase4.py --workers 2

Needs configs/phase4_selection.yaml and models/phase4/manifest.json
(scripts/train_phase4.py). Each scenario: 2000 test paths, references, the Phase 2
agents at their selected settings, the five RL seeds and the narrow run, all on the
same paths. Writes, write-once: runs/<...> (paths and every policy), evals/<...>
(Phase 1 metric tables), and evals/phase4_<stamp>/ with what the report needs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from bench import phase4 as p4
from bench.agents import load_agents_config
from bench.env import simulate
from bench.experiment import evaluate_phase2, load_scenario, references, selected_agents
from bench.io import git_state, write_run
from bench.metrics.config import load_metrics_config
from bench.metrics.evaluate import write_evaluation
from bench.metrics.policy import policy_error
from bench.portfolio import run_agent

ROOT = Path(__file__).resolve().parents[1]
MCFG = load_metrics_config(ROOT / "configs" / "metrics.yaml")
ACFG = load_agents_config(ROOT / "configs" / "agents.yaml")
SEL2 = yaml.safe_load((ROOT / "configs" / "phase2_selection.yaml").read_text())


def rl_agents(cfg4):
    man = json.loads((p4.MODELS / "manifest.json").read_text())
    cand = p4.selected_candidate(cfg4)
    out = []
    for mdl in man["models"]:
        if mdl["kind"] == "gate":
            continue
        f = p4.MODELS / mdl["file"]
        if hashlib.sha256(f.read_bytes()).hexdigest() != mdl["sha256"]:
            raise RuntimeError(f"{f.name}: checksum does not match the manifest")
        name = f"rl_s{mdl['seed']}" if mdl["kind"] == "final" else "rl_narrow"
        out.append(p4.load_agent(f, cand, cfg4, name))
    return out


def scenario_job(name: str) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    cfg4 = p4.load()
    ev4 = cfg4.raw["evaluation"]
    cfg = load_scenario(name)
    B = int(SEL2["burn_in"])
    m = simulate(cfg, "test", int(ev4["n_paths"]["test"]))
    refs = references(m)
    base = selected_agents(ACFG, SEL2["selection"], cfg)
    ros = [run_agent(m, a) for a in base] + [run_agent(m, a) for a in rl_agents(cfg4)]
    ev = evaluate_phase2(m, refs, ros, MCFG, B, extra_meta={"phase": 4, "phase4_config_hash": cfg4.hash,
                                                            "selection": p4.load_selection()["selected"],
                                                            "split_note": "test, used once"})
    run_dir = write_run(m, list(refs.rollouts.values()) + ros,
                        extra={"phase": 4, "phase4_config_hash": cfg4.hash, "burn_in": B})
    e1 = write_evaluation(ev.primary)
    e2 = write_evaluation(ev.vs_full) if ev.vs_full is not None else None
    ref = refs.rollouts[ev.meta["reference"]]
    names = [r.name for r in ros]
    pi = np.stack([r.pi for r in ros], 2)                          # (P, T, A)
    P, T, A = pi.shape
    err = policy_error(pi, ref.pi)

    pp = ev.primary.per_path.copy()
    tol = float(ev4["bound_tol"])
    lo, hi = cfg.portfolio.pi_min, cfg.portfolio.pi_max
    at_bound = ((pi[:, B:] <= lo + tol) | (pi[:, B:] >= hi - tol)).mean(1)          # (P, A)
    at_upper = (pi[:, B:] >= hi - tol).mean(1)
    tau = ev.tau_eval
    H = MCFG.post_shock_horizon
    n_post = np.where(tau >= 0, np.minimum(H, T - np.maximum(tau, 0)), 0)
    alloc_sd = pi[:, B:].std(1)
    extra = {"at_bound": at_bound, "at_upper": at_upper, "alloc_sd": alloc_sd}
    for k, v in extra.items():
        pp[k] = v.T.ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        pp["post_err_mean"] = pp["cde_post"] / np.tile(np.where(n_post > 0, n_post, np.nan), A)

    # event-time mean policy error and mean allocation, offsets -42..125 around tau_eval
    offs = np.arange(-42, 126)
    use = tau >= 0
    event = {}
    if use.any():
        idx = tau[use][:, None] + offs[None]
        ok = (idx >= 0) & (idx < T)
        ii = np.clip(idx, 0, T - 1)
        rows = np.arange(use.sum())[:, None]
        for key, arr in (("err", err), ("pi", pi)):
            e = np.where(ok[:, :, None], arr[use][rows, ii], np.nan)
            n = np.isfinite(e).sum(0)
            event[key] = np.where(n > 0, np.nansum(e, 0) / np.maximum(n, 1), np.nan)
        e = np.where(ok, ref.pi[use][rows, ii], np.nan)
        event["ref_pi"] = np.nanmean(e, 0)
    # time profile of mean allocation (all paths), for the figure and the timing check
    mean_pi_t = pi.mean(0)                                                       # (T, A)
    timing = None
    if name == ev4["timing_check"]["scenario"]:
        tc = ev4["timing_check"]
        timing = {}
        for t_ in tc["taus"]:
            inner = pi[:, t_ - tc["inner"]: t_ + tc["inner"]].mean(1)
            outer = np.concatenate([pi[:, t_ - tc["outer"][1]: t_ - tc["outer"][0]],
                                    pi[:, t_ + tc["outer"][0]: t_ + tc["outer"][1]]], axis=1).mean(1)
            timing[int(t_)] = inner - outer                                       # (P, A)
    sec = round(time.time() - t0, 1)
    print(f"  {name:16s} done in {sec:.0f}s", flush=True)
    return {"name": name, "names": names, "per_path": pp, "summary": ev.primary.summary,
            "summary_full": None if ev.vs_full is None else ev.vs_full.summary, "meta": ev.primary.meta,
            "run_dir": run_dir.name, "eval_dir": e1.name, "full_dir": None if e2 is None else e2.name,
            "event": {k: v for k, v in event.items()}, "offs": offs, "mean_pi_t": mean_pi_t,
            "ref_mean_pi_t": ref.pi.mean(0), "timing": timing, "B": B, "seconds": sec,
            "n_post_paths": int(use.sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--scenarios", nargs="*")
    args = ap.parse_args()
    cfg4 = p4.load()
    sel = p4.load_selection()
    if sel["phase4_config_hash"] != cfg4.hash:
        raise SystemExit("configs/phase4.yaml changed after selection")
    scen = args.scenarios or cfg4.raw["evaluation"]["scenarios"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "evals" / f"phase4_{stamp}_{cfg4.short_hash}"
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(scenario_job, scen))
    index = {}
    for r in res:
        n = r["name"]
        r["per_path"].assign(scenario=n).to_parquet(out / f"per_path_{n}.parquet", index=False)
        r["summary"].assign(scenario=n).to_parquet(out / f"summary_{n}.parquet", index=False)
        if r["summary_full"] is not None:
            r["summary_full"].assign(scenario=n).to_parquet(out / f"summary_full_{n}.parquet", index=False)
        arrays = {"offs": r["offs"], "mean_pi_t": r["mean_pi_t"], "ref_mean_pi_t": r["ref_mean_pi_t"]}
        arrays |= {f"event_{k}": v for k, v in r["event"].items()}
        if r["timing"]:
            arrays |= {f"timing_{t}": v for t, v in r["timing"].items()}
        np.savez_compressed(out / f"arrays_{n}.npz", **arrays)
        index[n] = {k: r[k] for k in ("names", "run_dir", "eval_dir", "full_dir", "B", "seconds", "n_post_paths")}
        index[n]["reference"] = r["meta"]["reference"]
    # statistics for the report (two-level bootstrap etc., D-058), written once next to the per-path tables
    parts = {k: [] for k in ("desc", "latency", "compare", "h1", "spread", "narrow")}
    timing = []
    for r in res:
        st = p4.analyse_scenario(r["per_path"], r["names"], cfg4, MCFG.cvar_alpha, MCFG.n_boot, MCFG.boot_seed)
        for k in parts:
            if not st[k].empty:
                parts[k].append(st[k].assign(scenario=r["name"]))
        for t_, dips in (r["timing"] or {}).items():
            for row in p4.timing_stats(dips, r["names"], cfg4, MCFG.n_boot, MCFG.boot_seed):
                timing.append(row | {"scenario": r["name"], "tau": int(t_)})
        print(f"  analysed {r['name']}", flush=True)
    for k, v in parts.items():
        if v:
            pd.concat(v, ignore_index=True).to_parquet(out / f"stats_{k}.parquet", index=False)
    pd.DataFrame(timing).to_parquet(out / "stats_timing.parquet", index=False)
    meta = {"created_utc": stamp, "phase4_config_hash": cfg4.hash, "selection": sel["selected"],
            "metrics_config_hash": MCFG.hash, "agents_config_hash": ACFG.hash, "git": git_state(),
            "torch": torch.__version__, "scenarios": index}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"results -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
