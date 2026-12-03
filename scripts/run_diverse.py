"""The diverse-agent experiment (D-081): H2, H3 and the diversity comparison.

    python scripts/run_diverse.py --split dev   [--workers 2]     practice run, as often as needed
    python scripts/run_diverse.py --split test2 [--workers 2]     the real run, ONCE

test2 is refused unless the checkout is clean, a full dev run has finished and test2 has never
finished before. An attempt that died may be repeated with --restart and unchanged code only.

Writes evals/diverse_<split>_<utc>/: h2, auroc, precursor, alarms, diagnostics and (dev) the
no-data-u sensitivity as parquet, verdicts.json and, last, meta.json. test2 also saves every
agent and allocator decision under runs/.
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

import numpy as np
import pandas as pd

from bench.diverse import (
    DCFG, MCFG, MEMBERS, POPULATIONS, all_signals, auroc_table, build, code_state, diversity_verdict, h2_table,
    h2_verdict, h3_verdict, load_calibration, load_selection, model_scores, precursor_table, run_allocators, run_pool,
    test2_guard,
)
from bench.env import simulate
from bench.experiment import evaluate_phase2, load_scenario, primary_reference, references
from bench.io import _versions
from bench.metrics._shape import NO_SHOCK
from bench.metrics.early_warning import detection_delay
from bench.metrics.shock import km_median
from bench.metrics.stats import bootstrap
from bench.phase3 import detection_labels, load_configs, phase2_selection, run_allocator

# the E1 AUROCs and the precursor pair read their controls from another scenario's score file
SCORES = "scores_{}.npz"


def alarm_rows(name: str, sig: dict, thr: dict, lab: np.ndarray, event: np.ndarray, B: int, lag: int) -> list[dict]:
    rows = []
    neg = lab == 0
    for k, s in sig.items():
        row = {"scenario": name, "signal": k, "threshold": np.nan if thr.get(k) is None else thr[k]}
        if thr.get(k) is not None:
            alarm = np.isfinite(s) & (s > thr[k])
            row["fa_cell_rate"] = float(alarm[neg].mean()) if neg.any() else np.nan
            if (event != NO_SHOCK).any():
                d = detection_delay(np.where(np.arange(s.shape[1]) >= B, s, np.nan), event, thr[k], lag)
                ok = d.applicable[:, 0]
                t, c = d.time[ok, 0], d.censored[ok, 0]
                est, lo, hi = bootstrap(lambda a, b: np.array(km_median(a, b)), t, c, n_boot=MCFG.n_boot, ci=MCFG.ci,
                                        seed=MCFG.boot_seed)
                row |= {"delay_km_median": float(est), "delay_lo": float(lo), "delay_hi": float(hi),
                        "censoring_rate": float(c.mean()), "n_events": int(ok.sum())}
        rows.append(row)
    return rows


def diagnostics(name: str, pool, ref_pi: np.ndarray, B: int) -> tuple[list[dict], list[dict]]:
    """Share of steps at a bound, and correlations of signed allocation errors over cells t >= B."""
    err, bounds = {}, []
    for k in MEMBERS:
        pi = pool.records[k].rollout.pi[:, B:]
        err[k] = (pi - ref_pi[:, B:]).ravel()
        bounds.append({"scenario": name, "member": k, "at_lower": float((pi <= 0.0).mean()),
                       "at_upper": float((pi >= 1.5).mean()), "mean_pi": float(pi.mean())})
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(np.stack([err[k] for k in MEMBERS]))
    corr = [{"scenario": name, "a": a, "b": b, "corr": float(R[i, j])}
            for i, a in enumerate(MEMBERS) for j, b in enumerate(MEMBERS) if i < j]
    return bounds, corr


def sensitivity(name: str, m, pool, al, sel: dict, ref_pi: np.ndarray, B: int) -> list[dict]:
    """IU with the no-data u set to 0, 0.375 or 0.75 (dev only, never a re-selection)."""
    rows = []
    for p in POPULATIONS:
        pop = build(pool, p)
        for u in (0.0, 0.375, 0.75):
            c, ro = run_allocator(m, pop, al, "inverse_uncertainty", sel["allocators"][p]["inverse_uncertainty"], u)
            rows.append({"scenario": name, "population": p, "no_data_u": u,
                         "policy_error_steady": float(np.abs(ro.pi - ref_pi)[:, B:].mean()),
                         "weight_fixed_mix": float(c.weights[:, B:, 0].mean())})
    return rows


def scenario_job(args) -> dict:
    """Agents, allocators, H2 tables, alarms and the score file of one scenario."""
    name, split, n, sel, cal, out, save_runs = args
    t0 = time.time()
    out = Path(out)
    al, ew = load_configs()
    _, B = phase2_selection()
    cfg = load_scenario(name)
    m = simulate(cfg, split, n)
    refs = references(m)
    ref_pi = refs.rollouts[primary_reference(cfg)].pi
    pool = run_pool(m, sel["agents"])
    allocs = {p: run_allocators(m, build(pool, p), p, al, sel["allocators"][p]) for p in POPULATIONS}
    ro = [pool.records[k].rollout for k in MEMBERS] + [r for a in allocs.values() for _, _, r in a]
    ev = evaluate_phase2(m, refs, ro, MCFG, B, extra_meta={"follow_up": "D-081"})
    agent_names = {k: pool.records[k].name for k in MEMBERS}
    alloc_names = {p: {f: r.name for f, _, r in a} for p, a in allocs.items()}
    h2 = h2_table(name, ev.primary.per_path, agent_names, alloc_names, sel["comparator"])

    sig = all_signals(m, pool, ew)
    lab, event, dropped = detection_labels(m, B, MCFG.ew_horizon, ew.detection_lag)
    files = {"lab": lab, "paths": m.paths}
    if cfg.regime is not None:
        files["lab_b2b"] = detection_labels(m, B, MCFG.ew_horizon, ew.detection_lag, "bear_to_bull")[0]
    scores = sig | model_scores(sig, cal["models"])
    np.savez(out / SCORES.format(name), **files, **{f"s|{k}": v for k, v in scores.items()})
    if save_runs:
        P, T = m.n_paths, m.n_steps
        cols = {"path": np.repeat(m.paths, T).astype(np.int32), "t": np.tile(np.arange(T), P).astype(np.int16)}
        cols |= {f"pi:{r.name}": r.pi.ravel().astype(np.float32) for r in ro}
        d = ROOT / "runs" / out.name
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_parquet(d / f"{name}.parquet", index=False)
    bounds, corr = diagnostics(name, pool, ref_pi, B)
    res = {"h2": h2, "summary": ev.primary.summary.assign(scenario=name), "bounds": bounds, "corr": corr,
           "alarms": alarm_rows(name, sig, cal["thresholds"], lab, event, B, ew.detection_lag),
           "counts": {"scenario": name, "n_events": int((event != NO_SHOCK).sum()), "dropped": dropped,
                      "n_pos": int((lab == 1).sum()), "n_neg": int((lab == 0).sum())},
           "sensitivity": sensitivity(name, m, pool, al, sel, ref_pi, B) if split == "dev" else []}
    print(f"  scenario {name:16s} in {time.time() - t0:6.1f}s", flush=True)
    return res


def _load(out: Path, name: str) -> dict:
    with np.load(out / SCORES.format(name)) as z:
        return {k: z[k] for k in z.files}


def auroc_job(args) -> pd.DataFrame:
    """Time-matched AUROCs of one scenario from the saved scores (D-073)."""
    name, out, control = args
    t0 = time.time()
    out = Path(out)
    z = _load(out, name)
    P, T = z["lab"].shape
    keys = [k for k in z if k.startswith("s|")]
    t, p = np.tile(np.arange(T), P), np.repeat(np.arange(P), T)
    frames = []
    if "lab_b2b" in z:                                                        # E2
        for event, lab in (("primary", z["lab"]), ("bear_to_bull", z["lab_b2b"])):
            if (lab == 1).any():
                use = lab.ravel() >= 0
                frames.append(auroc_table(name, {k[2:]: (z[k].ravel()[use], lab.ravel()[use], t[use], p[use]) for k in keys},
                                          P, False, event))
    elif (z["lab"] == 1).any():                                               # E1 against the shock-free control
        c = _load(out, control)
        if not np.array_equal(c["paths"], z["paths"]):
            raise RuntimeError(f"{name} and {control} are not on the same paths")
        i, j = np.nonzero(z["lab"] == 1)
        y = np.r_[np.ones(len(i), int), np.zeros(len(i), int)]
        frames.append(auroc_table(name, {k[2:]: (np.r_[z[k][i, j], c[k][i, j]], y, np.r_[j, j], np.r_[i, i]) for k in keys},
                                  P, True, "primary"))
    print(f"  auroc    {name:16s} in {time.time() - t0:6.1f}s", flush=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def precursor_job(args) -> pd.DataFrame:
    name, out, control, (a, b) = args
    lead, ctrl = _load(Path(out), name), _load(Path(out), control)
    if not np.array_equal(lead["paths"], ctrl["paths"]):
        raise RuntimeError(f"{name} and {control} are not on the same paths")
    keys = [k for k in lead if k.startswith("s|") and not k.startswith(("s|model:", "s|frozen:"))]
    return precursor_table(name, {k[2:]: lead[k][:, a:b] for k in keys}, {k[2:]: ctrl[k][:, a:b] for k in keys})


def run(split: str, n: int, sel: dict, cal: dict, out: Path, workers: int, save_runs: bool) -> dict:
    """The whole experiment into `out`; returns the verdicts."""
    al, ew = load_configs()
    if phase2_selection()[1] != 189:
        raise RuntimeError("the burn-in is fixed at 189 (D-081)")
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(scenario_job, [(s, split, n, sel, cal, str(out), save_runs) for s in al.eval_scenarios]))
        auc = pd.concat(ex.map(auroc_job, [(s, str(out), ew.detection_control) for s in al.eval_scenarios]),
                        ignore_index=True)
        prec = pd.concat(ex.map(precursor_job, [(s, str(out), ew.precursor_control, ew.precursor_window)
                                                for s in ew.precursor_scenarios]), ignore_index=True)
    h2 = pd.concat([r["h2"] for r in res], ignore_index=True)
    tables = {"h2": h2, "auroc": auc, "precursor": prec,
              "summary": pd.concat([r["summary"] for r in res], ignore_index=True),
              "counts": pd.DataFrame([r["counts"] for r in res])}
    tables |= {k: pd.DataFrame([x for r in res for x in r[k]]) for k in ("alarms", "bounds", "corr", "sensitivity")}
    for k, df in tables.items():
        if len(df):
            df.to_parquet(out / f"{k}.parquet", index=False)
    v = {"H2": h2_verdict(h2), "H3": h3_verdict(auc, prec), "diversity": diversity_verdict(h2, auc)}
    (out / "verdicts.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    for s in al.eval_scenarios:                                               # our own intermediate files
        (out / SCORES.format(s)).unlink()
    return v


def earlier(split: str) -> list[dict]:
    """Earlier full runs of a split: attempt.json is written first, meta.json last."""
    out = []
    for d in sorted((ROOT / "evals").glob(f"diverse_{split}_*")):
        a = json.loads((d / "attempt.json").read_text(encoding="utf-8"))
        if a["full"]:
            out.append({"finished": (d / "meta.json").exists(), "trees": a["code"]["trees"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test2"), required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-paths", type=int, default=None, help="dev only: fewer paths, for a quick look at the plumbing")
    ap.add_argument("--restart", action="store_true", help="repeat a test2 run that did not finish, with unchanged code")
    args = ap.parse_args()
    al, _ = load_configs()
    n = {"dev": al.n_dev, "test2": al.n_test}[args.split] if args.n_paths is None else args.n_paths
    if args.split == "test2" and args.n_paths is not None:
        sys.exit("test2 always uses the registered number of paths")
    sel, cal = load_selection(), load_calibration()
    if cal["agents"] != sel["agents"]:
        sys.exit("the calibration was made for other agent settings")
    state = code_state()
    if args.split == "test2":
        try:
            test2_guard(state, any(a["finished"] for a in earlier("dev")), earlier("test2"), args.restart)
        except RuntimeError as e:
            sys.exit(f"refused: {e}")
    t0 = time.time()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "evals" / f"diverse_{args.split}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    head = {"split": args.split, "n_paths": n, "full": n == {"dev": al.n_dev, "test2": al.n_test}[args.split], "code": state}
    (out / "attempt.json").write_text(json.dumps(head, indent=2), encoding="utf-8")
    v = run(args.split, n, sel, cal, out, args.workers, save_runs=args.split == "test2")
    meta = head | {"created_utc": stamp, "selection": sel, "agents_diverse_config_hash": DCFG.hash,
                   "metrics_config_hash": MCFG.hash, "versions": _versions(), "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"H2: {v['H2']['verdict']} | H3: {v['H3']['verdict']} | {time.time() - t0:.0f}s -> {out.name}")


if __name__ == "__main__":
    main()
