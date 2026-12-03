"""Sensitivity of the IU allocator to the no-data uncertainty value (D-077).

    python scripts/sensitivity_phase3_u.py [--workers 4] [--n 500]

Dev split only (never test). For each Phase 2 scenario, runs the population once and
the selected IU allocator with the no-data u (the fixed mix always, learners in
warm-up) set to each of NO_DATA_U, plus EW for reference. Reports, per scenario,
mean exact expected regret over t >= B against the primary reference, steady policy
error, and IU's mean weight on the fixed mix over t >= B. The pre-registered value
(D-075) is 0.75; the other two are the sensitivity check, not a re-selection.

Writes evals/phase3_u_sensitivity_<utc>/ (sensitivity.parquet, meta.json).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from bench.env import simulate  # noqa: E402
from bench.experiment import load_scenario, primary_reference, references  # noqa: E402
from bench.phase3 import load_configs, load_phase3_selection, phase2_selection, population, run_allocator  # noqa: E402

NO_DATA_U = (0.0, 0.375, 0.75)          # pre-registered in D-077; 0.75 = (pi_max - pi_min) / 2 is the primary


def _job(args):
    name, n = args
    from run_phase3 import _regret_exact            # same estimator as the main run
    t0 = time.time()
    al, ew = load_configs()
    sel2, B = phase2_selection()
    kappa = load_phase3_selection()["inverse_uncertainty"]
    m = simulate(load_scenario(name), "dev", n)
    refs = references(m)
    ref = refs.rollouts[primary_reference(m.cfg)]
    pop = population(m, sel2, ew)
    fx = pop.families.index("fixed_mix")
    runs = [("EW", None, *run_allocator(m, pop, al, "equal_weight", None))]
    runs += [(f"IU u0={u:g}", u, *run_allocator(m, pop, al, "inverse_uncertainty", kappa, no_data_u=u))
             for u in NO_DATA_U]
    pis = np.stack([ro.pi for *_, ro in runs], axis=2)
    reg = _regret_exact(m, refs, ref, pis, B)
    rows = []
    for j, (lab, u, c, ro) in enumerate(runs):
        rows.append({"scenario": name, "allocator": lab, "no_data_u": u, "kappa": kappa if u is not None else None,
                     "regret_exact_tB": float(reg[:, j].mean()),
                     "regret_exact_tB_se": float(reg[:, j].std(ddof=1) / np.sqrt(n)),
                     "policy_error_steady": float(np.abs(ro.pi - ref.pi)[:, B:].mean()),
                     "weight_fixed_mix_tB": float(c.weights[:, B:, fx].mean())})
    print(f"  {name:16s} {time.time() - t0:6.1f}s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    _, ew = load_configs()
    jobs = [(s, a.n) for s in ew.phase2_scenarios]
    t0 = time.time()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            rows = [r for rs in ex.map(_job, jobs) for r in rs]
    else:
        rows = [r for j in jobs for r in _job(j)]
    df = pd.DataFrame(rows)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "evals" / f"phase3_u_sensitivity_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    df.to_parquet(out / "sensitivity.parquet", index=False)
    (out / "meta.json").write_text(json.dumps({"no_data_u": NO_DATA_U, "split": "dev", "n_paths": a.n,
                                               "phase3_selection": load_phase3_selection(),
                                               "seconds": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df.pivot_table(index="scenario", columns="allocator", values="regret_exact_tB").to_string(float_format="%.4f"))
    print(df.pivot_table(index="scenario", columns="allocator", values="weight_fixed_mix_tB").to_string(float_format="%.3f"))
    print(f"-> {out.name}")


if __name__ == "__main__":
    main()
