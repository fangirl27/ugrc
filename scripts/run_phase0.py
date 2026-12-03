"""Simulate one config, roll out the oracle, the Merton reference and a grid of
fixed mixes on identical paths, and save everything as a write-once run.

    python scripts/run_phase0.py --config configs/e1_drift.yaml --n-paths 1000
"""

from __future__ import annotations

import argparse

import numpy as np

from bench.config import load_config
from bench.env import simulate
from bench.io import write_run
from bench.oracle import FullInfoOracle, MertonReference
from bench.portfolio import FixedMix, run_agent, run_oracle


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="dev", choices=["train", "val", "test", "dev"])
    ap.add_argument("--n-paths", type=int, default=1000)
    ap.add_argument("--fixed", type=float, nargs="*", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    ap.add_argument("--root", default=None, help="output root (default: <repo>/runs)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    m = simulate(cfg, args.split, args.n_paths)
    oracle = run_oracle(m, FullInfoOracle(cfg))
    rollouts = [oracle, run_oracle(m, MertonReference(cfg))] + [run_agent(m, FixedMix(p)) for p in args.fixed]

    kw = {} if args.root is None else {"root": args.root}
    run_dir = write_run(m, rollouts, **kw)

    print(f"config {cfg.name}  hash {cfg.short_hash}  split {args.split}  paths {m.n_paths}")
    print(f"{'agent':<14}{'mean log W_T':>14}{'95% CI':>24}{'oracle - agent':>22}")
    for ro in rollouts:
        u = ro.terminal_utility
        d = oracle.terminal_utility - u
        h = 1.96 * u.std(ddof=1) / np.sqrt(len(u))
        hd = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        print(f"{ro.name:<14}{u.mean():>14.4f}{f'[{u.mean() - h:.4f}, {u.mean() + h:.4f}]':>24}"
              f"{f'{d.mean():+.4f} +/- {hd:.4f}':>22}")
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
