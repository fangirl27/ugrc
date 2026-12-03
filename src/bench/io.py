"""Write-once experiment logging.

Each run gets its own directory  runs/<timestamp>_<config name>_<config hash>/
holding parquet tables and a meta.json. Writing into an existing directory is
refused, so earlier results can never be silently overwritten.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bench import __version__
from bench.env.gbm import MarketPaths
from bench.portfolio import Rollout

REPO_ROOT = Path(__file__).resolve().parents[2]


def git_state(repo: Path = REPO_ROOT) -> dict:
    def _git(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = _git("rev-parse", "HEAD")
    return {"commit": commit or None, "dirty": bool(_git("status", "--porcelain")) if commit else None}


def _versions() -> dict:
    import pyarrow
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "pyarrow": pyarrow.__version__, "bench": __version__}


def market_frame(m: MarketPaths) -> pd.DataFrame:
    P, T = m.n_paths, m.n_steps
    pad = lambda a: np.concatenate([a, np.full((P, 1), np.nan)], axis=1)  # returns have T entries, prices T+1
    extra = {} if m.schedule.regime is None else {"regime": pad(m.schedule.regime.astype(float)).ravel()}
    return pd.DataFrame({
        "path": np.repeat(m.paths, T + 1),
        "t": np.tile(np.arange(T + 1), P),
        "price": m.prices.ravel(),
        "log_ret": pad(m.log_ret).ravel(),
        "z": pad(m.z).ravel(),
        "mu": pad(m.schedule.mu).ravel(),
        "sigma": pad(m.schedule.sigma).ravel(),
        "log_jump": pad(m.schedule.log_jump).ravel(),
        **extra,
    })


def shocks_frame(m: MarketPaths) -> pd.DataFrame:
    rows = [
        {"path": int(p), "shock": j, "type": s.type, "value": s.value, "tau": int(m.schedule.tau[i, j]),
         "random_tau": s.is_random}
        for i, p in enumerate(m.paths) for j, s in enumerate(m.cfg.shocks)
    ]
    if m.schedule.regime is not None:  # E2: first switch out of the start state, -1 = never
        rows = [{"path": int(p), "shock": 0, "type": "regime_switch", "value": float("nan"),
                 "tau": int(m.schedule.tau[i, 0]), "random_tau": True} for i, p in enumerate(m.paths)]
    cols = ["path", "shock", "type", "value", "tau", "random_tau"]
    return pd.DataFrame(rows, columns=cols)


def policy_frame(m: MarketPaths, rollouts: list[Rollout]) -> pd.DataFrame:
    P, T = m.n_paths, m.n_steps
    frames = []
    for ro in rollouts:
        frames.append(pd.DataFrame({
            "agent": ro.name,
            "path": np.repeat(m.paths, T),
            "t": np.tile(np.arange(T), P),
            "pi_raw": ro.pi_raw.ravel(),
            "pi": ro.pi.ravel(),
            "wealth_before": ro.wealth[:, :-1].ravel(),
            "wealth_after": ro.wealth[:, 1:].ravel(),
        }))
    return pd.concat(frames, ignore_index=True)


def write_run(m: MarketPaths, rollouts: list[Rollout], root: str | Path = REPO_ROOT / "runs",
              extra: dict | None = None, run_id: str | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(root) / (run_id or f"{stamp}_{m.cfg.name}_{m.split}_{m.cfg.short_hash}")
    run_dir.mkdir(parents=True, exist_ok=False)  # refuse to overwrite

    market_frame(m).to_parquet(run_dir / "market.parquet", index=False)
    shocks_frame(m).to_parquet(run_dir / "shocks.parquet", index=False)
    policy_frame(m, rollouts).to_parquet(run_dir / "policies.parquet", index=False)
    meta = {
        "run_id": run_dir.name,
        "created_utc": stamp,
        "config": m.cfg.to_dict(),
        "config_hash": m.cfg.hash,
        "split": m.split,
        "paths": [int(m.paths[0]), int(m.paths[-1])],
        "n_paths": m.n_paths,
        "seed_master": m.cfg.seeds.master,
        "seed_scheme": "SeedSequence(entropy=master, spawn_key=(split_id, path, stream))",
        "agents": [ro.name for ro in rollouts],
        "git": git_state(),
        "versions": _versions(),
        **(extra or {}),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run_dir


def load_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    return {
        "meta": json.loads((run_dir / "meta.json").read_text(encoding="utf-8")),
        "market": pd.read_parquet(run_dir / "market.parquet"),
        "shocks": pd.read_parquet(run_dir / "shocks.parquet"),
        "policies": pd.read_parquet(run_dir / "policies.parquet"),
    }
