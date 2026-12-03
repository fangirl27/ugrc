"""Frozen settings of the D-081 agents (configs/agents_diverse.yaml) and their factory."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from bench.agents.diverse import BOCPDAgent, TrendFollower, VolTarget
from bench.config import Config

DIVERSE_FAMILIES = ("vol_target", "trend", "bocpd")
MAX_WARMUP = 189          # the Phase 3 burn-in B, which must not move (D-081)


@dataclass(frozen=True)
class DiverseConfig:
    name: str
    warmup_pi: float
    vol_grid: tuple[float, ...]
    vol_window: int
    trend_grid: tuple[int, ...]
    bocpd_grid: tuple[float, ...]
    bocpd_init: int
    bocpd_kappa0: float
    bocpd_alpha0: float
    bocpd_recent: int

    @property
    def hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def short_hash(self) -> str:
        return self.hash[:10]

    def grid(self, family: str) -> tuple:
        return {"vol_target": self.vol_grid, "trend": self.trend_grid, "bocpd": self.bocpd_grid}[family]

    def warmup_of(self, family: str, value) -> int:
        return {"vol_target": self.vol_window, "trend": int(value), "bocpd": self.bocpd_init}[family]


def from_dict(raw: dict) -> DiverseConfig:
    expected = {"": {"name", "warmup_pi", "vol_target", "trend", "bocpd"}, "vol_target": {"grid", "window"},
                "trend": {"grid"}, "bocpd": {"grid", "init", "kappa0", "alpha0", "recent"}}
    for sec, keys in expected.items():
        got = set(raw if sec == "" else raw[sec])
        if got != keys:
            raise ValueError(f"agents_diverse {sec or 'top level'}: expected keys {sorted(keys)}, got {sorted(got)}")
    v, tr, b = raw["vol_target"], raw["trend"], raw["bocpd"]
    c = DiverseConfig(
        name=str(raw["name"]), warmup_pi=float(raw["warmup_pi"]), vol_grid=tuple(float(x) for x in v["grid"]),
        vol_window=int(v["window"]), trend_grid=tuple(int(x) for x in tr["grid"]),
        bocpd_grid=tuple(float(x) for x in b["grid"]), bocpd_init=int(b["init"]), bocpd_kappa0=float(b["kappa0"]),
        bocpd_alpha0=float(b["alpha0"]), bocpd_recent=int(b["recent"]))
    for fam in DIVERSE_FAMILIES:
        if len(set(c.grid(fam))) != 6:
            raise ValueError(f"{fam}: every agent gets exactly six candidate values")
        if max(c.warmup_of(fam, x) for x in c.grid(fam)) > MAX_WARMUP:
            raise ValueError(f"{fam}: warm-up longer than the burn-in {MAX_WARMUP}")
    return c


def load_diverse_config(path: str | Path) -> DiverseConfig:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f) or {})


def make_diverse_agent(c: DiverseConfig, family: str, value, cfg: Config):
    """cfg supplies only public numerics (quadrature nodes, solver tolerance), never market parameters."""
    if family == "vol_target":
        return VolTarget(float(value), c.vol_window, c.warmup_pi)
    if family == "trend":
        return TrendFollower(int(value), c.warmup_pi)
    if family == "bocpd":
        return BOCPDAgent(float(value), c.bocpd_init, c.bocpd_kappa0, c.bocpd_alpha0, c.bocpd_recent, c.warmup_pi,
                          cfg.oracle.gh_nodes, cfg.oracle.xtol)
    raise ValueError(f"unknown agent family {family!r}")
