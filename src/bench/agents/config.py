"""Frozen agent / tuning / evaluation protocol (configs/agents.yaml)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class HMMOnlineSettings:
    grid: tuple[int, ...]
    refit_every: int
    n_iter: int
    tol: float
    init_switch: float
    kappa: float
    var_floor_frac: float
    p0: tuple[float, float]


@dataclass(frozen=True)
class AgentsConfig:
    name: str
    warmup_pi: float
    fixed_grid: tuple[float, ...]
    rolling_grid: tuple[int, ...]
    hmm: HMMOnlineSettings
    scenarios: tuple[str, ...]
    n_train: int
    n_val: int
    n_test: int
    burn_in_rule: str

    def to_dict(self) -> dict:
        def conv(x):
            if isinstance(x, tuple):
                return [conv(i) for i in x]
            if isinstance(x, dict):
                return {k: conv(v) for k, v in x.items()}
            return x
        return conv(asdict(self))

    @property
    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def short_hash(self) -> str:
        return self.hash[:10]


def from_dict(raw: dict) -> AgentsConfig:
    expected = {"name", "warmup_pi", "fixed_mix", "rolling_merton", "hmm_online", "hmm_true", "tuning", "evaluation"}
    unknown = set(raw) - expected
    if unknown:
        raise ValueError(f"unknown agents config keys: {sorted(unknown)}")
    h = raw["hmm_online"]
    hmm = HMMOnlineSettings(grid=tuple(int(x) for x in h["grid"]), refit_every=int(h["refit_every"]),
                            n_iter=int(h["n_iter"]), tol=float(h["tol"]), init_switch=float(h["init_switch"]),
                            kappa=float(h["kappa"]), var_floor_frac=float(h["var_floor_frac"]),
                            p0=(float(h["p0"][0]), float(h["p0"][1])))
    cfg = AgentsConfig(
        name=str(raw["name"]), warmup_pi=float(raw["warmup_pi"]),
        fixed_grid=tuple(float(x) for x in raw["fixed_mix"]["grid"]),
        rolling_grid=tuple(int(x) for x in raw["rolling_merton"]["grid"]), hmm=hmm,
        scenarios=tuple(raw["tuning"]["scenarios"]), n_train=int(raw["tuning"]["n_paths"]["train"]),
        n_val=int(raw["tuning"]["n_paths"]["val"]), n_test=int(raw["evaluation"]["n_paths"]["test"]),
        burn_in_rule=str(raw["evaluation"]["burn_in"]),
    )
    validate(cfg)
    return cfg


def validate(c: AgentsConfig) -> None:
    sizes = {len(c.fixed_grid), len(c.rolling_grid), len(c.hmm.grid)}
    if len(sizes) != 1:
        raise ValueError("every tunable agent must get the same number of candidate values")
    if max(sizes) > 8:
        raise ValueError("tuning budget is at most 8 values per agent")
    if min(c.rolling_grid + c.hmm.grid) < 2:
        raise ValueError("windows / warm-ups must be at least 2 returns")
    if c.hmm.refit_every < 1 or c.hmm.n_iter < 1 or c.hmm.kappa < 0 or not 0 < c.hmm.var_floor_frac < 1:
        raise ValueError("invalid hmm_online settings")
    if abs(sum(c.hmm.p0) - 1) > 1e-12 or min(c.hmm.p0) < 0:
        raise ValueError("hmm_online p0 must be a probability vector")
    if c.burn_in_rule != "max_selected_warmup":
        raise ValueError("only burn_in: max_selected_warmup is defined")
    if min(c.n_train, c.n_val, c.n_test) < 2:
        raise ValueError("need at least two paths per split")


def load_agents_config(path: str | Path) -> AgentsConfig:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f) or {})
