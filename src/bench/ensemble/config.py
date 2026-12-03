"""Phase 3 configs: allocators (configs/allocator.yaml) and early warning
(configs/early_warning.yaml). Frozen after loading; their hashes go into every
Phase 3 run and evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

ALLOCATOR_FAMILIES = ("equal_weight", "inverse_uncertainty", "exp_weights", "disagreement_gated")
TUNABLE = ("inverse_uncertainty", "exp_weights", "disagreement_gated")


def _hash(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class AllocatorConfig:
    name: str
    population: tuple[str, ...]
    u_floor: float
    iu_grid: tuple[float, ...]
    exp_grid: tuple[float, ...]
    exp_half_life: float
    gate_grid: tuple[float, ...]
    tuning_scenarios: tuple[str, ...]
    n_train: int
    n_val: int
    n_test: int
    n_dev: int
    eval_scenarios: tuple[str, ...]

    def grid(self, family: str) -> tuple[float, ...]:
        return {"equal_weight": (), "inverse_uncertainty": self.iu_grid, "exp_weights": self.exp_grid,
                "disagreement_gated": self.gate_grid}[family]

    def to_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @property
    def hash(self) -> str:
        return _hash(self.to_dict())


def load_allocator_config(path: str | Path) -> AllocatorConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    c = AllocatorConfig(
        name=str(raw["name"]), population=tuple(raw["population"]), u_floor=float(raw["uncertainty"]["floor"]),
        iu_grid=tuple(float(x) for x in raw["inverse_uncertainty"]["grid"]),
        exp_grid=tuple(float(x) for x in raw["exp_weights"]["grid"]),
        exp_half_life=float(raw["exp_weights"]["half_life"]),
        gate_grid=tuple(float(x) for x in raw["disagreement_gated"]["grid"]),
        tuning_scenarios=tuple(raw["tuning"]["scenarios"]), n_train=int(raw["tuning"]["n_paths"]["train"]),
        n_val=int(raw["tuning"]["n_paths"]["val"]), n_test=int(raw["evaluation"]["n_paths"]["test"]),
        n_dev=int(raw["evaluation"]["n_paths"]["dev"]), eval_scenarios=tuple(raw["evaluation"]["scenarios"]),
    )
    if c.population != ("fixed_mix", "rolling_merton", "hmm_online"):
        raise ValueError("the allocator population is the three Phase 2 agent families (D-034)")
    if c.u_floor <= 0 or c.exp_half_life <= 0:
        raise ValueError("uncertainty floor and half-life must be positive")
    for g in (c.iu_grid, c.exp_grid, c.gate_grid):
        if len(g) != 6 or min(g) <= 0 or list(g) != sorted(g):
            raise ValueError("each tunable allocator gets six positive, increasing candidates (D-037)")
    return c


@dataclass(frozen=True)
class EarlyWarningConfig:
    name: str
    disagreement_agents: tuple[str, ...]
    disagreement_all_agents: tuple[str, ...]
    vol_window: int
    volnorm_window: int
    cusum_ref_window: int
    cusum_min_ref: int
    cusum_k: float
    false_alarm_rate: float
    phase2_scenarios: tuple[str, ...]
    detection_lag: int
    detection_control: str
    ridge: float
    baseline: tuple[str, ...]
    baseline_plus_hmm: tuple[str, ...]
    added: tuple[str, ...]
    precursor_control: str
    precursor_scenarios: tuple[str, ...]
    precursor_window: tuple[int, int]

    def to_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @property
    def hash(self) -> str:
        return _hash(self.to_dict())


def load_early_warning_config(path: str | Path) -> EarlyWarningConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    s, ev, lg, pr = raw["signals"], raw["evaluation"], raw["logistic"], raw["precursor"]
    if s["cusum_mean"] != s["cusum_var"]:
        raise ValueError("both CUSUMs share one reference window and k")
    if ev["start"] != "burn_in":
        raise ValueError("early-warning scoring starts at the burn-in (D-041)")
    c = EarlyWarningConfig(
        name=str(raw["name"]), disagreement_agents=tuple(s["disagreement"]["agents"]),
        disagreement_all_agents=tuple(s["disagreement_all"]["agents"]), vol_window=int(s["rolling_vol"]["window"]),
        volnorm_window=int(s["disagreement_volnorm"]["vol_window"]),
        cusum_ref_window=int(s["cusum_mean"]["ref_window"]), cusum_min_ref=int(s["cusum_mean"]["min_ref"]),
        cusum_k=float(s["cusum_mean"]["k"]), false_alarm_rate=float(ev["false_alarm_rate"]),
        phase2_scenarios=tuple(ev["phase2_scenarios"]), detection_lag=int(ev.get("detection_lag", 0)),
        detection_control=str(ev.get("detection_control", "e0_base")), ridge=float(lg["ridge"]), baseline=tuple(lg["baseline"]),
        baseline_plus_hmm=tuple(lg["baseline_plus_hmm"]), added=tuple(lg["added"]),
        precursor_control=str(pr["control"]), precursor_scenarios=tuple(pr["scenarios"]),
        precursor_window=(int(pr["window"][0]), int(pr["window"][1])),
    )
    if s["disagreement"]["kind"] != "std" or s["disagreement_all"]["kind"] != "std":
        raise ValueError("disagreement is the population std (D-039)")
    if c.vol_window != c.volnorm_window:
        raise ValueError("the volatility in D-tilde is the rolling volatility signal (D-039)")
    if c.detection_lag < 0:
        raise ValueError("detection_lag must be >= 0")
    if not 0 < c.false_alarm_rate < 1 or c.cusum_min_ref < 2 or c.cusum_ref_window < c.cusum_min_ref:
        raise ValueError("bad early-warning settings")
    return c
