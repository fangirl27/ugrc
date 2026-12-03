"""Frozen, validated metric parameters (configs/metrics.yaml).

Separate from the market Config so that adding metrics did not change any Phase 0
config hash. Its own hash is stored next to every evaluation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

Window = tuple[int, int]


@dataclass(frozen=True)
class MetricsConfig:
    name: str
    zero_tol: float
    post_shock_horizon: int
    latency_epsilon: float
    latency_k: int
    recovery_early: Window
    recovery_late: Window
    cvar_alpha: float
    min_tail_obs: int
    crash_window: Window
    ew_horizon: int
    n_boot: int
    ci: float
    boot_seed: int

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    @property
    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def short_hash(self) -> str:
        return self.hash[:10]


def _window(w) -> Window:
    lo, hi = int(w[0]), int(w[1])
    if not 0 <= lo < hi:
        raise ValueError(f"window must satisfy 0 <= start < end, got {w}")
    return lo, hi


def from_dict(raw: dict) -> MetricsConfig:
    expected = {"name", "policy", "post_shock", "latency", "recovery", "risk", "early_warning", "bootstrap"}
    unknown = set(raw) - expected
    if unknown:
        raise ValueError(f"unknown metrics config keys: {sorted(unknown)}")
    cfg = MetricsConfig(
        name=str(raw["name"]),
        zero_tol=float(raw["policy"]["zero_tol"]),
        post_shock_horizon=int(raw["post_shock"]["horizon"]),
        latency_epsilon=float(raw["latency"]["epsilon"]),
        latency_k=int(raw["latency"]["k"]),
        recovery_early=_window(raw["recovery"]["early"]),
        recovery_late=_window(raw["recovery"]["late"]),
        cvar_alpha=float(raw["risk"]["cvar_alpha"]),
        min_tail_obs=int(raw["risk"]["min_tail_obs"]),
        crash_window=_window(raw["risk"]["crash_window"]),
        ew_horizon=int(raw["early_warning"]["horizon"]),
        n_boot=int(raw["bootstrap"]["n_boot"]),
        ci=float(raw["bootstrap"]["ci"]),
        boot_seed=int(raw["bootstrap"]["seed"]),
    )
    validate(cfg)
    return cfg


def validate(c: MetricsConfig) -> None:
    if c.zero_tol < 0:
        raise ValueError("zero_tol must be non-negative")
    if c.post_shock_horizon < 1:
        raise ValueError("post_shock horizon must be at least 1")
    if c.latency_epsilon <= 0:
        raise ValueError("latency epsilon must be positive")
    if c.latency_k < 1:
        raise ValueError("latency k must be at least 1")
    if c.recovery_early[1] > c.recovery_late[0]:
        raise ValueError("recovery early window must end before the late window starts")
    if not 0.5 <= c.cvar_alpha < 1:
        raise ValueError("cvar_alpha must lie in [0.5, 1)")
    if c.min_tail_obs < 1:
        raise ValueError("min_tail_obs must be at least 1")
    if c.ew_horizon < 1:
        raise ValueError("early-warning horizon must be at least 1")
    if c.n_boot < 100 or not 0 < c.ci < 1:
        raise ValueError("need n_boot >= 100 and 0 < ci < 1")


def load_metrics_config(path: str | Path) -> MetricsConfig:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f) or {})
