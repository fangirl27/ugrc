"""Frozen Phase 4 protocol (configs/phase4.yaml) and its hash."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Candidate:
    window: int
    learning_rate: float

    @property
    def tag(self) -> str:
        return f"L{self.window}_lr{self.learning_rate:.0e}".replace("e-0", "e-")


@dataclass(frozen=True)
class Phase4Config:
    raw: dict

    # ---- convenience accessors (the raw dict is the single source of truth)
    @property
    def name(self) -> str:
        return self.raw["name"]

    @property
    def algorithm(self) -> str:
        return self.raw["algorithm"]

    @property
    def reward_scale(self) -> float:
        return float(self.raw["reward"]["scale"])

    @property
    def gamma(self) -> float:
        return float(self.raw["reward"]["gamma"])

    @property
    def obs(self) -> dict:
        return self.raw["observation"]

    @property
    def ppo(self) -> dict:
        return self.raw["ppo"]

    @property
    def sac(self) -> dict:
        return self.raw["sac"]

    @property
    def n_envs(self) -> int:
        return int((self.raw["sac"] if self.algorithm == "sac" else self.raw["ppo"])["n_envs"])

    @property
    def network(self) -> dict:
        return self.raw["network"]

    @property
    def timesteps(self) -> int:
        return int(self.raw["budget"]["timesteps"])

    @property
    def checkpoint_every(self) -> int:
        return int(self.raw["budget"]["checkpoint_every"])

    @property
    def grid(self) -> tuple[Candidate, ...]:
        return tuple(Candidate(int(g["window"]), float(g["learning_rate"])) for g in self.raw["tuning"]["grid"])

    @property
    def dist(self) -> dict:
        return self.raw["training_distribution"]

    def candidate(self, d: dict) -> Candidate:
        return Candidate(int(d["window"]), float(d["learning_rate"]))

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.raw))

    @property
    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def short_hash(self) -> str:
        return self.hash[:10]


def validate(c: Phase4Config) -> None:
    r = c.raw
    if r["algorithm"] not in ("ppo", "sac"):
        raise ValueError("algorithm must be ppo or sac")
    if r["algorithm"] not in r:
        raise ValueError(f"missing settings section for {r['algorithm']}")
    b = r.get("budget")
    if not isinstance(b, dict) or not isinstance(b.get("timesteps"), int) or not isinstance(b.get("checkpoint_every"), int):
        raise ValueError("budget needs integer timesteps and checkpoint_every")
    if r["algorithm"] == "sac" and set(r["sac"]) != {"n_envs", "buffer_size", "learning_starts", "batch_size", "tau",
                                                     "train_freq", "gradient_steps", "ent_coef", "target_entropy"}:
        raise ValueError("sac section has unexpected keys")
    if len(c.grid) != 6:
        raise ValueError("tuning budget is six candidates, like every other family (D-026)")
    if len(set(c.grid)) != 6:
        raise ValueError("tuning candidates must be distinct")
    if c.reward_scale <= 0:
        raise ValueError("reward scale must be positive (it must not change the optimum)")
    if not 0 <= c.gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if max(g.window for g in c.grid) > c.obs["horizon"]:
        raise ValueError("observation window longer than the episode")
    seeds = list(r["final"]["training_seeds"]) + [r["tuning"]["selection_seed"], r["gate"]["seed"],
                                                  r["narrow"]["seed"]]
    if len(set(seeds)) != len(seeds):
        raise ValueError("training seeds of final, selection, gate and narrow runs must all differ")
    if "test" in r["tuning"]["n_paths"]:
        raise ValueError("never tune on test seeds")
    w = c.dist["family_weights"]
    if set(w) != {"e0", "drift", "vol", "jump", "crash", "precursor", "regime"} or min(w.values()) <= 0:
        raise ValueError("training distribution must give every scenario type positive weight (no held-out types)")


def load_phase4_config(path: str | Path) -> Phase4Config:
    with open(path, encoding="utf-8") as f:
        c = Phase4Config(yaml.safe_load(f))
    validate(c)
    return c
