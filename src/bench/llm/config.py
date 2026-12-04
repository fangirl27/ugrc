"""Frozen, validated Phase 5 protocol (configs/phase5.yaml).

Two hashes: `agent_hash` covers everything that shapes a prompt or a decision and is part of
every cache key; `hash` covers the whole file and is stored with every run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from bench.rng import TEST_SPLITS

ROOT = Path(__file__).resolve().parents[3]
MODES = ("direct", "hybrid")
BACKENDS = ("file_exchange", "mock")


@dataclass(frozen=True)
class AgentSettings:
    mode: str
    decision_interval: int
    first_decision: int
    warmup_pi: float
    history_window: int
    use_tools: bool
    use_memory: bool
    memory_k: int
    use_uncertainty: bool
    max_turns: int
    max_retries: int
    max_calls_per_turn: int
    window_min: int
    regime_min_returns: int
    note_max_chars: int
    rationale_max_chars: int
    mu_bounds: tuple[float, float]
    sigma_bounds: tuple[float, float]
    prompt_version: str


@dataclass(frozen=True)
class LLMSettings:
    backend: str
    model: str
    model_version: str
    temperature: float
    temperature_controlled: bool


@dataclass(frozen=True)
class Split:
    split: str
    n_paths: int


@dataclass(frozen=True)
class ExperimentSettings:
    scenarios: tuple[str, ...]
    pilot: Split
    final: Split
    repeat_paths: int
    min_effect: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Phase5Config:
    name: str
    agent: AgentSettings
    llm: LLMSettings
    experiment: ExperimentSettings

    def to_dict(self) -> dict:
        def conv(x):
            if isinstance(x, tuple):
                if x and all(isinstance(i, tuple) and len(i) == 2 and isinstance(i[0], str) for i in x):
                    return {k: conv(v) for k, v in x}
                return [conv(i) for i in x]
            if isinstance(x, dict):
                return {k: conv(v) for k, v in x.items()}
            return x
        return conv(asdict(self))

    @staticmethod
    def _digest(d) -> str:
        return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def hash(self) -> str:
        return self._digest(self.to_dict())

    @property
    def short_hash(self) -> str:
        return self.hash[:10]

    @property
    def agent_hash(self) -> str:
        return self._digest(self.to_dict()["agent"])

    def with_agent(self, **changes) -> "Phase5Config":
        """Copy with some agent settings changed (ablations, tests). Validated again."""
        from dataclasses import replace
        cfg = Phase5Config(self.name, replace(self.agent, **changes), self.llm, self.experiment)
        validate(cfg)
        return cfg


_AGENT_KEYS = {f for f in AgentSettings.__dataclass_fields__}
_LLM_KEYS = {f for f in LLMSettings.__dataclass_fields__}


def _pair(x, what: str) -> tuple[float, float]:
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise ValueError(f"{what} must be a list of two numbers")
    return float(x[0]), float(x[1])


def from_dict(raw: dict) -> Phase5Config:
    unknown = set(raw) - {"name", "agent", "llm", "experiment"}
    if unknown:
        raise ValueError(f"unknown top-level phase5 keys: {sorted(unknown)}")
    a = dict(raw["agent"])
    if set(a) != _AGENT_KEYS:
        raise ValueError(f"agent keys differ: missing {sorted(_AGENT_KEYS - set(a))}, "
                         f"unknown {sorted(set(a) - _AGENT_KEYS)}")
    agent = AgentSettings(
        mode=str(a["mode"]), decision_interval=int(a["decision_interval"]), first_decision=int(a["first_decision"]),
        warmup_pi=float(a["warmup_pi"]), history_window=int(a["history_window"]), use_tools=bool(a["use_tools"]),
        use_memory=bool(a["use_memory"]), memory_k=int(a["memory_k"]), use_uncertainty=bool(a["use_uncertainty"]),
        max_turns=int(a["max_turns"]), max_retries=int(a["max_retries"]),
        max_calls_per_turn=int(a["max_calls_per_turn"]), window_min=int(a["window_min"]),
        regime_min_returns=int(a["regime_min_returns"]), note_max_chars=int(a["note_max_chars"]),
        rationale_max_chars=int(a["rationale_max_chars"]), mu_bounds=_pair(a["mu_bounds"], "mu_bounds"),
        sigma_bounds=_pair(a["sigma_bounds"], "sigma_bounds"), prompt_version=str(a["prompt_version"]),
    )
    l = dict(raw["llm"])
    if set(l) != _LLM_KEYS:
        raise ValueError(f"llm keys differ: missing {sorted(_LLM_KEYS - set(l))}, unknown {sorted(set(l) - _LLM_KEYS)}")
    llm = LLMSettings(backend=str(l["backend"]), model=str(l["model"]), model_version=str(l["model_version"]),
                      temperature=float(l["temperature"]), temperature_controlled=bool(l["temperature_controlled"]))
    e = raw["experiment"]
    unknown = set(e) - {"scenarios", "pilot", "final", "repeat_paths", "min_effect"}
    if unknown:
        raise ValueError(f"unknown experiment keys: {sorted(unknown)}")
    exp = ExperimentSettings(
        scenarios=tuple(str(s) for s in e["scenarios"]),
        pilot=Split(str(e["pilot"]["split"]), int(e["pilot"]["n_paths"])),
        final=Split(str(e["final"]["split"]), int(e["final"]["n_paths"])),
        repeat_paths=int(e["repeat_paths"]),
        min_effect=tuple(sorted((str(k), float(v)) for k, v in e["min_effect"].items())),
    )
    cfg = Phase5Config(name=str(raw["name"]), agent=agent, llm=llm, experiment=exp)
    validate(cfg)
    return cfg


def validate(cfg: Phase5Config) -> None:
    a, l, e = cfg.agent, cfg.llm, cfg.experiment
    if a.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if a.decision_interval < 1:
        raise ValueError("decision_interval must be at least 1")
    if a.first_decision < max(a.window_min, a.decision_interval) or a.first_decision % a.decision_interval:
        raise ValueError("first_decision must be a multiple of decision_interval, at least window_min")
    if not 0.0 <= a.warmup_pi <= 1.5:
        raise ValueError("warmup_pi outside the allocation bounds")
    if a.history_window < 2 or a.window_min < 2 or a.regime_min_returns < a.window_min:
        raise ValueError("history_window and window_min must be at least 2, regime_min_returns at least window_min")
    if a.memory_k < 0 or a.max_retries < 0:
        raise ValueError("memory_k and max_retries must be non-negative")
    if a.max_calls_per_turn < 1 or a.note_max_chars < 1 or a.rationale_max_chars < 1:
        raise ValueError("max_calls_per_turn and the text limits must be positive")
    if a.max_turns < (2 if a.use_tools else 1):
        raise ValueError("max_turns must allow at least one tool turn plus the submit turn when tools are on")
    if not a.mu_bounds[0] < a.mu_bounds[1] or not 0 < a.sigma_bounds[0] < a.sigma_bounds[1]:
        raise ValueError("mu_bounds / sigma_bounds are not valid intervals")
    if l.backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if l.temperature < 0:
        raise ValueError("temperature must be non-negative")
    if not e.scenarios or len(set(e.scenarios)) != len(e.scenarios):
        raise ValueError("scenarios must be a non-empty list without repeats")
    if e.pilot.split in TEST_SPLITS:
        raise ValueError("the pilot must not use a test split")
    if e.final.split != "test3":
        raise ValueError("final results come from the test3 split (D-086)")
    if not 20 <= e.final.n_paths <= 40:
        raise ValueError("the final run uses 20 to 40 paths (D-086)")
    if min(e.pilot.n_paths, e.final.n_paths) < 2 or e.repeat_paths < 1 or e.repeat_paths > e.final.n_paths:
        raise ValueError("need at least two paths per run and 1 <= repeat_paths <= final n_paths")


def load_phase5_config(path: str | Path = ROOT / "configs" / "phase5.yaml") -> Phase5Config:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f) or {})
