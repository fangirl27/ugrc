"""Frozen, validated experiment configuration.

A config is loaded from YAML once, validated, and then never mutated. Its hash
(SHA-256 of the canonical JSON form) is stored with every run so results can
always be traced back to the exact parameters that produced them.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

ShockType = Literal["drift", "vol", "jump", "drift_ramp", "vol_ramp"]
_SHOCK_TYPES = ("drift", "vol", "jump", "drift_ramp", "vol_ramp")
_RAMPS = {"drift_ramp": "drift", "vol_ramp": "vol"}   # ramp type -> parameter it moves


@dataclass(frozen=True)
class MarketConfig:
    r: float
    mu: float
    sigma: float
    s0: float
    steps_per_year: int
    n_steps: int

    @property
    def dt(self) -> float:
        return 1.0 / self.steps_per_year


@dataclass(frozen=True)
class PortfolioConfig:
    w0: float
    pi_min: float
    pi_max: float


@dataclass(frozen=True)
class OracleConfig:
    gh_nodes: int
    xtol: float


@dataclass(frozen=True)
class SeedConfig:
    master: int


@dataclass(frozen=True)
class ShockConfig:
    """One scheduled shock.

    type  : "drift" sets mu to `value` from step tau onwards (persistent).
            "vol"   sets sigma to `value` from step tau onwards (persistent).
            "jump"  adds log(1 + value) to the log return over (tau, tau + 1] (one-off).
            "drift_ramp" / "vol_ramp": moves mu / sigma linearly from the config's base
                    value to `value` over [tau, tau + length), then holds `value` (D-032).
    tau   : fixed shock step, or None when tau_range is given.
    tau_range : inclusive [lo, hi]; tau is drawn uniformly per path.
    length : ramp length in steps (ramps only).
    """

    type: ShockType
    value: float
    tau: int | None = None
    tau_range: tuple[int, int] | None = None
    length: int | None = None

    @property
    def is_random(self) -> bool:
        return self.tau_range is not None


@dataclass(frozen=True)
class RegimeConfig:
    """Hidden two-state Markov regime (environment E2). State 0 is the bull state.

    mu, sigma          : per-state drift and volatility (annualised).
    expected_duration  : per-state mean sojourn in steps, d_i; the per-step switch
                         probability out of state i is 1 / d_i.
    p0                 : distribution of the state governing return 0.
    Regime s_k governs return k over (k, k+1], exactly like mu_k, sigma_k in E1.
    """

    mu: tuple[float, float]
    sigma: tuple[float, float]
    expected_duration: tuple[float, float]
    p0: tuple[float, float]

    @property
    def n_states(self) -> int:
        return len(self.mu)

    @property
    def switch_prob(self) -> tuple[float, float]:
        return tuple(1.0 / d for d in self.expected_duration)

    @property
    def transition(self):
        """Row-stochastic transition matrix P[i, j] = P(s_{k+1} = j | s_k = i)."""
        p01, p10 = self.switch_prob
        return np.array([[1.0 - p01, p01], [p10, 1.0 - p10]])


@dataclass(frozen=True)
class JumpConfig:
    """Jumps inside the hidden regimes (environment E3, D-089). Per regime i: on each step a jump
    happens with probability rate_i * dt, at most one, and its log size is N(mean_i, sd_i^2)."""

    rate: tuple[float, float]   # per year
    mean: tuple[float, float]
    sd: tuple[float, float]


@dataclass(frozen=True)
class StochVolConfig:
    """Stochastic variance (environment E4, D-089): an n_states Markov chain built from the CIR model
    dv = kappa (theta - v) dt + xi sqrt(v) dW. Drift is market.mu throughout."""

    theta: float
    kappa: float
    xi: float
    n_states: int


@dataclass(frozen=True)
class Config:
    name: str
    environment: str
    market: MarketConfig
    portfolio: PortfolioConfig
    oracle: OracleConfig
    seeds: SeedConfig
    shocks: tuple[ShockConfig, ...] = field(default_factory=tuple)
    regime: RegimeConfig | None = None
    jumps: JumpConfig | None = None
    stochvol: StochVolConfig | None = None

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        d = asdict(self)
        d["shocks"] = [
            {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items() if v is not None}
            for s in d["shocks"]
        ]
        # Omitted when absent, so E0/E1 canonical JSON (and every Phase 0/1 hash) is unchanged.
        if self.regime is None:
            del d["regime"]
        else:
            d["regime"] = {k: list(v) for k, v in d["regime"].items()}
        if self.jumps is None:            # likewise for E3 and E4 (D-089)
            del d["jumps"]
        else:
            d["jumps"] = {k: list(v) for k, v in d["jumps"].items()}
        if self.stochvol is None:
            del d["stochvol"]
        return d

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    @property
    def short_hash(self) -> str:
        return self.hash[:10]

    def replace_market(self, **kwargs) -> "Config":
        """Return a copy with some market fields changed (used by tests only)."""
        m = asdict(self.market) | kwargs
        cfg = Config(
            name=self.name, environment=self.environment, market=MarketConfig(**m),
            portfolio=self.portfolio, oracle=self.oracle, seeds=self.seeds, shocks=self.shocks,
            regime=self.regime, jumps=self.jumps, stochvol=self.stochvol,
        )
        validate(cfg)
        return cfg

    def with_shocks(self, shocks: list[dict] | tuple[ShockConfig, ...], name: str | None = None) -> "Config":
        """Return a copy with a different shock list (used by tests only; E0/E1 only)."""
        if self.regime is not None or self.stochvol is not None:
            raise ValueError("with_shocks is for E0/E1 configs")
        parsed = tuple(s if isinstance(s, ShockConfig) else _parse_shock(s) for s in shocks)
        cfg = Config(
            name=name or self.name, environment="E1" if parsed else "E0", market=self.market,
            portfolio=self.portfolio, oracle=self.oracle, seeds=self.seeds, shocks=parsed,
        )
        validate(cfg)
        return cfg


# ---------------------------------------------------------------------- loading
def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    parent = raw.pop("extends", None)
    if parent is not None:
        raw = _deep_merge(_read_yaml(path.parent / parent), raw)
    return raw


def _parse_shock(s: dict) -> ShockConfig:
    unknown = set(s) - {"type", "value", "tau", "tau_range", "length"}
    if unknown:
        raise ValueError(f"unknown shock keys: {sorted(unknown)}")
    tr = s.get("tau_range")
    return ShockConfig(
        type=s["type"],
        value=float(s["value"]),
        tau=None if s.get("tau") is None else int(s["tau"]),
        tau_range=None if tr is None else (int(tr[0]), int(tr[1])),
        length=None if s.get("length") is None else int(s["length"]),
    )


def _pair(x, what: str) -> tuple[float, float]:
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise ValueError(f"regime.{what} must be a list of two numbers (bull, bear)")
    return float(x[0]), float(x[1])


def _parse_regime(r: dict | None) -> RegimeConfig | None:
    if r is None:
        return None
    unknown = set(r) - {"mu", "sigma", "expected_duration", "p0"}
    if unknown:
        raise ValueError(f"unknown regime keys: {sorted(unknown)}")
    return RegimeConfig(mu=_pair(r["mu"], "mu"), sigma=_pair(r["sigma"], "sigma"),
                        expected_duration=_pair(r["expected_duration"], "expected_duration"),
                        p0=_pair(r["p0"], "p0"))


def _parse_jumps(r: dict | None) -> JumpConfig | None:
    if r is None:
        return None
    unknown = set(r) - {"rate", "mean", "sd"}
    if unknown:
        raise ValueError(f"unknown jumps keys: {sorted(unknown)}")
    return JumpConfig(rate=_pair(r["rate"], "rate"), mean=_pair(r["mean"], "mean"), sd=_pair(r["sd"], "sd"))


def _parse_stochvol(r: dict | None) -> StochVolConfig | None:
    if r is None:
        return None
    unknown = set(r) - {"theta", "kappa", "xi", "n_states"}
    if unknown:
        raise ValueError(f"unknown stochvol keys: {sorted(unknown)}")
    return StochVolConfig(theta=float(r["theta"]), kappa=float(r["kappa"]), xi=float(r["xi"]),
                          n_states=int(r["n_states"]))


def from_dict(raw: dict) -> Config:
    expected = {"name", "environment", "market", "portfolio", "oracle", "seeds", "shocks", "regime", "jumps",
                "stochvol"}
    unknown = set(raw) - expected
    if unknown:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown)}")
    cfg = Config(
        name=str(raw["name"]),
        environment=str(raw["environment"]),
        market=MarketConfig(
            r=float(raw["market"]["r"]), mu=float(raw["market"]["mu"]),
            sigma=float(raw["market"]["sigma"]), s0=float(raw["market"]["s0"]),
            steps_per_year=int(raw["market"]["steps_per_year"]),
            n_steps=int(raw["market"]["n_steps"]),
        ),
        portfolio=PortfolioConfig(**{k: float(v) for k, v in raw["portfolio"].items()}),
        oracle=OracleConfig(gh_nodes=int(raw["oracle"]["gh_nodes"]), xtol=float(raw["oracle"]["xtol"])),
        seeds=SeedConfig(master=int(raw["seeds"]["master"])),
        shocks=tuple(_parse_shock(s) for s in (raw.get("shocks") or [])),
        regime=_parse_regime(raw.get("regime")),
        jumps=_parse_jumps(raw.get("jumps")),
        stochvol=_parse_stochvol(raw.get("stochvol")),
    )
    validate(cfg)
    return cfg


def load_config(path: str | Path) -> Config:
    return from_dict(_read_yaml(Path(path)))


# ---------------------------------------------------------------------- validation
def validate(cfg: Config) -> None:
    m, p = cfg.market, cfg.portfolio
    if m.sigma <= 0:
        raise ValueError("sigma must be positive")
    if m.s0 <= 0 or p.w0 <= 0:
        raise ValueError("s0 and w0 must be positive")
    if m.steps_per_year <= 0 or m.n_steps <= 1:
        raise ValueError("steps_per_year must be positive and n_steps > 1")
    if not p.pi_min < p.pi_max:
        raise ValueError("pi_min must be below pi_max")
    if cfg.oracle.gh_nodes < 16:
        raise ValueError("use at least 16 Gauss-Hermite nodes")

    if (cfg.environment in ("E2", "E3")) != (cfg.regime is not None):
        raise ValueError("environments E2 and E3 need a regime section, and only they may have one")
    if (cfg.environment == "E3") != (cfg.jumps is not None):
        raise ValueError("environment E3 needs a jumps section, and only E3 may have one")
    if (cfg.environment == "E4") != (cfg.stochvol is not None):
        raise ValueError("environment E4 needs a stochvol section, and only E4 may have one")
    if cfg.jumps is not None:
        j = cfg.jumps
        if min(j.rate) < 0 or max(j.rate) * m.dt > 0.1:
            raise ValueError("jump rates must be non-negative with rate * dt <= 0.1")
        if min(j.sd) <= 0:
            raise ValueError("jump sds must be positive")
    if cfg.stochvol is not None:
        v = cfg.stochvol
        if cfg.shocks:
            raise ValueError("E4 configs take no scheduled shocks")
        if min(v.theta, v.kappa, v.xi) <= 0:
            raise ValueError("stochvol theta, kappa and xi must be positive")
        if 2 * v.kappa * v.theta < v.xi**2:
            raise ValueError("stochvol must satisfy the Feller condition 2 kappa theta >= xi^2")
        if not 3 <= v.n_states <= 50:
            raise ValueError("stochvol n_states must be between 3 and 50")
        if abs(m.sigma - v.theta**0.5) > 1e-12:
            raise ValueError("market.sigma must equal sqrt(stochvol.theta)")
    if cfg.regime is not None:
        g = cfg.regime
        if cfg.shocks:
            raise ValueError("E2 configs take no scheduled shocks; regime switches are the shocks")
        if min(g.sigma) <= 0:
            raise ValueError("regime sigmas must be positive")
        if min(g.expected_duration) <= 1:
            raise ValueError("regime expected durations must exceed one step")
        if min(g.p0) < 0 or abs(sum(g.p0) - 1.0) > 1e-12:
            raise ValueError("regime p0 must be a probability vector")
        if g.mu[0] <= g.mu[1]:
            raise ValueError("state 0 is the bull state: regime mu[0] must exceed mu[1]")
        # market.mu / market.sigma must describe the most likely starting state, so the
        # two sections can never disagree silently
        i0 = int(g.p0[1] > g.p0[0])
        if (m.mu, m.sigma) != (g.mu[i0], g.sigma[i0]):
            raise ValueError("market.mu and market.sigma must equal the regime parameters of the starting state")

    for s in cfg.shocks:
        if s.type not in _SHOCK_TYPES:
            raise ValueError(f"shock type must be one of {_SHOCK_TYPES}, got {s.type!r}")
        if (s.tau is None) == (s.tau_range is None):
            raise ValueError("each shock needs exactly one of tau or tau_range")
        lo, hi = (s.tau, s.tau) if s.tau is not None else s.tau_range
        if not 1 <= lo <= hi <= m.n_steps - 1:
            raise ValueError(f"shock time must lie in [1, {m.n_steps - 1}], got [{lo}, {hi}]")
        if s.type in ("vol", "vol_ramp") and s.value <= 0:
            raise ValueError("vol shock value is the new sigma and must be positive")
        if (s.type in _RAMPS) != (s.length is not None):
            raise ValueError("ramps (and only ramps) take a length")
        if s.type in _RAMPS:
            if s.is_random:
                raise ValueError("a ramp needs a fixed tau")
            if s.length < 1 or s.tau + s.length > m.n_steps:
                raise ValueError("ramp must have length >= 1 and end within the run")
            same = {_RAMPS[s.type], s.type}
            for o in cfg.shocks:
                if o is not s and o.type in same and (o.tau if o.tau is not None else o.tau_range[0]) <= s.tau:
                    raise ValueError("a ramp starts from the base value: no shock to the same parameter "
                                     "may come at or before it")
        if s.type == "jump":
            if s.value <= -1:
                raise ValueError("jump value is a simple return and must exceed -1")
            # Leverage + a large down-jump can make wealth negative within one step.
            # Require a safety margin: at pi_max, the jump alone must leave wealth > 0
            # even with a further 8-sigma adverse diffusion move on that day.
            if p.pi_max > 1:
                sig = max([m.sigma] + [x.value for x in cfg.shocks if x.type in ("vol", "vol_ramp")])
                worst = (1 + s.value) * math.exp(-8 * sig * math.sqrt(m.dt))
                if p.pi_max * worst <= (p.pi_max - 1) * math.exp(m.r * m.dt):
                    raise ValueError("jump too large for pi_max: wealth could go negative")
