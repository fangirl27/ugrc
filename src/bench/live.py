"""Live simulator (O1, D-091): one path, one day at a time, with shocks triggered while it runs.

The path's random draws and hidden-state path are those of simulate(cfg, split, [path]) (same seed streams), so with
no live shock everything equals the batch run. Live shocks act from the next return on:

    drift  x   add x to the drift of the normal part, in every state
    vol    k   multiply the volatility of the normal part by k, in every state
    jump   x   add log(1 + x) to the next return only

Each day t, in this order: price t is revealed; every agent decides from prices 0..t (MarketView); the full-information
oracle decides from the hidden state and the live shocks applied so far; the information-matched oracle decides from
its filter of returns 0..t-1 under the configured model (it does not know live shocks); then return t is drawn and
every wealth moves.

Expanded-state form (see hidden_model.py): each state x has a normal part (drift d_x, volatility s_x) and, in E3,
a jump part (mean m_x, variance v_x; zero otherwise). With live drift D and scale k, its one-step law has
    mu_x = d_x + D + m_x / dt + v_x / (2 dt),   sigma_x^2 = (k s_x)^2 + v_x / dt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import yaml

from bench.agents import make_agent
from bench.agents.diverse_config import make_diverse_agent
from bench.config import Config, _read_yaml, from_dict
from bench.env import simulate
from bench.env.hidden import diffusion_drift
from bench.filters import OnlineFilter
from bench.hidden_model import HiddenModel
from bench.optimize import mixture_optimum
from bench.portfolio import step_growth
from bench.views import MarketView

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = yaml.safe_load((ROOT / "configs" / "live.yaml").read_text(encoding="utf-8"))
SHOCK_KINDS = ("drift", "vol", "jump")


def load_market(name: str, n_steps: int | None = None) -> Config:
    raw = _read_yaml(ROOT / "configs" / f"{name}.yaml")
    if n_steps is not None:
        raw["market"]["n_steps"] = int(n_steps)
    return from_dict(raw)


def default_agents(cfg: Config) -> dict:
    from bench.diverse import ACFG, DCFG
    a = LIVE["agents"]
    out = {}
    for fam, v in a.items():
        out[fam] = make_diverse_agent(DCFG, fam, v, cfg) if fam in ("trend", "bocpd") else make_agent(ACFG, fam, v, cfg)
    return out


@dataclass(frozen=True)
class _States:
    """Expanded states of the configured model: normal part (d, s), jump part (m, v), chain (P, p0), W."""
    d: np.ndarray
    s: np.ndarray
    m: np.ndarray
    v: np.ndarray
    P: np.ndarray
    p0: np.ndarray
    W: np.ndarray

    @classmethod
    def of(cls, cfg: Config) -> "_States":
        if cfg.environment in ("E0", "E1"):
            one = np.ones((1, 1))
            return cls(np.array([cfg.market.mu]), np.array([cfg.market.sigma]), np.zeros(1), np.zeros(1), one, np.ones(1), one)
        md = HiddenModel.from_config(cfg)
        X = len(md.mu)
        m, v = np.zeros(X), np.zeros(X)
        d, s = md.mu.copy(), md.sigma.copy()
        if cfg.environment == "E3":
            j = cfg.jumps
            dd = diffusion_drift(cfg)
            d, s = np.repeat(dd, 2), np.repeat(np.asarray(cfg.regime.sigma, float), 2)
            m[1::2], v[1::2] = j.mean, np.square(j.sd)
        return cls(d, s, m, v, md.P, md.p0, md.W)

    def law(self, dt: float, D: float = 0.0, k: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        return self.d + D + self.m / dt + self.v / (2 * dt), np.sqrt((k * self.s) ** 2 + self.v / dt)


class _History:
    """Prices revealed one day at a time, in the form MarketView.from_history expects (one path)."""

    def __init__(self, cfg: Config):
        self.buf = np.full((1, cfg.market.n_steps + 1), np.nan)
        self.revealed = -1
        self.r, self.dt = cfg.market.r, cfg.market.dt
        self.pi_min, self.pi_max = cfg.portfolio.pi_min, cfg.portfolio.pi_max


@dataclass
class Record:
    """Everything logged so far, one entry per decided day."""
    price: list = field(default_factory=list)       # S_0 .. S_t (one more than decisions once a return is drawn)
    state: list = field(default_factory=list)       # full-information state per day
    pi: dict = field(default_factory=dict)          # policy -> allocations
    wealth: dict = field(default_factory=dict)      # policy -> W_0 .. W_t
    drift: list = field(default_factory=list)       # live drift D per day
    scale: list = field(default_factory=list)       # live volatility multiplier k per day
    shocks: list = field(default_factory=list)      # (day, kind, value) in the order triggered


class LiveMarket:
    def __init__(self, cfg: Config, path: int = 0, split: str | None = None, agents: dict | None = None,
                 ensemble: tuple | None = None):
        self.cfg, self.path = cfg, int(path)
        self.split = split or LIVE["split"]
        base = simulate(cfg, self.split, paths=np.array([self.path]))
        sc = base.schedule
        self.T = cfg.market.n_steps
        self._mu, self._sigma = np.array(sc.mu[0]), np.array(sc.sigma[0])
        self._jump = np.array(sc.log_jump[0])                   # scheduled jumps (E1) and regime jumps (E3)
        self._z = np.array(base.z[0])
        self._state = np.zeros(self.T, np.int64) if sc.regime is None else np.asarray(sc.regime[0], np.int64)
        self._live_jump = np.zeros(self.T)
        self.states = _States.of(cfg)
        self.agents = default_agents(cfg) if agents is None else dict(agents)
        self.ensemble = tuple(LIVE["ensemble"] if ensemble is None else ensemble)
        for a in self.agents.values():
            if hasattr(a, "reset"):
                a.reset(1)
        c = cfg.market
        mu0, sg0 = self.states.law(c.dt)
        self._filter = OnlineFilter(mu0, sg0, self.states.P, self.states.p0[None], c.dt)
        self._hist = _History(cfg)
        self._hist.buf[0, 0] = c.s0
        self.D, self.k, self.t = 0.0, 1.0, 0
        names = ["oracle_full", "oracle_matched", *self.agents, "EW"]
        self.rec = Record(price=[c.s0], pi={n: [] for n in names}, wealth={n: [cfg.portfolio.w0] for n in names})

    @classmethod
    def from_name(cls, name: str, path: int = 0, n_steps: int | None = None, **kw) -> "LiveMarket":
        return cls(load_market(name, LIVE["n_steps"] if n_steps is None else n_steps), path, **kw)

    @property
    def done(self) -> bool:
        return self.t >= self.T

    # ------------------------------------------------------------------ shocks
    def shock(self, kind: str, value: float) -> None:
        """Apply a live shock from the next return (return t) on."""
        if self.done:
            raise RuntimeError("the session is over")
        value = float(value)
        if kind == "drift":
            self.D += value
        elif kind == "vol":
            if value <= 0:
                raise ValueError("the volatility multiplier must be positive")
            self.k *= value
        elif kind == "jump":
            if value <= -1:
                raise ValueError("a jump must keep the price positive")
            self._live_jump[self.t] += np.log1p(value)
        else:
            raise ValueError(f"shock kind must be one of {SHOCK_KINDS}")
        self.rec.shocks.append((self.t, kind, value))

    # ------------------------------------------------------------------ one day
    def _optimum(self, q: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
        c, p = self.cfg, self.cfg.portfolio
        live = q > 0
        return float(mixture_optimum(q[live][None], mu[live], sigma[live], c.market.r, c.market.dt, p.pi_min,
                                     p.pi_max, c.oracle.gh_nodes, c.oracle.xtol)[0])

    def full_info(self) -> float:
        """Allocation of the full-information oracle for return t."""
        t, c = self.t, self.cfg.market
        if self.cfg.environment in ("E0", "E1"):                 # current scheduled parameters, plus live shocks
            mu, sg = np.array([self._mu[t] + self.D]), np.array([self.k * self._sigma[t]])
            return self._optimum(np.ones(1), mu, sg)
        mu, sg = self.states.law(c.dt, self.D, self.k)
        return self._optimum(self.states.W[self._state[t]], mu, sg)

    def matched(self) -> float:
        mu, sg = self.states.law(self.cfg.market.dt)
        return self._optimum(self._filter.q[0], mu, sg)

    def step(self) -> dict:
        if self.done:
            raise RuntimeError("the session is over")
        t, c, p = self.t, self.cfg.market, self.cfg.portfolio
        h = self._hist
        h.revealed = t
        view = MarketView.from_history(h, t)
        pi = {"oracle_full": self.full_info(), "oracle_matched": self.matched()}
        for n, a in self.agents.items():
            pi[n] = float(np.clip(np.asarray(a.decide(view), float).reshape(-1)[0], p.pi_min, p.pi_max))
        pi["EW"] = float(np.mean([pi[n] for n in self.ensemble]))
        mu, sg = self._mu[t] + self.D, self.k * self._sigma[t]
        lr = (mu - 0.5 * sg**2) * c.dt + sg * np.sqrt(c.dt) * self._z[t] + self._jump[t] + self._live_jump[t]
        price = self.rec.price[-1] * np.exp(lr)
        h.buf[0, t + 1] = price
        self._filter.update(np.array([lr]))
        gross = np.exp(lr)
        for n, x in pi.items():
            self.rec.pi[n].append(x)
            self.rec.wealth[n].append(float(self.rec.wealth[n][-1] * step_growth(np.array(x), gross, c.r, c.dt)))
        self.rec.price.append(float(price))
        self.rec.state.append(int(self._state[t]))
        self.rec.drift.append(self.D)
        self.rec.scale.append(self.k)
        self.t += 1
        out = {"t": t, "log_return": float(lr), "price": float(price), "pi": pi,
               "disagreement": float(np.std([pi[n] for n in self.ensemble]))}
        return out

    def run(self, n: int) -> list[dict]:
        return [self.step() for _ in range(min(n, self.T - self.t))]

    # ------------------------------------------------------------------ replay
    def log_returns(self) -> np.ndarray:
        return np.diff(np.log(np.asarray(self.rec.price)))

    @classmethod
    def replay(cls, cfg: Config, path: int, shocks: list, days: int, **kw) -> "LiveMarket":
        """Rebuild a session from its shock list [(day, kind, value), ...]."""
        lm = cls(cfg, path, **kw)
        todo = sorted(shocks, key=lambda s: s[0])
        i = 0
        while lm.t < days:
            while i < len(todo) and todo[i][0] == lm.t:
                lm.shock(todo[i][1], todo[i][2])
                i += 1
            lm.step()
        return lm
