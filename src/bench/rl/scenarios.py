"""Training scenarios for the RL agent (D-051).

Every training episode is one market path of a freshly drawn scenario. The draw
picks a scenario type (E0, drift step, vol step, jump, crash, precursor ramp + crash,
hidden regime) and its parameters, builds an ordinary validated Config, and the path
is produced by the same simulator every other agent is evaluated on
(bench.env.simulate). So training and evaluation markets share one code path.

Seeds. Episode e of training seed s uses path index  s * EPISODES_PER_SEED + e  of
the train split. Its scenario parameters come from Stream.RL_SCENARIO of that path
index; its Brownian draws, regime path and random shock times from the simulator's
usual streams. Different training seeds therefore see disjoint sets of markets, and
none of them is ever a val, test or dev path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.config import Config, from_dict
from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.rng import path_rng

RL_SCENARIO_STREAM = 3          # first agent stream (D-019); scenario parameter draws
EPISODES_PER_SEED = 10_000_000  # train-split path indices reserved per training seed
FAMILIES = ("e0", "drift", "vol", "jump", "crash", "precursor", "regime")


def _u(rng: np.random.Generator, lo_hi) -> float:
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def _i(rng: np.random.Generator, lo_hi) -> int:
    lo, hi = lo_hi
    return int(rng.integers(int(lo), int(hi) + 1))


def sample_scenario_dict(rng: np.random.Generator, base: Config, dist: dict) -> dict:
    """Raw config dict of one random scenario. `base` supplies r, s0, steps, T,
    portfolio bounds, oracle numerics and the master seed (all public or fixed)."""
    w = dist["family_weights"]
    p = np.array([float(w[f]) for f in FAMILIES])
    fam = FAMILIES[int(rng.choice(len(FAMILIES), p=p / p.sum()))]
    raw = base.to_dict()
    raw.pop("regime", None)
    raw["shocks"] = []
    mu, sigma = _u(rng, dist["base_mu"]), _u(rng, dist["base_sigma"])
    raw["market"] = dict(raw["market"], mu=mu, sigma=sigma)
    raw["environment"] = "E1"
    if fam == "e0":
        raw["environment"] = "E0"
    elif fam == "drift":
        raw["shocks"] = [{"type": "drift", "value": _u(rng, dist["drift_new_mu"]), "tau": _i(rng, dist["tau"])}]
    elif fam == "vol":
        raw["shocks"] = [{"type": "vol", "value": _u(rng, dist["vol_new_sigma"]), "tau": _i(rng, dist["tau"])}]
    elif fam == "jump":
        raw["shocks"] = [{"type": "jump", "value": _u(rng, dist["jump_value"]), "tau": _i(rng, dist["tau"])}]
    elif fam == "crash":
        tau = _i(rng, dist["tau"])
        raw["shocks"] = [{"type": "jump", "value": _u(rng, dist["jump_value"]), "tau": tau},
                         {"type": "vol", "value": _u(rng, dist["crash_sigma"]), "tau": tau}]
    elif fam == "precursor":
        pc = dist["precursor"]
        tc, lead = _i(rng, pc["crash_tau"]), _i(rng, pc["lead_in"])
        kind = pc["kinds"][int(rng.integers(len(pc["kinds"])))]
        shocks = [{"type": "jump", "value": _u(rng, dist["jump_value"]), "tau": tc}]
        start = max(1, tc - lead)
        if kind == "drift_ramp":
            shocks.append({"type": "drift_ramp", "value": _u(rng, pc["drift_ramp_end"]), "tau": start,
                           "length": tc - start})
            shocks.append({"type": "drift", "value": mu, "tau": tc})     # drift back to base at the crash
        elif kind == "vol_ramp":
            shocks.append({"type": "vol_ramp", "value": sigma + _u(rng, pc["vol_ramp_rise"]),
                           "tau": start, "length": tc - start})
        shocks.append({"type": "vol", "value": _u(rng, dist["crash_sigma"]), "tau": tc})
        raw["shocks"] = shocks
    elif fam == "regime":
        g = dist["regime"]
        mb, mr = _u(rng, g["mu_bull"]), _u(rng, g["mu_bear"])
        if mr >= mb:                                     # bull must have the higher drift
            mr = mb - 1e-3
        sb = _u(rng, g["sigma_bull"])
        sr = min(sb * _u(rng, g["sigma_bear_ratio"]), 0.45)
        raw["environment"] = "E2"
        raw["market"] = dict(raw["market"], mu=mb, sigma=sb)
        raw["regime"] = {"mu": [mb, mr], "sigma": [sb, sr],
                         "expected_duration": [_u(rng, g["duration_bull"]), _u(rng, g["duration_bear"])],
                         "p0": [1.0, 0.0]}
    raw["name"] = f"rl_train_{fam}"
    return raw


def sample_scenario(rng: np.random.Generator, base: Config, dist: dict) -> Config:
    return from_dict(sample_scenario_dict(rng, base, dist))


@dataclass
class EpisodeSource:
    """Produces the market path of training episode e. Either draws a random scenario
    per episode (`dist` given) or cycles through a fixed list of configs (`fixed`)."""

    base: Config
    seed: int
    dist: dict | None = None
    fixed: tuple[Config, ...] = ()
    split: str = "train"

    def path_index(self, e: int) -> int:
        if not 0 <= e < EPISODES_PER_SEED:
            raise ValueError("episode index out of range")
        return self.seed * EPISODES_PER_SEED + e

    def config(self, e: int) -> Config:
        p = self.path_index(e)
        if self.fixed:
            rng = path_rng(self.base.seeds.master, self.split, p, RL_SCENARIO_STREAM)
            return self.fixed[int(rng.integers(len(self.fixed)))]
        rng = path_rng(self.base.seeds.master, self.split, p, RL_SCENARIO_STREAM)
        return sample_scenario(rng, self.base, self.dist)

    def market(self, e: int) -> MarketPaths:
        return simulate(self.config(e), self.split, paths=np.array([self.path_index(e)]))
