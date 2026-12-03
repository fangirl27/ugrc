"""Phase 2 non-learning agents. Every agent sees only MarketView (D-007)."""

from __future__ import annotations

from bench.agents.config import AgentsConfig, load_agents_config
from bench.agents.hmm import FilterAgent, OnlineHMMAgent
from bench.agents.rolling import RollingMerton, rolling_estimates
from bench.config import Config
from bench.portfolio import FixedMix

FAMILIES = ("fixed_mix", "rolling_merton", "hmm_online")


def grid(acfg: AgentsConfig, family: str) -> tuple:
    return {"fixed_mix": acfg.fixed_grid, "rolling_merton": acfg.rolling_grid, "hmm_online": acfg.hmm.grid}[family]


def make_agent(acfg: AgentsConfig, family: str, value, cfg: Config):
    """One agent of a tunable family at one grid value. cfg supplies only public
    numerics (quadrature nodes, solver tolerance), never the market parameters."""
    n, xtol = cfg.oracle.gh_nodes, cfg.oracle.xtol
    if family == "fixed_mix":
        return FixedMix(float(value))
    if family == "rolling_merton":
        return RollingMerton(int(value), acfg.warmup_pi, n, xtol)
    if family == "hmm_online":
        h = acfg.hmm
        return OnlineHMMAgent(int(value), h.refit_every, acfg.warmup_pi, h.n_iter, h.init_switch, h.kappa,
                              h.var_floor_frac, h.p0, h.tol, n, xtol)
    raise ValueError(f"unknown agent family {family!r}")


def warmup_of(family: str, value) -> int:
    """Steps an agent spends before it acts on data (fixed mixes never need data)."""
    return 0 if family == "fixed_mix" else int(value)


__all__ = ["AgentsConfig", "FAMILIES", "FilterAgent", "FixedMix", "OnlineHMMAgent", "RollingMerton", "grid",
           "load_agents_config", "make_agent", "rolling_estimates", "warmup_of"]
