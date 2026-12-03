"""Shared helpers for the Phase 5 tests."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from bench.agents import load_agents_config
from bench.env.gbm import MarketPaths
from bench.llm.agent import LLMAgent
from bench.llm.backends import MockBackend
from bench.llm.cache import LLMCache
from bench.llm.config import load_phase5_config
from bench.portfolio import run_agent

ROOT = Path(__file__).resolve().parents[1]
P5 = load_phase5_config()
HMM = load_agents_config(ROOT / "configs" / "agents.yaml").hmm
FAST = dict(decision_interval=63, first_decision=63)      # 7 decisions instead of 23, for the slower tests


def make_agent(tmp_path, fn, cfg=None, backend=None, replicate=0, sub="cache"):
    cfg = cfg or P5
    be = backend or MockBackend(fn)
    return LLMAgent(cfg, be, LLMCache(Path(tmp_path) / sub), HMM, replicate=replicate), be


def run(market: MarketPaths, agent: LLMAgent):
    agent.set_path_ids(market.paths)
    return run_agent(market, agent)


def poisoned(m: MarketPaths) -> MarketPaths:
    s = m.schedule
    nan = np.full(s.mu.shape, np.nan)
    sched = replace(s, mu=nan, sigma=nan.copy(), log_jump=nan.copy(), tau=np.full(s.tau.shape, 7),
                    regime=None if s.regime is None else np.full(s.regime.shape, -9, dtype=np.int8))
    return replace(m, schedule=sched, z=np.full(m.z.shape, np.nan))


def perturbed(m: MarketPaths, t0: int) -> MarketPaths:
    lr = m.log_ret.copy()
    lr[:, t0:] += np.random.default_rng(t0).normal(0, 0.02, lr[:, t0:].shape)
    log_s = np.log(m.prices[:, :1]) + np.concatenate([np.zeros((m.n_paths, 1)), np.cumsum(lr, axis=1)], axis=1)
    return replace(m, log_ret=lr, prices=np.exp(log_s))


def turn_keys(agent: LLMAgent):
    """(path, t, turn, key) for every model call of the last rollout."""
    return [(r["path"], r["t"], r["turn"], r["key"]) for r in agent.trace.turns]
