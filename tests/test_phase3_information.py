"""End-to-end information boundary of the Phase 3 allocator and signals (D-034).

Poison test: the true parameters, jumps, regime path and shock times of the market
are replaced by NaN or garbage. Every allocator output and every signal must be
identical, because none of them may read those fields.

No-lookahead test: returns from step t0 on are changed. Every allocator decision and
every signal at t <= t0 must be identical (r_{t0} is first observable at t0 + 1).
"""

from dataclasses import replace

import numpy as np
import pytest

from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.phase3 import candidates, load_configs, phase2_selection, population, run_allocator, signals
from conftest import SPLIT, cfg_of

AL, EW = load_configs()
SEL, B = phase2_selection()


def _everything(m):
    pop = population(m, SEL, EW)
    out = {f"pi_{r.name}": r.rollout.pi for r in pop.records}
    out |= {f"u_{r.name}": r.u for r in pop.records}
    for fam, v in candidates(AL):
        c, ro = run_allocator(m, pop, AL, fam, v)
        out[f"alloc_{c.name}"] = ro.pi
        out[f"wealth_{c.name}"] = ro.wealth[:, :-1]         # W_t uses returns up to r_{t-1}
    out |= {f"sig_{k}": v for k, v in signals(m, pop, EW).items()}
    return out


def _poisoned(m: MarketPaths) -> MarketPaths:
    s = m.schedule
    nan = np.full(s.mu.shape, np.nan)
    sched = replace(s, mu=nan, sigma=nan.copy(), log_jump=nan.copy(), tau=np.full(s.tau.shape, 7),
                    regime=None if s.regime is None else np.full(s.regime.shape, -9, dtype=np.int8))
    return replace(m, schedule=sched, z=np.full(m.z.shape, np.nan))


def _perturbed(m: MarketPaths, t0: int) -> MarketPaths:
    lr = m.log_ret.copy()
    lr[:, t0:] += np.random.default_rng(t0).normal(0, 0.02, lr[:, t0:].shape)
    log_s = np.log(m.prices[:, :1]) + np.concatenate([np.zeros((m.n_paths, 1)), np.cumsum(lr, axis=1)], axis=1)
    return replace(m, log_ret=lr, prices=np.exp(log_s))


@pytest.mark.parametrize("name", ["e2b_regime", "e1p_drift"])
def test_poisoned_market_gives_identical_outputs(name):
    m = simulate(cfg_of(name), SPLIT, 12)
    a, b = _everything(m), _everything(_poisoned(m))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("name, t0", [("e2b_regime", 250), ("e1_crash", 200), ("e1p_vol", 400)])
def test_changing_returns_after_t0_leaves_everything_up_to_t0_unchanged(name, t0):
    m = simulate(cfg_of(name), SPLIT, 10)
    a, b = _everything(m), _everything(_perturbed(m, t0))
    changed_later = 0
    for k in a:
        np.testing.assert_array_equal(a[k][:, :t0 + 1], b[k][:, :t0 + 1], err_msg=k)
        changed_later += not np.allclose(a[k][:, t0 + 1:], b[k][:, t0 + 1:], equal_nan=True)
    assert changed_later > 10        # the perturbation does reach the later outputs
