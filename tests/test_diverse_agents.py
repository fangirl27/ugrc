"""The D-081 agents: definitions, exactness of the change-point filter, information boundary.
Dev split only; the fresh test2 split is never simulated here."""

from dataclasses import replace

import numpy as np
import pytest

from bench.agents import load_agents_config
from bench.agents.diverse import BOCPDAgent, TrendFollower, VolTarget
from bench.agents.diverse_config import DIVERSE_FAMILIES, load_diverse_config, make_diverse_agent
from bench.ensemble import run_observed
from bench.env import simulate
from bench.experiment import tuning_runs
from bench.rng import SPLITS, TEST_SPLITS
from bench.views import MarketView
from conftest import CONFIG_DIR, SPLIT, cfg_of

C = load_diverse_config(CONFIG_DIR / "agents_diverse.yaml")
R, DT = 0.03, 1 / 252


class View:
    """A stand-in for MarketView at the last price of a (P, t+1) array."""

    def __init__(self, prices):
        self.prices = np.asarray(prices, float)
        self.t, self.n_paths = self.prices.shape[1] - 1, self.prices.shape[0]
        self.r, self.dt, self.pi_min, self.pi_max = R, DT, 0.0, 1.5


def prices_of(lr):
    lr = np.atleast_2d(lr)
    return 100 * np.exp(np.concatenate([np.zeros((lr.shape[0], 1)), np.cumsum(lr, axis=1)], axis=1))


def bocpd(H=126.0, init=21, kappa0=1008.0, alpha0=11.0, recent=21):
    return BOCPDAgent(H, init, kappa0, alpha0, recent, 0.5)


# ---------------------------------------------------------------- splits and config
def test_test2_is_a_new_key_and_the_old_ones_are_unchanged():
    assert SPLITS == {"train": 0, "val": 1, "test": 2, "dev": 3, "test2": 4, "test3": 5, "test4": 6,
                      "test5": 7, "calib": 8}     # test4: D-089, test5: D-092, calib: D-093
    assert TEST_SPLITS == {"test", "test2", "test3", "test4", "test5", "calib"}


@pytest.mark.parametrize("split", ["test", "test2", "test3"])
def test_tuning_refuses_every_test_split(split):
    with pytest.raises(ValueError, match="never tune"):
        tuning_runs(load_agents_config(CONFIG_DIR / "agents.yaml"), cfg_of("e0_base"), split, 2)


def test_config_is_the_registered_one():
    assert C.vol_grid == (0.05, 0.075, 0.10, 0.15, 0.20, 0.25) and C.vol_window == 21
    assert C.trend_grid == (21, 42, 63, 105, 126, 189)
    assert C.bocpd_grid == (42, 63, 126, 252, 504, 1008)
    assert (C.bocpd_init, C.bocpd_kappa0, C.bocpd_alpha0, C.bocpd_recent) == (21, 1008, 11, 21)


# ---------------------------------------------------------------- simple rules
def test_vol_target_by_hand():
    lr = np.random.default_rng(1).normal(0, 0.012, (4, 60))
    sig = lr[:, -21:].std(axis=1, ddof=1) * np.sqrt(252)
    np.testing.assert_allclose(VolTarget(0.1, 21, 0.5).decide(View(prices_of(lr))), np.clip(0.1 / sig, 0, 1.5), rtol=1e-10)
    np.testing.assert_array_equal(VolTarget(0.1, 21, 0.5).decide(View(prices_of(lr[:, :20]))), 0.5)
    assert VolTarget(0.1, 21, 0.5).decide(View(np.full((1, 30), 100.0)))[0] == 1.5


def test_trend_levels_and_windows():
    up, down = prices_of(np.full(40, 0.01)), prices_of(np.full(40, -0.01))
    assert TrendFollower(21, 0.5).decide(View(up))[0] == 1.5
    assert TrendFollower(21, 0.5).decide(View(down))[0] == 0.0
    # above the 7-price average only: long fall, then a small recovery
    p = np.r_[np.linspace(200, 100, 30), 101.0][None, :]
    avg = [p[0, -h:].mean() for h in (7, 14, 21)]
    want = 0.5 * sum(p[0, -1] > a for a in avg)
    assert TrendFollower(21, 0.5).decide(View(p))[0] == want
    assert TrendFollower(21, 0.5).decide(View(up[:, :21]))[0] == 0.5        # t = 20, still warm-up
    with pytest.raises(ValueError):
        TrendFollower(22, 0.5)


# ---------------------------------------------------------------- change-point filter
def _segment(x, m0, k0, a0, b0):
    """(log marginal likelihood, posterior mean of m, E[s2], kappa) of one segment, batch formulas."""
    from scipy.special import gammaln
    n = len(x)
    if n == 0:
        return 0.0, m0, b0 / (a0 - 1), k0
    xb = x.mean()
    k, a = k0 + n, a0 + n / 2
    b = b0 + 0.5 * ((x - xb) ** 2).sum() + 0.5 * k0 * n * (xb - m0) ** 2 / k
    ll = gammaln(a) - gammaln(a0) + a0 * np.log(b0) - a * np.log(b) + 0.5 * np.log(k0 / k) - n / 2 * np.log(2 * np.pi)
    return ll, (k0 * m0 + n * xb) / k, b / (a - 1), k


def test_bocpd_matches_brute_force_over_every_segmentation():
    rng = np.random.default_rng(3)
    init, H, k0, a0, n = 5, 6.0, 4.0, 3.0, 9
    lr = np.r_[rng.normal(0, 0.01, init), rng.normal(0.002, 0.01, 4), rng.normal(-0.01, 0.03, 5)]
    x, m0 = lr[init:], R * DT
    b0 = (a0 - 1) * lr[:init].var(ddof=1)
    logs, stat = [], []
    for mask in range(2**n):                          # bit i: a new segment starts after x_i
        cuts = [0] + [i + 1 for i in range(n) if mask >> i & 1]
        ends = cuts[1:] + [n]
        seg = [_segment(x[s:e], m0, k0, a0, b0) for s, e in zip(cuts, ends)]
        c = len(cuts) - 1
        logs.append(sum(s[0] for s in seg) - c * np.log(H) + (n - c) * np.log(1 - 1 / H))
        stat.append((n - cuts[-1],) + seg[-1][1:])
    w = np.exp(np.array(logs) - max(logs))
    w /= w.sum()
    run, m, s2, k = np.array(stat).T
    m_hat, s2_hat = (w * m).sum(), (w * s2).sum()
    var_m = (w * (s2 / k + (m - m_hat) ** 2)).sum()
    ag = BOCPDAgent(H, init, k0, a0, 3, 0.5)
    ag.decide(View(prices_of(lr)))
    _, mu, se, sig = ag.belief
    np.testing.assert_allclose(np.exp(ag.logw[0]), [w[run == j].sum() for j in range(n + 1)], rtol=1e-9)
    np.testing.assert_allclose(sig[0] ** 2, s2_hat / DT, rtol=1e-9)
    np.testing.assert_allclose(mu[0], m_hat / DT + 0.5 * s2_hat / DT, rtol=1e-9)
    np.testing.assert_allclose(se[0], np.sqrt(var_m) / DT, rtol=1e-9)
    np.testing.assert_allclose(ag.p_recent[0], w[run < 3].sum(), rtol=1e-9)


def test_bocpd_prior_gives_half_and_first_update_is_the_hazard():
    lr = np.random.default_rng(5).normal(0, 0.0126, (3, 22))
    ag = bocpd()
    np.testing.assert_allclose(ag.decide(View(prices_of(lr[:, :21]))), 0.5, atol=1e-6)   # prior only
    s2 = lr[:, :21].var(axis=1, ddof=1)
    np.testing.assert_allclose(ag.belief[2], 0.5 * ag.belief[3], rtol=1e-10)             # drift sd = sigma / 2
    # one return: run-length weights are 1/H and 1 - 1/H whatever it is (one predecessor only)
    ag.decide(View(prices_of(lr)))
    np.testing.assert_allclose(np.exp(ag.logw), [[1 / 126, 1 - 1 / 126]] * 3, rtol=1e-12)


def test_bocpd_notices_a_volatility_break():
    rng = np.random.default_rng(7)
    lr = np.concatenate([rng.normal(0, 0.01, (50, 250)), rng.normal(0, 0.03, (50, 15))], axis=1)
    ag = bocpd()
    ag.decide(View(prices_of(lr[:, :250])))
    before = ag.p_recent.mean()
    ag.decide(View(prices_of(lr)))
    assert ag.p_recent.mean() > before + 0.5


def test_bocpd_rejects_steps_out_of_order():
    m = simulate(cfg_of("e0_base"), SPLIT, 2)
    ag = bocpd()
    ag.decide(MarketView(m, 60))
    with pytest.raises(ValueError, match="in order"):
        ag.decide(MarketView(m, 30))


# ---------------------------------------------------------------- rollouts and information boundary
def _outputs(m):
    out = {}
    for fam in DIVERSE_FAMILIES:
        for v in (C.grid(fam)[0], C.grid(fam)[-1]):
            rec = run_observed(m, make_diverse_agent(C, fam, v, m.cfg))
            out[f"pi_{rec.name}"], out[f"u_{rec.name}"] = rec.rollout.pi, rec.u
    return out


def test_rollouts_are_in_bounds_and_uncertainty_follows_d075(any_cfg):
    m = simulate(any_cfg, SPLIT, 6)
    for k, v in _outputs(m).items():
        assert np.isfinite(v).all(), k
        if k.startswith("pi_"):
            assert v.min() >= 0.0 and v.max() <= 1.5, k
        elif "bocpd" in k:
            assert (v[:, :21] == 0.75).all() and (v[:, 21:] < 0.75).all(), k
        else:
            assert (v == 0.75).all(), k


def test_a_reused_agent_and_any_batch_size_give_the_same_decisions():
    m, small = simulate(cfg_of("e2b_regime"), SPLIT, 6), simulate(cfg_of("e2b_regime"), SPLIT, 2)
    for fam in DIVERSE_FAMILIES:
        ag = make_diverse_agent(C, fam, C.grid(fam)[2], m.cfg)
        a, b = run_observed(m, ag).rollout.pi, run_observed(m, ag).rollout.pi
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(run_observed(small, ag).rollout.pi, a[:2], atol=1e-10)


@pytest.mark.parametrize("name", ["e2b_regime", "e1p_drift"])
def test_poisoned_market_gives_identical_outputs(name):
    m = simulate(cfg_of(name), SPLIT, 6)
    s = m.schedule
    nan = np.full(s.mu.shape, np.nan)
    bad = replace(m, z=np.full(m.z.shape, np.nan), schedule=replace(
        s, mu=nan, sigma=nan.copy(), log_jump=nan.copy(), tau=np.full(s.tau.shape, 7),
        regime=None if s.regime is None else np.full(s.regime.shape, -9, dtype=np.int8)))
    a, b = _outputs(m), _outputs(bad)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("name, t0", [("e2b_regime", 250), ("e1_crash", 200)])
def test_no_lookahead(name, t0):
    m = simulate(cfg_of(name), SPLIT, 6)
    p = np.array(m.prices)
    p[:, t0 + 1:] *= np.exp(np.cumsum(np.random.default_rng(t0).normal(0, 0.02, p[:, t0 + 1:].shape), axis=1))
    a, b = _outputs(m), _outputs(replace(m, prices=p))
    for k in a:
        np.testing.assert_array_equal(a[k][:, : t0 + 1], b[k][:, : t0 + 1], err_msg=k)
        if k.startswith("pi_"):
            assert not np.array_equal(a[k][:, t0 + 1:], b[k][:, t0 + 1:]), k
