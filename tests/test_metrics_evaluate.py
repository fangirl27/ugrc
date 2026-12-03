"""End-to-end evaluation of rollouts, metrics config, and write-once storage."""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import SPLIT, cfg_of

from bench.env import simulate
from bench.metrics.config import from_dict, load_metrics_config
from bench.metrics.evaluate import evaluate, write_evaluation
from bench.oracle import FullInfoOracle, MertonReference, expected_terminal_log_wealth
from bench.portfolio import FixedMix, run_agent, run_oracle

MCFG = Path(__file__).resolve().parents[1] / "configs" / "metrics.yaml"


@pytest.fixture(scope="module")
def mcfg():
    return load_metrics_config(MCFG)


def _eval(name, mcfg, n=60, fixed=(0.0, 0.5, 1.25)):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, n)
    o = run_oracle(m, FullInfoOracle(cfg))
    copy = dataclasses.replace(run_oracle(m, FullInfoOracle(cfg)), name="oracle_copy")
    ros = [copy, run_oracle(m, MertonReference(cfg))] + [run_agent(m, FixedMix(p)) for p in fixed]
    return m, o, ros, evaluate(m, o, ros, mcfg, n_boot=200)


def test_metrics_config_is_frozen_and_validated(mcfg):
    assert mcfg.latency_epsilon == 0.10 and mcfg.latency_k == 10
    assert mcfg.recovery_early == (0, 21) and mcfg.recovery_late == (105, 126)
    assert load_metrics_config(MCFG).hash == mcfg.hash
    raw = {"name": "x", "policy": {"zero_tol": 0}, "post_shock": {"horizon": 10}, "latency": {"epsilon": 0.1, "k": 2},
           "recovery": {"early": [0, 5], "late": [3, 8]}, "risk": {"cvar_alpha": 0.95, "min_tail_obs": 1,
           "crash_window": [0, 2]}, "early_warning": {"horizon": 3}, "bootstrap": {"n_boot": 100, "ci": 0.9,
           "seed": 1}}
    with pytest.raises(ValueError):
        from_dict(raw)                                          # overlapping recovery windows
    raw["recovery"]["late"] = [5, 8]
    from_dict(raw)
    with pytest.raises(ValueError):
        from_dict(raw | {"extra": 1})


def test_phase0_config_hashes_unchanged():
    """Adding the metrics module must not change any market config (see VALIDATION.md)."""
    expected = {"e0_base": "2c279dc2a7", "e1_drift": "61ffb5bbac", "e1_vol": "0a92dba1df",
                "e1_jump": "7c03e27209", "e1_drift_random": "3226aa501b"}
    assert {k: cfg_of(k).short_hash for k in expected} == expected


def test_oracle_copy_scores_zero_on_every_decision_metric(mcfg):
    _, _, _, ev = _eval("e1_drift", mcfg)
    s = ev.summary[ev.summary.agent == "oracle_copy"].set_index("metric").estimate
    for k in ("policy_error_mean", "cde_total", "cde_post", "max_post_dev", "regret_terminal", "regret_expected",
              "regret_post", "regret_post_expected", "latency_km_median", "latency_censoring_rate"):
        assert s[k] == 0.0, k


def test_fixed_mix_known_answers_e1_drift(mcfg):
    m, o, ros, ev = _eval("e1_drift", mcfg)
    v = ev.value
    pre, post = o.pi[0, 0], 0.0              # oracle: 1.24996 before tau = 252, 0 after
    assert v("fixed_0.500", "max_post_dev") == pytest.approx(0.5)
    assert v("fixed_0.500", "cde_post") == pytest.approx(0.5 * 126)
    assert v("fixed_0.500", "recovery_quality") == pytest.approx(0.0)
    assert v("fixed_0.500", "latency_censoring_rate") == 1.0
    assert v("fixed_0.500", "latency_km_median") == np.inf
    assert v("fixed_0.000", "latency_km_median") == 0.0           # already at the new optimum
    assert v("fixed_1.250", "policy_error_mean") == pytest.approx((252 * abs(1.25 - pre) + 252 * 1.25) / 504)
    # exact expected regret equals the Phase 0 exact gap
    s = m.schedule
    e_o = expected_terminal_log_wealth(o.pi, s.mu, s.sigma, s.log_jump, m.cfg)
    for p in (0.0, 0.5, 1.25):
        f = next(r for r in ros if r.name == f"fixed_{p:.3f}")
        gap = (e_o - expected_terminal_log_wealth(f.pi, s.mu, s.sigma, s.log_jump, m.cfg)).mean()
        assert v(f"fixed_{p:.3f}", "regret_expected") == pytest.approx(gap, abs=1e-12)
    # recovery status reported in the note, not dropped
    note = ev.summary[(ev.summary.agent == "fixed_0.000") & (ev.summary.metric == "recovery_quality")].note.item()
    assert note == "no_initial_error=60"


def test_e0_has_no_post_shock_metrics(mcfg):
    _, _, _, ev = _eval("e0_base", mcfg, n=20)
    pp = ev.per_path
    for k in ("cde_post", "max_post_dev", "regret_post", "recovery_quality", "latency", "crash_return"):
        assert pp[k].isna().all(), k
    assert "latency_censoring_rate" not in set(ev.summary.metric)
    assert pp.policy_error_mean.notna().all()


def test_per_path_table_shape_and_disagreement(mcfg):
    m, _, ros, ev = _eval("e1_drift_random", mcfg, n=30)
    assert len(ev.per_path) == 30 * len(ros)
    assert set(ev.per_path.agent) == {r.name for r in ros}
    np.testing.assert_array_equal(ev.tau, m.schedule.tau[:, 0])
    assert ev.disagreement.shape == (30, m.n_steps) and np.all(np.isfinite(ev.disagreement))


def test_write_evaluation_is_write_once(mcfg, tmp_path):
    _, _, _, ev = _eval("e1_vol", mcfg, n=10)
    out = write_evaluation(ev, root=tmp_path, run_id="x")
    back = pd.read_parquet(out / "summary.parquet")
    pd.testing.assert_frame_equal(back, ev.summary)
    assert len(pd.read_parquet(out / "per_path.parquet")) == len(ev.per_path)
    with pytest.raises(FileExistsError):
        write_evaluation(ev, root=tmp_path, run_id="x")



def test_regret_start_restricts_whole_run_regrets(mcfg):
    """D-069: with regret_start = B, terminal and exact regret cover t >= B only."""
    m, o, ros, ev0 = _eval("e1_drift", mcfg, n=20)
    B = 100
    ev = evaluate(m, o, ros, mcfg, n_boot=50, regret_start=B)
    pp, pp0 = ev.per_path, ev0.per_path
    for a, r in zip(ev.agents, ros):
        got = pp[pp.agent == a].regret_terminal.to_numpy()
        want = (o.log_wealth[:, -1] - o.log_wealth[:, B]) - (r.log_wealth[:, -1] - r.log_wealth[:, B])
        np.testing.assert_allclose(got, want, atol=1e-12)
    # expected regret over t >= B is at most the whole-run sum for the dominated fixed mixes
    for a in ev.agents[2:]:
        assert (pp[pp.agent == a].regret_expected.to_numpy() <= pp0[pp0.agent == a].regret_expected.to_numpy() + 1e-12).all()
    assert ev.meta["regret_start"] == B
    with pytest.raises(ValueError):
        evaluate(m, o, ros, mcfg, n_boot=10, regret_start=m.n_steps)
