"""Phase 2 evaluation wrapper: right reference per environment, burn-in filtering,
the added metrics, and the regret decomposition through the two oracles."""

from pathlib import Path

import numpy as np
import pytest

from bench.agents import FilterAgent, FixedMix, RollingMerton
from bench.env import simulate
from bench.experiment import evaluate_phase2, primary_reference, references
from bench.metrics.config import load_metrics_config
from bench.portfolio import run_agent
from conftest import SPLIT, cfg_of

MCFG = load_metrics_config(Path(__file__).resolve().parents[1] / "configs" / "metrics.yaml")


def _run(name, n=80, B=63):
    cfg = cfg_of(name)
    m = simulate(cfg, SPLIT, n)
    refs = references(m)
    agents = [FixedMix(0.5), RollingMerton(42, 0.5)]
    if cfg.regime is not None:
        agents.append(FilterAgent.from_config(cfg))
    ros = [run_agent(m, a) for a in agents]
    return cfg, m, refs, ros, evaluate_phase2(m, refs, ros, MCFG, B, n_boot=200)


def test_reference_choice():
    assert primary_reference(cfg_of("e2a_regime")) == "oracle_matched"
    assert primary_reference(cfg_of("e1_crash")) == "oracle_full"


def test_e2_evaluation_burn_in_and_added_metrics():
    cfg, m, refs, ros, ev = _run("e2b_regime")
    assert set(refs.rollouts) == {"oracle_full", "merton_ref", "oracle_matched", "merton_filtered_ref"}
    assert ev.primary.meta["oracle"] == "oracle_matched" and ev.meta["reference"] == "oracle_matched"
    tau = m.schedule.tau[:, 0]
    np.testing.assert_array_equal(ev.tau_all, tau)
    np.testing.assert_array_equal(ev.tau_eval, np.where(tau >= 63, tau, -1))
    pp = ev.primary.per_path
    early = np.isin(pp.path, m.paths[(tau >= 0) & (tau < 63)])
    assert pp.loc[early, "max_post_dev"].isna().all() and pp.loc[early, "latency"].isna().all()
    # added metrics
    s = ev.primary.summary
    for metric in ("policy_error_steady", "regret_expected_matched"):
        assert set(s[s.metric == metric].agent) == {r.name for r in ros}
    assert (pp.regret_expected_matched >= -1e-12).all()
    hm = s[s.agent == "hmm_true"].set_index("metric").estimate
    assert hm["policy_error_mean"] < 1e-8 and abs(hm["regret_expected_matched"]) < 1e-8
    assert abs(hm["regret_terminal"]) < 1e-8


def test_regret_decomposes_through_the_matched_oracle():
    """agent vs full = (matched vs full) + (agent vs matched), path by path."""
    cfg, m, refs, ros, ev = _run("e2a_regime", n=40)
    full = ev.vs_full.per_path.pivot(index="path", columns="agent", values="regret_terminal")
    prim = ev.primary.per_path.pivot(index="path", columns="agent", values="regret_terminal")
    voi = full["oracle_matched"]
    assert (ev.vs_full.per_path.query("agent == 'oracle_matched'").regret_expected >= -1e-12).all()
    for a in ("fixed_0.500", "rolling_merton_42", "hmm_true"):
        np.testing.assert_allclose(full[a], voi + prim[a], rtol=0, atol=1e-12)


def test_e1_evaluation_uses_the_full_information_oracle():
    cfg, m, refs, ros, ev = _run("e1_crash", n=40, B=126)
    assert ev.vs_full is None and set(refs.rollouts) == {"oracle_full", "merton_ref"}
    np.testing.assert_array_equal(ev.tau_eval, 252)
    s = ev.primary.summary
    assert "regret_expected_matched" not in set(s.metric)
    note = s[(s.metric == "policy_error_steady")].note.iloc[0]
    assert note == "t >= 126"
