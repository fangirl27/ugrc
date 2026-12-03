"""Phase 2 protocol: references, equal-budget tuning, and evaluation (D-022 to D-026).

    references   oracle_full (knows theta_t), merton_ref; in E2 also oracle_matched
                 (price-only, true model) and merton_filtered_ref.
    tuning       every grid value of every tunable family on train seeds (and val
                 seeds as a check), scored by mean terminal log wealth with every
                 scenario weighted equally. Never touches an oracle.
    selection    per family, argmax of the train score; ties go to the smaller value.
    burn-in      B = largest warm-up among the selected agents (configs/agents.yaml).
    evaluation   test seeds only, once. Primary reference: oracle_matched in E2,
                 oracle_full otherwise. Post-shock metrics use paths with tau >= B.
                 Whole-run regrets (terminal, exact expected) and steady policy
                 error all cover decision steps t >= B (D-069).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bench.agents import FAMILIES, AgentsConfig, FilterAgent, grid, make_agent, warmup_of
from bench.config import Config, load_config
from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.metrics._shape import NO_SHOCK
from bench.metrics.config import MetricsConfig
from bench.metrics.evaluate import Evaluation, evaluate, shock_times
from bench.metrics.policy import mean_policy_error, policy_error
from bench.metrics.regret import expected_step_regret_mixture
from bench.metrics.stats import mean_ci
from bench.oracle import FullInfoOracle, MertonReference
from bench.oracle_matched import (
    FilteredMertonReference, InfoMatchedOracle, RegimeModel, run_matched_oracle, run_reference,
)
from bench.portfolio import Rollout, run_agent, run_oracle
from bench.rng import TEST_SPLITS

ROOT = Path(__file__).resolve().parents[2]


def load_scenario(name: str) -> Config:
    return load_config(ROOT / "configs" / f"{name}.yaml")


def primary_reference(cfg: Config) -> str:
    return "oracle_matched" if cfg.regime is not None else "oracle_full"


@dataclass
class References:
    rollouts: dict[str, Rollout]
    q: np.ndarray | None = None          # (P, T, K) true-model beliefs, E2 only; evaluator-only


def references(market: MarketPaths) -> References:
    cfg = market.cfg
    ro = {"oracle_full": run_oracle(market, FullInfoOracle(cfg)), "merton_ref": run_oracle(market, MertonReference(cfg))}
    q = None
    if cfg.regime is not None:
        mr = run_matched_oracle(market, InfoMatchedOracle(cfg))
        ro["oracle_matched"] = mr.rollout
        q = mr.q
        ro["merton_filtered_ref"] = run_reference(market, FilteredMertonReference(cfg), q)
    return References(ro, q)


# ------------------------------------------------------------------ tuning
def tuning_runs(acfg: AgentsConfig, cfg: Config, split: str, n_paths: int, log=print) -> pd.DataFrame:
    """Terminal log wealth of every grid agent on (cfg, split). One row per (agent, path)."""
    if split in TEST_SPLITS:
        raise ValueError("never tune on test seeds")
    m = simulate(cfg, split, n_paths)
    rows = []
    for fam in FAMILIES:
        for v in grid(acfg, fam):
            ro = run_agent(m, make_agent(acfg, fam, v, cfg))
            rows.append(pd.DataFrame({"scenario": cfg.name, "split": split, "family": fam, "value": float(v),
                                      "agent": ro.name, "path": m.paths, "terminal_log_wealth": ro.log_wealth[:, -1]}))
            log(f"  {cfg.name:16s} {split:5s} {ro.name:20s} mean log W_T = {rows[-1].terminal_log_wealth.mean():+.5f}")
    return pd.concat(rows, ignore_index=True)


def tuning_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Per (split, family, value): mean over scenarios of the per-scenario mean terminal log wealth."""
    per = df.groupby(["split", "family", "value", "agent", "scenario"]).terminal_log_wealth.mean().reset_index()
    return per.groupby(["split", "family", "value", "agent"]).terminal_log_wealth.mean().rename("score").reset_index()


def select(scores: pd.DataFrame, split: str = "train") -> dict[str, float]:
    out = {}
    for fam in FAMILIES:
        s = scores[(scores.split == split) & (scores.family == fam)].sort_values("value", kind="stable")
        out[fam] = float(s.value.iloc[int(np.argmax(s.score.to_numpy()))])   # first maximum = smaller value
    return out


def burn_in(selection: dict[str, float]) -> int:
    return max(warmup_of(f, v) for f, v in selection.items())


def selected_agents(acfg: AgentsConfig, selection: dict[str, float], cfg: Config) -> list:
    agents = [make_agent(acfg, f, selection[f], cfg) for f in FAMILIES]
    if cfg.regime is not None:
        agents.append(FilterAgent.from_config(cfg))       # true-parameter mode, E2 only
    return agents


# ------------------------------------------------------------------ evaluation
@dataclass
class Phase2Eval:
    primary: Evaluation                  # agents vs the primary reference (D-024)
    vs_full: Evaluation | None           # E2 only: everything vs oracle_full (value of information)
    agents: list[Rollout]
    refs: References
    tau_all: np.ndarray                  # (P,) shock / first switch, before the burn-in filter
    tau_eval: np.ndarray                 # (P,) after the burn-in filter
    burn_in: int
    meta: dict = field(default_factory=dict)


def extra_metrics(names: list[str], pi: np.ndarray, ref: Rollout, refs: References, cfg: Config, B: int,
                  mcfg: MetricsConfig, n_boot: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Phase 2 additions (D-024, D-025): steady-state policy error over t >= B, and in
    E2 the information-matched expected regret, also over t >= B (D-069). Returns
    summary rows and per-path arrays."""
    P, T, A = pi.shape
    err = policy_error(pi, ref.pi)
    mask = np.zeros((P, T), bool)
    mask[:, B:] = True
    per = {"policy_error_steady": mean_policy_error(err, mask)[0]}
    if refs.q is not None:
        md = RegimeModel.from_config(cfg)
        r = expected_step_regret_mixture(pi, ref.pi, refs.q, md.mu, md.sigma, cfg.market.r, cfg.market.dt,
                                         cfg.oracle.gh_nodes)
        per["regret_expected_matched"] = r[:, B:].sum(axis=1)
    rows = []
    for metric, v in per.items():
        est, lo, hi = mean_ci(v, n_boot=n_boot, ci=mcfg.ci, seed=mcfg.boot_seed)
        for a in range(A):
            rows.append({"agent": names[a], "metric": metric, "estimate": float(est[a]), "lo": float(lo[a]),
                         "hi": float(hi[a]), "n": int(np.isfinite(v[:, a]).sum()),
                         "note": f"t >= {B}" if metric == "policy_error_steady"
                         else f"vs oracle_matched, exact, t >= {B}"})
    return pd.DataFrame(rows), per


def _augment(ev: Evaluation, rows: pd.DataFrame, per: dict[str, np.ndarray]) -> None:
    ev.summary = pd.concat([ev.summary, rows], ignore_index=True)
    for k, v in per.items():
        ev.per_path[k] = v.T.ravel()


def evaluate_phase2(market: MarketPaths, refs: References, agent_rollouts: list[Rollout], mcfg: MetricsConfig,
                    B: int, n_boot: int | None = None, extra_meta: dict | None = None) -> Phase2Eval:
    cfg = market.cfg
    nb = mcfg.n_boot if n_boot is None else n_boot
    tau_all = shock_times(market)
    tau_eval = np.where(tau_all >= B, tau_all, NO_SHOCK)
    ref_name = primary_reference(cfg)
    ref = refs.rollouts[ref_name]
    names = [r.name for r in agent_rollouts]
    ev = evaluate(market, ref, agent_rollouts, mcfg, n_boot=nb, tau=tau_eval, regret_start=B)
    pi = np.stack([r.pi for r in agent_rollouts], axis=2)
    rows, per = extra_metrics(names, pi, ref, refs, cfg, B, mcfg, nb)
    _augment(ev, rows, per)
    meta = {"reference": ref_name, "burn_in": B, "n_shock_paths": int((tau_all != NO_SHOCK).sum()),
            "n_shock_paths_after_burn_in": int((tau_eval != NO_SHOCK).sum()), **(extra_meta or {})}
    ev.meta.update(meta)
    vs_full = None
    if cfg.regime is not None:
        others = [refs.rollouts["oracle_matched"], refs.rollouts["merton_filtered_ref"]] + agent_rollouts
        vs_full = evaluate(market, refs.rollouts["oracle_full"], others, mcfg, n_boot=nb, tau=tau_eval,
                           regret_start=B)
        vs_full.meta.update(meta | {"reference": "oracle_full"})
    return Phase2Eval(primary=ev, vs_full=vs_full, agents=agent_rollouts, refs=refs, tau_all=tau_all,
                      tau_eval=tau_eval, burn_in=B, meta=meta)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
