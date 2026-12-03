"""Evaluation of agent rollouts against the oracle on identical paths.

evaluate() takes the market, the oracle's rollout and any number of agent rollouts
(all on the same paths), computes every metric per (path, agent), and summarises
each with a paired bootstrap CI over paths. The oracle enters only as the reference
policy and the reference wealth path; true parameters enter only through the
expected-regret estimator. Nothing computed here is ever passed back to an agent.

write_evaluation() stores the result write-once under evals/, next to the
market and metrics config hashes, mirroring io.write_run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bench.env.gbm import MarketPaths
from bench.io import REPO_ROOT, _versions, git_state
from bench.metrics._shape import NO_SHOCK, window_mask
from bench.metrics.config import MetricsConfig
from bench.metrics.disagreement import disagreement
from bench.metrics.policy import cumulative_decision_error, mean_policy_error, policy_error
from bench.metrics.regret import expected_step_regret, terminal_regret, window_regret
from bench.metrics.risk import cvar, gross_exposure, max_drawdown, turnover, window_return
from bench.metrics.shock import RECOVERY_STATUS, adaptation_latency, km_median, max_post_shock_deviation, \
    recovery_quality
from bench.metrics.stats import bootstrap, nanmean0
from bench.portfolio import Rollout

# per-path metrics, summarised by their mean over paths
PER_PATH = {
    "policy_error_mean": "mean |pi - pi*| over the run",
    "cde_total": "sum of |pi - pi*| over the run (allocation x steps)",
    "cde_post": "sum of |pi - pi*| over [tau, tau+H)",
    "max_post_dev": "max |pi - pi*| over [tau, tau+H)",
    "regret_terminal": "paired log-growth shortfall over [regret_start, T): log W_T/W_s (oracle - agent)",
    "regret_expected": "sum over t >= regret_start of exact one-step expected log-growth shortfall",
    "regret_post": "paired log-growth shortfall over [tau, tau+H)",
    "regret_post_expected": "expected log-growth shortfall over [tau, tau+H)",
    "recovery_quality": "1 - mean err(late) / mean err(early)",
    "err_early": "mean |pi - pi*| in the early recovery window",
    "err_late": "mean |pi - pi*| in the late recovery window",
    "max_drawdown": "maximum drawdown of wealth over the run",
    "crash_return": "wealth return over the crash window",
    "exposure_mean": "mean |pi| over the run",
    "exposure_max": "max |pi| over the run",
    "turnover": "mean |pi_t - pi_{t-1}|",
}


@dataclass
class Agents:
    names: list[str]
    pi: np.ndarray          # (P, T, A)
    log_wealth: np.ndarray  # (P, T+1, A)


def stack(rollouts: list[Rollout]) -> Agents:
    if not rollouts:
        raise ValueError("need at least one rollout")
    names = [r.name for r in rollouts]
    if len(set(names)) != len(names):
        raise ValueError(f"agent names must be unique: {names}")
    return Agents(names=names, pi=np.stack([r.pi for r in rollouts], axis=2),
                  log_wealth=np.stack([r.log_wealth for r in rollouts], axis=2))


def shock_times(market: MarketPaths, shock_index: int = 0) -> np.ndarray:
    """Per-path shock step. E0: -1. E1: the scheduled shock. E2: the first regime switch
    (-1 if the path never switches), D-020."""
    if market.schedule.tau.shape[1] <= shock_index:
        return np.full(market.n_paths, NO_SHOCK, dtype=np.int64)
    return np.asarray(market.schedule.tau[:, shock_index], dtype=np.int64)


@dataclass
class Evaluation:
    agents: list[str]
    per_path: pd.DataFrame
    summary: pd.DataFrame
    latency_time: np.ndarray      # (P, A)
    latency_censored: np.ndarray  # (P, A)
    disagreement: np.ndarray      # (P, T), NaN if fewer than two agents
    tau: np.ndarray               # (P,)
    meta: dict = field(default_factory=dict)

    def value(self, agent: str, metric: str) -> float:
        row = self.summary[(self.summary.agent == agent) & (self.summary.metric == metric)]
        if len(row) != 1:
            raise KeyError((agent, metric))
        return float(row.estimate.iloc[0])


def evaluate(market: MarketPaths, oracle: Rollout, rollouts: list[Rollout], mcfg: MetricsConfig,
             shock_index: int = 0, n_boot: int | None = None, tau: np.ndarray | None = None,
             regret_start: int = 0) -> Evaluation:
    """tau overrides the per-path shock times (Phase 2 uses it to drop paths whose
    shock falls inside the common burn-in, D-025); -1 marks a path with no shock.
    regret_start: whole-run regrets (regret_terminal, regret_expected) count decision
    steps t >= regret_start only. Phases 2-4 pass the burn-in B, so regret and steady
    policy error cover the same steps (D-069); 0 keeps the whole run (Phase 1)."""
    ag = stack(rollouts)
    P, T, A = ag.pi.shape
    if oracle.pi.shape != (P, T):
        raise ValueError(f"oracle rollout has shape {oracle.pi.shape}, agents ({P}, {T})")
    cfg = market.cfg
    tau = shock_times(market, shock_index) if tau is None else np.asarray(tau, dtype=np.int64)
    if tau.shape != (P,):
        raise ValueError(f"tau must have shape ({P},)")
    H = mcfg.post_shock_horizon
    post = window_mask(tau, T, 0, H)

    err = policy_error(ag.pi, oracle.pi)
    m = {}
    m["policy_error_mean"], _ = mean_policy_error(err)
    m["cde_total"] = cumulative_decision_error(err)
    m["cde_post"] = cumulative_decision_error(err, post)
    m["max_post_dev"] = max_post_shock_deviation(err, tau, H)

    s0 = int(regret_start)
    if not 0 <= s0 < T:
        raise ValueError(f"regret_start must be in [0, {T})")
    m["regret_terminal"] = terminal_regret(oracle.log_wealth[:, -1] - oracle.log_wealth[:, s0],
                                           ag.log_wealth[:, -1, :] - ag.log_wealth[:, s0, :])
    step_reg = expected_step_regret(ag.pi, oracle.pi, market.schedule.mu, market.schedule.sigma,
                                    market.schedule.log_jump, cfg.market.r, cfg.market.dt, cfg.oracle.gh_nodes)
    m["regret_expected"] = step_reg[:, s0:].sum(axis=1)
    m["regret_post"] = window_regret(oracle.log_wealth, ag.log_wealth, tau, 0, H)
    m["regret_post_expected"] = cumulative_decision_error(step_reg, post)   # masked sum
    m["regret_post_expected"][~np.isfinite(m["regret_post"])] = np.nan       # same paths as paired

    rec = recovery_quality(err, tau, mcfg.recovery_early, mcfg.recovery_late, mcfg.zero_tol)
    m["recovery_quality"], m["err_early"], m["err_late"] = rec.rq, rec.early, rec.late
    lat = adaptation_latency(err, tau, mcfg.latency_epsilon, mcfg.latency_k)

    m["max_drawdown"] = max_drawdown(ag.log_wealth)
    m["crash_return"] = window_return(ag.log_wealth, tau, *mcfg.crash_window)
    m["exposure_mean"], m["exposure_max"] = gross_exposure(ag.pi)
    m["turnover"] = turnover(ag.pi)

    # ------------------------------------------------------------ per-path table
    cols = {"agent": np.repeat(ag.names, P), "path": np.tile(market.paths, A), "tau": np.tile(tau, A)}
    for k, v in m.items():
        cols[k] = v.T.ravel()
    cols["latency"] = lat.time.T.ravel()
    cols["latency_censored"] = lat.censored.T.ravel()
    cols["recovery_status"] = pd.Categorical([RECOVERY_STATUS[int(s)] for s in rec.status.T.ravel()])
    per_path = pd.DataFrame(cols)

    # ------------------------------------------------------------ summaries with paired bootstrap
    nb = mcfg.n_boot if n_boot is None else n_boot
    bs = dict(n_boot=nb, ci=mcfg.ci, seed=mcfg.boot_seed)
    rows = []

    def add(metric, est, lo, hi, n, note=""):
        for a in range(A):
            rows.append({"agent": ag.names[a], "metric": metric, "estimate": float(est[a]), "lo": float(lo[a]),
                         "hi": float(hi[a]), "n": int(n[a]), "note": note if isinstance(note, str) else note[a]})

    for k, v in m.items():
        est, lo, hi = bootstrap(nanmean0, v, **bs)
        note = f"t >= {s0}" if (s0 > 0 and k in ("regret_terminal", "regret_expected")) else ""
        add(k, est, lo, hi, np.isfinite(v).sum(axis=0), note)

    rq_counts = [", ".join(f"{RECOVERY_STATUS[s]}={int((rec.status[:, a] == s).sum())}"
                           for s in RECOVERY_STATUS if (rec.status[:, a] == s).any()) for a in range(A)]
    rows = [r | {"note": rq_counts[ag.names.index(r["agent"])]} if r["metric"] == "recovery_quality" else r
            for r in rows]

    n_app = lat.applicable.sum(axis=0)
    if n_app.any():
        cens = lambda t, c, ap: np.where(ap.sum(0) > 0, (c & ap).sum(0) / np.maximum(ap.sum(0), 1), np.nan)
        est, lo, hi = bootstrap(cens, lat.time, lat.censored, lat.applicable, **bs)
        add("latency_censoring_rate", est, lo, hi, n_app)
        kmm = lambda t, c: np.array([km_median(t[:, a], c[:, a]) for a in range(t.shape[1])])
        est, lo, hi = bootstrap(kmm, lat.time, lat.censored, **bs)
        add("latency_km_median", est, lo, hi, n_app, "steps; inf = more than half never recover")

    a_ = mcfg.cvar_alpha
    for metric, losses in (("cvar_terminal", -np.expm1(ag.log_wealth[:, -1, :] - ag.log_wealth[:, 0, :])),
                           ("cvar_crash", -m["crash_return"])):
        if not np.isfinite(losses).any():
            continue
        cv = cvar(losses, a_, mcfg.min_tail_obs)
        est, lo, hi = bootstrap(lambda x: cvar(x, a_, mcfg.min_tail_obs).value, losses, **bs)
        add(metric, cv.value, lo, hi, cv.n, ["unstable: tail < min_tail_obs" if u else "" for u in cv.unstable])

    summary = pd.DataFrame(rows)

    D = disagreement(ag.pi) if A >= 2 else np.full((P, T), np.nan)
    meta = {"market_config": cfg.name, "market_config_hash": cfg.hash, "split": market.split,
            "paths": [int(market.paths[0]), int(market.paths[-1])], "n_paths": P,
            "metrics_config": mcfg.to_dict(), "metrics_config_hash": mcfg.hash, "shock_index": shock_index,
            "regret_start": s0,
            "oracle": oracle.name, "agents": ag.names, "n_boot": nb}
    return Evaluation(agents=ag.names, per_path=per_path, summary=summary, latency_time=lat.time,
                      latency_censored=lat.censored, disagreement=D, tau=tau, meta=meta)


def write_evaluation(ev: Evaluation, root: str | Path = REPO_ROOT / "evals", run_id: str | None = None) -> Path:
    """Write-once: refuses to touch an existing directory."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = run_id or (f"{stamp}_{ev.meta['market_config']}_{ev.meta['split']}_"
                      f"{ev.meta['market_config_hash'][:10]}_{ev.meta['metrics_config_hash'][:10]}")
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=False)
    ev.per_path.to_parquet(out / "per_path.parquet", index=False)
    ev.summary.to_parquet(out / "summary.parquet", index=False)
    meta = {"eval_id": name, "created_utc": stamp, **ev.meta, "git": git_state(), "versions": _versions()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
