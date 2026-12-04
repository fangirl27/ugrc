"""Populations, measures and pass rules of the H4 experiment (D-086).

Three groups of three agents that share the LLM agent. Same: the other two run on the same LLM.
Mixed: rolling Merton and online HMM. Mixed2 (exploratory, never part of a verdict): trend and BOCPD.

Everything is computed twice: classical agents deciding daily, and held on the LLM's schedule.
All functions work on allocation arrays (P, T); nothing here calls a model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bench.agents import make_agent
from bench.agents.diverse_config import make_diverse_agent
from bench.diverse import ACFG, DCFG, MCFG, load_selection
from bench.ensemble.ewstats import auroc_boot_stratified, ci, resample_counts
from bench.env.gbm import MarketPaths
from bench.metrics.stats import bootstrap
from bench.phase3 import phase2_selection
from bench.portfolio import run_agent

LLM_AGENTS = {"llm": {}, "llm_notools": {"use_tools": False}, "llm_hybrid": {"mode": "hybrid"}}
CLASSICAL = ("rolling_merton", "hmm_online", "trend", "bocpd")
GROUPS = {"Same": ("llm", "llm_notools", "llm_hybrid"), "Mixed": ("llm", "rolling_merton", "hmm_online"),
          "Mixed2": ("llm", "trend", "bocpd")}
SCHEDULES = ("daily", "held")
MEASURES = ("disagreement", "benefit", "ew_policy_error")
# part -> (measure, scenarios that must pass)
PARTS = {"A_disagreement": ("disagreement", ("e2a_regime", "e2b_regime")), "B_benefit": ("benefit", ("e2a_regime",))}


def hold(pi: np.ndarray, interval: int, first: int) -> np.ndarray:
    """The allocation an agent would have if it could only act at first, first + interval, ..."""
    t = np.arange(pi.shape[1])
    return pi[:, np.where(t < first, 0, t - t % interval)]


def run_classical(market: MarketPaths) -> dict[str, np.ndarray]:
    """Executed allocations of the four classical members, at their frozen settings."""
    sel2, new = phase2_selection()[0], load_selection()["agents"]
    out = {}
    for k in CLASSICAL:
        ag = make_agent(ACFG, k, sel2[k], market.cfg) if k in sel2 else make_diverse_agent(DCFG, k, new[k], market.cfg)
        out[k] = run_agent(market, ag).pi
    return out


def on_schedule(pi: dict[str, np.ndarray], schedule: str, interval: int, first: int) -> dict[str, np.ndarray]:
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}")
    return {k: hold(v, interval, first) if schedule == "held" and k in CLASSICAL else v for k, v in pi.items()}


def measures(members: np.ndarray, ref: np.ndarray, B: int) -> dict[str, np.ndarray]:
    """members (A, P, T), ref (P, T) -> per-path means over t >= B (D-086 section 4)."""
    m, r = members[:, :, B:], ref[:, B:]
    ew = np.abs(m.mean(axis=0) - r)
    return {"disagreement": m.std(axis=0).mean(axis=1), "benefit": (np.abs(m - r).mean(axis=0) - ew).mean(axis=1),
            "ew_policy_error": ew.mean(axis=1)}


def per_path_table(scenario: str, paths, pi: dict[str, np.ndarray], ref: np.ndarray, B: int, interval: int,
                   first: int) -> pd.DataFrame:
    frames = []
    for sch in SCHEDULES:
        x = on_schedule(pi, sch, interval, first)
        for g, mem in GROUPS.items():
            m = measures(np.stack([x[k] for k in mem]), ref, B)
            frames.append(pd.DataFrame({"scenario": scenario, "schedule": sch, "group": g, "path": np.asarray(paths)} | m))
    return pd.concat(frames, ignore_index=True)


def comparison_table(pp: pd.DataFrame) -> pd.DataFrame:
    """Mixed minus Same and Mixed2 minus Same, paired on paths."""
    rows = []
    for (sc, sch), d in pp.groupby(["scenario", "schedule"], sort=False):
        w = {g: x.set_index("path").sort_index() for g, x in d.groupby("group")}
        for g in ("Mixed", "Mixed2"):
            if not w[g].index.equals(w["Same"].index):
                raise ValueError("groups are not on the same paths")
            for k in MEASURES:
                a, b = w[g][k].to_numpy(), w["Same"][k].to_numpy()
                est, lo, hi = bootstrap(lambda v: v.mean(axis=0), a - b, n_boot=MCFG.n_boot, ci=0.95, seed=MCFG.boot_seed)
                rows.append({"scenario": sc, "schedule": sch, "group": g, "measure": k, "value": a.mean(),
                             "value_same": b.mean(), "diff": float(est), "lo": float(lo), "hi": float(hi), "n": len(a)})
    return pd.DataFrame(rows)


def verdict(table: pd.DataFrame, min_effect: dict[str, float]) -> dict:
    """D-086 section 5. Uses Mixed only; Mixed2 never enters."""
    minimum = {"disagreement": min_effect["disagreement"], "benefit": min_effect["policy_error"]}
    checks, passes, ruled_out = {}, {}, {}
    for part, (measure, scenarios) in PARTS.items():
        ok, out = [], []
        for sc in scenarios:
            for sch in SCHEDULES:
                r = table[(table.scenario == sc) & (table.schedule == sch) & (table.group == "Mixed") & (table.measure == measure)]
                if len(r) != 1:
                    raise ValueError(f"need exactly one row for {part}, {sc}, {sch}; found {len(r)}")
                r = r.iloc[0]
                if not np.isfinite([r["diff"], r["lo"], r["hi"]]).all():
                    raise ValueError(f"no finite interval for {part}, {sc}, {sch}")
                ok.append(bool(r["diff"] >= minimum[measure] and r["lo"] > 0))
                out.append(bool(r["hi"] < minimum[measure]))
                checks[f"{part}|{sc}|{sch}"] = {"pass": ok[-1], "ruled_out": out[-1]}
        passes[part], ruled_out[part] = all(ok), any(out)
    n = sum(passes.values())
    v = {2: "supported", 1: "partly supported"}.get(n, "not supported" if all(ruled_out.values()) else "inconclusive")
    return {"verdict": v, "parts": passes, "ruled_out": ruled_out, "checks": checks}


# ------------------------------------------------------------------ reported, never used for a verdict
def agent_table(scenario: str, pi: dict[str, np.ndarray], ref: np.ndarray, B: int, hi: float = 1.5) -> pd.DataFrame:
    return pd.DataFrame([{"scenario": scenario, "agent": k, "policy_error": float(np.abs(v - ref)[:, B:].mean()),
                          "exposure": float(v[:, B:].mean()), "at_lower": float((v[:, B:] <= 0).mean()),
                          "at_upper": float((v[:, B:] >= hi).mean())} for k, v in pi.items()])


def error_correlations(scenario: str, pi: dict[str, np.ndarray], ref: np.ndarray, B: int) -> pd.DataFrame:
    names = list(pi)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(np.stack([(pi[k] - ref)[:, B:].ravel() for k in names]))
    return pd.DataFrame([{"scenario": scenario, "a": a, "b": b, "corr": float(R[i, j])}
                         for i, a in enumerate(names) for j, b in enumerate(names) if i < j])


def detection_table(scenario: str, pi: dict[str, np.ndarray], lab: np.ndarray, interval: int, first: int) -> pd.DataFrame:
    """Time-matched AUROC of each group's D_t for the first bull -> bear switch (exploratory, D-086 section 1)."""
    P, T = lab.shape
    C = resample_counts(P, MCFG.n_boot, MCFG.boot_seed)
    t, p = np.tile(np.arange(T), P), np.repeat(np.arange(P), T)
    rows = []
    for sch in SCHEDULES:
        x = on_schedule(pi, sch, interval, first)
        for g, mem in GROUPS.items():
            row = {"scenario": scenario, "schedule": sch, "group": g, "events": int((lab == 1).any(axis=1).sum()),
                   "auroc": np.nan, "lo": np.nan, "hi": np.nan}
            if (lab == 1).any() and (lab == 0).any():
                b = auroc_boot_stratified(np.stack([x[k] for k in mem]).std(axis=0).ravel(), lab.ravel(), t, p, P, C)
                lo, hi = ci(b.reps) if np.isfinite(b.reps).any() else (np.nan, np.nan)
                row |= {"auroc": b.estimate, "lo": lo, "hi": hi}
            rows.append(row)
    return pd.DataFrame(rows)


def repeat_spread(a: np.ndarray, b: np.ndarray, B: int) -> dict:
    """How far two independent runs of the same agent on the same paths are apart, t >= B."""
    d = np.abs(a - b)[:, B:]
    return {"mean_abs_diff": float(d.mean()), "max_abs_diff": float(d.max()), "share_identical": float((d == 0).mean())}
