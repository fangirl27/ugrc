"""Phase 4 protocol: learnability gate, selection on val seeds, test evaluation and the
two-level bootstrap over training seeds and paths (D-053 to D-058).

    gate        train on e0_base at fixed parameters (dev split for scoring); the
                deterministic policy must recover the oracle allocation (D-055).
    selection   six candidates, one training run each (selection seed), scored by mean
                terminal log wealth on 500 val paths per Phase 2 scenario, equal weights
                (the D-026 criterion). Never an oracle, never test seeds.
    final       the selected candidate, five independent training seeds (D-054).
    evaluation  test seeds, once, all eleven scenarios, same references, metrics, burn-in
                B and paired paths as Phases 2 and 3 (D-058).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from bench.config import Config
from bench.env import simulate
from bench.experiment import load_scenario
from bench.oracle import FullInfoOracle
from bench.portfolio import run_agent, run_oracle
from bench.rl.agent import RLAgent
from bench.rl.config import Candidate, Phase4Config, load_phase4_config

ROOT = Path(__file__).resolve().parents[2]
CFG4_PATH = ROOT / "configs" / "phase4.yaml"
SEL4_PATH = ROOT / "configs" / "phase4_selection.yaml"
MODELS = ROOT / "models" / "phase4"


def load() -> Phase4Config:
    return load_phase4_config(CFG4_PATH)


def base_config() -> Config:
    return load_scenario("e0_base")


def load_selection() -> dict:
    with open(SEL4_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def selected_candidate(cfg4: Phase4Config) -> Candidate:
    return cfg4.candidate(load_selection()["selected"])


def model_name(kind: str, cand: Candidate, seed: int) -> str:
    return f"{kind}_{cand.tag}_seed{seed}.zip"


def load_agent(path: Path, cand: Candidate, cfg4: Phase4Config, name: str) -> RLAgent:
    return RLAgent.load(path, cand.window, cfg4.obs, name, cfg4.algorithm)


# ------------------------------------------------------------------ gate (D-055)
def gate_scores(agent: RLAgent, cfg4: Phase4Config) -> dict:
    g = cfg4.raw["gate"]
    cfg = load_scenario(g["scenario"])
    m = simulate(cfg, "dev", int(g["n_paths"]))
    ro = run_agent(m, agent)
    ref = run_oracle(m, FullInfoOracle(cfg))
    k = int(g["from_step"])
    err = np.abs(ro.pi[:, k:] - ref.pi[:, k:])
    pe = float(err.mean())
    gap = float(abs(ro.pi[:, k:].mean() - ref.pi[:, k:].mean()))
    return {"policy_error": pe, "mean_gap": gap, "mean_pi": float(ro.pi[:, k:].mean()),
            "oracle_pi": float(ref.pi[:, k:].mean()), "share_at_upper": float((ro.pi[:, k:] >= 1.5 - 1e-6).mean()),
            "share_at_lower": float((ro.pi[:, k:] <= 1e-6).mean()),
            "pass": bool(pe <= g["max_policy_error"] and gap <= g["max_mean_gap"]),
            "criteria": {"max_policy_error": g["max_policy_error"], "max_mean_gap": g["max_mean_gap"]}}


# ------------------------------------------------------------------ selection (D-053)
def val_score(agent: RLAgent, cfg4: Phase4Config) -> dict:
    """Mean terminal log wealth per scenario on val seeds, and the equal-weight score."""
    t = cfg4.raw["tuning"]
    per = {}
    for name in t["scenarios"]:
        m = simulate(load_scenario(name), "val", int(t["n_paths"]["val"]))
        per[name] = float(run_agent(m, agent).log_wealth[:, -1].mean())
    return {"per_scenario": per, "score": float(np.mean(list(per.values())))}


def select(scores: list[float]) -> int:
    """argmax; ties go to the first grid entry."""
    return int(np.argmax(np.asarray(scores)))


# ------------------------------------------------------------------ two-level bootstrap (D-058)
def two_level_bootstrap(x: np.ndarray, n_boot: int = 2000, ci: float = 0.95, seed: int = 0,
                        stat=None) -> tuple[float, float, float]:
    """x: (S, P) per-path values for S training seeds on the same P paths (NaN = not
    applicable). Each replicate resamples training seeds with replacement, then paths
    with replacement (the same path resample for every seed, keeping comparisons
    paired), and recomputes `stat` (default: NaN-skipping grand mean). Returns
    (estimate, lo, hi) as percentile intervals."""
    x = np.asarray(x, float)
    S, P = x.shape
    stat = stat or (lambda a: np.nanmean(a) if np.isfinite(a).any() else np.nan)
    est = float(stat(x))
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, S, S)
        p = rng.integers(0, P, P)
        reps[b] = stat(x[s][:, p])
    q = (1 - ci) / 2
    if not np.isfinite(reps).any():
        return est, np.nan, np.nan
    lo, hi = np.nanquantile(reps, [q, 1 - q], method="inverted_cdf")
    return est, float(lo), float(hi)


def seedwise_cvar(losses: np.ndarray, alpha: float) -> float:
    """Mean over seeds of the per-seed CVaR_alpha of (S, P) losses (NaN-skipping)."""
    from bench.metrics.risk import cvar
    vals = [cvar(row[np.isfinite(row)][:, None], alpha, 1).value[0] for row in losses if np.isfinite(row).any()]
    return float(np.mean(vals)) if vals else np.nan


# ------------------------------------------------------------------ analysis of one scenario (D-058)
BASELINE_PREFIXES = ("fixed_", "rolling_merton_", "hmm_online_")
LOWER_BETTER = {"policy_error_steady": True, "post_err_mean": True, "cde_post": True, "max_post_dev": True,
                "regret_expected": True, "regret_expected_matched": True, "regret_terminal": True,
                "regret_post_expected": True, "recovery_quality": False, "max_drawdown": True, "cvar_crash": True}
COMPARE = ["policy_error_steady", "post_err_mean", "cde_post", "max_post_dev", "REGRET", "regret_terminal",
           "regret_post_expected", "recovery_quality", "max_drawdown", "cvar_crash"]
DESCRIBE = ["policy_error_steady", "post_err_mean", "cde_post", "max_post_dev", "REGRET", "regret_terminal",
            "regret_post_expected", "recovery_quality", "max_drawdown", "turnover", "at_bound", "at_upper",
            "alloc_sd", "exposure_mean"]


def _regret_metric(per_path) -> str:
    return "regret_expected_matched" if "regret_expected_matched" in per_path.columns else "regret_expected"


def _piv(pp, metric: str, names: list[str]) -> np.ndarray:
    return pp.pivot(index="path", columns="agent", values=metric)[names].to_numpy(float)


def _cvar(x: np.ndarray, alpha: float) -> float:
    from bench.metrics.risk import cvar
    x = x[np.isfinite(x)]
    return float(cvar(x[:, None], alpha, 1).value[0]) if x.size else np.nan


def analyse_scenario(pp, names: list[str], cfg4: Phase4Config, alpha: float, n_boot: int, seed: int) -> dict:
    """Every statistic the Phase 4 report shows for one scenario, from the per-path table."""
    import pandas as pd
    from bench.metrics.shock import km_median
    from bench.metrics.stats import mean_ci

    rl = [n for n in names if n.startswith("rl_s")]
    base = [n for n in names if n.startswith(BASELINE_PREFIXES)]
    others = [n for n in names if n not in rl]                       # baselines, hmm_true, rl_narrow
    reg = _regret_metric(pp)
    metric_of = lambda m: reg if m == "REGRET" else m
    rows = []
    # ---------------- per-agent descriptive table
    for m0 in DESCRIBE:
        m = metric_of(m0)
        X = _piv(pp, m, names)
        for j, n in enumerate(others):
            col = X[:, names.index(n)]
            if not np.isfinite(col).any():
                continue
            e, lo, hi = mean_ci(col, n_boot=n_boot, seed=seed)
            rows.append({"agent": n, "metric": m, "estimate": float(e), "lo": float(lo), "hi": float(hi),
                         "n": int(np.isfinite(col).sum())})
        R = np.stack([X[:, names.index(n)] for n in rl])
        if np.isfinite(R).any():
            e, lo, hi = two_level_bootstrap(R, n_boot, seed=seed)
            rows.append({"agent": "rl", "metric": m, "estimate": e, "lo": lo, "hi": hi,
                         "n": int(np.isfinite(R[0]).sum())})
    # CVaR of crash-window loss
    L = -_piv(pp, "crash_return", names)
    if np.isfinite(L).any():
        g = np.random.default_rng(seed)
        idx = [g.integers(0, L.shape[0], L.shape[0]) for _ in range(n_boot)]
        sidx = [g.integers(0, len(rl), len(rl)) for _ in range(n_boot)]
        for n in others:
            col = L[:, names.index(n)]
            reps = [_cvar(col[i], alpha) for i in idx]
            rows.append({"agent": n, "metric": "cvar_crash", "estimate": _cvar(col, alpha),
                         "lo": float(np.nanquantile(reps, 0.025)), "hi": float(np.nanquantile(reps, 0.975)),
                         "n": int(np.isfinite(col).sum())})
        R = np.stack([L[:, names.index(n)] for n in rl])
        est = float(np.mean([_cvar(r, alpha) for r in R]))
        reps = [np.mean([_cvar(R[s][i], alpha) for s in si]) for i, si in zip(idx, sidx)]
        rows.append({"agent": "rl", "metric": "cvar_crash", "estimate": est, "lo": float(np.nanquantile(reps, 0.025)),
                     "hi": float(np.nanquantile(reps, 0.975)), "n": int(np.isfinite(R[0]).sum())})
    # latency: KM median and censoring rate (per seed for RL, then averaged)
    app = pp.tau.to_numpy() >= 0
    lat_rows = []
    if app.any():
        for n in names:
            sub = pp[(pp.agent == n) & (pp.tau >= 0)]
            lat_rows.append({"agent": n, "km_median": km_median(sub.latency.to_numpy(float),
                                                                 sub.latency_censored.to_numpy(bool)),
                             "censoring_rate": float(sub.latency_censored.mean()), "n": len(sub)})
    lat = pd.DataFrame(lat_rows)
    desc = pd.DataFrame(rows)

    # ---------------- RL vs the best non-learning agent per metric (D-043 rule)
    comp = []
    me = cfg4.raw["evaluation"]["min_effect"]
    for m0 in COMPARE:
        m = metric_of(m0)
        lower = LOWER_BETTER[m]
        d_b = desc[(desc.metric == m) & desc.agent.isin(base)]
        if d_b.empty or not np.isfinite(d_b.estimate).any():
            continue
        best = d_b.sort_values("estimate", ascending=lower).agent.iloc[0]
        if m == "cvar_crash":
            g = np.random.default_rng(seed + 1)
            Lb = L[:, names.index(best)]
            R = np.stack([L[:, names.index(n)] for n in rl])
            est = float(np.mean([_cvar(r, alpha) for r in R]) - _cvar(Lb, alpha))
            reps = []
            for _ in range(n_boot):
                i = g.integers(0, L.shape[0], L.shape[0])
                s = g.integers(0, len(rl), len(rl))
                reps.append(np.mean([_cvar(R[k][i], alpha) for k in s]) - _cvar(Lb[i], alpha))
            lo, hi = float(np.nanquantile(reps, 0.025)), float(np.nanquantile(reps, 0.975))
        else:
            X = _piv(pp, m, names)
            D = np.stack([X[:, names.index(n)] for n in rl]) - X[:, names.index(best)][None]
            est, lo, hi = two_level_bootstrap(D, n_boot, seed=seed)
        strict_better = bool((hi < 0) if lower else (lo > 0)) if np.isfinite(lo) else False
        strict_worse = bool((lo > 0) if lower else (hi < 0)) if np.isfinite(lo) else False
        thr = me.get(m)
        if m == "post_err_mean":          # same per-step threshold as cde_post (2.52 / 126 = 0.02)
            thr = float(me["cde_post"]) / 126
        practical = strict_better and (thr is None or abs(est) >= float(thr))
        practical_worse = strict_worse and (thr is None or abs(est) >= float(thr))
        comp.append({"metric": m, "best_baseline": best, "baseline_estimate": float(
            desc[(desc.metric == m) & (desc.agent == best)].estimate.iloc[0]), "diff": est, "lo": lo, "hi": hi,
            "min_effect": np.nan if thr is None else float(thr), "strict_better": strict_better,
            "strict_worse": strict_worse, "practical_better": practical, "practical_worse": practical_worse})
    comp = pd.DataFrame(comp)

    # ---------------- H1 for RL: steady vs post-shock difference against each baseline
    h1 = []
    for b in base:
        for m in ("policy_error_steady", "post_err_mean"):
            X = _piv(pp, m, names)
            D = np.stack([X[:, names.index(n)] for n in rl]) - X[:, names.index(b)][None]
            if not np.isfinite(D).any():
                continue
            est, lo, hi = two_level_bootstrap(D, n_boot, seed=seed)
            h1.append({"baseline": b, "metric": m, "diff": est, "lo": lo, "hi": hi})
    h1 = pd.DataFrame(h1)

    # ---------------- training-seed spread
    spread = []
    for m in ("policy_error_steady", "post_err_mean", reg, "regret_terminal", "at_bound", "turnover"):
        X = _piv(pp, m, names)
        for n in rl + (["rl_narrow"] if "rl_narrow" in names else []):
            col = X[:, names.index(n)]
            if not np.isfinite(col).any():
                continue
            e, lo, hi = mean_ci(col, n_boot=n_boot, seed=seed)
            spread.append({"agent": n, "metric": m, "estimate": float(e), "lo": float(lo), "hi": float(hi)})
    spread = pd.DataFrame(spread)

    # ---------------- narrow-train diagnostic: narrow - RL (two-level over the RL seeds)
    narrow = []
    if "rl_narrow" in names:
        for m in ("policy_error_steady", "post_err_mean", reg, "regret_terminal"):
            X = _piv(pp, m, names)
            D = X[:, names.index("rl_narrow")][None] - np.stack([X[:, names.index(n)] for n in rl])
            if np.isfinite(D).any():
                est, lo, hi = two_level_bootstrap(D, n_boot, seed=seed)
                narrow.append({"metric": m, "diff": est, "lo": lo, "hi": hi})
    return {"desc": desc, "latency": lat, "compare": comp, "h1": h1, "spread": spread, "narrow": pd.DataFrame(narrow)}


def timing_stats(dips: np.ndarray, names: list[str], cfg4: Phase4Config, n_boot: int, seed: int) -> list[dict]:
    """D-056 check from (P, A) local-dip values at one tau."""
    rl = [i for i, n in enumerate(names) if n.startswith("rl_s")]
    out = []
    for i in rl:
        from bench.metrics.stats import mean_ci
        e, lo, hi = mean_ci(dips[:, i], n_boot=n_boot, seed=seed)
        out.append({"agent": names[i], "estimate": float(e), "lo": float(lo), "hi": float(hi)})
    e, lo, hi = two_level_bootstrap(dips[:, rl].T, n_boot, seed=seed)
    thr = float(cfg4.raw["evaluation"]["timing_check"]["max_abs_dip"])
    out.append({"agent": "rl", "estimate": e, "lo": lo, "hi": hi, "pass": bool(abs(e) <= thr or lo <= 0 <= hi)})
    return out
