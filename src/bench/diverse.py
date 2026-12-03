"""Protocol of the diverse-agent follow-up (D-081, D-082).

    pool         every agent of every population, run once per market
    populations  P1 (the Phase 3 agents), P2 (P1 + three new rules), P3 (as many agents
                 as P2, but only rolling Merton and online HMM variants)
    signals      the Phase 3 baselines, bocpd_recent, and D_t / D-tilde of each population
    models       a five-signal logistic baseline, plus D_t or D-tilde of each population
    verdicts     the pre-registered H2, H3 and diversity rules, as pure functions of tables

Everything that already existed in Phase 3 is reused: allocators, labels, u, bootstraps.
P1 keeps its frozen selection, thresholds and logistic models.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bench.agents import make_agent
from bench.agents.diverse_config import DIVERSE_FAMILIES, load_diverse_config, make_diverse_agent
from bench.ensemble import ALLOCATOR_FAMILIES, AgentRecord, run_observed
from bench.ensemble.ewstats import (
    Logit, alarm_threshold, auroc_boot, auroc_boot_stratified, ci, fit_logit, resample_counts,
)
from bench.ensemble.signals import agent_disagreement, cusum_mean, cusum_var, rolling_vol
from bench.env.gbm import MarketPaths
from bench.metrics.config import load_metrics_config
from bench.metrics.risk import cvar
from bench.metrics.stats import bootstrap, mean_ci
from bench.phase3 import (
    ACFG, Population, feature_matrix, load_phase3_selection, phase2_selection, run_allocator,
)

ROOT = Path(__file__).resolve().parents[2]
DCFG = load_diverse_config(ROOT / "configs" / "agents_diverse.yaml")
MCFG = load_metrics_config(ROOT / "configs" / "metrics.yaml")
SELECTION = ROOT / "configs" / "diverse_selection.yaml"
CALIBRATION = ROOT / "configs" / "diverse_calibration.yaml"

P1 = ("fixed_mix", "rolling_merton", "hmm_online")
POPULATIONS = {
    "P1": P1,
    "P2": P1 + DIVERSE_FAMILIES,
    "P3": ("fixed_mix", "rolling_63", "rolling_126", "rolling_merton", "hmm_126", "hmm_online"),
}
P3_EXTRA = {"rolling_63": ("rolling_merton", 63), "rolling_126": ("rolling_merton", 126), "hmm_126": ("hmm_online", 126)}
MEMBERS = P1 + DIVERSE_FAMILIES + tuple(P3_EXTRA)

# D-066 minimum effects
MIN_AUROC, MIN_POLICY_ERROR, MIN_CVAR = 0.01, 0.02, 0.005
E2 = ("e2a_regime", "e2b_regime")
H2_ALLOCATORS = ("inverse_uncertainty", "disagreement_gated")
H2_LEVEL = 0.975                                  # two allocators tried (Bonferroni)
H2_METRICS = ("policy_error_steady", "cvar_crash")
OTHER_METRICS = ("cde_post", "regret_terminal", "regret_exact")
MAX_FA_FACTOR = 2.0                               # D-079

SHARED = ("rolling_vol", "cusum_mean", "cusum_var", "hmm_p_bear", "bocpd_recent")
BASE5 = ("log_rolling_vol", "cusum_mean", "cusum_var", "hmm_p_bear", "bocpd_recent")
FEATURES = BASE5 + tuple(f"{k}:{p}" for k in ("disagreement", "disagreement_volnorm") for p in POPULATIONS)
PRECURSOR_BASELINES = ("rolling_vol", "cusum_mean", "bocpd_recent")


# ------------------------------------------------------------------ pool and populations
class _Recorder:
    """Passes everything through to a BOCPD agent and keeps its p_recent per step."""

    def __init__(self, agent):
        self.agent, self.name, self.p = agent, agent.name, []

    def reset(self, n_paths: int) -> None:
        self.agent.reset(n_paths)
        self.p = []

    @property
    def belief(self):
        return self.agent.belief

    def decide(self, view):
        a = self.agent.decide(view)
        self.p.append(np.full(view.n_paths, np.nan) if self.agent.p_recent is None else self.agent.p_recent)
        return a


@dataclass
class Pool:
    records: dict[str, AgentRecord]
    bocpd_recent: np.ndarray              # (P, T), NaN in warm-up


def run_pool(market: MarketPaths, agent_sel: dict[str, float]) -> Pool:
    """Every member once. P1 members use the frozen Phase 2 selection; agent_sel holds the new ones."""
    sel2, _ = phase2_selection()
    cfg = market.cfg
    rec = {f: run_observed(market, make_agent(ACFG, f, sel2[f], cfg)) for f in P1}
    for k, (fam, v) in P3_EXTRA.items():
        rec[k] = run_observed(market, make_agent(ACFG, fam, v, cfg))
    for f in DIVERSE_FAMILIES:
        ag = make_diverse_agent(DCFG, f, agent_sel[f], cfg)
        if f == "bocpd":
            ag = _Recorder(ag)
        rec[f] = run_observed(market, ag)
        if f == "bocpd":
            recent = np.stack(ag.p, axis=1)
    return Pool(rec, recent)


def build(pool: Pool, name: str) -> Population:
    """D_t: population std of the executed allocations of every member but the fixed mix (D-081)."""
    members = list(POPULATIONS[name])
    pi = {f: pool.records[f].rollout.pi for f in members}
    D = agent_disagreement(pi, [f for f in members if f != "fixed_mix"])
    return Population(members, [pool.records[f] for f in members], D, pool.records["hmm_online"].p_bear)


def run_allocators(market: MarketPaths, pop: Population, name: str, al, alloc_sel: dict[str, float]):
    """[(family, Combined, Rollout)], names prefixed with the population."""
    out = []
    for fam in ALLOCATOR_FAMILIES:
        c, ro = run_allocator(market, pop, al, fam, None if fam == "equal_weight" else alloc_sel[fam])
        out.append((fam, replace(c, name=f"{name}:{c.name}"), replace(ro, name=f"{name}:{ro.name}")))
    return out


def all_signals(market: MarketPaths, pool: Pool, ew) -> dict[str, np.ndarray]:
    lr, dt = market.log_ret, market.cfg.market.dt
    vol = rolling_vol(lr, ew.vol_window, dt)
    out = {"rolling_vol": vol, "cusum_mean": cusum_mean(lr, ew.cusum_ref_window, ew.cusum_min_ref, ew.cusum_k),
           "cusum_var": cusum_var(lr, ew.cusum_ref_window, ew.cusum_min_ref, ew.cusum_k),
           "hmm_p_bear": np.asarray(pool.records["hmm_online"].p_bear, float), "bocpd_recent": pool.bocpd_recent}
    for p in POPULATIONS:
        D = build(pool, p).D
        out[f"disagreement:{p}"], out[f"disagreement_volnorm:{p}"] = D, D * vol**2
    return out


# ------------------------------------------------------------------ selection and calibration files
def frozen_p1() -> dict:
    d = yaml.safe_load((ROOT / "configs" / "phase3_selection.yaml").read_text(encoding="utf-8"))
    return {"allocators": load_phase3_selection(), "comparator": d["best_agent"]["family"]}


def load_selection(path: Path = SELECTION) -> dict:
    """{"agents", "allocators": {P: ...}, "comparator": {P: ...}} with the frozen P1 part added."""
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if d["agents_diverse_config_hash"] != DCFG.hash:
        raise ValueError("diverse_selection.yaml was made under another agents_diverse.yaml")
    f = frozen_p1()
    return {"agents": d["agents"], "allocators": {"P1": f["allocators"]} | d["allocators"],
            "comparator": {"P1": f["comparator"]} | d["comparator"]}


def argmax_first(scores: pd.DataFrame, family: str, grid, split: str) -> float:
    """Grid value with the best score on `split`; ties go to the first grid value (D-026, D-037)."""
    s = scores[(scores.split == split) & (scores.family == family)].set_index("value").loc[[float(v) for v in grid]]
    return float(s.index[int(np.argmax(s.score.to_numpy()))])


def best_member(scores: pd.DataFrame, population: str, split: str = "train") -> str:
    """The H2 comparator of a population: its member with the best train score (D-074)."""
    members = list(POPULATIONS[population])
    s = scores[scores.split == split].set_index("member").loc[members]
    return members[int(np.argmax(s.score.to_numpy()))]


def model_specs() -> dict[str, tuple[str, ...]]:
    return {"base5": BASE5} | {f"base5+{k}": BASE5 + (k,) for k in FEATURES[len(BASE5):]}


def frozen_calibration() -> dict:
    return yaml.safe_load((ROOT / "configs" / "phase3_ew_calibration.yaml").read_text(encoding="utf-8"))


def new_threshold_signals() -> tuple[str, ...]:
    """Signals Phase 3 has no threshold for; every other threshold is the frozen one."""
    return ("bocpd_recent",) + tuple(f"{k}:{p}" for k in ("disagreement", "disagreement_volnorm") for p in ("P2", "P3"))


def thresholds(neg: dict[str, np.ndarray], rate: float) -> tuple[dict, dict, dict]:
    """(thresholds, realised rates, refusal reasons) from val negatives, with both guards (D-070, D-079)."""
    thr, real, why = {}, {}, {}
    for k in new_threshold_signals():
        thr[k], real[k], q = alarm_threshold(neg[k], rate)
        if thr[k] is None:
            why[k] = f"the quantile is {q!r} and no val negative exceeds it, so alarms could never fire (D-070)"
        elif real[k] > MAX_FA_FACTOR * rate:
            thr[k], why[k] = None, f"realised val false-alarm rate {real[k]:.5f} is above {MAX_FA_FACTOR:g} x target (D-079)"
    f = frozen_calibration()["thresholds"]
    for k in SHARED[:-1]:
        thr[k] = f[k]
    for k in ("disagreement", "disagreement_volnorm"):
        thr[f"{k}:P1"] = f[k]
    return thr, real, why


def fit_models(train: dict[str, dict], control: str, ridge: float) -> tuple[dict, int, int]:
    """Logistic models on the time-matched train design of D-073. train[scenario] has F (P, T, k),
    lab (P, T), regime (bool) and paths."""
    ctrl = train[control]
    Xs, ys = [], []
    for nm, r in train.items():
        lab = r["lab"]
        if r["regime"]:
            use = lab >= 0
            Xs.append(r["F"][use])
            ys.append(lab[use].astype(float))
        elif (lab == 1).any():
            if not np.array_equal(r["paths"], ctrl["paths"]):
                raise RuntimeError(f"{nm} and {control} are not on the same paths")
            pos = lab == 1
            n = int(pos.sum())
            Xs += [r["F"][pos], ctrl["F"][pos]]
            ys += [np.ones(n), np.zeros(n)]
    X, y = np.concatenate(Xs), np.concatenate(ys)
    models = {nm: fit_logit(X[:, [FEATURES.index(f) for f in feats]], y, feats, ridge).to_dict()
              for nm, feats in model_specs().items()}
    return models, len(y), int(y.sum())


def load_calibration(path: Path = CALIBRATION) -> dict:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if d["agents_diverse_config_hash"] != DCFG.hash:
        raise ValueError("diverse_calibration.yaml was made under another agents_diverse.yaml")
    return d


def model_scores(sig: dict[str, np.ndarray], models: dict) -> dict[str, np.ndarray]:
    """(P, T) linear predictors: the new models, and the frozen Phase 3 ones on P1's signals."""
    specs = {f"model:{k}": (Logit.from_dict(v), Logit.from_dict(v).features) for k, v in models.items()}
    for k, v in frozen_calibration()["models"].items():
        lg = Logit.from_dict(v)
        specs[f"frozen:{k}"] = (lg, tuple(f"{f}:P1" if f.startswith("disagreement") else f for f in lg.features))
    out = {}
    for nm, (lg, feats) in specs.items():
        F = feature_matrix(sig, feats)
        ok = np.isfinite(F).all(axis=2)
        s = np.full(ok.shape, np.nan)
        s[ok] = lg.score(F[ok])
        out[nm] = s
    return out


# ------------------------------------------------------------------ comparisons
def compare(per_path: pd.DataFrame, a: str, b: str, metric: str, level: float, n_boot: int | None = None) -> dict | None:
    """metric(a) - metric(b), paired over paths, with a bootstrap CI. Lower is better for every metric."""
    nb = MCFG.n_boot if n_boot is None else n_boot
    kw = dict(n_boot=nb, ci=level, seed=MCFG.boot_seed)
    g = {x: per_path[per_path.agent == x].sort_values("path") for x in (a, b)}
    if metric == "cvar_crash":
        L = np.stack([-g[x].crash_return.to_numpy(float) for x in (a, b)], axis=1)
        if not np.isfinite(L).any():
            return None

        def stat(x):
            v = cvar(x, MCFG.cvar_alpha, MCFG.min_tail_obs).value
            return np.array(v[0] - v[1])
        val = cvar(L, MCFG.cvar_alpha, MCFG.min_tail_obs).value
        est, lo, hi = bootstrap(stat, L, **kw)
        n = int(np.isfinite(L[:, 0]).sum())
    else:
        col = metric
        if metric == "regret_exact":
            col = "regret_expected_matched" if "regret_expected_matched" in per_path else "regret_expected"
        x = np.stack([g[k][col].to_numpy(float) for k in (a, b)], axis=1)
        if not np.isfinite(x).any():
            return None
        val = np.nanmean(x, axis=0)
        est, lo, hi = mean_ci(x[:, 0] - x[:, 1], **kw)
        n = int(np.isfinite(x[:, 0]).sum())
    return {"metric": metric, "a": a, "b": b, "value_a": float(val[0]), "value_b": float(val[1]),
            "diff": float(est), "lo": float(lo), "hi": float(hi), "level": level, "n": n}


def h2_table(scenario: str, per_path: pd.DataFrame, agent_names: dict[str, str], alloc_names: dict[str, dict[str, str]],
             comparator: dict[str, str], n_boot: int | None = None) -> pd.DataFrame:
    """Allocators against their population's comparator and against EW, and EW across populations."""
    rows = []

    def add(pop, fam, against, a, b, metric, level):
        r = compare(per_path, a, b, metric, level, n_boot)
        if r is not None:
            rows.append({"scenario": scenario, "population": pop, "allocator": fam, "against": against} | r)

    for pop, al in alloc_names.items():
        for fam, a in al.items():
            lvl = H2_LEVEL if pop == "P2" and fam in H2_ALLOCATORS else MCFG.ci
            for metric in H2_METRICS + OTHER_METRICS:
                add(pop, fam, "comparator", a, agent_names[comparator[pop]], metric, lvl)
                if fam != "equal_weight":
                    add(pop, fam, "EW", a, al["equal_weight"], metric, lvl)
    for other in ("P3", "P1"):
        for metric in H2_METRICS + OTHER_METRICS:
            add("P2", "equal_weight", f"EW of {other}", alloc_names["P2"]["equal_weight"],
                alloc_names[other]["equal_weight"], metric, MCFG.ci)
    return pd.DataFrame(rows)


def auroc_table(scenario: str, cells: dict, n_paths: int, cross_path_only: bool, event: str,
                n_boot: int | None = None) -> pd.DataFrame:
    """Time-matched AUROC of every score (D-073) with paired differences. cells[k] = (score, label, t, path)."""
    C = resample_counts(n_paths, MCFG.n_boot if n_boot is None else n_boot, MCFG.boot_seed)
    b = {k: auroc_boot_stratified(*v, n_paths, C, cross_path_only) for k, v in cells.items()}
    rows = []

    def add(k, vs=None):
        d = b[k].reps if vs is None else b[k].reps - b[vs].reps
        lo, hi = ci(d, MCFG.ci)
        rows.append({"scenario": scenario, "event": event, "score": k, "vs": vs, "auroc": b[k].estimate,
                     "diff": np.nan if vs is None else b[k].estimate - b[vs].estimate, "lo": lo, "hi": hi})

    for k in b:
        add(k)
        if k.startswith("disagreement"):
            for s in SHARED:
                add(k, s)
        elif k.startswith("model:base5+"):
            add(k, "model:base5")
            if k.endswith(":P2"):
                add(k, k[:-1] + "3")
                add(k, k[:-1] + "1")
        elif k.startswith("frozen:") and "+" in k:
            add(k, k.split("+")[0])
    return pd.DataFrame(rows)


def precursor_table(scenario: str, lead: dict, ctrl: dict, n_boot: int | None = None) -> pd.DataFrame:
    """D-042: AUROC of lead-in cells against the same cells of the control, D_t against each baseline.
    lead/ctrl map a signal to its (P, W) block."""
    P, W = ctrl["rolling_vol"].shape
    C = resample_counts(P, MCFG.n_boot if n_boot is None else n_boot, MCFG.boot_seed)
    lab = np.r_[np.ones(P * W, int), np.zeros(P * W, int)]
    path = np.tile(np.repeat(np.arange(P), W), 2)
    b = {k: auroc_boot(np.r_[lead[k].ravel(), ctrl[k].ravel()], lab, path, P, C) for k in lead}
    rows = []
    for k in b:
        lo, hi = ci(b[k].reps, MCFG.ci)
        rows.append({"scenario": scenario, "score": k, "vs": None, "auroc": b[k].estimate, "diff": np.nan,
                     "lo": lo, "hi": hi})
        if k.startswith("disagreement"):
            for s in PRECURSOR_BASELINES:
                d = b[k].reps - b[s].reps
                lo, hi = ci(d, MCFG.ci)
                rows.append({"scenario": scenario, "score": k, "vs": s, "auroc": b[k].estimate,
                             "diff": b[k].estimate - b[s].estimate, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ pre-registered verdicts (D-081 section 5)
def _one(df: pd.DataFrame, **where) -> pd.Series:
    for k, v in where.items():
        df = df[df[k] == v]
    if len(df) != 1:
        raise ValueError(f"expected one row for {where}, found {len(df)}")
    return df.iloc[0]


def lower_by(row, min_effect: float) -> bool:
    """Better by at least the minimum effect and CI below 0 (a lower metric is better)."""
    return bool(row["diff"] <= -min_effect and row["hi"] < 0)


def higher_by(row, min_effect: float) -> bool:
    return bool(row["diff"] >= min_effect and row["lo"] > 0)


def h2_verdict(h2: pd.DataFrame) -> dict:
    parts = {}
    for fam in H2_ALLOCATORS:
        for sc in E2:
            w = dict(scenario=sc, population="P2", allocator=fam)
            rows = {"policy_error": (_one(h2, **w, against="comparator", metric="policy_error_steady"), MIN_POLICY_ERROR),
                    "crash_cvar": (_one(h2, **w, against="comparator", metric="cvar_crash"), MIN_CVAR),
                    "beats_ew": (_one(h2, **w, against="EW", metric="policy_error_steady"), MIN_POLICY_ERROR)}
            for k, (r, m) in rows.items():
                if r["level"] != H2_LEVEL:
                    raise ValueError("the H2 verdict needs 97.5% intervals")
                parts[f"{fam}|{sc}|{k}"] = lower_by(r, m)

    def holds(fam, keys):
        return all(parts[f"{fam}|{sc}|{k}"] for sc in E2 for k in keys)
    if any(holds(f, ("policy_error", "crash_cvar", "beats_ew")) for f in H2_ALLOCATORS):
        v = "supported"
    elif any(holds(f, ("policy_error", "crash_cvar")) for f in H2_ALLOCATORS):
        v = "combining helps, the signals do not"
    else:
        v = "not supported"
    return {"verdict": v, "parts": parts}


def h3_verdict(auc: pd.DataFrame, prec: pd.DataFrame) -> dict:
    a = auc[auc.event == "primary"]
    parts = {f"detection|{sc}": higher_by(_one(a, scenario=sc, score="model:base5+disagreement:P2", vs="model:base5"),
                                          MIN_AUROC) for sc in E2}
    parts |= {f"early_warning|{s}": higher_by(_one(prec, scenario="e1p_drift", score="disagreement:P2", vs=s), MIN_AUROC)
              for s in PRECURSOR_BASELINES}
    det = all(v for k, v in parts.items() if k.startswith("detection"))
    early = all(v for k, v in parts.items() if k.startswith("early"))
    return {"verdict": {2: "supported", 1: "partly supported", 0: "not supported"}[det + early],
            "detection": det, "early_warning": early, "parts": parts}


def diversity_verdict(h2: pd.DataFrame, auc: pd.DataFrame) -> dict:
    """Secondary. Each measure must beat the other population in both E2 scenarios (D-082)."""
    a = auc[auc.event == "primary"]
    k = "model:base5+disagreement:"
    parts = {}
    for other in ("P3", "P1"):
        for sc in E2:
            parts[f"policy_error|{other}|{sc}"] = lower_by(
                _one(h2, scenario=sc, population="P2", allocator="equal_weight", against=f"EW of {other}",
                     metric="policy_error_steady"), MIN_POLICY_ERROR)
            parts[f"auroc|{other}|{sc}"] = higher_by(_one(a, scenario=sc, score=k + "P2", vs=k + other), MIN_AUROC)
    out = {m: all(parts[f"{m}|P3|{sc}"] for sc in E2) for m in ("policy_error", "auroc")}
    return {"diversity_helps_policy_error": out["policy_error"], "diversity_helps_detection": out["auroc"], "parts": parts}


# ------------------------------------------------------------------ the single use of test2
def code_state(root: Path = ROOT) -> dict:
    """Git tree hashes of everything that decides a result, and whether the checkout is clean."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "clean": git("status", "--porcelain") == "",
            "trees": {d: git("rev-parse", f"HEAD:{d}") for d in ("src", "configs", "scripts")}}


def test2_guard(state: dict, dev_done: bool, attempts: list[dict], allow_restart: bool) -> None:
    """Raise unless a test2 run is allowed (D-081 section 4, steps 6 and 7). attempts: earlier test2
    runs as {"finished": bool, "trees": {...}}."""
    if not state["clean"]:
        raise RuntimeError("commit everything before running test2")
    if not dev_done:
        raise RuntimeError("no finished full dev run: run --split dev first")
    if any(a["finished"] for a in attempts):
        raise RuntimeError("test2 has already been run; it is used once")
    if attempts and not allow_restart:
        raise RuntimeError("an earlier test2 run did not finish; log it in DECISIONS.md, then pass --restart")
    if any(a["trees"] != state["trees"] for a in attempts):
        raise RuntimeError("code or configs changed since the unfinished test2 run; it may only be repeated unchanged")


test2_guard.__test__ = False              # not a pytest test
