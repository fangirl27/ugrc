"""Regenerate docs/3_agents_hidden_regimes_H1.md and its figures for the Phase 2 checkpoint:
"the true-parameter HMM agent has near-zero error against the oracle".

    python scripts/validate_phase2.py [--workers 2]

Needs configs/phase2_selection.yaml (scripts/tune_phase2.py). Correctness checks use
the dev split; agent results use the test split, once, with the pre-registered
selection. Every test run and evaluation is written once under runs/ and evals/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from bench.agents import FilterAgent, FixedMix, RollingMerton, load_agents_config
from bench.config import RegimeConfig
from bench.env import simulate
from bench.experiment import evaluate_phase2, load_scenario, references, selected_agents
from bench.filters import emission_logpdf, predictive_log
from bench.io import git_state, write_run
from bench.metrics.config import load_metrics_config
from bench.metrics.evaluate import write_evaluation
from bench.metrics.policy import policy_error
from bench.metrics.regret import expected_step_regret_mixture
from bench.metrics.shock import kaplan_meier
from bench.metrics.stats import mean_ci
from bench.optimize import mixture_log_growth, mixture_optimum
from bench.oracle import FullInfoOracle, discrete_optimum, expected_terminal_log_wealth
from bench.oracle_matched import InfoMatchedOracle, RegimeModel, run_matched_oracle
from bench.portfolio import run_agent, run_oracle

ROOT = Path(__file__).resolve().parents[1]
DOCS, FIGS = ROOT / "docs", ROOT / "docs" / "figures"
MCFG = load_metrics_config(ROOT / "configs" / "metrics.yaml")
ACFG = load_agents_config(ROOT / "configs" / "agents.yaml")
SEL_PATH = ROOT / "configs" / "phase2_selection.yaml"
SHOCK_SCENARIOS = ["e1_drift", "e1_vol", "e1_jump", "e1_crash", "e1_drift_random", "e2a_regime", "e2b_regime"]

# categorical slots 1-4 (validated: dataviz validate_palette.js, light surface); references in ink
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, SURFACE, SHADE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb", "#efeeea"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})


def family_of(name: str) -> str:
    for f in ("rolling_merton", "hmm_online", "hmm_true", "fixed", "oracle_matched", "oracle_full"):
        if name.startswith(f):
            return f
    return name


STYLE = {"rolling_merton": dict(color=BLUE), "hmm_online": dict(color=ORANGE), "hmm_true": dict(color=AQUA),
         "fixed": dict(color=YELLOW), "oracle_matched": dict(color=INK, lw=1.4),
         "oracle_full": dict(color=MUTED, lw=1.4, ls="--")}


def table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def mark(ok: bool) -> str:
    return "✓" if ok else "**✗**"


def fv(x, d=3) -> str:
    if np.isnan(x):
        return "–"
    if np.isinf(x):
        return "∞" if x > 0 else "−∞"
    if abs(x) < 0.5 * 10 ** -d:
        x = 0.0                                            # no "-0.000"
    return f"{x:.{d}f}"


def fmt_ci(est, lo, hi, d=3) -> str:
    if np.isnan(est):
        return "–"
    return f"{fv(est, d)} [{fv(lo, d)}, {fv(hi, d)}]"


def run_tests() -> str:
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                         capture_output=True, text=True)
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr.strip()[-300:]


# ============================================================================ test-split scenario
def test_scenario(name: str, sel: dict, B: int) -> dict:
    t0 = time.time()
    cfg = load_scenario(name)
    m = simulate(cfg, "test", ACFG.n_test)
    refs = references(m)
    agents = selected_agents(ACFG, sel, cfg)
    ros = [run_agent(m, a) for a in agents]
    ev = evaluate_phase2(m, refs, ros, MCFG, B, extra_meta={"agents_config_hash": ACFG.hash,
                                                            "selection": sel, "split_note": "test, used once"})
    write_run(m, list(refs.rollouts.values()) + ros, extra={"phase": 2, "agents_config_hash": ACFG.hash,
                                                             "selection": sel, "burn_in": B})
    out_eval = write_evaluation(ev.primary)
    out_full = write_evaluation(ev.vs_full) if ev.vs_full is not None else None
    ref = refs.rollouts[ev.meta["reference"]]
    names = [r.name for r in ros]

    res = {"name": name, "summary": ev.primary.summary, "meta": ev.primary.meta, "eval_dir": out_eval.name,
           "names": names, "B": B, "tau_all": ev.tau_all, "tau_eval": ev.tau_eval,
           "lat_time": ev.primary.latency_time, "lat_cens": ev.primary.latency_censored}
    if ev.vs_full is not None:
        res["summary_full"] = ev.vs_full.summary
        res["full_dir"] = out_full.name
    # event-time policy error, offsets -42 .. 125 around tau_eval
    err = policy_error(np.stack([r.pi for r in ros], 2), ref.pi)
    offs = np.arange(-42, 126)
    use = ev.tau_eval >= 0
    idx = ev.tau_eval[use][:, None] + offs[None]
    ok = (idx >= 0) & (idx < m.n_steps)
    e = np.where(ok[:, :, None], err[use][np.arange(use.sum())[:, None], np.clip(idx, 0, m.n_steps - 1)], np.nan)
    n = np.isfinite(e).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.nansum(e, 0) / np.maximum(n, 1), np.nan)
        var = np.where(n > 1, np.nansum((e - mean) ** 2, 0) / np.maximum(n - 1, 1), np.nan)
        se = np.sqrt(var / n)
    res["event"] = {"offs": offs, "mean": mean, "se": se}
    # paired H1 comparisons
    pp = ev.primary.per_path
    piv = lambda col: pp.pivot(index="path", columns="agent", values=col)[names].to_numpy()
    res["paired"] = {}
    for col in ("cde_post", "max_post_dev"):
        res["paired"][col] = piv(col)
    # error jump at the shock: mean error on [tau, tau+21) minus [tau-21, tau)
    pre = np.full((m.n_paths, len(ros)), np.nan)
    post = np.full((m.n_paths, len(ros)), np.nan)
    for i in np.flatnonzero(use):
        t = ev.tau_eval[i]
        if t >= 21 and t + 21 <= m.n_steps:
            pre[i] = err[i, t - 21: t].mean(0)
            post[i] = err[i, t: t + 21].mean(0)
    res["paired"]["error_jump"] = post - pre
    if cfg.regime is not None:
        h = names.index("hmm_true")
        mo = refs.rollouts["oracle_matched"]
        res["check"] = {"max_dpi": float(np.max(np.abs(ros[h].pi - mo.pi))),
                        "mean_dpi": float(np.mean(np.abs(ros[h].pi - mo.pi))),
                        "max_dlogw": float(np.max(np.abs(ros[h].log_wealth - mo.log_wealth))),
                        "n_paths": int(m.n_paths), "n_cells": int(mo.pi.size)}
        # sample allocation paths for the figure: first two test paths whose first switch is after B
        cand = np.flatnonzero((ev.tau_all >= max(B, 60)) & (ev.tau_all <= 330))[:2]
        res["sample"] = {"paths": m.paths[cand], "regime": m.schedule.regime[cand],
                         "pi": {r.name: r.pi[cand] for r in ros},
                         "oracle_matched": mo.pi[cand], "oracle_full": refs.rollouts["oracle_full"].pi[cand],
                         "q_bear": refs.q[cand, :, 1]}
        res["q_quantiles"] = np.quantile(refs.q[:, :, 1], [0.5, 0.9, 0.99, 1.0]).tolist()
    res["seconds"] = round(time.time() - t0, 1)
    print(f"  test {name:16s} done in {res['seconds']:.0f}s", flush=True)
    return res


# ============================================================================ dev-split correctness
def brute_force_predictive(r, mu, sigma, P, p0, dt):
    import itertools
    dens = np.exp(emission_logpdf(r, mu, sigma, dt))
    out = np.empty((r.size, 2))
    for t in range(r.size):
        num = np.zeros(2)
        for seq in itertools.product((0, 1), repeat=t + 1):
            w = p0[seq[0]]
            for k in range(1, t + 1):
                w *= P[seq[k - 1], seq[k]]
            for k in range(t):
                w *= dens[k, seq[k]]
            num[seq[t]] += w
        out[t] = num / num.sum()
    return out


def dev_checks() -> dict:
    out = {}
    R, DT = 0.03, 1 / 252
    # solver vs Brent
    M, S = np.meshgrid(np.linspace(-0.3, 0.4, 15), [0.05, 0.1, 0.15, 0.2, 0.3, 0.4], indexing="ij")
    vec = mixture_optimum(np.ones((M.size, 1)), M.reshape(-1, 1), S.reshape(-1, 1), R, DT, 0, 1.5)
    ref = np.array([discrete_optimum(a, b, R, DT, 0, 1.5) for a, b in zip(M.ravel(), S.ravel())])
    out["solver_vs_brent"] = float(np.max(np.abs(vec - ref)))
    # mixture solver vs fine grid
    worst = 0.0
    grid = np.linspace(0, 1.5, 3001)
    for mu, sg in (((0.08, 0.0), (0.2, 0.2)), ((0.08, -0.1), (0.15, 0.3))):
        for qb in np.linspace(0, 1, 21):
            q = np.array([[qb, 1 - qb]])
            p = mixture_optimum(q, np.array(mu), np.array(sg), R, DT, 0, 1.5)
            G = mixture_log_growth(grid, np.repeat(q, grid.size, 0), np.array(mu), np.array(sg), R, DT)
            gs = mixture_log_growth(p, q, np.array(mu), np.array(sg), R, DT)[0]
            worst = max(worst, G.max() - gs)
    out["solver_vs_grid"] = worst
    for name in ("e2a_regime", "e2b_regime"):
        cfg = load_scenario(name)
        md = RegimeModel.from_config(cfg)
        d = {}
        m = simulate(cfg, "dev", 2000)
        # simulator
        s = m.schedule.regime
        prev, nxt = s[:, :-1].ravel(), s[:, 1:].ravel()
        d["switch_freq"] = [float(((prev == i) & (nxt != i)).sum() / (prev == i).sum()) for i in (0, 1)]
        d["no_switch_share"] = float((m.schedule.tau[:, 0] == -1).mean())
        d["bear_share"] = float(s.mean())
        # brute force (enlarged returns, uniform prior, 10 steps, 5 paths)
        r = m.log_ret[:5, :10] * 3
        p0 = np.array([0.3, 0.7])
        off = predictive_log(r, md.mu, md.sigma, md.P, p0, DT)
        d["brute_force"] = float(max(np.max(np.abs(off[i] - brute_force_predictive(r[i], md.mu, md.sigma, md.P, p0,
                                                                                   DT))) for i in range(5)))
        # oracles, dominance, calibration, regret estimators
        mr = run_matched_oracle(m, InfoMatchedOracle(cfg))
        full = run_oracle(m, FullInfoOracle(cfg))
        sc = m.schedule
        e_full = expected_terminal_log_wealth(full.pi, sc.mu, sc.sigma, sc.log_jump, cfg)
        e_match = expected_terminal_log_wealth(mr.rollout.pi, sc.mu, sc.sigma, sc.log_jump, cfg)
        pols = {f"fixed {c:.2f}": np.full_like(full.pi, c) for c in np.linspace(0, 1.5, 16)}
        pols["rolling_merton_63"] = run_agent(m, RollingMerton(63, 0.5)).pi
        min_full, min_match = np.inf, np.inf
        for pi in pols.values():
            e = expected_terminal_log_wealth(pi, sc.mu, sc.sigma, sc.log_jump, cfg)
            min_full = min(min_full, float((e_full - e).min()))
            reg = expected_step_regret_mixture(pi, mr.rollout.pi, mr.q, md.mu, md.sigma, cfg.market.r, DT)
            min_match = min(min_match, float(reg.min()))
        d["min_full_minus_policy"] = min(min_full, float((e_full - e_match).min()))
        d["min_mixture_step_regret"] = min_match
        voi_exact = e_full - e_match
        voi_mc = full.terminal_utility - mr.rollout.terminal_utility
        d["voi_exact"] = mean_ci(voi_exact, n_boot=MCFG.n_boot, seed=MCFG.boot_seed)
        d["voi_mc"] = mean_ci(voi_mc, n_boot=MCFG.n_boot, seed=MCFG.boot_seed)
        q = mr.q[:, :, 1]
        bear = (s == 1).astype(float)
        zs = []
        hi, lo = np.quantile(q, 0.9), np.quantile(q, 0.5)
        for f in (np.ones_like(q), q, (q > hi).astype(float), ((q > lo) & (q <= hi)).astype(float)):
            dd = ((bear - q) * f).sum(1)
            zs.append(float(dd.mean() / (dd.std(ddof=1) / np.sqrt(dd.size))))
        d["calibration_z"] = zs
        ro = run_agent(m, RollingMerton(42, 0.5))
        paired = mr.rollout.terminal_utility - ro.terminal_utility
        exact = expected_step_regret_mixture(ro.pi, mr.rollout.pi, mr.q, md.mu, md.sigma, cfg.market.r,
                                             DT)[:, :, 0].sum(1)
        diff = paired - exact
        d["regret_agree"] = {"paired": mean_ci(paired, seed=1), "exact": mean_ci(exact, seed=1),
                             "z": float(diff.mean() / (diff.std(ddof=1) / np.sqrt(diff.size))),
                             "var_ratio": float(paired.var() / exact.var())}
        # true-parameter agent on dev paths
        fa = run_agent(m, FilterAgent.from_config(cfg))
        d["dev_agent_max_dpi"] = float(np.max(np.abs(fa.pi - mr.rollout.pi)))
        # identical regimes -> full-information oracle
        same = replace(cfg, regime=RegimeConfig(mu=(cfg.regime.mu[0], cfg.regime.mu[0] - 1e-15),
                                                sigma=(cfg.regime.sigma[0],) * 2,
                                                expected_duration=cfg.regime.expected_duration, p0=cfg.regime.p0))
        ms = simulate(same, "dev", 100)
        d["identical_regimes"] = float(np.max(np.abs(run_matched_oracle(ms, InfoMatchedOracle(same)).rollout.pi
                                                     - run_oracle(ms, FullInfoOracle(same)).pi)))
        out[name] = d
        print(f"  dev checks {name} done", flush=True)
    return out


# ============================================================================ figures
LABEL = {"rolling_merton": "rolling Merton", "hmm_online": "HMM, online fit", "hmm_true": "HMM, true parameters",
         "fixed": "fixed mix", "oracle_matched": "information-matched oracle", "oracle_full": "full-information oracle"}


def fig_event_time(res: dict, B: int, path: Path) -> None:
    names = ["e1_drift", "e1_vol", "e1_crash", "e2a_regime", "e2b_regime"]
    fig, axes = plt.subplots(1, len(names), figsize=(16, 3.6), sharey=False)
    for ax, n in zip(axes, names):
        r = res[n]
        ev = r["event"]
        for a, nm in enumerate(r["names"]):
            st = STYLE[family_of(nm)]
            ax.plot(ev["offs"], ev["mean"][:, a], color=st["color"], lw=2, label=LABEL[family_of(nm)])
            ax.fill_between(ev["offs"], ev["mean"][:, a] - 1.96 * ev["se"][:, a],
                            ev["mean"][:, a] + 1.96 * ev["se"][:, a], color=st["color"], alpha=0.15, lw=0)
        ax.axvline(0, color=INK2, lw=1)
        ref = "matched oracle" if n.startswith("e2") else "full-info oracle"
        npath = int((r["tau_eval"] >= 0).sum())
        ax.set_title(f"{n}\nvs {ref}, n = {npath} paths", fontsize=10)
        ax.set_xlabel("steps since shock τ")
        ax.set_ylim(bottom=-0.03)                          # keep a zero-error line (hmm_true in E2) visible
    axes[0].set_ylabel("mean |π − π*|")
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Policy error around the shock (test seeds, 95% bands)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_survival(res: dict, path: Path) -> None:
    names = ["e1_drift", "e1_vol", "e1_crash", "e2a_regime", "e2b_regime"]
    fig, axes = plt.subplots(1, len(names), figsize=(16, 3.4), sharey=True)
    for ax, n in zip(axes, names):
        r = res[n]
        for a, nm in enumerate(r["names"]):
            t, c = r["lat_time"][:, a], r["lat_cens"][:, a]
            if not np.isfinite(t).any():
                continue
            et, s = kaplan_meier(t, c)
            x = np.concatenate([[0], np.repeat(et, 2)])
            y = np.concatenate([[1, 1], np.repeat(s, 2)[:-1]]) if et.size else np.array([1.0])
            if et.size == 0:
                x, y = np.array([0.0]), np.array([1.0])
            tmax = float(np.nanmax(t))
            if tmax > x[-1]:                                   # carry the curve out to the last censoring time
                x, y = np.append(x, tmax), np.append(y, y[-1])
            ax.plot(x, y, color=STYLE[family_of(nm)]["color"], lw=2, label=LABEL[family_of(nm)])
        ax.axhline(0.5, color=MUTED, lw=1, ls=":")
        ax.set_title(n)
        ax.set_xlabel("steps after τ")
    axes[0].set_ylabel("share not yet recovered")
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"Adaptation latency, Kaplan–Meier (ε = {MCFG.latency_epsilon}, k = {MCFG.latency_k})", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_sample_paths(r: dict, path: Path) -> None:
    sm = r["sample"]
    k = len(sm["paths"])
    fig, axes = plt.subplots(k, 1, figsize=(12, 3.3 * k), sharex=True, squeeze=False)
    T = sm["regime"].shape[1]
    t = np.arange(T)
    for i in range(k):
        ax = axes[i, 0]
        bear = sm["regime"][i] == 1
        edges = np.flatnonzero(np.diff(np.concatenate([[0], bear.astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(a, b, color=SHADE, lw=0, zorder=0)
        ax.step(t, sm["oracle_full"][i], where="post", **STYLE["oracle_full"], label=LABEL["oracle_full"])
        ax.plot(t, sm["oracle_matched"][i], **STYLE["oracle_matched"], label=LABEL["oracle_matched"])
        for nm, pi in sm["pi"].items():
            f = family_of(nm)
            if f == "hmm_true":
                ax.plot(t, pi[i], color=AQUA, lw=0, marker="o", markersize=2.2, markevery=6, label=LABEL[f])
            else:
                ax.plot(t, pi[i], color=STYLE[f]["color"], lw=1.4, label=LABEL[f])
        ax.set_ylim(-0.05, 1.6)
        ax.set_ylabel("allocation π")
        ax.set_title(f"e2b_regime, test path {sm['paths'][i]}  (shaded: hidden bear regime)", loc="left")
    axes[-1, 0].set_xlabel("step")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================================ report
KEY_DECISION = ["policy_error_steady", "max_post_dev", "cde_post", "latency_km_median", "latency_censoring_rate",
                "recovery_quality"]
KEY_UTILITY = ["regret_terminal", "regret_expected", "regret_expected_matched", "regret_post", "max_drawdown",
               "cvar_terminal"]
NICE = {"policy_error_steady": "steady-state error", "max_post_dev": "max post-shock dev.",
        "cde_post": "post-shock CDE", "latency_km_median": "latency (KM median)",
        "latency_censoring_rate": "never recovered", "recovery_quality": "recovery quality",
        "regret_terminal": "regret, paired", "regret_expected": "regret, exact (true θ)",
        "regret_expected_matched": "regret, exact (matched)", "regret_post": "post-shock regret",
        "max_drawdown": "max drawdown", "cvar_terminal": "CVaR95 terminal loss", "policy_error_mean": "mean error"}


def metric_table(summary: pd.DataFrame, names: list[str], metrics: list[str]) -> str:
    present = [m for m in metrics if m in set(summary.metric)]
    rows = []
    for nm in names:
        s = summary[summary.agent == nm].set_index("metric")
        row = [f"`{nm}`"]
        for mt in present:
            d = 0 if mt == "latency_km_median" else 3
            if mt == "latency_censoring_rate":
                row.append(f"{100 * s.estimate[mt]:.1f}%")
            else:
                row.append(fmt_ci(s.estimate[mt], s.lo[mt], s.hi[mt], d))
        rows.append(row)
    return table(["agent"] + [NICE[m] for m in present], rows)


def paired_diff(res, col, a, b):
    names = res["names"]
    x = res["paired"][col]
    d = x[:, names.index(a)] - x[:, names.index(b)]
    d = d[np.isfinite(d)]
    if d.size < 2:
        return np.nan, np.nan, np.nan, 0
    est, lo, hi = mean_ci(d, n_boot=MCFG.n_boot, seed=MCFG.boot_seed)
    return float(est), float(lo), float(hi), int(d.size)


def verdict(lo, hi, pos="rolling worse", neg="rolling better"):
    if not np.isfinite(lo):
        return "n/a"
    if lo > 0:
        return pos
    if hi < 0:
        return neg
    return "no clear difference"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    sel_doc = yaml.safe_load(SEL_PATH.read_text(encoding="utf-8"))
    if sel_doc["agents_config_hash"] != ACFG.hash:
        sys.exit("phase2_selection.yaml was made with a different agents.yaml")
    sel, B = sel_doc["selection"], int(sel_doc["burn_in"])
    FIGS.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    tests = "skipped" if args.skip_tests else run_tests()
    print("tests:", tests, flush=True)
    git = git_state()

    names = ACFG.scenarios
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            futs = {n: ex.submit(test_scenario, n, sel, B) for n in names}
            dev = dev_checks()
            res = {n: f.result() for n, f in futs.items()}
    else:
        dev = dev_checks()
        res = {n: test_scenario(n, sel, B) for n in names}

    fig_event_time(res, B, FIGS / "phase2_event_time.png")
    fig_survival(res, FIGS / "phase2_latency_km.png")
    fig_sample_paths(res["e2b_regime"], FIGS / "phase2_e2b_paths.png")

    # ------------------------------------------------------------------ tuning table
    tun_dir = ROOT / "runs" / sel_doc["tuning_run"]
    tun_rows = []
    if not (tun_dir / "scores.parquet").exists():
        print(f"note: {tun_dir.name}/scores.parquet not found; tuning table left out", flush=True)
        tun_rows.append(["(tuning run not on this machine)", "", "", "", ""])
        piv = pd.DataFrame(columns=["family", "value", "train", "val"])
    else:
        scores = pd.read_parquet(tun_dir / "scores.parquet")
        piv = scores.pivot_table(index=["family", "value"], columns="split", values="score").reset_index()
    for _, r in piv.iterrows():
        v = r.value if r.family == "fixed_mix" else int(r.value)
        chosen = "**selected**" if float(sel[r.family]) == float(r.value) else ""
        best_val = "best on val" if float(sel_doc["best_on_val"][r.family]) == float(r.value) else ""
        tun_rows.append([r.family, v, f"{r.train:+.5f}", f"{r.val:+.5f}", " ".join(x for x in (chosen, best_val) if x)])

    # ------------------------------------------------------------------ checkpoint table
    chk_rows, chk_ok = [], True
    for n in ("e2a_regime", "e2b_regime"):
        c = res[n]["check"]
        ok = c["max_dpi"] < 1e-8 and c["max_dlogw"] < 1e-8
        chk_ok &= ok
        chk_rows.append([n, c["n_paths"], f"{c['n_cells']:,}", f"{c['max_dpi']:.2e}", f"{c['mean_dpi']:.2e}",
                         f"{c['max_dlogw']:.2e}", mark(ok)])

    dev_rows, dev_ok = [], True
    dev_ok &= dev["solver_vs_brent"] < 1e-10 and dev["solver_vs_grid"] < 1e-15
    for n in ("e2a_regime", "e2b_regime"):
        d = dev[n]
        z = d["regret_agree"]["z"]
        items = [
            ("filter vs brute force over all 2^10 regime paths (max abs)", f"{d['brute_force']:.1e}", d["brute_force"] < 1e-13),
            ("identical regimes: matched oracle − full oracle (max abs π)", f"{d['identical_regimes']:.1e}", d["identical_regimes"] < 1e-10),
            ("full oracle − any policy, exact E log W_T, worst path", f"{d['min_full_minus_policy']:+.2e}", d["min_full_minus_policy"] >= -1e-14),
            ("matched step regret of fixed mixes / rolling, worst cell", f"{d['min_mixture_step_regret']:+.2e}", d["min_mixture_step_regret"] >= -1e-15),
            ("belief calibration z (4 test functions)", ", ".join(f"{x:+.2f}" for x in d["calibration_z"]), max(abs(x) for x in d["calibration_z"]) < 4),
            ("mixture regret vs paired regret, rolling_merton_42: z", f"{z:+.2f} (variance ratio {d['regret_agree']['var_ratio']:.0f}×)", abs(z) < 4),
            ("true-parameter agent vs matched oracle, 2000 dev paths (max |Δπ|)", f"{d['dev_agent_max_dpi']:.1e}", d["dev_agent_max_dpi"] < 1e-8),
        ]
        for lab, val, ok in items:
            dev_ok &= bool(ok)
            dev_rows.append([n, lab, val, mark(ok)])
    voi_rows = []
    for n in ("e2a_regime", "e2b_regime"):
        d = dev[n]
        voi_rows.append([n, fmt_ci(*[float(x) for x in d["voi_exact"]], 4), fmt_ci(*[float(x) for x in d["voi_mc"]], 4),
                         f"{d['switch_freq'][0]:.5f} / {d['switch_freq'][1]:.5f}", f"{d['no_switch_share']:.3f}",
                         f"{d['bear_share']:.3f}"])

    # ------------------------------------------------------------------ H1 table
    h1_rows = []
    for n in SHOCK_SCENARIOS:
        r = res[n]
        rm = next(x for x in r["names"] if x.startswith("rolling"))
        # hmm_true equals the E2 reference to ~1e-13 (section 1), so a comparison with it only
        # restates the rolling agent's own error (in the scenario tables); compare filter agents that learn
        others = [x for x in r["names"] if x.startswith("hmm_online")]
        for o in others:
            for col in ("cde_post", "error_jump"):
                est, lo, hi, k = paired_diff(r, col, rm, o)
                h1_rows.append([n, f"`{rm}` − `{o}`", NICE.get(col, "error jump at τ"),
                                fmt_ci(est, lo, hi, 3), k, verdict(lo, hi)])
    tally = {}
    for row in h1_rows:
        tally.setdefault(row[2], {}).setdefault(row[5], 0)
        tally[row[2]][row[5]] += 1
    tally_txt = "; ".join(f"{m}: " + ", ".join(f"{k} in {v}" for k, v in sorted(d.items())) for m, d in tally.items())
    sfa, sfb = res["e2a_regime"]["summary_full"], res["e2b_regime"]["summary_full"]
    val = lambda sf, a, mt: float(sf[(sf.agent == a) & (sf.metric == mt)].estimate.iloc[0])
    learn = [x for x in res["e2a_regime"]["names"] if x.startswith(("rolling", "hmm_online"))]
    qa, qb = res["e2a_regime"]["q_quantiles"], res["e2b_regime"]["q_quantiles"]
    learn_txt = ", ".join(f"{a} {val(sfa, a, 'regret_expected'):.4f}" for a in learn)
    voi_share = val(sfa, "oracle_matched", "regret_expected") / np.mean([val(sfa, a, "regret_expected") for a in learn])
    e2_txt = (
        f"In E2a the regimes differ only in drift (8% vs 0% at σ = 20%). On the test paths the matched oracle's "
        f"P(bear) has median {qa[0]:.2f} and never exceeds {qa[3]:.2f}, so it barely reacts to a switch and "
        f"behaves almost like a fixed mix: its mean distance from the full-information oracle is "
        f"{val(sfa, 'oracle_matched', 'policy_error_mean'):.3f}, and its exact regret against it "
        f"({val(sfa, 'oracle_matched', 'regret_expected'):.4f}) is {voi_share:.0%} of what the learning agents lose "
        f"against the same oracle ({learn_txt}). "
        f"In E2b the volatility difference shows up in daily returns: P(bear) reaches {qb[3]:.2f}, and the matched "
        f"oracle stays close to the full-information one (mean distance "
        f"{val(sfb, 'oracle_matched', 'policy_error_mean'):.3f}, exact regret {val(sfb, 'oracle_matched', 'regret_expected'):.4f}).")

    # ------------------------------------------------------------------ assemble
    scen_md = []
    for n in names:
        r = res[n]
        meta = r["meta"]
        head = f"### {n}\n\nReference: `{meta['reference']}`. "
        if n != "e0_base":
            head += (f"Paths with a shock: {meta['n_shock_paths']}; with τ ≥ B = {B} (used for post-shock metrics): "
                     f"{meta['n_shock_paths_after_burn_in']}. ")
        head += f"Evaluation `evals/{r['eval_dir']}`."
        body = [head, "", "Decision quality (mean over paths, 95% paired-bootstrap CI):", "",
                metric_table(r["summary"], r["names"], KEY_DECISION if n != "e0_base" else ["policy_error_steady", "policy_error_mean"]),
                "", "Utility and risk:", "", metric_table(r["summary"], r["names"], KEY_UTILITY), ""]
        if "summary_full" in r:
            sf = r["summary_full"]
            rows = []
            for nm in ["oracle_matched"] + r["names"]:
                s = sf[sf.agent == nm].set_index("metric")
                rows.append([f"`{nm}`", fmt_ci(s.estimate["regret_expected"], s.lo["regret_expected"], s.hi["regret_expected"], 4),
                             fmt_ci(s.estimate["regret_terminal"], s.lo["regret_terminal"], s.hi["regret_terminal"], 4),
                             fmt_ci(s.estimate["policy_error_mean"], s.lo["policy_error_mean"], s.hi["policy_error_mean"], 3)])
            body += ["Against the full-information oracle (the `oracle_matched` row is the value of knowing the regime):",
                     "", table(["policy", "regret, exact (true θ)", "regret, paired", "mean error vs full oracle"], rows), ""]
            qq = r["q_quantiles"]
            body += [f"Beliefs behind the matched oracle, P(bear): median {qq[0]:.3f}, 90% {qq[1]:.3f}, "
                     f"99% {qq[2]:.3f}, max {qq[3]:.3f}.", ""]
        scen_md.append("\n".join(body))

    checkpoint_ok = chk_ok and dev_ok
    sel_txt = ", ".join(f"{f} = {v}" for f, v in sel.items())
    md = f"""# Phase 2 validation: agents, hidden regimes, information-matched oracle

Generated by `scripts/validate_phase2.py` on {date.today().isoformat()}. Git commit `{(git['commit'] or 'none')[:10]}`{' (dirty)' if git['dirty'] else ''}.
Agents config `{ACFG.name}` (hash `{ACFG.short_hash}`), metrics config `{MCFG.name}` (hash `{MCFG.short_hash}`).
Correctness checks use the dev split. Agent results use the test split ({ACFG.n_test} paths per scenario),
evaluated once with the selection fixed on train seeds: {sel_txt}; common burn-in B = {B} (D-025).
Decisions: DECISIONS.md D-017 to D-030.

**Test suite:** `{tests}`.
**Checkpoint (true-parameter HMM agent ≈ information-matched oracle):** {"passes" if chk_ok else "**FAILS**"}.
**All Phase 2 correctness checks:** {"pass" if checkpoint_ok else "**some fail**"}.

## 1. Checkpoint: true-parameter filter agent vs information-matched oracle, every test path

`hmm_true` filters online in probability space through MarketView; `oracle_matched` filters offline in
log space over the whole price path. They share only the emission formula and the mixture objective.
Required: max |Δπ| and max |Δ log W| below 1e-8 on every cell of every test path.

{table(["scenario", "paths", "decisions", "max abs Δπ", "mean abs Δπ", "max abs Δ log W", ""], chk_rows)}

## 2. Oracle and filter correctness (dev split, 2000 paths)

Mixture solver vs scalar Brent solver of the full-information oracle (90 parameter pairs): max abs
difference {dev['solver_vs_brent']:.1e}. Mixture solver vs a 3001-point grid (42 belief/parameter cases): worst
shortfall in expected log growth {dev['solver_vs_grid']:.1e}. Both {mark(dev['solver_vs_brent'] < 1e-10 and dev['solver_vs_grid'] < 1e-15)}.

{table(["scenario", "check", "value", ""], dev_rows)}

Value of information (expected terminal log wealth, full-information minus information-matched oracle),
and the regime simulator against theory (switch probabilities 1/252 = 0.00397 and 1/63 = 0.01587;
no-switch share (1 − 1/252)^503 = 0.135):

{table(["scenario", "value of information, exact", "value of information, paired MC", "switch freq. bull / bear", "no-switch share", "bear share"], voi_rows)}

{e2_txt}

## 3. Tuning (train seeds select, val seeds check)

Score: mean terminal log wealth, {ACFG.n_train} train / {ACFG.n_val} val paths per scenario, averaged over the
{len(ACFG.scenarios)} scenarios with equal weight (D-026). Run `runs/{sel_doc['tuning_run']}`.

{table(["family", "value", "train score", "val score", ""], tun_rows)}

Val agrees with the train selection: {", ".join(f"{f} {'yes' if v else 'no'}" for f, v in sel_doc['val_agrees'].items())}.
The selection is kept either way (pre-registered).

## 4. H1: do rolling-window agents lag after shocks?

Paired differences over paths (rolling Merton minus the online-fit HMM), against the scenario's reference.
"Post-shock CDE" is Σ|π − π*| over [τ, τ+126). "Error jump at τ" is the mean error over [τ, τ+21)
minus the mean over [τ−21, τ). Positive = the rolling agent is worse. Paths with τ < B are excluded (D-025).
The true-parameter agent is left out here: it equals the E2 reference (section 1), so its comparison would
only restate the rolling agent's own error, which the scenario tables already give.

{table(["scenario", "comparison", "metric", "mean difference [95% CI]", "paths", "reading"], h1_rows)}

Tally over the {len(SHOCK_SCENARIOS)} shock scenarios. {tally_txt}.

![Policy error around the shock](figures/phase2_event_time.png)

![Adaptation latency](figures/phase2_latency_km.png)

## 5. Results by scenario (test split)

Regret in `e1_jump` and `e1_crash` is measured against the best non-anticipating policy and can be
negative (D-004, D-028); read those scenarios through the post-shock metrics. A latency of ∞ means more
than half the paths never came within ε = {MCFG.latency_epsilon} of the reference for k = {MCFG.latency_k}
steps; those paths are kept as censored, never dropped.

{chr(10).join(scen_md)}

![Allocations on two E2b test paths](figures/phase2_e2b_paths.png)

## 6. Caveats

This is a synthetic benchmark; nothing here is evidence of live-market profit. Rankings are relative to
this agent set. The selected rolling and HMM settings come from one equal-budget grid each, with one score
pooled over all scenarios, so a setting tuned per scenario could do better in that scenario. The regime
switches are a memoryless Markov chain, so no price-based signal can anticipate a switch, only detect it
(relevant to H3 in Phase 3).

Run time: {time.time() - t_start:.0f} s.
"""
    (DOCS / "3_agents_hidden_regimes_H1.md").write_text(md, encoding="utf-8")
    print(f"wrote docs/3_agents_hidden_regimes_H1.md; checkpoint {'passes' if chk_ok else 'FAILS'}; "
          f"all checks {'pass' if checkpoint_ok else 'FAIL'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
