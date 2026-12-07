"""Regenerate docs/VALIDATION_PHASE1.md and its figures for the Phase 1 checkpoint:
"metrics match known answers".

    python scripts/validate_phase1.py

Uses the dev split only. Deterministic given the configs.
"""

from __future__ import annotations

import dataclasses
import math
import subprocess
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench.config import load_config
from bench.env import simulate
from bench.io import git_state
from bench.metrics import (
    adaptation_latency, auroc, cumulative_decision_error, cvar, expected_step_regret, km_median, max_drawdown,
    max_post_shock_deviation, recovery_quality, terminal_regret,
)
from bench.metrics._shape import window_mask
from bench.metrics.config import load_metrics_config
from bench.metrics.evaluate import evaluate
from bench.metrics.probes import TrendProbe
from bench.oracle import FullInfoOracle, MertonReference
from bench.portfolio import FixedMix, run_agent, run_oracle

ROOT = Path(__file__).resolve().parents[1]
DOCS, FIGS = ROOT / "docs", ROOT / "docs" / "figures"
SPLIT, N = "dev", 2000
MCFG = load_metrics_config(ROOT / "configs" / "metrics.yaml")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})


def cfg(name):
    return load_config(ROOT / "configs" / f"{name}.yaml")


def run_tests() -> str:
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                         capture_output=True, text=True)
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr.strip()[-300:]


def table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def mark(ok: bool) -> str:
    return "✓" if ok else "**✗**"


# ---------------------------------------------------------------------------- 1. synthetic decay
def decay(amp, theta, tau, T=504):
    t = np.arange(T, dtype=float)
    return np.where(t < tau, 0.0, amp * np.exp(-(t - tau) / theta))


def synthetic_decay():
    amp, tau, T = 1.25, 252, 504
    eps, k, H = MCFG.latency_epsilon, MCFG.latency_k, MCFG.post_shock_horizon
    (e0, e1), (l0, l1) = MCFG.recovery_early, MCFG.recovery_late
    rows, all_ok = [], True
    for theta in (2.0, 5.0, 10.0, 21.0, 40.0, 80.0, 120.0):
        e = decay(amp, theta, tau)[None, :]
        q = math.exp(-1 / theta)
        lat_x = math.ceil(theta * math.log(amp / eps))
        lat_x_cens = tau + lat_x + k > T
        lat_show = f"censored at {T - k - tau}" if lat_x_cens else str(lat_x)
        if lat_x_cens:
            lat_x = T - k - tau            # censoring time: L is known only to exceed it
        wmean = lambda a, b: amp * q**a * (1 - q ** (b - a)) / ((b - a) * (1 - q))
        rq_x = 1 - wmean(l0, l1) / wmean(e0, e1)
        cde_x = amp * (1 - q**H) / (1 - q)
        lat = adaptation_latency(e, np.array([tau]), eps, k)
        rq = recovery_quality(e, np.array([tau]), MCFG.recovery_early, MCFG.recovery_late).rq[0, 0]
        cde = cumulative_decision_error(e, window_mask(np.array([tau]), T, 0, H))[0, 0]
        mpd = max_post_shock_deviation(e, np.array([tau]), H)[0, 0]
        ok = (lat.time[0, 0] == lat_x and lat.censored[0, 0] == lat_x_cens and abs(rq - rq_x) < 1e-12
              and abs(cde - cde_x) < 1e-10 and abs(mpd - amp) < 1e-15)
        all_ok &= ok
        got_show = f"censored at {lat.time[0, 0]:.0f}" if lat.censored[0, 0] else f"{lat.time[0, 0]:.0f}"
        rows.append([theta, f"{got_show} / {lat_show}", f"{rq:.6f} / {rq_x:.6f}", f"{cde:.4f} / {cde_x:.4f}",
                     f"{mpd:.2f} / {amp:.2f}", mark(ok)])
    return table(["θ (steps)", "latency: got / exact", "recovery quality: got / exact", "CDE post: got / exact",
                  "max dev: got / exact", ""], rows), all_ok


# ---------------------------------------------------------------------------- 2. hand examples
def hand_examples():
    rows = []
    L20, L30 = np.arange(1, 21.0), np.arange(1, 31.0)
    w = np.log(np.array([[1, 1.2, 0.9, 1.1, 0.6, 0.8]]))
    t_km = np.array([1, 2, 3, 4, 5.0])
    c_km = np.array([False, True, False, False, True])
    err_rq = np.zeros((1, 10))
    err_rq[0, 2:4], err_rq[0, 6:8] = [0.4, 0.2], [0.1, 0.1]
    lo, la = np.log([[1.0, 1.1, 1.2, 1.3]]), np.log([[[1.0, 1.05, 1.0, 1.1]]]).transpose(0, 2, 1)
    cases = [
        ("CVaR95, losses 1..20", "worst 1 path", 20.0, cvar(L20, 0.95).value[0]),
        ("CVaR90, losses 1..20", "(20 + 19) / 2", 19.5, cvar(L20, 0.90).value[0]),
        ("CVaR95, losses 1..30", "(30 + 0.5·29) / 1.5", (30 + 14.5) / 1.5, cvar(L30, 0.95).value[0]),
        ("Max drawdown, W = 1, 1.2, 0.9, 1.1, 0.6, 0.8", "1 − 0.6/1.2", 0.5, max_drawdown(w)[0, 0]),
        ("KM median, times 1, 2+, 3, 4, 5+", "S drops to 0.267 at t = 4", 4.0, km_median(t_km, c_km)),
        ("Recovery, early 0.4, 0.2 / late 0.1, 0.1", "1 − 0.1/0.3", 2 / 3,
         recovery_quality(err_rq, np.array([2]), (0, 2), (4, 6)).rq[0, 0]),
        ("Terminal regret, W_T 1.3 vs 1.1", "log(1.3/1.1)", math.log(1.3 / 1.1), terminal_regret(lo, la)[0, 0]),
        ("AUROC, perfectly ranked signal", "1", 1.0, auroc(np.array([.1, .2, .3, .8, .9]), np.array([0, 0, 0, 1, 1]))),
        ("AUROC, constant signal", "0.5 (all ties)", 0.5, auroc(np.full(5, .4), np.array([0, 0, 0, 1, 1]))),
    ]
    all_ok = True
    for name, how, exp, got in cases:
        ok = abs(got - exp) < 1e-12
        all_ok &= ok
        rows.append([name, how, f"{exp:.6f}", f"{got:.6f}", mark(ok)])
    return table(["example", "by hand", "expected", "computed", ""], rows), all_ok


# ---------------------------------------------------------------------------- 3. regret estimators
FIXED = (0.0, 0.5, 1.0, 1.5)


def regret_agreement():
    rows, panels, all_ok = [], {}, True
    labels = [f"fixed {p:g}" for p in FIXED] + ["trend probe"]
    for name in ["e0_base", "e1_drift", "e1_vol", "e1_jump"]:
        c = cfg(name)
        m = simulate(c, SPLIT, N)
        o = run_oracle(m, FullInfoOracle(c))
        ros = [run_agent(m, FixedMix(p)) for p in FIXED] + [run_agent(m, TrendProbe())]
        s = m.schedule
        pi = np.stack([f.pi for f in ros], 2)
        mc = terminal_regret(o.log_wealth, np.stack([f.log_wealth for f in ros], 2))
        ex = expected_step_regret(pi, o.pi, s.mu, s.sigma, s.log_jump, c.market.r, c.market.dt).sum(1)
        panels[name] = (mc, ex)
        for j, lab in enumerate(labels):
            d = mc[:, j] - ex[:, j]
            z = d.mean() / (d.std(ddof=1) / math.sqrt(N))
            se_mc, se_ex = mc[:, j].std(ddof=1) / math.sqrt(N), ex[:, j].std(ddof=1) / math.sqrt(N)
            ok = abs(z) < 4
            all_ok &= ok
            ratio = f"{(se_mc / se_ex) ** 2:,.0f}x" if j == len(FIXED) else "deterministic policy"
            rows.append([name, lab, f"{mc[:, j].mean():+.5f} ± {1.96 * se_mc:.5f}",
                         f"{ex[:, j].mean():+.5f} ± {1.96 * se_ex:.5f}", f"{z:+.2f}", ratio, mark(ok)])
    return table(["config", "policy", "paired MC regret (95% CI)", "expected regret (95% CI)", "z (MC − exact)",
                  "variance ratio MC / exact", ""], rows), panels, labels, all_ok


# ---------------------------------------------------------------------------- 4. full evaluation
SHOW = [("policy_error_mean", 4), ("cde_post", 2), ("max_post_dev", 3), ("regret_terminal", 4),
        ("regret_expected", 4), ("regret_post_expected", 4), ("latency_km_median", 0),
        ("latency_censoring_rate", 3), ("recovery_quality", 3), ("max_drawdown", 3), ("cvar_crash", 4),
        ("cvar_terminal", 4), ("turnover", 4)]


def scenario(name):
    c = cfg(name)
    m = simulate(c, SPLIT, N)
    o = run_oracle(m, FullInfoOracle(c))
    copy = dataclasses.replace(run_oracle(m, FullInfoOracle(c)), name="oracle_copy")
    ros = [copy, run_oracle(m, MertonReference(c))] + [run_agent(m, FixedMix(p)) for p in (0.0, 0.5, 1.25)]
    ev = evaluate(m, o, ros, MCFG)
    s = ev.summary.set_index(["metric", "agent"])
    rows = []
    for metric, d in SHOW:
        if (metric, ev.agents[0]) not in s.index:
            continue
        cells = []
        for a in ev.agents:
            r = s.loc[(metric, a)]
            if not np.isfinite(r.estimate):
                cells.append("n/a" if not np.isinf(r.estimate) else "∞")
            elif r.lo == r.hi:
                cells.append(f"{r.estimate:.{d}f}")
            else:
                f = lambda x: "∞" if np.isinf(x) else f"{x:.{d}f}"
                cells.append(f"{r.estimate:.{d}f} [{f(r.lo)}, {f(r.hi)}]")
        rows.append([metric] + cells)
    notes = ev.summary[(ev.summary.note != "") & (ev.summary.metric != "latency_km_median")]
    note_lines = sorted({f"- `{r.agent}` {r.metric}: {r.note}" for r in notes.itertuples()})
    return table(["metric"] + ev.agents, rows), note_lines, ev


# ---------------------------------------------------------------------------- figures
def fig_decay():
    amp, theta, tau, T = 1.25, 21.0, 252, 504
    eps, k = MCFG.latency_epsilon, MCFG.latency_k
    e = decay(amp, theta, tau)
    lat = int(adaptation_latency(e[None, :], np.array([tau]), eps, k).time[0, 0])
    t = np.arange(T)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for (a, b), lab in ((MCFG.recovery_early, "early window"), (MCFG.recovery_late, "late window")):
        ax.axvspan(tau + a, tau + b, color=GRID, alpha=0.7, lw=0)
        ax.text(tau + (a + b) / 2, amp * 1.04, lab, ha="center", color=INK2, fontsize=9)
    ax.axhline(eps, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(416, eps + 0.03, f"ε = {eps}", ha="right", color=INK2, fontsize=9)
    ax.plot(t, e, color=BLUE, label="policy error |π − π*|")
    ax.axvline(tau, color=INK2, linewidth=1)
    ax.text(tau - 3, amp * 0.6, "shock τ", ha="right", color=INK2, fontsize=9)
    ax.annotate(f"latency = {lat} steps\n(exact: ⌈θ ln(A/ε)⌉ = {math.ceil(theta * math.log(amp / eps))})",
                (tau + lat, eps), xytext=(25, 45), textcoords="offset points", color=INK, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.plot([tau + lat], [e[tau + lat]], "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set(xlim=(200, 420), ylim=(-0.05, amp * 1.12), xlabel="step (days)", ylabel="policy error",
           title=f"Synthetic check: exponential decay with θ = {theta:g} steps")
    fig.tight_layout()
    fig.savefig(FIGS / "phase1_decay.png", dpi=160)
    plt.close(fig)


def fig_regret(panels, labels):
    names = list(panels)
    fig, axes = plt.subplots(1, len(names), figsize=(13, 3.4))
    x = np.arange(len(labels))
    for ax, n in zip(axes, names):
        mc, ex = panels[n]
        for arr, col, off, lab in ((mc, ORANGE, -0.12, "paired Monte Carlo"), (ex, BLUE, 0.12, "exact expected")):
            mean, h = arr.mean(0), 1.96 * arr.std(0, ddof=1) / math.sqrt(arr.shape[0])
            ax.errorbar(x + off, mean, yerr=h, fmt="o", color=col, markersize=6, capsize=0, elinewidth=2,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, label=lab)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(x, [l.replace("fixed ", "π=").replace("trend probe", "probe") for l in labels], fontsize=8)
        ax.set(title=n)
    axes[0].set_ylabel("terminal log-utility regret")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Two regret estimators agree; the exact one has far tighter intervals (95% CI, 2000 paths)",
                 color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "phase1_regret.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------- main
def main():
    g = git_state()
    FIGS.mkdir(parents=True, exist_ok=True)
    tests = run_tests()
    dec_tbl, dec_ok = synthetic_decay()
    hand_tbl, hand_ok = hand_examples()
    reg_tbl, panels, reg_labels, reg_ok = regret_agreement()
    scen = {n: scenario(n) for n in ("e1_drift", "e1_vol", "e1_jump")}
    fig_decay()
    fig_regret(panels, reg_labels)

    def scen_block(n):
        tbl, notes, _ = scen[n]
        return f"### {n}\n\n{tbl}\n\n" + ("\n".join(notes) + "\n" if notes else "")

    verdict = "all known-answer checks pass" if dec_ok and hand_ok and reg_ok else "**SOME CHECKS FAILED**"
    md = f"""# Phase 1 validation: metrics match known answers

Generated by `scripts/validate_phase1.py` on {date.today().isoformat()}. Git commit `{(g['commit'] or 'none')[:10]}`{' (uncommitted changes)' if g['dirty'] else ''}.
Split `{SPLIT}`, {N} paths. Metrics config `{MCFG.name}` (hash `{MCFG.short_hash}`): ε = {MCFG.latency_epsilon},
k = {MCFG.latency_k}, post-shock horizon H = {MCFG.post_shock_horizon}, recovery windows early
{list(MCFG.recovery_early)} / late {list(MCFG.recovery_late)}, CVaR α = {MCFG.cvar_alpha}, crash window
{list(MCFG.crash_window)}, bootstrap {MCFG.n_boot} replicates. Definitions: DECISIONS.md D-009 to D-016.

**Test suite:** `{tests}`. **Checkpoint:** {verdict}.

## 1. Synthetic error curves with known answers

Policy error e_t = 1.25·exp(−(t − τ)/θ) from τ = 252, zero before. Closed forms:
latency ⌈θ ln(A/ε)⌉ (monotone curve, so k does not matter while the run fits),
recovery quality 1 − mean(late)/mean(early) from geometric sums, post-shock CDE
A(1 − q^H)/(1 − q) with q = e^(−1/θ), max deviation A. θ = 120 would need 304 steps, more
than the 252 left after τ, so it must come back censored at T − k − τ = 242, not dropped.

{dec_tbl}

![Exponential decay check](figures/phase1_decay.png)

## 2. Small examples calculated by hand

{hand_tbl}

## 3. Regret: paired Monte Carlo vs exact expectation

Both estimate E[log W_T(oracle) − log W_T(agent)] on the same paths. `z` tests that their
per-path difference has mean zero (|z| < 4 required). The exact estimator integrates out
return noise using the true parameters, so it is for evaluation only. For fixed mixes it
has no sampling noise at all (the policy is a fixed function of the shock schedule), so
those rows are a weak check. The trend probe (`bench/metrics/probes.py`, a test policy
that reacts to the last 20 days of prices, not a baseline) is the real test: its
allocation is random and depends on past returns, and the two estimators still agree,
with the exact one 12× to 3,000× less noisy. In `e1_jump`,
regret is negative for low π: holding less stock through the unannounced −10% jump
beats the non-anticipating oracle (D-004).

{reg_tbl}

![Regret estimators](figures/phase1_regret.png)

## 4. Every metric on the Phase 0 scenarios

Point estimate and paired bootstrap 95% CI over paths. Reference rows: `oracle_copy` is
a second run of the oracle and must score exactly 0 on every decision metric;
`merton_ref` differs from the oracle by the O(dt) gap only; fixed mixes have known
answers, e.g. in `e1_drift` fixed 0.5 keeps error 0.5 after the crash, so max deviation
0.5, CDE 0.5 × 126 = 63, recovery quality 0, censoring rate 1, KM median ∞.
Entries without brackets have a zero-width interval. `n/a` = not defined for that agent
(see notes).

{scen_block("e1_drift")}
{scen_block("e1_vol")}
{scen_block("e1_jump")}
## 5. Edge cases (all covered by `tests/test_metrics_boundary.py`)

| case | behaviour |
|---|---|
| zero error | policy error, CDE, max deviation, regret are exactly 0; latency 0; recovery quality NaN with status `no_initial_error` (no 0/0), late-window error still reported |
| missing decision (NaN) | elementwise error NaN; CDE / drawdown over a window containing it NaN; mean error skips it and reports the count; a NaN never counts as "within ε", so it breaks a latency run |
| no recovery in the horizon | latency right-censored at T − k − τ, kept in the data, reported through censoring rate and Kaplan–Meier median (∞ when over half are censored) |
| no shock / window past T | post-shock metrics NaN with status `no_shock` or `window_incomplete`; latency not applicable when τ + k > T |
| zero variance | disagreement exactly 0 when all agents agree; NaN with fewer than two valid agents; bootstrap CI of a constant collapses to the constant |
| unstable tail | CVaR still computed with the exact fractional estimator, flagged `unstable` when n(1 − α) < {MCFG.min_tail_obs} |
| one class only | AUROC NaN |
"""
    out = DOCS / "VALIDATION_PHASE1.md"
    out.write_text(md, encoding="utf-8")
    # Only the path is printed: the report holds symbols such as π that a Windows console (cp1252) cannot show.
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
