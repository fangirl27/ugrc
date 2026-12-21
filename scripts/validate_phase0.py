"""Regenerate docs/1_simulator_and_oracle.md and its figures for the Phase 0 checkpoint.

    python scripts/validate_phase0.py

Uses the dev split only. Everything here is deterministic given the configs.
"""

from __future__ import annotations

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
from bench.oracle import (
    FullInfoOracle, continuous_growth, discrete_optimum, expected_log_growth, expected_terminal_log_wealth,
    merton_fraction,
)
from bench.portfolio import FixedMix, run_agent, run_oracle

ROOT = Path(__file__).resolve().parents[1]
DOCS, FIGS = ROOT / "docs", ROOT / "docs" / "figures"
SPLIT, N = "dev", 2000
E1 = ["e1_drift", "e1_vol", "e1_jump", "e1_drift_random"]
FIXED = np.round(np.linspace(0, 1.5, 31), 3)

# reference palette (dataviz skill, light mode): slot 1 blue, slot 2 orange, slot 3 aqua; ink + surface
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


# ---------------------------------------------------------------------------- sections
def oracle_vs_merton(base):
    r, dt = base.market.r, base.market.dt
    rows = []
    for mu, s in [(0.08, 0.20), (-0.10, 0.20), (0.08, 0.40), (0.06, 0.25), (0.20, 0.15)]:
        d = discrete_optimum(mu, s, r, dt, 0, 1.5)
        mf = float(merton_fraction(mu, s, r, 0, 1.5))
        d2 = discrete_optimum(mu, s, r, dt / 2, 0, 1.5)
        ratio = (d - mf) / (d2 - mf) if abs(d2 - mf) > 1e-12 else float("nan")
        rows.append([mu, s, f"{d:.6f}", f"{mf:.6f}", f"{d - mf:+.2e}",
                     "at bound" if np.isnan(ratio) else f"{ratio:.3f}"])
    return table(["mu", "sigma", "oracle pi* (discrete)", "Merton (clipped)", "gap", "gap(dt)/gap(dt/2)"], rows)


def growth_vs_theory(base):
    rows = []
    for mu, s, pi in [(0.08, 0.20, 1.25), (0.08, 0.20, 0.5), (0.08, 0.20, 1.5), (0.12, 0.30, 1.0),
                      (-0.05, 0.25, 0.8), (0.05, 0.10, 1.5)]:
        c = base.replace_market(mu=mu, sigma=s)
        g = run_agent(simulate(c, SPLIT, N), FixedMix(pi)).step_log_growth.ravel()
        dt = c.market.dt
        sim, se = g.mean() / dt, g.std(ddof=1) / np.sqrt(g.size) / dt
        exact = float(expected_log_growth(pi, mu, s, c.market.r, dt)) / dt
        cont = float(continuous_growth(pi, mu, s, c.market.r))
        rows.append([mu, s, pi, f"{sim:.5f} ± {1.96 * se:.5f}", f"{exact:.6f}", f"{cont:.6f}",
                     f"{exact - cont:+.1e}", f"{(sim - exact) / se:+.2f}"])
    return table(["mu", "sigma", "pi", "simulated (95% CI)", "exact discrete", "r+pi(mu-r)-pi^2 sigma^2/2",
                  "discretisation gap", "z vs exact"], rows)


def dominance():
    rows, panels = [], {}
    for name in ["e0_base"] + E1:
        c = cfg(name)
        m = simulate(c, SPLIT, N)
        o = run_oracle(m, FullInfoOracle(c))
        s = m.schedule
        e_or = expected_terminal_log_wealth(o.pi, s.mu, s.sigma, s.log_jump, c).mean()
        e_fx = np.array([expected_terminal_log_wealth(np.full_like(o.pi, p), s.mu, s.sigma, s.log_jump, c).mean()
                         for p in FIXED])
        best = int(np.argmax(e_fx))
        f = run_agent(m, FixedMix(FIXED[best]))
        d = o.terminal_utility - f.terminal_utility
        h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        verdict = "oracle ≥ all fixed" if e_or >= e_fx.max() - 1e-14 else "**fixed beats oracle** (see D-004)"
        rows.append([name, f"{e_or:.5f}", f"{FIXED[best]:.2f}", f"{e_fx[best]:.5f}", f"{e_or - e_fx[best]:+.5f}",
                     f"{d.mean():+.5f} ± {h:.5f}", verdict])
        # MC mean terminal log wealth of each fixed mix with CI, for the figure
        mc = np.array([run_agent(m, FixedMix(p)).terminal_utility for p in FIXED[::2]])
        panels[name] = dict(grid=FIXED[::2], mean=mc.mean(1), ci=1.96 * mc.std(1, ddof=1) / np.sqrt(N),
                            oracle=o.terminal_utility.mean(),
                            oracle_ci=1.96 * o.terminal_utility.std(ddof=1) / np.sqrt(N), exact=e_or)
    tbl = table(["config", "E[log W_T] oracle", "best fixed pi", "E[log W_T] best fixed", "exact gap",
                 "paired MC gap (95% CI)", "result"], rows)
    return tbl, panels


def shock_moments():
    rows = []
    for name in ["e1_drift", "e1_vol"]:
        c = cfg(name)
        m, dt, tau = simulate(c, SPLIT, N), c.market.dt, c.shocks[0].tau
        for seg, sl in [("pre", slice(0, tau)), ("post", slice(tau, None))]:
            mu, sg = m.schedule.mu[0, sl][0], m.schedule.sigma[0, sl][0]
            x = m.log_ret[:, sl].ravel()
            mu_hat = x.mean() / dt + 0.5 * x.var() / dt
            rows.append([name, seg, mu, f"{mu_hat:.4f} ± {1.96 * x.std() / np.sqrt(x.size) / dt:.4f}", sg,
                         f"{np.sqrt(x.var() / dt):.5f}"])
    c = cfg("e1_jump")
    m = simulate(c, SPLIT, N)
    s, dt, tau = m.schedule, c.market.dt, c.shocks[0].tau
    j = (m.log_ret - ((s.mu - 0.5 * s.sigma**2) * dt + s.sigma * np.sqrt(dt) * m.z))[:, tau]
    jump_row = f"Jump at step {tau}: recovered log-jump {j.mean():.12f} (max abs error {np.abs(j - np.log(0.9)).max():.1e}); configured log(0.9) = {np.log(0.9):.12f}."
    return table(["config", "segment", "true mu", "estimated mu (95% CI)", "true sigma", "estimated sigma"], rows), jump_row


# ---------------------------------------------------------------------------- figures
def fig_growth_curve(base):
    r, dt, mu, s = base.market.r, base.market.dt, base.market.mu, base.market.sigma
    grid = np.linspace(0, 1.5, 301)
    g = expected_log_growth(grid, mu, s, r, dt) / dt
    pi_star = discrete_optimum(mu, s, r, dt, 0, 1.5)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(grid, g, color=BLUE, label="exact discrete (daily rebalancing)")
    ax.plot(grid, continuous_growth(grid, mu, s, r), color=ORANGE, linestyle=(0, (4, 3)), linewidth=1.5,
            label="continuous formula")
    ax.plot([pi_star], [expected_log_growth(pi_star, mu, s, r, dt) / dt], "o", color=BLUE, markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.annotate(f"oracle π* = {pi_star:.5f}\nMerton = {(mu - r) / s**2:.5f}", (pi_star, g.max()),
                xytext=(-60, -95), textcoords="offset points", color=INK2, fontsize=9)
    ax.set(xlabel="allocation to risky asset, π", ylabel="expected log growth per year",
           title="E0: oracle sits at the top of the growth curve")
    ax.legend(loc="lower center")
    fig.tight_layout()
    fig.savefig(FIGS / "e0_growth_curve.png", dpi=160)
    plt.close(fig)


def fig_dominance(panels):
    names = ["e0_base"] + E1
    fig, axes = plt.subplots(1, len(names), figsize=(14, 3.4), sharey=False)
    for ax, n in zip(axes, names):
        p = panels[n]
        ax.errorbar(p["grid"], p["mean"], yerr=p["ci"], fmt="o-", color=ORANGE, markersize=4, linewidth=1.5,
                    capsize=0, label="fixed mix (MC, 95% CI)")
        ax.axhspan(p["oracle"] - p["oracle_ci"], p["oracle"] + p["oracle_ci"], color=BLUE, alpha=0.15, lw=0)
        ax.axhline(p["oracle"], color=BLUE, label="oracle (MC)")
        ax.set_title(n)
        ax.set_xlabel("fixed π")
    axes[0].set_ylabel("mean terminal log wealth")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Oracle vs every fixed allocation on identical paths (dev split, 2000 paths)", color=INK,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "dominance.png", dpi=160)
    plt.close(fig)


def fig_paths():
    fig, axes = plt.subplots(2, len(E1), figsize=(14, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for j, n in enumerate(E1):
        c = cfg(n)
        m = simulate(c, SPLIT, 3)
        o = run_oracle(m, FullInfoOracle(c))
        t = np.arange(c.market.n_steps + 1)
        for i, col in enumerate([BLUE, ORANGE, AQUA]):
            axes[0, j].plot(t, m.prices[i], color=col, linewidth=1.2)
            axes[1, j].step(t[:-1], o.pi[i], where="post", color=col, linewidth=1.5)
            axes[0, j].axvline(m.schedule.tau[i, 0], color=col, linewidth=0.8, linestyle=":")
        axes[0, j].set_title(n)
        axes[1, j].set_ylim(-0.1, 1.6)
        axes[1, j].set_xlabel("step (days)")
    axes[0, 0].set_ylabel("price")
    axes[1, 0].set_ylabel("oracle π")
    fig.suptitle("Three sample paths per shock config; dotted line = realised τ (oracle lines overlap when τ is shared)", color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "sample_paths.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------- main
def main():
    g = git_state()  # record before this script writes anything
    FIGS.mkdir(parents=True, exist_ok=True)
    base = cfg("e0_base")
    tests = run_tests()
    dom_tbl, panels = dominance()
    mom_tbl, jump_line = shock_moments()
    fig_growth_curve(base)
    fig_dominance(panels)
    fig_paths()
    hashes = ", ".join(f"`{n}` {cfg(n).short_hash}" for n in ["e0_base"] + E1)

    md = f"""# Phase 0 validation

Generated by `scripts/validate_phase0.py` on {date.today().isoformat()}. Git commit `{(g['commit'] or 'none')[:10]}`{' (uncommitted changes)' if g['dirty'] else ''}.
Split `{SPLIT}`, {N} paths per config. Config hashes: {hashes}.

**Test suite:** `{tests}`

## 1. Oracle vs Merton

The oracle maximises the exact one-step expected log growth under daily rebalancing
(D-001). The continuous-time Merton fraction is within O(dt) of it: the gap halves
when dt halves.

{oracle_vs_merton(base)}

![E0 growth curve](figures/e0_growth_curve.png)

## 2. Simulated growth vs theory (E0, fixed π)

Annualised mean log growth per step. `z vs exact` is the Monte Carlo z-score of the
simulated mean against the exact discrete expectation; |z| < 4 is required by the tests.
The discretisation gap to the continuous formula is far below Monte Carlo resolution.
All rows reuse the same normal draws (common random numbers on the dev split), so their
z-scores move together; that is expected and is not six independent confirmations.

{growth_vs_theory(base)}

## 3. Oracle dominance over fixed allocations

`exact` uses summed one-step expectations (no sampling noise). `paired MC` is the mean
difference in realised terminal log wealth, oracle minus best fixed mix, on identical paths.

{dom_tbl}

![Dominance](figures/dominance.png)

**e1_jump:** the oracle is told the current μ and σ but not future jumps (D-004), so
its policy is identical to E0 and a lower fixed allocation can do better in
expectation by holding less stock through the −10% jump. Dominance holds on every
step except the jump step (tested in `test_jump_shock_breaks_dominance_as_expected`).
Regret in jump scenarios must therefore be read as distance from the best
non-anticipating policy, not from the best policy with hindsight.

## 4. Shock behaviour

{mom_tbl}

{jump_line}

Shock-free configs reproduce E0 bit for bit, and shocked paths are identical to E0
up to τ because shock times come from a separate random stream.

![Sample paths](figures/sample_paths.png)

## 5. Reproducibility and information boundary

Covered by tests: same seed and config give bit-identical prices, shock times and
wealth; train/val/test/dev seed pools never collide; path i is the same whatever the
batch size; agents see only a read-only view of prices up to t, and nothing reachable
from that view (array bases included) holds a future price; changing anything after t
leaves every decision up to t unchanged, for agents and for the oracle; the oracle
holds its pre-shock allocation through τ−1 on every path.
"""
    out = DOCS / "1_simulator_and_oracle.md"
    out.write_text(md, encoding="utf-8")
    # Only the path is printed: the report holds symbols such as π that a Windows console (cp1252) cannot show.
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
