"""Figures for the QRD 2027 paper (paper/qrd2027.html). Reads saved results only, except Figure 2,
which simulates a few `dev` paths of e2b_regime with the project's own code.

    PYTHONPATH=src python paper/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# categorical slots 1-4 (validated earlier with the dataviz palette checker, light surface)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, SHADE = "#111111", "#4a4a4a", "#8a8984", "#e4e3df", "#ecebe7"
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "svg.fonttype": "none", "lines.linewidth": 1.2,
})
COL1 = 3.35  # one column, inches
PCT = FuncFormatter(lambda v, _: f"{v * 100:+.0f}%" if v else "0")


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")  # for the slides
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2: one hidden-regime path
def fig_path():
    from bench.experiment import load_scenario, references, selected_agents
    from bench.agents import load_agents_config
    from bench.env import simulate
    from bench.portfolio import run_agent

    cfg = load_scenario("e2b_regime")
    m = simulate(cfg, "dev", 60)
    refs = references(m)
    sel = yaml.safe_load(open(ROOT / "configs" / "phase2_selection.yaml"))["selection"]
    agents = selected_agents(load_agents_config(ROOT / "configs" / "agents.yaml"), sel, cfg)
    ros = {r.name: r for r in (run_agent(m, a) for a in agents)}
    reg = m.schedule.regime
    # first path whose first bear spell starts well after the burn-in and lasts a while
    i = next(k for k in range(m.n_paths)
             if 200 <= np.argmax(reg[k] == 1) <= 330 and reg[k].sum() >= 60)
    T = reg.shape[1]
    t = np.arange(T)
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(COL1, 2.75), sharex=True, gridspec_kw={"height_ratios": [1, 1.9]})
    bear = reg[i] == 1
    edges = np.flatnonzero(np.diff(np.concatenate([[0], bear.astype(int), [0]])))
    for ax in (a0, a1):
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(a, b, color=SHADE, lw=0, zorder=0)
    price = m.prices[i]
    a0.plot(np.arange(len(price)), price, color=INK, lw=0.8)
    a0.set_ylabel("price")
    a0.grid(axis="x", visible=False)
    a1.step(t, refs.rollouts["oracle_full"].pi[i], where="post", color=INK, lw=0.9, label="full-information oracle")
    a1.plot(t, refs.rollouts["oracle_matched"].pi[i], color=MUTED, lw=1.0, ls=(0, (3, 1.5)),
            label="information-matched oracle")
    rm = next(n for n in ros if n.startswith("rolling_merton"))
    hm = next(n for n in ros if n.startswith("hmm_online"))
    a1.plot(t, ros[hm].pi[i], color=ORANGE, lw=0.6, alpha=0.75, label="online HMM", zorder=2)
    a1.plot(t, ros[rm].pi[i], color=BLUE, lw=1.4, label="rolling Merton (189 d)", zorder=3)
    a1.set_ylim(-0.05, 1.62)
    a1.set_ylabel(r"allocation $\pi_t$")
    a1.set_xlabel("trading day")
    a1.set_xlim(0, T)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=2, handlelength=1.8, columnspacing=1.0)
    a1.grid(axis="x", visible=False)
    fig.align_ylabels((a0, a1))
    save(fig, "fig2_path")
    return int(m.paths[i])


# ---------------------------------------------------------------- H4 data
bcfg = yaml.safe_load(open(ROOT / "configs" / "boundary.yaml"))
G = np.array(bcfg["prediction"])
D = [0.5, 1, 1.5, 2, 3]
TAU = [0.25, 0.5, 1, 2, 4]
SEEN = {tuple(x) for x in bcfg["seen_on_dev"]}
gf = pd.read_parquet(ROOT / "evals/boundary_final/gains.parquet")
fx = gf[gf.against == "fixed_mix"]


def role(d, t):
    g = G[D.index(d), TAU.index(t)]
    if abs(g) < 0.002:
        return "close"
    if (d, t) in SEEN:
        return "seen"
    return "win" if g > 0 else "lose"


# ---------------------------------------------------------------- Figure 3: the map
def fig_map():
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#b2352a", "#e0796b", "#f3c9c2", "#f2f2f0", "#bcd6f3", "#5e9ae0", "#1d5aa8"])
    fig, ax = plt.subplots(figsize=(COL1, 2.55))
    ax.grid(False)
    im = ax.imshow(G, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-0.015, vmax=0.06), origin="lower", aspect="auto")
    for i, d in enumerate(D):
        for j, t in enumerate(TAU):
            g = G[i, j]
            r = role(d, t)
            dark = g > 0.045
            col = "white" if dark else INK
            ax.text(j, i + (0.13 if r in ("close", "seen") else 0), f"{g * 100:+.1f}", ha="center", va="center",
                    fontsize=7.6, color=col, fontweight="bold" if r in ("win", "lose") else "normal")
            if r in ("close", "seen"):
                ax.text(j, i - 0.24, "too close" if r == "close" else "trial", ha="center", va="center",
                        fontsize=5.8, color="white" if dark else INK2, style="italic")
    for s in range(6):
        ax.axhline(s - 0.5, color="white", lw=1.6)
        ax.axvline(s - 0.5, color="white", lw=1.6)
    ax.set_xticks(range(5), [f"{t:g}" for t in TAU])
    ax.set_yticks(range(5), [f"{d:g}" for d in D])
    ax.set_xlabel(r"expected regime length $\tau$ (years)")
    ax.set_ylabel(r"Sharpe-ratio gap $d$")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=0)
    cb.set_label("predicted gain (% per year)", fontsize=7.5)
    cb.set_ticks([-0.01, 0, 0.02, 0.04, 0.06])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:+.0f}" if v else "0"))
    save(fig, "fig3_map")


# ---------------------------------------------------------------- Figure 4: predicted vs measured
def fig_pred():
    fig, ax = plt.subplots(figsize=(COL1, 2.75))
    lim = [-0.02, 0.15]
    ax.plot(lim, lim, color=MUTED, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.axhline(0, color="#b5b5b5", lw=0.6)
    ax.axvline(0, color="#b5b5b5", lw=0.6)
    style = (("hmm_online", "#b9b8b3", "online HMM (reported)", "v"),
             ("bocpd", AQUA, "BOCPD", "D"), ("trend", ORANGE, "trend", "s"),
             ("rolling_merton", BLUE, "rolling Merton", "o"))
    for pol, col, lab, mk in style:
        r = fx[fx.policy == pol]
        ax.errorbar(r.prediction, r["diff"], yerr=[r["diff"] - r.lo, r.hi - r["diff"]], fmt=mk, ms=3.6, color=col,
                    ecolor=col, elinewidth=0.7, capsize=0, mec="white", mew=0.5, label=lab, zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.set_yticks([0, 0.05, 0.10, 0.15])
    ax.set_xlabel("predicted gain over best fixed allocation (per year)")
    ax.set_ylabel("measured gain on test3 (per year)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, handletextpad=0.2,
              columnspacing=0.8)
    # zoom inset near the boundary
    ins = ax.inset_axes([0.09, 0.56, 0.36, 0.40])
    for pol, col, lab, mk in style[1:]:
        r = fx[fx.policy == pol]
        ins.errorbar(r.prediction, r["diff"], yerr=[r["diff"] - r.lo, r.hi - r["diff"]], fmt=mk, ms=2.6,
                     color=col, ecolor=col, elinewidth=0.6, capsize=0, mec="white", mew=0.4)
    z = [-0.015, 0.015]
    ins.plot(z, z, color=MUTED, lw=0.6, ls=(0, (4, 2)))
    ins.axhline(0, color="#b5b5b5", lw=0.5)
    ins.axvline(0, color="#b5b5b5", lw=0.5)
    ins.set_xlim(z)
    ins.set_ylim(z)
    ins.set_xticks([-0.01, 0, 0.01])
    ins.set_yticks([-0.01, 0, 0.01])
    ins.xaxis.set_major_formatter(PCT)
    ins.yaxis.set_major_formatter(PCT)
    ins.tick_params(labelsize=5.8, length=1.5, pad=1)
    ins.grid(True, lw=0.3)
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    save(fig, "fig4_pred")


# ---------------------------------------------------------------- Figure 5: cost of averaging
def fig_avg():
    bs = gf[gf.against == "best_single"]
    orc = fx[fx.policy == "oracle"].set_index(["gap", "tau"])["diff"]
    fig, ax = plt.subplots(figsize=(COL1, 2.45))
    ax.axhline(0, color="#9a9a9a", lw=0.7)
    ax.axhline(-0.002, color="#c0392b", lw=0.7, ls=(0, (3, 2)))
    ax.text(0.123, -0.0017, "H4c margin", color="#c0392b", fontsize=6.6, ha="right", va="bottom")
    for pol, col, lab, mk in (("EW", BLUE, "average of all four (registered)", "o"),
                              ("EW_no_hmm", ORANGE, "average without the HMM (reported)", "s")):
        r = bs[bs.policy == pol].copy()
        x = [orc[(g, t)] for g, t in zip(r.gap, r.tau)]
        ax.errorbar(x, r["diff"], yerr=[r["diff"] - r.lo, r.hi - r["diff"]], fmt=mk, ms=3.4, color=col, ecolor=col,
                    elinewidth=0.6, capsize=0, mec="white", mew=0.5, label=lab, zorder=3)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(0, 0.13)
    ax.set_xticks([0, 0.005, 0.01, 0.02, 0.05, 0.1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:+.1f}%" if v else "0"))
    ax.set_xlabel("oracle gain over the fixed allocation (per year)")
    ax.set_ylabel("average minus best single agent")
    ax.legend(loc="lower left")
    save(fig, "fig5_avg")


# ---------------------------------------------------------------- Figure 6: early-warning AUROC
def fig_h3():
    a = pd.read_parquet(ROOT / "evals/phase3_results_20261203T140613Z/auroc.parquet")
    sc = ["e1_drift", "e1_drift_random", "e2a_regime", "e1_vol", "e2b_regime", "e1_jump", "e1_crash"]
    name = {"e1_drift": "E1 drift", "e1_drift_random": "E1 drift (random τ)", "e2a_regime": "E2a regime",
            "e1_vol": "E1 volatility", "e2b_regime": "E2b regime", "e1_jump": "E1 jump", "e1_crash": "E1 crash"}
    val = lambda s, k: float(a[(a.scenario == s) & (a.score == k)].auroc.iloc[0])
    fig, ax = plt.subplots(figsize=(COL1, 2.15))
    y = np.arange(len(sc))[::-1]
    h = 0.26
    for k, (score, col, lab) in enumerate((("rolling_vol", BLUE, "rolling volatility"),
                                           ("cusum_mean", AQUA, "CUSUM on the mean"),
                                           ("disagreement", ORANGE, "agent disagreement"))):
        ax.barh(y + (1 - k) * (h + 0.02), [val(s, score) - 0.4 for s in sc], h, left=0.4, color=col, label=lab)
    ax.axvline(0.5, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.axhspan(3.5, 6.5, color="#f4f4f2", zorder=0)
    ax.text(0.985, 5.0, "only the\ndrift\nchanges", fontsize=6.6, color=INK2, ha="right", va="center")
    ax.set_yticks(y, [name[s] for s in sc])
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("detection AUROC (0.5 = chance)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=3, handlelength=1.1, columnspacing=0.8)
    save(fig, "fig6_h3")


# ---------------------------------------------------------------- Figure 7: E3 and E4
def fig_e34():
    t = pd.read_parquet(ROOT / "evals/hidden_final/results.parquet")
    pols = [("rolling_merton", "rolling Merton"), ("trend", "trend"), ("bocpd", "BOCPD"), ("hmm_online", "online HMM"),
            ("EW", "average (EW)"), ("oracle_matched", "info.-matched oracle")]
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    y = np.arange(len(pols))[::-1].astype(float)
    h = 0.36
    for k, (mk, col, lab) in enumerate((("e3_regime_jump", BLUE, "E3: regimes with jumps"),
                                        ("e4_stochvol", ORANGE, "E4: stochastic volatility"))):
        r = t[t.market == mk].set_index("policy")
        v = np.array([r.loc[p, "vs_fixed"] for p, _ in pols])
        lo = np.array([r.loc[p, "vs_fixed_lo"] for p, _ in pols])
        hi = np.array([r.loc[p, "vs_fixed_hi"] for p, _ in pols])
        ax.barh(y + (0.5 - k) * (h + 0.03), v, h, color=col, label=lab, xerr=[v - lo, hi - v],
                error_kw={"elinewidth": 0.6, "ecolor": INK})
    ax.axvline(0, color=INK2, lw=0.7)
    ax.axhspan(-0.5, 1.5, color="#f4f4f2", zorder=0)
    ax.set_yticks(y, [n for _, n in pols])
    ax.set_ylim(-0.5, len(pols) - 0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:+.0f}%" if x else "0"))
    ax.set_xticks([-0.01, 0, 0.01, 0.02, 0.03])
    ax.set_xlabel("gain over the best fixed allocation (per year)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, columnspacing=1.0)
    save(fig, "fig7_e34")


# ---------------------------------------------------------------- Figure 8: markets calibrated to 24 real indices (D-093)
def fig_calib():
    from bench import boundary as bd
    cal = yaml.safe_load(open(ROOT / "configs" / "calibrated_markets.yaml"))["markets"]
    g = pd.read_csv(ROOT / "evals" / "calibrated_final" / "gains.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL1, 4.9), gridspec_kw={"height_ratios": [1, 1.05], "hspace": 0.42})
    # (a) the indices on the H4 map, with the H4 zero line (average Sharpe ratio 0.25, equal regime lengths)
    tau, d = np.geomspace(0.06, 5, 50), np.geomspace(0.2, 8, 50)
    m = bd.market_config(bd.CELLS[0]).market
    mean, top = (bd.CFG["markets"]["mean_drift"] - m.r) / m.sigma, 1.5 * m.sigma
    G = np.array([[max(bd.predicted_gain(di, ti, W / 252, mean, top) for W in bd.GRID["rolling_merton"]) for ti in tau]
                  for di in d])
    a.contour(tau, d, G, levels=[0.0], colors=INK2, linewidths=0.9)
    a.text(1.6, 1.25, "H4 boundary", fontsize=7, color=INK2, rotation=-9)
    col = {"win": BLUE, "lose": ORANGE, None: MUTED}
    for t, c in cal.items():
        s = "win" if c["prediction"] >= 0.002 else "lose" if c["prediction"] <= -0.002 else None
        a.scatter(c["tau"], c["d"], s=13, color=col[s], edgecolor="white", linewidth=0.5, zorder=3)
    names = {"^GSPC": "S&P 500", "^NSEI": "Nifty 50", "^TWII": "Taiwan", "^GSPTSE": "TSX", "000001.SS": "Shanghai",
             "^MXX": "Mexico"}
    off = {"^GSPC": (40, 4), "^NSEI": (30, -10), "^TWII": (-42, 14), "^GSPTSE": (-40, 8), "000001.SS": (14, -2),
           "^MXX": (22, -6)}
    for t, lab in names.items():
        a.annotate(lab, (cal[t]["tau"], cal[t]["d"]), xytext=off[t], textcoords="offset points", fontsize=6.5,
                   color=INK2, va="center", arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.5, "shrinkA": 1,
                                                       "shrinkB": 2})
    for c_, lab in ((BLUE, "predicted win"), (ORANGE, "predicted lose"), (MUTED, "too close")):
        a.scatter([], [], s=13, color=c_, label=lab)
    a.set(xscale="log", yscale="log", xlim=(0.06, 5), ylim=(0.2, 8), xlabel=r"mean regime length $\tau$ (years)",
          ylabel=r"Sharpe-ratio gap $d$")
    a.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.2)
    a.set_title("(a) 24 calibrated markets on the H4 map", loc="left")
    # (b) predicted against measured gain
    for f, lab, mk, c_ in (("rolling_merton", "rolling Merton", "o", BLUE), ("trend", "trend", "s", ORANGE),
                           ("bocpd", "BOCPD", "^", AQUA)):
        x = g[g.policy == f]
        b.scatter(x.prediction, x["diff"], s=10, marker=mk, color=c_, edgecolor="white", linewidth=0.4, label=lab, zorder=3)
    lim = [-0.16, 0.045]
    b.plot(lim, lim, color=MUTED, lw=0.8, ls="--", zorder=1)
    b.axhline(0, color="#9a9a9a", lw=0.6)
    b.axvline(0, color="#9a9a9a", lw=0.6)
    b.set(xlim=[-0.06, 0.02], ylim=lim, xlabel="predicted gain per year", ylabel="measured gain per year")
    b.xaxis.set_major_formatter(PCT)
    b.yaxis.set_major_formatter(PCT)
    b.text(-0.058, 0.03, "measured > predicted", fontsize=6.5, color=INK2)
    b.legend(loc="lower right", handletextpad=0.2)
    b.set_title("(b) predicted against measured gain over the fixed allocation", loc="left")
    save(fig, "fig8_calib")


if __name__ == "__main__":
    fig_map()
    fig_pred()
    fig_avg()
    fig_h3()
    fig_e34()
    fig_calib()
    print("path figure: dev path", fig_path())
    print(sorted(p.name for p in OUT.iterdir()))
