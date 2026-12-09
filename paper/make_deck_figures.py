"""Extra figures for the detailed, read-alone slide deck (paper/make_deck.py).

All four are computed from formulas or from numbers already reported in paper/qrd2027.html.

    python paper/make_deck_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID = "#111111", "#4a4a4a", "#8a8984", "#e4e3df"
plt.rcParams.update({
    "font.family": "Calibri", "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 2,
})
R, MU, SIG = 0.03, 0.08, 0.20


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=250, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def growth():
    """Expected log growth of a fixed allocation: flat near the top."""
    pi = np.linspace(0, 2.5, 400)
    g = R + pi * (MU - R) - 0.5 * pi ** 2 * SIG ** 2
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.axvspan(0, 1.5, color="#eef2f6", zorder=0)
    ax.text(0.75, 2.05, "allowed range 0 to 1.5", ha="center", color=INK2, fontsize=11)
    ax.plot(pi, g * 100, color=BLUE)
    gs = R + 1.25 * (MU - R) - 0.5 * 1.25 ** 2 * SIG ** 2
    g87 = R + 0.87 * (MU - R) - 0.5 * 0.87 ** 2 * SIG ** 2
    ax.plot([1.25], [gs * 100], "o", color=ORANGE, ms=8, mec="white", mew=1.5, zorder=5)
    ax.annotate("best: π* = 1.25\ngrowth 6.13% a year", (1.25, gs * 100), (1.55, 6.55), fontsize=11,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.plot([0.87], [g87 * 100], "o", color=INK2, ms=7, mec="white", mew=1.5, zorder=5)
    ax.annotate("hold 0.87 instead:\nonly 0.29% a year less", (0.87, g87 * 100), (0.62, 3.7), fontsize=11,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.axhline(R * 100, color=MUTED, lw=0.8, ls=(0, (4, 2)))
    ax.text(2.48, R * 100 + 0.08, "all cash: 3%", ha="right", color=INK2, fontsize=10)
    ax.set_xlim(0, 2.5)
    ax.set_ylim(1.8, 6.9)
    ax.set_xlabel("fraction of wealth in stocks, π")
    ax.set_ylabel("expected log growth (% a year)")
    save(fig, "deck_growth")


def noise():
    """How well the Merton fraction is known from T years of data: ±5/√T."""
    t = np.logspace(np.log10(0.25), np.log10(100), 300)
    se = (SIG / np.sqrt(t)) / SIG ** 2
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.axhspan(0, 0.75, color="#eef2f6", zorder=0)
    ax.text(0.27, 0.45, "error smaller than half the allowed range (0.75)", color=INK2, fontsize=10.5)
    ax.plot(t, se, color=ORANGE)
    for yrs, lab, off in ((1, "1 year: ±5.0", (1.4, 6.6)), (8, "8 years: ±1.8", (10, 2.9)),
                          (64, "64 years: ±0.6", (25, 1.3))):
        v = 5 / np.sqrt(yrs)
        ax.plot([yrs], [v], "o", color=INK2, ms=6, mec="white", mew=1.2, zorder=5)
        ax.annotate(lab, (yrs, v), off, fontsize=11, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xscale("log")
    ax.set_xticks([0.25, 1, 4, 16, 64])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0, 10.5)
    ax.set_xlabel("years of price data used")
    ax.set_ylabel("error (1 s.d.) in estimated π*")
    save(fig, "deck_noise")


def threshold():
    """Unconstrained break-even curves d²τ = 13.4 and 4, with the 25 test markets and their roles."""
    roles = {  # (d, tau): role, from paper Fig. 4 / Table A1
        (0.5, 0.25): "lose", (0.5, 0.5): "trial", (0.5, 1): "lose", (0.5, 2): "lose", (0.5, 4): "lose",
        (1, 0.25): "lose", (1, 0.5): "trial", (1, 1): "close", (1, 2): "trial", (1, 4): "win",
        (1.5, 0.25): "close", (1.5, 0.5): "win", (1.5, 1): "trial", (1.5, 2): "win", (1.5, 4): "win",
        (2, 0.25): "win", (2, 0.5): "trial", (2, 1): "win", (2, 2): "win", (2, 4): "win",
        (3, 0.25): "win", (3, 0.5): "win", (3, 1): "win", (3, 2): "trial", (3, 4): "win"}
    tau = np.logspace(np.log10(0.18), np.log10(5.5), 300)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(tau, np.sqrt(13.4 / tau), color=INK2, label="flat window, no limits: d²τ = 13.4")
    ax.plot(tau, np.sqrt(4 / tau), color=INK2, ls=(0, (5, 3)), label="exponential weights, no limits: d²τ = 4")
    sty = {"win": (BLUE, "o", "predicted win (12)"), "lose": (ORANGE, "s", "predicted lose (5)"),
           "close": ("#b9b8b3", "D", "too close to call (2)"), "trial": ("white", "o", "seen in pilot (6)")}
    for role, (c, m, lab) in sty.items():
        pts = [k for k, v in roles.items() if v == role]
        ax.scatter([p[1] for p in pts], [p[0] for p in pts], s=80, c=c, marker=m, label=lab, zorder=5,
                   edgecolors=INK2 if role == "trial" else "white", linewidths=1.2)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0, 3.6)
    ax.set_xlim(0.18, 5.5)
    ax.set_xlabel("τ: expected length of each regime (years)")
    ax.set_ylabel("d: Sharpe-ratio gap between regimes")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10.5)
    save(fig, "deck_threshold")


def capture():
    """Median share of the information-matched oracle's gain each agent captures (markets with oracle gain > 2%)."""
    names = ["Trend", "Rolling Merton", "BOCPD", "Online HMM"]
    vals = [95, 89, 75, 28]
    cols = [ORANGE, BLUE, AQUA, "#b9b8b3"]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=cols, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v + 1.5, yi, f"{v}%", va="center", fontsize=12, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of the best possible price-only gain captured (median)")
    save(fig, "deck_capture")


if __name__ == "__main__":
    growth()
    noise()
    threshold()
    capture()
    print("wrote deck_growth, deck_noise, deck_threshold, deck_capture")
