"""Write docs/VALIDATION_PHASE4.md and its figures from a results directory of
scripts/run_phase4.py (the latest one unless --results is given). Reads only saved
results (per-path tables, statistics, selection, training logs); computes nothing
new except formatting and the training-curve smoothing.

    python scripts/report_phase4.py [--results evals/phase4_<utc>_<hash>] [--no-tests]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from bench import phase4 as p4
from bench.io import git_state

ROOT = Path(__file__).resolve().parents[1]
DOCS, FIGS = ROOT / "docs", ROOT / "docs" / "figures"

# reference palette (dataviz skill, references/palette.md), light surface; slots 1-4 keep
# the Phase 2 agent identities, slot 7 is the RL agent, slot 5 the narrow-train diagnostic.
S1, S2, S3, S4, S5, S7 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})
SCEN = ["e0_base", "e1_drift", "e1_vol", "e1_jump", "e1_crash", "e1_drift_random", "e2a_regime", "e2b_regime",
        "e1p_ctrl", "e1p_drift", "e1p_vol"]
LABEL = {"fixed_0.250": "fixed 0.25", "rolling_merton_189": "rolling Merton 189", "hmm_online_189": "online HMM 189",
         "hmm_true": "hmm_true (= matched oracle)", "rl": "RL (5 seeds)", "rl_narrow": "RL narrow (diagnostic)"}
COLOR = {"fixed_0.250": S4, "rolling_merton_189": S1, "hmm_online_189": S2, "hmm_true": S3, "rl": S7,
         "rl_narrow": S5}
MLABEL = {"policy_error_steady": "steady-state policy error", "post_err_mean": "post-shock error per step",
          "cde_post": "post-shock CDE", "max_post_dev": "max post-shock deviation",
          "regret_expected": "expected regret (exact)", "regret_expected_matched": "expected regret (matched, exact)",
          "regret_terminal": "terminal regret (paired)", "regret_post_expected": "post-shock expected regret",
          "recovery_quality": "recovery quality", "max_drawdown": "max drawdown", "cvar_crash": "crash-window CVaR95",
          "turnover": "turnover", "at_bound": "share of decisions at a bound", "at_upper": "share at 1.5",
          "alloc_sd": "std of allocation over time", "exposure_mean": "mean exposure"}


def table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fv(x, d=3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if np.isinf(x):
        return "∞" if x > 0 else "−∞"
    if abs(x) < 0.5 * 10 ** -d:
        x = 0.0
    return f"{x:.{d}f}".replace("-", "−")


def fci(est, lo, hi, d=3) -> str:
    if est is None or (isinstance(est, float) and np.isnan(est)):
        return "–"
    return f"{fv(est, d)} [{fv(lo, d)}, {fv(hi, d)}]"


def latest_results() -> Path:
    c = sorted((ROOT / "evals").glob("phase4_*"))
    if not c:
        sys.exit("no evals/phase4_* results: run scripts/run_phase4.py first")
    return c[-1]


def run_tests() -> str:
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                         capture_output=True, text=True)
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr.strip()[-300:]


def load(res: Path) -> dict:
    d = {"meta": json.loads((res / "meta.json").read_text())}
    for k in ("desc", "latency", "compare", "h1", "spread", "narrow", "timing"):
        f = res / f"stats_{k}.parquet"
        d[k] = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    d["arrays"] = {n: dict(np.load(res / f"arrays_{n}.npz")) for n in SCEN if (res / f"arrays_{n}.npz").exists()}
    return d


def get(desc, scen, agent, metric):
    r = desc[(desc.scenario == scen) & (desc.agent == agent) & (desc.metric == metric)]
    return (np.nan, np.nan, np.nan) if r.empty else tuple(float(r[c].iloc[0]) for c in ("estimate", "lo", "hi"))


def regret_of(scen: str) -> str:
    return "regret_expected_matched" if scen.startswith("e2") else "regret_expected"


# ============================================================================ figures
def fig_training(cfg4, path: Path) -> str | None:
    root = ROOT / "runs" / "phase4"
    runs = sorted(root.glob(f"*_{cfg4.short_hash}"))
    if not runs:
        return None
    from bench.rl.train import train_log
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for d in runs:
        lg = train_log(d)
        if lg.empty:
            continue
        kind = d.name.split("_")[0]
        x = lg.timesteps / 1e6
        y = lg.ep_reward_mean.astype(float)
        ys = y.interpolate(limit_direction="both").rolling(40, min_periods=5).mean() / 100   # mean log W_T per episode
        style = {"gate": dict(color=MUTED, ls=":"), "select": dict(color=S1, alpha=0.55, lw=1.2),
                 "final": dict(color=S7, lw=1.5), "narrow": dict(color=S5, ls="--", lw=1.5)}[kind]
        axes[0].plot(x, ys, **style)
        axes[1].plot(x, lg["exploration"] if "exploration" in lg else lg["policy_std"], **style)
    axes[0].set(title="Mean log W_T of training episodes", xlabel="timesteps (millions)",
                ylabel="log W_T (rolling mean)")
    axes[1].set(title="Exploration: SAC entropy temperature α", xlabel="timesteps (millions)", yscale="log")
    handles = [plt.Line2D([], [], color=MUTED, ls=":"), plt.Line2D([], [], color=S1, alpha=0.55),
               plt.Line2D([], [], color=S7), plt.Line2D([], [], color=S5, ls="--")]
    axes[1].legend(handles, ["gate (E0 only)", "selection runs", "final runs", "narrow run"], loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def fig_event(d: dict, path: Path) -> str:
    show = ["e1_drift", "e1_vol", "e1_crash", "e1_drift_random", "e2b_regime", "e1p_drift"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    for ax, n in zip(axes.ravel(), show):
        a = d["arrays"].get(n)
        if a is None or "event_err" not in a:
            ax.set_visible(False)
            continue
        names = d["meta"]["scenarios"][n]["names"]
        offs, err = a["offs"], a["event_err"]
        rl_idx = [i for i, x in enumerate(names) if x.startswith("rl_s")]
        for i, x in enumerate(names):
            if x.startswith("rl_s") or x == "hmm_true":
                continue
            ax.plot(offs, err[:, i], color=COLOR.get(x, MUTED), lw=1.5 if x != "rl_narrow" else 1.2,
                    ls="--" if x == "rl_narrow" else "-", label=LABEL.get(x, x))
        for i in rl_idx:
            ax.plot(offs, err[:, i], color=S7, lw=0.6, alpha=0.5)
        ax.plot(offs, err[:, rl_idx].mean(1), color=S7, lw=2, label=LABEL["rl"])
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(f"{n} (ref: {d['meta']['scenarios'][n]['reference']})")
    axes[0, 0].set_ylabel("mean |π − π*|")
    axes[1, 0].set_ylabel("mean |π − π*|")
    for ax in axes[1]:
        ax.set_xlabel("steps from the shock τ")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def fig_profile(d: dict, cfg4, path: Path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, n in zip(axes, ["e0_base", "e1_drift", "e2b_regime"]):
        a = d["arrays"].get(n)
        if a is None:
            continue
        names = d["meta"]["scenarios"][n]["names"]
        t = np.arange(a["mean_pi_t"].shape[0])
        ax.plot(t, a["ref_mean_pi_t"], color=INK, lw=1.2, label="reference policy (mean)")
        for i, x in enumerate(names):
            if x.startswith("rl_s"):
                ax.plot(t, a["mean_pi_t"][:, i], color=S7, lw=0.9, alpha=0.8,
                        label=LABEL["rl"] if x == "rl_s0" else None)
            elif x in ("rolling_merton_189", "hmm_online_189"):
                ax.plot(t, a["mean_pi_t"][:, i], color=COLOR[x], lw=1.0, alpha=0.9, label=LABEL[x])
        if n == "e0_base":
            for tau in cfg4.raw["evaluation"]["timing_check"]["taus"]:
                ax.axvline(tau, color=MUTED, ls=":", lw=1)
        ax.set_title(f"{n}: mean allocation over 2000 test paths")
        ax.set_xlabel("decision step t")
    axes[0].set_ylabel("mean π_t")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


# ============================================================================ report
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path)
    ap.add_argument("--no-tests", action="store_true")
    args = ap.parse_args()
    res = args.results or latest_results()
    cfg4 = p4.load()
    sel = p4.load_selection()
    man = json.loads((p4.MODELS / "manifest.json").read_text())
    d = load(res)
    FIGS.mkdir(parents=True, exist_ok=True)
    tests = "not run (--no-tests)" if args.no_tests else run_tests()
    figs = {"training": fig_training(cfg4, FIGS / "phase4_training.png"),
            "event": fig_event(d, FIGS / "phase4_event_time.png"),
            "profile": fig_profile(d, cfg4, FIGS / "phase4_allocation_profile.png")}
    from report_phase4_text import write_report      # prose + tables, kept separate like Phase 3
    md = write_report(d, cfg4, sel, man, res, tests, figs, git_state())
    (DOCS / "VALIDATION_PHASE4.md").write_text(md, encoding="utf-8")
    print(f"wrote docs/VALIDATION_PHASE4.md from {res.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
