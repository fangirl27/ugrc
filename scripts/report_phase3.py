"""Write docs/4_combining_and_early_warning_H2_H3.md and its figures from a results directory of
scripts/run_phase3.py (the latest one unless --results is given). Reads only saved
results; computes nothing new except formatting.

    python scripts/report_phase3.py [--results evals/phase3_results_<utc>] [--no-tests]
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

from bench.io import git_state

ROOT = Path(__file__).resolve().parents[1]
DOCS, FIGS = ROOT / "docs", ROOT / "docs" / "figures"

# reference palette (dataviz skill, references/palette.md), light surface.
# Slots 1-4 keep the Phase 2 agent identities; slots 5-8 are the allocators.
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
S5, S6, S7, S8 = "#e87ba4", "#008300", "#6250d6", "#e34948"
INK, INK2, MUTED, GRID, SURFACE, SHADE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb", "#efeeea"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})
AGENT_COLOR = {"fixed_mix": S4, "rolling_merton": S1, "hmm_online": S2}
ALLOC_LABEL = {"alloc_ew": "EW", "alloc_iu": "IU", "alloc_exp": "EXP", "alloc_gate": "Gated"}
ALLOC_COLOR = {"alloc_ew": S5, "alloc_iu": S6, "alloc_exp": S7, "alloc_gate": S8}
SIG_LABEL = {"disagreement": "D (2 learners)", "disagreement_all": "D (3 agents)", "disagreement_volnorm": "D·σ̂²",
             "rolling_vol": "rolling vol", "cusum_mean": "CUSUM mean", "cusum_var": "CUSUM var",
             "hmm_p_bear": "HMM P(bear)"}
SCEN_ORDER = ["e0_base", "e1_drift", "e1_vol", "e1_jump", "e1_crash", "e1_drift_random", "e2a_regime", "e2b_regime",
              "e1p_ctrl", "e1p_drift", "e1p_vol"]
METRIC_LABEL = {"policy_error_steady": "steady-state policy error", "cde_post": "post-shock CDE",
                "regret_terminal": "terminal regret (paired)", "regret_exact": "expected regret (exact)",
                "cvar_crash": "crash-window CVaR95"}


def akey(name: str) -> str:
    for k in ALLOC_LABEL:
        if name.startswith(k):
            return k
    return name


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
    if est is None or np.isnan(est):
        return "–"
    return f"{fv(est, d)} [{fv(lo, d)}, {fv(hi, d)}]"


def run_tests() -> str:
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                         capture_output=True, text=True)
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr.strip()[-300:]


def latest_results() -> Path:
    c = sorted((ROOT / "evals").glob("phase3_results_*"))
    if not c:
        sys.exit("no evals/phase3_results_* directory; run scripts/run_phase3.py first")
    return c[-1]


# ============================================================================ figures
def fig_h2(h2: pd.DataFrame, path: Path) -> None:
    metrics = ["policy_error_steady", "cde_post", "cvar_crash"]
    scen = [s for s in SCEN_ORDER if s in set(h2.scenario)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 0.42 * len(scen) + 1.6), sharey=True)
    allocs = list(dict.fromkeys(h2.allocator))
    for ax, metric in zip(axes, metrics):
        d = h2[h2.metric == metric]
        for j, a in enumerate(allocs):
            dd = d[d.allocator == a].set_index("scenario").reindex(scen)
            y = np.arange(len(scen)) + (j - 1.5) * 0.17
            ok = dd["diff"].notna().to_numpy()
            ax.errorbar(dd["diff"][ok], y[ok], xerr=[(dd["diff"] - dd.lo)[ok], (dd.hi - dd["diff"])[ok]], fmt="o",
                        ms=4, lw=1.2, color=ALLOC_COLOR[akey(a)], label=ALLOC_LABEL[akey(a)])
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(METRIC_LABEL[metric])
        ax.set_xlabel("allocator − best agent (lower is better)")
        ax.set_yticks(np.arange(len(scen)))
        ax.set_yticklabels(scen)
        ax.invert_yaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_profiles(fd, path: Path) -> None:
    scen = [s for s in ("e1_vol", "e1_crash", "e2a_regime", "e2b_regime") if f"profile|{s}|rolling_vol" in fd]
    sigs = [("disagreement", S1), ("rolling_vol", S2), ("cusum_var", S3), ("hmm_p_bear", S4)]
    fig, axes = plt.subplots(1, len(scen), figsize=(3.4 * len(scen), 3.4), sharey=True)
    off = np.arange(-63, 63)
    for ax, s in zip(np.atleast_1d(axes), scen):
        for k, col in sigs:
            v = fd[f"profile|{s}|{k}"]
            base = np.nanmean(v[:63])
            ax.plot(off, v / base, color=col, label=SIG_LABEL[k])
        ax.axvline(0, color=INK2, lw=1)
        ax.axhline(1, color=MUTED, lw=1, ls=":")
        n = int(fd[f"profile|{s}|n_paths"])
        ax.set_title(f"{s} ({n} paths)")
        ax.set_xlabel("steps from the change")
        ax.set_yscale("log")
    np.atleast_1d(axes)[0].set_ylabel("mean signal / pre-change mean")
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_precursor(fd, path: Path) -> None:
    sigs = ["disagreement", "rolling_vol", "cusum_mean", "hmm_p_bear"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    t = np.arange(504)
    for ax, k in zip(axes, sigs):
        for sc, col, lab in (("e1p_ctrl", INK2, "control"), ("e1p_drift", S1, "drift erosion"),
                             ("e1p_vol", S2, "vol ramp")):
            v = fd[f"series|{sc}|{k}"]
            ax.plot(t[189:400], v[189:400], color=col, lw=1.6 if sc != "e1p_ctrl" else 1.2, label=lab)
        ax.axvspan(252, 315, color=SHADE, zorder=0)
        ax.axvline(315, color=INK2, lw=1)
        ax.set_title(SIG_LABEL[k])
        ax.set_xlabel("step (lead-in shaded, crash at 315)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_weights(fd, path: Path) -> None:
    cases = [(s, a) for s in ("e1_crash", "e2b_regime") for a in ("alloc_iu", "alloc_exp")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, (s, a) in zip(axes, cases):
        key = next(k for k in fd.files if k.startswith(f"weights|{s}|{a}"))
        w = fd[key]
        for i, f in enumerate(("fixed_mix", "rolling_merton", "hmm_online")):
            ax.plot(w[:, i], color=AGENT_COLOR[f], label=f)
        ax.axvline(189, color=MUTED, lw=1, ls=":")
        if s == "e1_crash":
            ax.axvline(252, color=INK2, lw=1)
        ax.set_title(f"{key.split('|')[2]} in {s}")
        ax.set_xlabel("step")
        ax.set_ylim(0, 0.6)
    axes[0].set_ylabel("mean weight across paths")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def diagnostics(counts: pd.DataFrame) -> dict:
    """Descriptive statistics of the saved test runs (no new experiment): how often the
    learning agents sit at a bound, how often D_t is at its maximum, and the online
    HMM's P(low-drift state) by true regime in E2 (the regime path is re-simulated
    from the seeds, read-only)."""
    from bench.env import simulate
    from bench.experiment import load_scenario
    out = {}
    for _, c in counts.iterrows():
        cols = ["sig:disagreement", "pi:rolling_merton", "pi:hmm_online", "sig:hmm_p_bear", "u:rolling_merton",
                "u:hmm_online"]
        d = pd.read_parquet(ROOT / "runs" / c.run / "phase3.parquet", columns=cols)
        P = 2000
        a = {k: d[k].to_numpy().reshape(P, -1)[:, 189:] for k in cols}
        r = {"D_at_max": float(np.mean(a["sig:disagreement"] >= 0.75 - 1e-12)),
             "D_mean": float(np.nanmean(a["sig:disagreement"])),
             "rolling_at_bound": float(np.mean(np.isin(a["pi:rolling_merton"], (0.0, 1.5)))),
             "hmm_at_bound": float(np.mean(np.isin(a["pi:hmm_online"], (0.0, 1.5)))),
             "u_rolling": float(np.nanmean(a["u:rolling_merton"])), "u_hmm": float(np.nanmean(a["u:hmm_online"]))}
        if c.scenario.startswith("e2"):
            reg = simulate(load_scenario(c.scenario), "test", P).schedule.regime[:, 189:]
            pb = a["sig:hmm_p_bear"]
            r["p_bear_bull"], r["p_bear_bear"] = float(np.nanmean(pb[reg == 0])), float(np.nanmean(pb[reg == 1]))
        out[c.scenario] = r
    return out


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=None)
    ap.add_argument("--no-tests", action="store_true")
    args = ap.parse_args()
    R = args.results or latest_results()
    meta = json.loads((R / "meta.json").read_text(encoding="utf-8"))
    ck = pd.read_parquet(R / "checkpoint.parquet")
    h2 = pd.read_parquet(R / "h2.parquet")
    auc = pd.read_parquet(R / "auroc.parquet")
    alarms = pd.read_parquet(R / "alarms.parquet")
    counts = pd.read_parquet(R / "counts.parquet")
    pa = pd.read_parquet(R / "precursor_auroc.parquet")
    pw = pd.read_parquet(R / "precursor_warning.parquet")
    fd = np.load(R / "figure_data.npz")
    import yaml
    meta["_selection_file"] = yaml.safe_load((ROOT / "configs" / "phase3_selection.yaml").read_text(encoding="utf-8"))
    b2b = R / "auroc_bear_to_bull.parquet"
    meta["_auc_b2b"] = pd.read_parquet(b2b) if b2b.exists() else None
    sens = sorted((ROOT / "evals").glob("phase3_u_sensitivity_*"))
    meta["_sensitivity"] = (pd.read_parquet(sens[-1] / "sensitivity.parquet"), sens[-1].name) if sens else None
    FIGS.mkdir(parents=True, exist_ok=True)
    fig_h2(h2, FIGS / "phase3_h2_forest.png")
    fig_profiles(fd, FIGS / "phase3_event_profiles.png")
    fig_precursor(fd, FIGS / "phase3_precursor.png")
    fig_weights(fd, FIGS / "phase3_weights.png")
    diag = diagnostics(counts)
    tests = "not run (--no-tests)" if args.no_tests else run_tests()
    from report_phase3_text import build
    md = build(meta=meta, diag=diag, ck=ck, h2=h2, auc=auc, alarms=alarms, counts=counts, pa=pa, pw=pw, fd=fd, tests=tests,
               results=R.name, git=git_state(), today=date.today().isoformat(), helpers=dict(
                   table=table, fv=fv, fci=fci, akey=akey, ALLOC_LABEL=ALLOC_LABEL, SIG_LABEL=SIG_LABEL,
                   SCEN_ORDER=SCEN_ORDER, METRIC_LABEL=METRIC_LABEL))
    (DOCS / "4_combining_and_early_warning_H2_H3.md").write_text(md, encoding="utf-8")
    print(f"wrote docs/4_combining_and_early_warning_H2_H3.md from {R.name}; tests: {tests}")


if __name__ == "__main__":
    main()
