"""Phase 4 gate diagnostics (D-061): why PPO and SAC fail the learnability gate, and how
their gate policies compare with the Phase 2 agents on the same dev paths.

    python scripts/diagnose_phase4_gate.py

Dev split only (500 e0_base paths, the gate's own paths). Test seeds are not touched.
Writes docs/phase4_gate_diagnostics.json and docs/figures/phase4_gate.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from bench.agents import load_agents_config, make_agent
from bench.env import simulate
from bench.experiment import load_scenario
from bench.metrics.regret import expected_step_regret
from bench.oracle import FullInfoOracle
from bench.portfolio import FixedMix, run_agent, run_oracle
from bench.rl.agent import RLAgent
from bench.rl.config import load_phase4_config

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "phase4"
S1, S2, S4, S7, S8 = "#2a78d6", "#eb6834", "#eda100", "#6250d6", "#e34948"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})
# the two gate runs: PPO under config v1 (hash aaf7c1ff9a), SAC under v2 (hash 8f77ea011f)
GATES = {"ppo": ("gate_L63_lr3e-4_seed200_aaf7c1ff9a", "ppo"), "sac": ("gate_L63_lr3e-4_seed200_8f77ea011f", "sac")}


def stats(pi: np.ndarray, ref: np.ndarray, m, k: int) -> dict:
    """Policy-error decomposition over t >= k, plus exact expected regret over t >= k."""
    err = np.abs(pi[:, k:] - ref[:, k:])
    reg = expected_step_regret(pi[:, :, None], ref, m.schedule.mu, m.schedule.sigma, m.schedule.log_jump,
                               m.cfg.market.r, m.cfg.market.dt, m.cfg.oracle.gh_nodes)[:, k:, 0].sum(1)
    within = pi[:, k:].std(1)
    # noise chasing: slope of pi_t on the trailing 63-day mean log return (annualised)
    lr = m.log_ret
    trail = np.full(pi.shape, np.nan)
    c = np.concatenate([np.zeros((lr.shape[0], 1)), np.cumsum(lr, 1)], 1)
    for t in range(63, pi.shape[1]):
        trail[:, t] = (c[:, t] - c[:, t - 63]) / (63 * m.cfg.market.dt)
    x, y = trail[:, k:].ravel(), pi[:, k:].ravel()
    ok = np.isfinite(x)
    slope, icpt = np.polyfit(x[ok], y[ok], 1)
    r2 = float(np.corrcoef(x[ok], y[ok])[0, 1] ** 2)
    return {"policy_error": float(err.mean()), "mean_pi": float(pi[:, k:].mean()),
            "mean_gap": float(abs(pi[:, k:].mean() - ref[:, k:].mean())), "within_path_sd": float(within.mean()),
            "share_at_bound": float(((pi[:, k:] <= 1e-6) | (pi[:, k:] >= 1.5 - 1e-6)).mean()),
            "expected_regret": float(reg.mean()), "expected_regret_se": float(reg.std(ddof=1) / np.sqrt(len(reg))),
            "slope_on_trailing_return": float(slope), "r2_trailing_return": r2}


def main() -> None:
    cfg4 = load_phase4_config(ROOT / "configs" / "phase4.yaml")
    g = cfg4.raw["gate"]
    cand = cfg4.candidate(g["candidate"])
    k = int(g["from_step"])
    cfg = load_scenario(g["scenario"])
    m = simulate(cfg, "dev", int(g["n_paths"]))
    ref = run_oracle(m, FullInfoOracle(cfg)).pi
    out = {"paths": int(g["n_paths"]), "split": "dev", "from_step": k, "oracle_pi": float(ref[:, k:].mean()),
           "rl": {}, "checkpoints": {}, "baselines": {}, "behaviour": {}}
    for algo, (run, a) in GATES.items():
        d = RUNS / run
        final = d / "model_final.zip"
        if not final.exists():                     # runs/ is not in git; the final models are
            final = ROOT / "models" / "phase4" / f"gate_{algo}_L63_lr3e-4_seed200.zip"
        ag = RLAgent.load(final, cand.window, cfg4.obs, f"rl_{algo}", a)
        out["rl"][algo] = stats(run_agent(m, ag).pi, ref, m, k)
        cks = sorted(d.glob("ckpt_*.zip"), key=lambda p: int(p.stem.split("_")[1]))   # empty without runs/
        out["checkpoints"][algo] = []
        for ck in cks:
            ag = RLAgent.load(ck, cand.window, cfg4.obs, f"rl_{algo}", a)
            s = stats(run_agent(m, ag).pi, ref, m, k)
            out["checkpoints"][algo].append({"timesteps": int(ck.stem.split("_")[1]), **s})
        pi = run_agent(m, ag).pi[:, k:]
        dev = pi - pi.mean(1, keepdims=True)
        tr21 = np.stack([m.log_ret[:, t - 21: t].sum(1) for t in range(k, m.n_steps)], 1)
        out["behaviour"][algo] = {"lag1_autocorr": float((dev[:, 1:] * dev[:, :-1]).sum() / (dev * dev).sum()),
                                  "mean_abs_daily_change": float(np.abs(np.diff(pi, axis=1)).mean()),
                                  "corr_trailing_21d_return": float(np.corrcoef(tr21.ravel(), pi.ravel())[0, 1]),
                                  "corr_last_return": float(np.corrcoef(m.log_ret[:, k - 1: -1].ravel(),
                                                                        pi.ravel())[0, 1])}
        print(algo, {kk: round(v, 4) for kk, v in (out["rl"][algo] | out["behaviour"][algo]).items()}, flush=True)
    acfg = load_agents_config(ROOT / "configs" / "agents.yaml")
    base = {"fixed 1.00": FixedMix(1.0), "fixed 1.25": FixedMix(1.25), "fixed 0.25 (selected)": FixedMix(0.25),
            "rolling Merton 63": make_agent(acfg, "rolling_merton", 63, cfg),
            "rolling Merton 189 (selected)": make_agent(acfg, "rolling_merton", 189, cfg),
            "online HMM 189 (selected)": make_agent(acfg, "hmm_online", 189, cfg)}
    for name, agent in base.items():
        out["baselines"][name] = stats(run_agent(m, agent).pi, ref, m, k)
        print(name, round(out["baselines"][name]["policy_error"], 4), flush=True)
        if name.startswith(("rolling", "online")):
            pi = run_agent(m, agent).pi[:, k:]
            out["baselines"][name]["mean_abs_daily_change"] = float(np.abs(np.diff(pi, axis=1)).mean())
    (ROOT / "docs" / "phase4_gate_diagnostics.json").write_text(json.dumps(out, indent=2))

    if not out["checkpoints"]["sac"]:
        print("no checkpoints under runs/phase4: figure not redrawn")
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for algo, col in (("ppo", S8), ("sac", S7)):
        ck = out["checkpoints"][algo]
        x = [c["timesteps"] / 1e6 for c in ck]
        axes[0].plot(x, [c["policy_error"] for c in ck], color=col, marker="o", ms=3, label=algo.upper())
        axes[1].plot(x, [c["mean_pi"] for c in ck], color=col, marker="o", ms=3, label=algo.upper())
        axes[2].plot(x, [c["within_path_sd"] for c in ck], color=col, marker="o", ms=3, label=algo.upper())
    axes[0].axhline(g["max_policy_error"], color=INK2, ls="--", lw=1)
    axes[0].text(20, g["max_policy_error"] - 0.035, "gate limit 0.20", color=INK2, fontsize=8, ha="right")
    axes[1].axhline(out["oracle_pi"], color=INK, lw=1)
    axes[1].text(20, out["oracle_pi"] + 0.04, "oracle π* = 1.25", color=INK, fontsize=8, ha="right")
    axes[0].set(title="Policy error, t ≥ 63", xlabel="timesteps (millions)", ylabel="mean |π − π*|", ylim=(0, None))
    axes[1].set(title="Mean allocation", xlabel="timesteps (millions)", ylabel="mean π")
    axes[2].set(title="Within-path std of π (oracle: 0)", xlabel="timesteps (millions)", ylabel="std of π_t over t",
                ylim=(0, None))
    axes[0].legend(loc="upper right")
    fig.suptitle("Learnability gate on e0_base, 500 dev paths, checkpoints every 2M steps", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "phase4_gate.png", dpi=150)
    plt.close(fig)
    print("wrote docs/phase4_gate_diagnostics.json and docs/figures/phase4_gate.png")


if __name__ == "__main__":
    main()
