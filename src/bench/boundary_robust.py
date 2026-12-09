"""Does the H4 boundary hold outside the market it was computed for? The robustness test of D-092.

Two new families of 25 markets each, on fresh seeds (test5), with every agent setting frozen from the H4 run (D-087/D-088):

    fat      the H4 markets with Student-t (4 degrees of freedom) return noise of the same variance instead of normal noise.
             The prediction is the unchanged H4 map: the boundary should depend on the signal-to-noise ratio only.
    unequal  bull regimes last 1.5 tau and bear regimes 0.5 tau (ratio 3, same mean length tau). The regime drifts are
             moved so that the long-run mean drift stays 8% and the gap stays d (so the best constant allocation is
             1.25, as in H4). The prediction is recomputed for the unequal chain before any run (predict_general).

Agents: rolling Merton, trend and BOCPD at their H4 settings for the same (d, tau). Comparison: the best constant
allocation of the true model, clip((mean drift - r) / sigma^2, 0, 1.5), not tuned.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bench import boundary as bd
from bench.config import Config
from bench.env import simulate
from bench.env.gbm import MarketPaths, log_returns
from bench.metrics.stats import mean_ci
from bench.diverse import MCFG
from bench.rng import Stream, path_rng

ROOT = bd.ROOT
CFG = yaml.safe_load((ROOT / "configs" / "boundary_robust.yaml").read_text(encoding="utf-8"))
CFG_HASH = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()
FAMILIES = ("rolling_merton", "trend", "bocpd")
VARIANTS = ("fat", "unequal")
B, BLOCK, CELLS = bd.B, bd.BLOCK, bd.CELLS
SPLIT = CFG["split"]


# ------------------------------------------------------------------ markets
def market_config(variant: str, cell) -> Config:
    cfg = bd.market_config(cell)
    if variant == "fat":
        return replace(cfg, name=f"fat_{cfg.name}")
    if variant != "unequal":
        raise ValueError(variant)
    r = cfg.regime
    L = cell[1] * cfg.market.steps_per_year
    long, short = CFG["unequal"]["bull"] * L, CFG["unequal"]["bear"] * L
    p_bull = long / (long + short)
    gap = cell[0] * cfg.market.sigma
    mu = (CFG_MEAN + (1 - p_bull) * gap, CFG_MEAN - p_bull * gap)
    return replace(cfg, name=f"unequal_{cfg.name}", market=replace(cfg.market, mu=mu[0]),
                   regime=replace(r, mu=mu, expected_duration=(long, short), p0=(p_bull, 1 - p_bull)))


def t_noise(cfg: Config, split: str, paths: np.ndarray) -> np.ndarray:
    """Student-t draws scaled to variance 1."""
    nu, T = CFG["fat"]["dof"], cfg.market.n_steps
    z = np.empty((len(paths), T))
    for i, p in enumerate(paths):
        z[i] = path_rng(cfg.seeds.master, split, int(p), Stream.DIFFUSION).standard_t(nu, T)
    return z / np.sqrt(nu / (nu - 2))


def make_market(variant: str, cell, split: str, paths: np.ndarray) -> MarketPaths:
    cfg = market_config(variant, cell)
    m = simulate(cfg, split, paths=paths)
    if variant == "unequal":
        return m
    z = t_noise(cfg, split, m.paths)
    lr = log_returns(z, m.schedule, cfg.market.dt)
    prices = np.exp(np.log(cfg.market.s0) + np.concatenate([np.zeros((len(paths), 1)), np.cumsum(lr, axis=1)], axis=1))
    for a in (lr, z, prices):
        a.setflags(write=False)
    return replace(m, prices=prices, log_ret=lr, z=z)


def best_constant(variant: str, cell) -> float:
    cfg = market_config(variant, cell)
    g, m = cfg.regime, cfg.market
    d = np.asarray(g.expected_duration)
    p = d / d.sum()                                    # stationary probabilities of a two-state chain
    mean = float(p @ np.asarray(g.mu))
    return float(np.clip((mean - m.r) / m.sigma**2, cfg.portfolio.pi_min, cfg.portfolio.pi_max))


# ------------------------------------------------------------------ prediction for any two-state chain
def window_moments(dur: tuple[float, float], W: int, n: int, seed: int) -> dict[int, np.ndarray]:
    """Samples of X = mean of s over the last W days (s = +1 bull, -1 bear), given the state at the window's end.
    Only the regime chain is simulated, never a price. The chain is reversed in time, which for a two-state chain in
    its stationary distribution has the same law, so the window can be drawn backwards from its end state."""
    rng = np.random.default_rng(seed)
    q = 1.0 / np.asarray(dur, float)
    out = {}
    for s0 in (0, 1):
        s = np.full(n, s0)
        tot = np.zeros(n)
        for _ in range(W):
            tot += np.where(s == 0, 1.0, -1.0)
            flip = rng.random(n) < q[s]
            s = np.where(flip, 1 - s, s)
        out[s0] = tot / W
    return out


def predict_general(cell, dur_years: tuple[float, float], window_days: int, n: int, seed: int) -> float:
    """Yearly growth of clipped rolling Merton minus the best constant allocation, in the same units as
    bd.predicted_gain (allocation x volatility); reduces to it for equal durations."""
    cfg = bd.market_config(cell)
    m, d = cfg.market, cell[0]
    mean, hi = (CFG_MEAN - m.r) / m.sigma, cfg.portfolio.pi_max * m.sigma
    p = np.asarray(dur_years) / sum(dur_years)
    a = {0: mean + p[1] * d, 1: mean - p[0] * d}                     # Sharpe ratio of each regime; mean stays `mean`
    dur_days = tuple(x * m.steps_per_year for x in dur_years)
    X = window_moments(dur_days, window_days, n, seed)
    w = window_days / m.steps_per_year
    g = 0.0
    for s in (0, 1):
        est = a[1] + d * 0.5 * (1 + X[s])                              # average Sharpe ratio over the window
        m1, m2 = bd.clipped_moments(est, 1.0 / np.sqrt(w), hi)
        g += p[s] * float(np.mean(a[s] * m1 - 0.5 * m2))
    abar = float(p @ np.array([a[0], a[1]]))
    c = min(max(abar, 0.0), hi)
    return g - (abar * c - 0.5 * c * c)


CFG_MEAN = bd.CFG["markets"]["mean_drift"]


def predict_unequal(cell) -> tuple[float, int]:
    """(gain, window) at the best window of the H4 grid, as bd.predict does."""
    tau = cell[1]
    dur = (CFG["unequal"]["bull"] * tau, CFG["unequal"]["bear"] * tau)
    P = CFG["prediction_paths"]
    return max((predict_general(cell, dur, W, P, CFG["prediction_seed"]), W) for W in bd.GRID["rolling_merton"])


def prediction(variant: str) -> dict:
    rows = CFG["prediction"][variant]
    return dict(zip(CELLS, (x for row in rows for x in row)))


def deciding(variant: str, side: str) -> list:
    p = prediction(variant)
    c = [x for x in CELLS if abs(p[x]) >= CFG["too_close"]]
    return [x for x in c if (p[x] > 0) == (side == "win")]


# ------------------------------------------------------------------ pieces of work
def pieces(split: str = SPLIT, n_paths: int = CFG["paths"]) -> list[tuple]:
    """(split, variant, cell, family, block). The final run uses test5; a practice run may use dev (D-092 section 6)."""
    return [(split, v, c, f, b) for f in ("bocpd", "rolling_merton", "trend") for v in VARIANTS for c in CELLS
            for b in range(n_paths // BLOCK)]


def piece_file(root: Path, piece) -> Path:
    _, v, c, f, b = piece
    return root / v / bd.cell_name(c) / f"{f}_{b}.npz"


def run_piece(args) -> None:
    root, piece = args
    split, v, c, f, b = piece
    out = piece_file(Path(root), piece)
    if out.exists():
        return
    sel = bd.load_selection()[bd.cell_name(c)][f]
    m = make_market(v, c, split, np.arange(b * BLOCK, (b + 1) * BLOCK))
    pi = bd.compute(m, f, sel)["pi"].astype(float)
    res = {"growth": bd.growth(pi, m), "fixed": bd.growth(np.full(pi.shape, best_constant(v, c)), m)}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as h:
        np.savez_compressed(h, **res)
    os.replace(tmp, out)


def load(root: Path, v: str, c, f: str, key: str, n_paths: int = CFG["paths"]) -> np.ndarray:
    parts = []
    for b in range(n_paths // BLOCK):
        with np.load(piece_file(root, (None, v, c, f, b))) as z:
            parts.append(z[key])
    return np.concatenate(parts)


# ------------------------------------------------------------------ results and pass rules (D-092)
def gains(root: Path, n_paths: int = CFG["paths"]) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        p = prediction(v)
        for c in CELLS:
            for f in FAMILIES:
                x = load(root, v, c, f, "growth", n_paths) - load(root, v, c, f, "fixed", n_paths)
                est, lo, hi = mean_ci(x, n_boot=MCFG.n_boot, ci=MCFG.ci, seed=MCFG.boot_seed)
                rows.append({"variant": v, "gap": c[0], "tau": c[1], "policy": f, "prediction": p[c],
                             "diff": float(est), "lo": float(lo), "hi": float(hi), "n": len(x)})
    return pd.DataFrame(rows)


def verdicts(g: pd.DataFrame) -> dict:
    out = {}
    for v in VARIANTS:
        win, lose = deciding(v, "win"), deciding(v, "lose")
        res = {}
        for f in FAMILIES:
            d = g[(g.variant == v) & (g.policy == f)].set_index(["gap", "tau"])
            n = {"win": sum(bool(d.loc[c, "lo"] > 0) for c in win), "lose": sum(bool(d.loc[c, "hi"] < 0) for c in lose)}
            ok = n["win"] >= len(win) - CFG["rules"]["misses"] and n["lose"] >= len(lose) - CFG["rules"]["misses"]
            r = d["diff"].to_numpy()
            pr = d["prediction"].to_numpy()
            res[f] = {"correct": n, "of": {"win": len(win), "lose": len(lose)}, "pass": bool(ok),
                      "corr": float(np.corrcoef(pr, r)[0, 1]), "mean_abs_error": float(np.abs(pr - r).mean())}
        k = sum(res[f]["pass"] for f in FAMILIES)
        out[v] = {"verdict": "supported" if k == 3 else "partly supported" if k else "not supported", "agents": res}
    return out
