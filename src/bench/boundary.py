"""When does adapting to a changing market pay? The H4 experiment of D-087.

    markets     25 two-regime markets: Sharpe ratio gap d, expected regime length tau
    prediction  expected gain of a clipped rolling Merton rule over the best fixed allocation, without simulation
    pieces      one agent setting on one block of paths; saved one by one, so a run can be stopped at any time
    tables      settings chosen on train, then gains against the fixed allocation with paired bootstrap intervals
    verdicts    the H4a, H4b and H4c rules, as pure functions of the gain table
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import ive
from scipy.stats import norm

from bench.agents import make_agent
from bench.agents.diverse_config import make_diverse_agent
from bench.config import Config, _read_yaml, from_dict
from bench.diverse import ACFG, BASE5, DCFG, MCFG, _Recorder
from bench.ensemble import run_observed
from bench.ensemble.ewstats import auroc_boot_stratified, ci, fit_logit, resample_counts
from bench.ensemble.signals import cusum_mean, cusum_var, rolling_vol
from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.metrics.stats import mean_ci
from bench.oracle import continuous_growth
from bench.oracle_matched import InfoMatchedOracle
from bench.phase3 import detection_labels, feature_matrix, load_configs
from bench.portfolio import run_agent

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "configs" / "boundary.yaml").read_text(encoding="utf-8"))
CFG_HASH = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()
SELECTION = ROOT / "configs" / "boundary_selection.yaml"

B, BLOCK = CFG["burn_in"], CFG["block"]
GRID = CFG["agents"]
ADAPTIVE = ("rolling_merton", "trend", "bocpd", "hmm_online")
CELLS = [(d, tau) for d in CFG["markets"]["gaps"] for tau in CFG["markets"]["durations"]]
PREDICTION = dict(zip(CELLS, (x for row in CFG["prediction"] for x in row)))
_SEEN = {tuple(c) for c in CFG["seen_on_dev"]}


def cell_name(cell) -> str:
    return f"gap{cell[0]:g}_tau{cell[1]:g}"


def deciding(side: str) -> list:
    """Markets that count towards a verdict: 'win', 'lose', or 'strong' (the H4c ones)."""
    c = [x for x in CELLS if x not in _SEEN and abs(PREDICTION[x]) >= CFG["too_close"]]
    if side == "strong":
        return [x for x in c if PREDICTION[x] >= CFG["rules"]["h4c"]["min_prediction"]]
    return [x for x in c if (PREDICTION[x] > 0) == {"win": True, "lose": False}[side]]


def market_config(cell) -> Config:
    d, tau = cell
    raw = _read_yaml(ROOT / "configs" / "_base.yaml")
    half = 0.5 * d * raw["market"]["sigma"]
    mu = [CFG["markets"]["mean_drift"] + half, CFG["markets"]["mean_drift"] - half]
    length = tau * raw["market"]["steps_per_year"]
    raw["market"] |= {"mu": mu[0], "n_steps": CFG["markets"]["n_steps"]}
    raw |= {"name": cell_name(cell), "environment": "E2",
            "regime": {"mu": mu, "sigma": [raw["market"]["sigma"]] * 2, "expected_duration": [length, length],
                       "p0": [0.5, 0.5]}}
    return from_dict(raw)


# ------------------------------------------------------------------ the prediction (D-087 section 4)
def window_average(a: float, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of X = mean of s(u) over a window, given s = +1 at its end. s is a symmetric +-1 Markov
    chain and a = (window length) / (expected regime length). X = 1 with probability exp(-a) (no switch); otherwise
    it has the Goldstein-Kac density, integrated here over x = cos(phi)."""
    z, w = np.polynomial.legendre.leggauss(n)
    phi, w = 0.5 * np.pi * (z + 1), 0.5 * np.pi * w
    s = a * np.sin(phi)
    dens = 0.5 * a * np.exp(s - a) * (ive(0, s) * np.sin(phi) + ive(1, s) * (1 + np.cos(phi)))
    return np.append(np.cos(phi), 1.0), np.append(w * dens, np.exp(-a))


def clipped_moments(m, s: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """E[Y] and E[Y^2] for Y = clip(N(m, s^2), 0, hi). hi = inf means no limits at all, not even at 0."""
    m = np.asarray(m, float)
    if np.isinf(hi):
        return m, m * m + s * s
    lo, up = -m / s, (hi - m) / s
    P, fl, fu, above = norm.cdf(up) - norm.cdf(lo), norm.pdf(lo), norm.pdf(up), norm.sf(up)
    return (m * P + s * (fl - fu) + hi * above,
            (m * m + s * s) * P + 2 * m * s * (fl - fu) + s * s * (lo * fl - up * fu) + hi * hi * above)


def predicted_gain(d: float, tau: float, window: float, mean: float = 0.25, hi: float = 0.3) -> float:
    """Yearly growth of rolling Merton (window in years) minus that of the best fixed allocation.
    Units: allocation x volatility, so `mean` is the average Sharpe ratio and `hi` the upper limit x volatility."""
    x, w = window_average(window / tau)
    g = 0.0
    for s in (1.0, -1.0):
        m1, m2 = clipped_moments(mean + 0.5 * s * d * x, 1.0 / np.sqrt(window), hi)
        g += 0.5 * float(w @ ((mean + 0.5 * s * d) * m1 - 0.5 * m2))
    c = mean if np.isinf(hi) else min(max(mean, 0.0), hi)
    return g - (mean * c - 0.5 * c * c)


def predict(cell) -> tuple[float, int]:
    """(gain, window in days) at the best window of the grid."""
    m = market_config(cell).market
    mean, hi = (CFG["markets"]["mean_drift"] - m.r) / m.sigma, _pi_max() * m.sigma
    return max((predicted_gain(*cell, W / m.steps_per_year, mean, hi), W) for W in GRID["rolling_merton"])


def _pi_max() -> float:
    return market_config(CELLS[0]).portfolio.pi_max


# ------------------------------------------------------------------ pieces of work
def blocks(n_paths: int) -> list[np.ndarray]:
    if n_paths % BLOCK:
        raise ValueError(f"the number of paths must be a multiple of {BLOCK}")
    return [np.arange(i, i + BLOCK) for i in range(0, n_paths, BLOCK)]


def pieces(split: str, settings: dict | None) -> list[tuple]:
    """(split, cell, family, value, block). settings None: the whole grid (train). Otherwise the chosen values plus the
    oracle. Slow agents come first, so the processes finish together."""
    out = []
    for fam in ("hmm_online", "bocpd", "rolling_merton", "trend") + (() if settings is None else ("oracle",)):
        for c in CELLS:
            vals = GRID[fam] if settings is None else [0] if fam == "oracle" else [settings[cell_name(c)][fam]]
            out += [(split, c, fam, v, b) for v in vals for b in range(CFG["splits"][split] // BLOCK)]
    return out


def piece_file(root: Path, piece) -> Path:
    _, cell, fam, v, b = piece
    return root / cell_name(cell) / f"{fam}_{v}_{b}.npz"


def growth(pi, m: MarketPaths) -> np.ndarray:
    """(P,) yearly log growth given the true drift, averaged over t >= B."""
    c = m.cfg.market
    return continuous_growth(pi, m.schedule.mu, m.schedule.sigma, c.r)[:, B:].mean(axis=1)


def compute(m: MarketPaths, fam: str, v) -> dict[str, np.ndarray]:
    """growth (P,), pi (P, T) and, where the agent has one, its warning signal (P, T)."""
    extra = {}
    if fam == "oracle":
        return {"growth": growth(InfoMatchedOracle(m.cfg).policy(m.prices)[0], m)}
    if fam == "hmm_online":
        rec = run_observed(m, make_agent(ACFG, fam, v, m.cfg))
        pi, extra = rec.rollout.pi, {"signal": rec.p_bear}
    elif fam == "bocpd":
        ag = _Recorder(make_diverse_agent(DCFG, fam, v, m.cfg))
        pi = run_agent(m, ag).pi
        extra = {"signal": np.stack(ag.p, axis=1)}
    elif fam == "trend":
        pi = run_agent(m, make_diverse_agent(DCFG, fam, v, m.cfg)).pi
    else:
        pi = run_agent(m, make_agent(ACFG, fam, v, m.cfg)).pi
    return {"growth": growth(pi, m), "pi": pi.astype(np.float32)} | {k: x.astype(np.float32) for k, x in extra.items()}


def run_piece(args) -> None:
    """Compute and save one piece. The file appears only when complete, so a stopped run leaves no half pieces."""
    root, piece = args
    split, cell, fam, v, b = piece
    f = piece_file(Path(root), piece)
    if f.exists():
        return
    out = compute(simulate(market_config(cell), split, paths=np.arange(b * BLOCK, (b + 1) * BLOCK)), fam, v)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as h:
        np.savez_compressed(h, **out)
    os.replace(tmp, f)


def load(root: Path, split: str, cell, fam: str, v, key: str) -> np.ndarray:
    """One array of a finished setting, blocks joined in path order."""
    parts = []
    for b in range(CFG["splits"][split] // BLOCK):
        with np.load(piece_file(root, (split, cell, fam, v, b))) as z:
            parts.append(z[key])
    return np.concatenate(parts)


# ------------------------------------------------------------------ choosing settings (train only)
def choose(scores: dict[str, dict]) -> dict:
    """scores[family][value] = mean growth. Best value per family (ties: first) and the best adaptive agent."""
    sel = {f: max(scores[f], key=lambda v: scores[f][v]) for f in GRID}
    return sel | {"best_single": max(ADAPTIVE, key=lambda f: scores[f][sel[f]])}


def select(root: Path) -> dict:
    out = {}
    for c in CELLS:
        m = simulate(market_config(c), "train", CFG["splits"]["train"])
        s = {f: {v: float(load(root, "train", c, f, v, "growth").mean()) for v in GRID[f]} for f in ADAPTIVE}
        s["fixed_mix"] = {v: float(growth(np.full(m.log_ret.shape, v), m).mean()) for v in GRID["fixed_mix"]}
        out[cell_name(c)] = choose(s)
    return out


def load_selection(path: Path = SELECTION) -> dict:
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    if d["boundary_config_hash"] != CFG_HASH:
        raise ValueError("boundary_selection.yaml was made under another boundary.yaml")
    return d["settings"]


# ------------------------------------------------------------------ results of one market
PAIRS = [(a, "fixed_mix") for a in (*ADAPTIVE, "EW", "EW_no_hmm", "oracle")] + [("EW", "best_single"),
                                                                               ("EW_no_hmm", "best_single")]


def gain_rows(cell, g: dict[str, np.ndarray], n_boot: int | None = None) -> list[dict]:
    """Paired differences in yearly growth. g maps every policy to (P,)."""
    rows = []
    for a, b in PAIRS:
        est, lo, hi = mean_ci(g[a] - g[b], n_boot=n_boot or MCFG.n_boot, ci=MCFG.ci, seed=MCFG.boot_seed)
        rows.append({"gap": cell[0], "tau": cell[1], "policy": a, "against": b, "prediction": PREDICTION[cell],
                     "value": float(g[a].mean()), "diff": float(est), "lo": float(lo), "hi": float(hi), "n": len(g[a])})
    return rows


def policies(root: Path, split: str, cell, sel: dict) -> tuple[MarketPaths, dict, dict]:
    """The market, (P, T) allocations of the four adaptive agents, and (P,) growth of every policy."""
    m = simulate(market_config(cell), split, CFG["splits"][split])
    pi = {f: load(root, split, cell, f, sel[f], "pi").astype(float) for f in ADAPTIVE}
    g = {f: load(root, split, cell, f, sel[f], "growth") for f in ADAPTIVE}
    g["fixed_mix"] = growth(np.full(m.log_ret.shape, sel["fixed_mix"]), m)
    g["EW"] = growth(np.mean([pi[f] for f in ADAPTIVE], axis=0), m)
    g["EW_no_hmm"] = growth(np.mean([pi[f] for f in ADAPTIVE if f != "hmm_online"], axis=0), m)
    g["best_single"] = g[sel["best_single"]]
    return m, pi, g


def _features(root: Path, split: str, cell, sel: dict, m: MarketPaths, pi: dict) -> tuple[np.ndarray, np.ndarray]:
    _, ew = load_configs()
    lr = m.log_ret
    sig = {"rolling_vol": rolling_vol(lr, ew.vol_window, m.cfg.market.dt),
           "cusum_mean": cusum_mean(lr, ew.cusum_ref_window, ew.cusum_min_ref, ew.cusum_k),
           "cusum_var": cusum_var(lr, ew.cusum_ref_window, ew.cusum_min_ref, ew.cusum_k),
           "hmm_p_bear": load(root, split, cell, "hmm_online", sel["hmm_online"], "signal").astype(float),
           "bocpd_recent": load(root, split, cell, "bocpd", sel["bocpd"], "signal").astype(float),
           "disagreement": np.std([pi[f] for f in ADAPTIVE], axis=0)}
    return feature_matrix(sig, BASE5 + ("disagreement",)), detection_labels(m, B, MCFG.ew_horizon, ew.detection_lag)[0]


def detection_row(train_root: Path, root: Path, split: str, cell, sel: dict, m: MarketPaths, pi: dict) -> dict:
    """Exploratory: does disagreement add to the five-signal model for bull -> bear switches? Fitted on train."""
    _, ew = load_configs()
    mt = simulate(market_config(cell), "train", CFG["splits"]["train"])
    Ft, lt = _features(train_root, "train", cell, sel, mt,
                       {f: load(train_root, "train", cell, f, sel[f], "pi").astype(float) for f in ADAPTIVE})
    F, lab = _features(root, split, cell, sel, m, pi)
    use, fit = lab >= 0, lt >= 0
    path, t = np.nonzero(use)
    C = resample_counts(m.n_paths, MCFG.n_boot, MCFG.boot_seed)
    feats, res = BASE5 + ("disagreement",), {}
    for name, k in (("base5", len(BASE5)), ("base5+D", len(feats))):
        lg = fit_logit(Ft[fit][:, :k], lt[fit].astype(float), feats[:k], ew.ridge)
        res[name] = auroc_boot_stratified(lg.score(F[use][:, :k]), lab[use], t, path, m.n_paths, C)
    res["D"] = auroc_boot_stratified(F[use][:, -1], lab[use], t, path, m.n_paths, C)
    lo, hi = ci(res["base5+D"].reps - res["base5"].reps, MCFG.ci)
    return {"gap": cell[0], "tau": cell[1]} | {f"auroc_{k}": v.estimate for k, v in res.items()} | {
        "gain": res["base5+D"].estimate - res["base5"].estimate, "lo": lo, "hi": hi}


def analyse_cell(args) -> tuple[list[dict], dict]:
    train_root, root, split, cell, sel = args
    train_root, root = Path(train_root), Path(root)
    m, pi, g = policies(root, split, cell, sel)
    g["oracle"] = load(root, split, cell, "oracle", 0, "growth")
    return gain_rows(cell, g), detection_row(train_root, root, split, cell, sel, m, pi)


# ------------------------------------------------------------------ pass rules (D-087 section 6)
def _row(gains: pd.DataFrame, cell, policy: str, against: str) -> pd.Series:
    r = gains[(gains.gap == cell[0]) & (gains.tau == cell[1]) & (gains.policy == policy) & (gains.against == against)]
    if len(r) != 1 or not np.isfinite(r[["diff", "lo", "hi"]].to_numpy(float)).all():
        raise ValueError(f"need one finite row for {cell}, {policy} against {against}")
    return r.iloc[0]


def count_correct(gains: pd.DataFrame, policy: str) -> dict[str, int]:
    """Markets whose interval against the fixed allocation lies wholly on the predicted side of 0."""
    return {"win": sum(bool(_row(gains, c, policy, "fixed_mix")["lo"] > 0) for c in deciding("win")),
            "lose": sum(bool(_row(gains, c, policy, "fixed_mix")["hi"] < 0) for c in deciding("lose"))}


def verdicts(gains: pd.DataFrame) -> dict:
    R = CFG["rules"]
    n = {f: count_correct(gains, f) for f in ("rolling_merton", "trend", "bocpd")}

    def ok(f, rule):
        return n[f]["win"] >= rule["win"] and n[f]["lose"] >= rule["lose"]
    b = {f: ok(f, R["h4b"]) for f in ("trend", "bocpd")}
    worse = 0
    for c in deciding("strong"):
        r = _row(gains, c, "EW", "best_single")
        worse += bool(r["diff"] <= -R["h4c"]["min_effect"] and r["hi"] < 0)
    word = {True: "supported", False: "not supported"}
    return {"H4a": {"verdict": word[ok("rolling_merton", R["h4a"])], "correct": n["rolling_merton"]},
            "H4b": {"verdict": ("not supported", "partly supported", "supported")[sum(b.values())], "passes": b,
                    "correct": {f: n[f] for f in b}},
            "H4c": {"verdict": word[worse >= R["h4c"]["markets"]], "ensemble_worse": worse},
            "markets": {s: len(deciding(s)) for s in ("win", "lose", "strong")}}
