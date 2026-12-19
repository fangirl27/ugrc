"""H4 in markets calibrated to 24 real indices (D-093).

    data        24 daily index series and the 13-week US T-bill rate, frozen in data/market/ (checksum in the manifest)
    calibrate   2-state Gaussian HMM with a separate variance per regime on each index's daily log excess returns
    markets     one E2 market per index: fitted regime drifts (+ r), volatilities and lengths; 1000 paths on `calib`
    prediction  the D-092 formula with the market's own average Sharpe ratio, pooled volatility and unequal lengths
    pieces      one block of paths of one market: rolling Merton, trend, BOCPD, their equal-weight average, the best
                constant allocation and the information-matched oracle, all scored by exact expected log growth
    verdicts    the D-093 rule

The calibration is written once to configs/calibrated_markets.yaml (scripts/run_calibrated.py --calibrate) and
committed before any agent runs on `calib`; every later step reads only that file.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bench import boundary as bd
from bench import boundary_robust as br
from bench.config import Config, _read_yaml, from_dict
from bench.diverse import MCFG
from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.filters import baum_welch
from bench.metrics.stats import mean_ci
from bench.optimize import mixture_optimum
from bench.oracle_matched import InfoMatchedOracle

ROOT = bd.ROOT
CFG = yaml.safe_load((ROOT / "configs" / "calibrated.yaml").read_text(encoding="utf-8"))
CFG_HASH = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()
DATA, MANIFEST = ROOT / "data" / "market" / "prices.parquet", ROOT / "data" / "market" / "manifest.json"
CALIBRATION = ROOT / "configs" / "calibrated_markets.yaml"
TICKERS = [t for group in CFG["tickers"].values() for t in group]
FAMILIES = ("rolling_merton", "trend", "bocpd")
SPLIT, PATHS, BLOCK = CFG["split"], CFG["paths"], bd.BLOCK
DT = 1.0 / 252
B = CFG["markets"]["burn_in"]


# ------------------------------------------------------------------ data
def check_data() -> str:
    """SHA-256 of the frozen data file; raises if it differs from the manifest."""
    sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    want = json.loads(MANIFEST.read_text(encoding="utf-8"))["sha256"]
    if sha != want:
        raise RuntimeError(f"{DATA.name} does not match its manifest (sha256 {sha[:12]} != {want[:12]})")
    return sha


def excess_returns(data: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Daily log excess returns of every index: log(S_k / S_{k-1}) minus the previous trading day's T-bill rate."""
    data = pd.read_parquet(DATA) if data is None else data
    rf = data[data.ticker == CFG["risk_free"]].set_index("date")["close"] / 100.0 / 252
    out = {}
    for t in TICKERS:
        s = data[data.ticker == t].set_index("date")["close"].sort_index()
        r = rf.reindex(rf.index.union(s.index)).ffill().reindex(s.index)
        x = np.diff(np.log(s.to_numpy(float))) - r.to_numpy(float)[:-1]
        if not np.all(np.isfinite(x)):
            raise RuntimeError(f"{t}: non-finite excess return")
        out[t] = x
    return out


# ------------------------------------------------------------------ calibration
def fit(x: np.ndarray) -> dict:
    """2-state Gaussian HMM with a separate variance per regime (D-093 section 2). Regime 0 = higher drift.
    Returns annual excess drifts, volatilities and expected lengths in days."""
    f = CFG["fit"]
    mu, s = x.mean(), x.std()
    starts = [(np.array([mu + 0.5 * g * s, mu - 0.5 * g * s]), np.array([[1 - q, q], [q, 1 - q]]))
              for q in f["starts"] for g in f["gaps"]]
    P = len(starts)
    res = baum_welch(np.broadcast_to(x, (P, len(x))), np.stack([a for a, _ in starts]), np.full((P, 2), x.var()),
                     np.stack([A for _, A in starts]), np.array([0.5, 0.5]), f["n_iter"],
                     np.full(P, f["var_floor_frac"] * x.var()), f["kappa"], DT, tol=1e-9)
    b = int(np.argmax(res.logpost))
    m, v, A = res.m[b], res.v[b], res.A[b]
    return {"mu_excess": (m / DT + 0.5 * v / DT).tolist(), "sigma": np.sqrt(v / DT).tolist(),
            "duration_days": (1.0 / (1.0 - np.diag(A))).tolist(), "logpost": float(res.logpost[b]), "n_returns": len(x)}


def stationary(duration_days) -> np.ndarray:
    d = np.asarray(duration_days, float)
    return d / d.sum()


def map_point(c: dict) -> dict:
    """d, tau (years), pooled volatility and average Sharpe ratio of a calibrated market (D-093 sections 4 and 5)."""
    p = stationary(c["duration_days"])
    mu, sig = np.asarray(c["mu_excess"]), np.asarray(c["sigma"])
    pool = float(np.sqrt(p @ sig**2))
    tau = float(np.mean(c["duration_days"]) / 252)
    d = float((mu[0] - mu[1]) / pool)
    return {"d": d, "tau": tau, "d2tau": d * d * tau, "sigma_pool": pool, "sharpe": float(p @ mu / pool)}


def predict_gain(d: float, dur_years, mean: float, hi: float, window_days: int,
                 n: int = CFG["prediction_paths"], seed: int = CFG["prediction_seed"]) -> float:
    """br.predict_general with the market's own average Sharpe ratio and limit (allocation x volatility)."""
    p = stationary(dur_years)
    a = {0: mean + p[1] * d, 1: mean - p[0] * d}
    X = br.window_moments(tuple(x * 252 for x in dur_years), window_days, n, seed)
    w = window_days / 252
    g = 0.0
    for s in (0, 1):
        est = a[1] + d * 0.5 * (1 + X[s])
        m1, m2 = bd.clipped_moments(est, 1.0 / np.sqrt(w), hi)
        g += p[s] * float(np.mean(a[s] * m1 - 0.5 * m2))
    abar = float(p @ np.array([a[0], a[1]]))
    c = min(max(abar, 0.0), hi)
    return g - (abar * c - 0.5 * c * c)


def predict(c: dict) -> tuple[float, int]:
    """(gain per year, window) at the best window of the H4 rolling-Merton grid."""
    q = map_point(c)
    dur = tuple(x / 252 for x in c["duration_days"])
    pi_max = float(_read_yaml(ROOT / "configs" / "_base.yaml")["portfolio"]["pi_max"])
    return max((predict_gain(q["d"], dur, q["sharpe"], pi_max * q["sigma_pool"], W), W)
               for W in bd.GRID["rolling_merton"])


def nearest_cell(d: float, tau: float):
    return min(bd.CELLS, key=lambda c: np.log(max(d, 1e-9) / c[0]) ** 2 + np.log(max(tau, 1e-9) / c[1]) ** 2)


def calibrate(returns: dict[str, np.ndarray]) -> dict:
    """Fits, map points, predictions and H4 settings of every market. Runs no agent and simulates no price."""
    out = {}
    for t in TICKERS:
        c = fit(returns[t])
        q = map_point(c)
        gain, W = predict(c)
        out[t] = c | q | {"prediction": float(gain), "window": int(W),
                          "cell": bd.cell_name(nearest_cell(q["d"], q["tau"]))}
    return out


def load_calibration(path: Path = CALIBRATION) -> dict:
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    if d["config_hash"] != CFG_HASH:
        raise ValueError("calibrated_markets.yaml was made under another calibrated.yaml")
    return d["markets"]


# ------------------------------------------------------------------ markets
def market_config(name: str, c: dict) -> Config:
    """E2 market with the calibrated regimes (D-093 section 3). Regime drifts are excess drift + r."""
    raw = _read_yaml(ROOT / "configs" / "_base.yaml")
    r = CFG["markets"]["r"]
    mu = [float(m + r) for m in c["mu_excess"]]
    sig = [float(s) for s in c["sigma"]]
    p0 = stationary(c["duration_days"]).tolist()
    i0 = int(p0[1] > p0[0])              # market.mu / sigma name the likelier starting state (config.validate); E2 paths
    raw["market"] |= {"r": r, "mu": mu[i0], "sigma": sig[i0], "n_steps": CFG["markets"]["n_steps"]}   # do not use them
    raw |= {"name": f"calib_{name}", "environment": "E2",
            "regime": {"mu": mu, "sigma": sig, "expected_duration": [float(x) for x in c["duration_days"]], "p0": p0}}
    return from_dict(raw)


def best_constant(cfg: Config) -> float:
    """The allocation that maximises the stationary mixture of expected log growth, clipped (D-093 section 6)."""
    g, m, pf = cfg.regime, cfg.market, cfg.portfolio
    p = stationary(g.expected_duration)
    return float(mixture_optimum(p[None, :], np.asarray(g.mu)[None, :], np.asarray(g.sigma)[None, :], m.r, m.dt,
                                 pf.pi_min, pf.pi_max, cfg.oracle.gh_nodes, cfg.oracle.xtol)[0])


def growth(pi, m: MarketPaths) -> np.ndarray:
    """(P,) yearly expected log growth given the true regime, averaged over t >= B; bd.growth, whose burn-in is B."""
    assert B == bd.B, "D-093 scores from the H4 burn-in"
    return bd.growth(pi, m)


# ------------------------------------------------------------------ pieces of work
def pieces(split: str = SPLIT, n_paths: int = PATHS) -> list[tuple]:
    return [(split, t, b) for t in TICKERS for b in range(n_paths // BLOCK)]


def piece_file(root: Path, piece) -> Path:
    _, t, b = piece
    return root / t.replace("^", "") / f"block_{b}.npz"


def run_piece(args) -> None:
    """All policies on one block of paths of one market; the file appears only when complete."""
    root, piece = args
    split, t, b = piece
    out = piece_file(Path(root), piece)
    if out.exists():
        return
    cal = load_calibration()[t]
    sel = bd.load_selection()[cal["cell"]]
    m = simulate(market_config(t, cal), split, paths=np.arange(b * BLOCK, (b + 1) * BLOCK))
    pi = {f: bd.compute(m, f, sel[f])["pi"].astype(float) for f in FAMILIES}
    res = {f: growth(pi[f], m) for f in FAMILIES}
    res["EW"] = growth(np.mean([pi[f] for f in FAMILIES], axis=0), m)
    res["fixed"] = growth(np.full(m.log_ret.shape, best_constant(m.cfg)), m)
    res["oracle"] = growth(InfoMatchedOracle(m.cfg).policy(m.prices)[0], m)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as h:
        np.savez_compressed(h, **res)
    os.replace(tmp, out)


def load(root: Path, t: str, key: str, n_paths: int = PATHS) -> np.ndarray:
    parts = []
    for b in range(n_paths // BLOCK):
        with np.load(piece_file(root, (None, t, b))) as z:
            parts.append(z[key])
    return np.concatenate(parts)


# ------------------------------------------------------------------ results and pass rule (D-093 section 7)
def gains(root: Path, cal: dict, n_paths: int = PATHS) -> pd.DataFrame:
    rows = []
    for t in TICKERS:
        g = {k: load(root, t, k, n_paths) for k in (*FAMILIES, "EW", "fixed", "oracle")}
        oracle_gain = float((g["oracle"] - g["fixed"]).mean())
        best = max(FAMILIES, key=lambda f: g[f].mean())
        for f in (*FAMILIES, "EW"):
            est, lo, hi = mean_ci(g[f] - g["fixed"], n_boot=MCFG.n_boot, ci=MCFG.ci, seed=MCFG.boot_seed)
            rows.append({"ticker": t, "policy": f, "prediction": cal[t]["prediction"], "diff": float(est),
                         "lo": float(lo), "hi": float(hi), "oracle_gain": oracle_gain,
                         "capture": float(est) / oracle_gain if oracle_gain > 0 else np.nan, "n": len(g[f])})
        est, lo, hi = mean_ci(g["EW"] - g[best], n_boot=MCFG.n_boot, ci=MCFG.ci, seed=MCFG.boot_seed)
        rows.append({"ticker": t, "policy": "EW_vs_best_single", "prediction": cal[t]["prediction"], "diff": float(est),
                     "lo": float(lo), "hi": float(hi), "oracle_gain": oracle_gain, "capture": np.nan,
                     "n": len(g["EW"]), "best_single": best})
    return pd.DataFrame(rows)


def side(prediction: float) -> str | None:
    if abs(prediction) < CFG["too_close"]:
        return None
    return "win" if prediction > 0 else "lose"


def verdicts(g: pd.DataFrame) -> dict:
    R = CFG["rules"]
    agents = {}
    for f in FAMILIES:
        d = g[g.policy == f]
        n, ok = {"win": 0, "lose": 0}, {"win": 0, "lose": 0}
        for _, r in d.iterrows():
            s = side(r.prediction)
            if s is None:
                continue
            n[s] += 1
            ok[s] += bool(r.lo > 0) if s == "win" else bool(r.hi < 0)
        judged = [s for s in ("win", "lose") if n[s] >= R["min_side"]]
        tot, cor = sum(n[s] for s in judged), sum(ok[s] for s in judged)
        if not judged:
            word = "not judged"
        else:
            word = "supported" if cor / tot >= R["min_correct_share"] else "not supported"
        pr, res = d.prediction.to_numpy(), d["diff"].to_numpy()
        agents[f] = {"verdict": word, "correct": ok, "of": n, "judged_sides": judged,
                     "corr": float(np.corrcoef(pr, res)[0, 1]), "mean_abs_error": float(np.abs(pr - res).mean())}
    k = sum(a["verdict"] == "supported" for a in agents.values())
    if all(a["verdict"] == "not judged" for a in agents.values()):
        overall = "not judged"
    else:
        overall = "supported" if k == len(FAMILIES) else "partly supported" if k else "not supported"
    return {"overall": overall, "agents": agents}
