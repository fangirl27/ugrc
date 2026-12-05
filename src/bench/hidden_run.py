"""First run of the existing agents on E3 and E4 (D-089).

    pieces    one agent setting on one block of paths, saved one by one, so a run can be stopped at any time
    choose    per market and family, the grid value with the best mean train score (ties: the smaller value)
    tables    mean yearly score of every policy; differences from the fixed mix and from the information-matched
              oracle, paired by path with bootstrap intervals; share of the oracle's gain captured
    checks    K1 (the full-information oracle is never beaten on a path) and K2 (hmm_true = matched oracle)
Descriptive only: no verdicts (D-089 section 8).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bench.agents import FilterAgent, make_agent
from bench.agents.diverse_config import make_diverse_agent
from bench.config import Config, load_config
from bench.diverse import ACFG, DCFG, MCFG
from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.hidden_model import HiddenModel, run_full_info, run_matched, score
from bench.metrics.stats import mean_ci
from bench.portfolio import run_agent

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "configs" / "hidden_run.yaml").read_text(encoding="utf-8"))
CFG_HASH = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()
SELECTION = ROOT / "configs" / "hidden_selection.yaml"

B, BLOCK = CFG["burn_in"], CFG["block"]
GRID = CFG["agents"]
MARKETS = list(CFG["markets"])
ADAPTIVE = ("rolling_merton", "trend", "bocpd", "hmm_online")
POLICIES = ("fixed_mix", *ADAPTIVE, "EW", "EW_no_hmm", "hmm_true", "oracle_matched", "oracle_full")


def market_config(name: str) -> Config:
    return load_config(ROOT / "configs" / f"{name}.yaml")


# ------------------------------------------------------------------ pieces of work
def blocks(split: str) -> range:
    n = CFG["splits"][split]
    if n % BLOCK:
        raise ValueError(f"the number of paths must be a multiple of {BLOCK}")
    return range(n // BLOCK)


def pieces(split: str, settings: dict | None) -> list[tuple]:
    """(split, market, family, value, block). settings None: the whole grid (train). Otherwise the chosen values
    plus the oracles. Slow work first, so the processes finish together."""
    fams = ("hmm_online", "bocpd", "rolling_merton", "trend") + (() if settings is None else ("oracles",))
    out = []
    for fam in fams:
        for mk in MARKETS:
            vals = GRID[fam] if settings is None else [0] if fam == "oracles" else [settings[mk][fam]]
            out += [(split, mk, fam, v, b) for v in vals for b in blocks(split)]
    return out


def piece_file(root: Path, piece) -> Path:
    _, mk, fam, v, b = piece
    return root / mk / f"{fam}_{v}_{b}.npz"


def growth(pi, m: MarketPaths, md: HiddenModel) -> np.ndarray:
    """(P,) exact expected log growth per year given the full-information state, averaged over days t >= B."""
    return score(pi, m.schedule.regime, md, m.cfg)[:, B:].mean(axis=1) / m.cfg.market.dt


def compute(m: MarketPaths, fam: str, v) -> dict[str, np.ndarray]:
    md = HiddenModel.from_config(m.cfg)
    if fam == "oracles":
        full = run_full_info(m, md)
        matched, _ = run_matched(m, md)
        ht = run_agent(m, FilterAgent(md.regime_model(), m.cfg.oracle.gh_nodes, m.cfg.oracle.xtol)).pi
        return {"oracle_full": growth(full, m, md), "oracle_matched": growth(matched, m, md),
                "hmm_true": growth(ht, m, md), "k2": np.abs(ht - matched).max(axis=1)}
    if fam in ("trend", "bocpd"):
        agent = make_diverse_agent(DCFG, fam, v, m.cfg)
    else:
        agent = make_agent(ACFG, fam, v, m.cfg)
    pi = run_agent(m, agent).pi
    return {"growth": growth(pi, m, md), "pi": pi.astype(np.float32)}


def run_piece(args) -> None:
    """Compute and save one piece. The file appears only when complete, so a stopped run leaves no half pieces."""
    root, piece = args
    split, mk, fam, v, b = piece
    f = piece_file(Path(root), piece)
    if f.exists():
        return
    out = compute(simulate(market_config(mk), split, paths=np.arange(b * BLOCK, (b + 1) * BLOCK)), fam, v)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as h:
        np.savez_compressed(h, **out)
    os.replace(tmp, f)


def load(root: Path, split: str, mk: str, fam: str, v, key: str) -> np.ndarray:
    parts = []
    for b in blocks(split):
        with np.load(piece_file(root, (split, mk, fam, v, b))) as z:
            parts.append(z[key])
    return np.concatenate(parts)


def fixed_growth(m: MarketPaths, value: float) -> np.ndarray:
    return growth(np.full(m.log_ret.shape, float(value)), m, HiddenModel.from_config(m.cfg))


# ------------------------------------------------------------------ choosing settings (train only)
def choose(scores: dict[str, dict]) -> dict:
    """scores[family][value] = mean growth. Best value per family (ties: the first, i.e. smaller) and the best
    adaptive agent."""
    sel = {f: max(scores[f], key=lambda v: scores[f][v]) for f in GRID}
    return sel | {"best_single": max(ADAPTIVE, key=lambda f: scores[f][sel[f]])}


def train_scores(root: Path, mk: str) -> dict[str, dict]:
    m = simulate(market_config(mk), "train", CFG["splits"]["train"])
    s = {f: {v: float(load(root, "train", mk, f, v, "growth").mean()) for v in GRID[f]} for f in ADAPTIVE}
    s["fixed_mix"] = {v: float(fixed_growth(m, v).mean()) for v in GRID["fixed_mix"]}
    return s


def select(root: Path) -> dict:
    return {mk: choose(train_scores(root, mk)) for mk in MARKETS}


def load_selection(path: Path = SELECTION) -> dict:
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    if d["config_hash"] != CFG_HASH:
        raise ValueError("hidden_selection.yaml was made under another hidden_run.yaml")
    return d["settings"]


# ------------------------------------------------------------------ results of one market
def policies(root: Path, split: str, mk: str, sel: dict) -> tuple[dict, dict]:
    """(P,) growth of every policy, and the K2 deviations (P,)."""
    m = simulate(market_config(mk), split, CFG["splits"][split])
    md = HiddenModel.from_config(m.cfg)
    pi = {f: load(root, split, mk, f, sel[f], "pi").astype(float) for f in ADAPTIVE}
    g = {f: load(root, split, mk, f, sel[f], "growth") for f in ADAPTIVE}
    g["fixed_mix"] = fixed_growth(m, sel["fixed_mix"])
    g["EW"] = growth(np.mean([pi[f] for f in ADAPTIVE], axis=0), m, md)
    g["EW_no_hmm"] = growth(np.mean([pi[f] for f in ADAPTIVE if f != "hmm_online"], axis=0), m, md)
    for k in ("hmm_true", "oracle_matched", "oracle_full"):
        g[k] = load(root, split, mk, "oracles", 0, k)
    g["best_single"] = g[sel["best_single"]]
    return g, load(root, split, mk, "oracles", 0, "k2")


def _ci(x: np.ndarray) -> tuple[float, float, float]:
    est, lo, hi = mean_ci(x, n_boot=MCFG.n_boot, ci=MCFG.ci, seed=MCFG.boot_seed)
    return float(est), float(lo), float(hi)


def table(mk: str, g: dict, sel: dict) -> list[dict]:
    gain = g["oracle_matched"].mean() - g["fixed_mix"].mean()
    rows = []
    for p in POLICIES:
        v = _ci(g[p])
        d_fix, d_match = _ci(g[p] - g["fixed_mix"]), _ci(g[p] - g["oracle_matched"])
        rows.append({"market": mk, "policy": p, "setting": str(sel.get(p, "")), "score": v[0], "score_lo": v[1],
                     "score_hi": v[2], "vs_fixed": d_fix[0], "vs_fixed_lo": d_fix[1], "vs_fixed_hi": d_fix[2],
                     "vs_matched": d_match[0], "vs_matched_lo": d_match[1], "vs_matched_hi": d_match[2],
                     "share_of_matched_gain": float((g[p].mean() - g["fixed_mix"].mean()) / gain),
                     "n": len(g[p])})
    for p in ("EW", "EW_no_hmm"):
        d = _ci(g[p] - g["best_single"])
        rows.append({"market": mk, "policy": f"{p}_minus_best_single", "setting": str(sel["best_single"]), "score": d[0],
                     "score_lo": d[1], "score_hi": d[2], "n": len(g[p])})
    d = _ci(g["oracle_full"] - g["oracle_matched"])
    rows.append({"market": mk, "policy": "value_of_information", "setting": "", "score": d[0], "score_lo": d[1],
                 "score_hi": d[2], "n": len(g["oracle_full"]),
                 "share_of_matched_gain": float(gain / (g["oracle_full"].mean() - g["fixed_mix"].mean()))})
    return rows


def checks(g: dict, k2: np.ndarray) -> dict:
    """K1 and K2 of D-089 section 7."""
    worst = {p: float((g["oracle_full"] - g[p]).min()) for p in POLICIES if p != "oracle_full"}
    k1 = min(worst.values())
    return {"K1": {"passed": bool(k1 >= -CFG["checks"]["k1_tol"]), "min_full_minus_policy_per_path": k1,
                   "by_policy": worst},
            "K2": {"passed": bool(k2.max() <= CFG["checks"]["k2_tol"]), "max_abs_diff": float(k2.max())}}


def analyse(args) -> tuple[list[dict], dict]:
    root, split, mk, sel = args
    g, k2 = policies(Path(root), split, mk, sel)
    return table(mk, g, sel), checks(g, k2)
