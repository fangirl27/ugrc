"""O3 ranked benchmark (D-091 section 2): every price-only policy, ranked per market on two measures, with tiers.

    python scripts/benchmark_o3.py            -> evals/benchmark_o3/, then docs/8_ranked_benchmark.md

Built only from saved allocations: the diverse-agent run on test2 (11 markets) and the E3/E4 run on test4. Markets and
oracles are recomputed from their seeds; nothing is re-run or re-tuned. Needs the local runs/ folders of those runs.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bench import hidden_run as hr  # noqa: E402
from bench.config import load_config  # noqa: E402
from bench.diverse import MCFG, code_state  # noqa: E402
from bench.env import simulate  # noqa: E402
from bench.hidden_model import HiddenModel, run_full_info, run_matched, score  # noqa: E402
from bench.io import _versions  # noqa: E402
from bench.metrics.stats import mean_ci  # noqa: E402
from bench.oracle import FullInfoOracle, expected_log_growth  # noqa: E402
from bench.portfolio import run_oracle  # noqa: E402

DIVERSE_RUN = "diverse_test2_20261204T003204Z"
DIVERSE_MARKETS = ["e0_base", "e1_drift", "e1_vol", "e1_jump", "e1_crash", "e1_drift_random", "e2a_regime", "e2b_regime",
                   "e1p_ctrl", "e1p_drift", "e1p_vol"]
DIVERSE_B = 189
MEASURES = {"decision": "mean |pi - pi_ref| over the scored days (lower is better)",
            "outcome": "exact expected log growth per year over the scored days (higher is better)"}
OUT = ROOT / "evals" / "benchmark_o3"


# ------------------------------------------------------------------ the tier rule
def tiers(x: dict[str, np.ndarray], lower_better: bool, n_boot: int = MCFG.n_boot) -> pd.DataFrame:
    """x maps policy -> (P,) per-path values, paired by path. The best remaining policy leads the next tier; every
    remaining policy whose paired 95% bootstrap interval for (policy - leader) contains 0 joins it."""
    left, rows, tier = dict(x), [], 1
    sign = 1.0 if lower_better else -1.0
    while left:
        leader = min(left, key=lambda p: (sign * left[p].mean(), p))
        joined = []
        for p in sorted(left, key=lambda p: sign * left[p].mean()):
            if p == leader:
                d = (0.0, 0.0, 0.0)
            else:
                est, lo, hi = mean_ci(left[p] - left[leader], n_boot=n_boot, ci=MCFG.ci, seed=MCFG.boot_seed)
                d = (float(est), float(lo), float(hi))
            if p == leader or d[1] <= 0.0 <= d[2]:
                joined.append(p)
                rows.append({"policy": p, "tier": tier, "leader": leader, "vs_leader": d[0], "vs_leader_lo": d[1],
                             "vs_leader_hi": d[2]})
        for p in joined:
            del left[p]
        tier += 1
    return pd.DataFrame(rows)


def rank_market(market: str, env: str, values: dict[str, dict[str, np.ndarray]], refs: dict[str, dict[str, np.ndarray]],
                B: int, n_paths: int, n_boot: int = MCFG.n_boot) -> pd.DataFrame:
    """values[measure][policy] = (P,) for ranked policies; refs likewise for reference lines (not ranked)."""
    out = []
    for meas, lower in (("decision", True), ("outcome", False)):
        t = tiers(values[meas], lower, n_boot).set_index("policy")
        for p, v in list(values[meas].items()) + list(refs.get(meas, {}).items()):
            est, lo, hi = mean_ci(v, n_boot=n_boot, ci=MCFG.ci, seed=MCFG.boot_seed)
            row = {"market": market, "environment": env, "measure": meas, "policy": p, "value": float(est),
                   "lo": float(lo), "hi": float(hi), "scored_from": B, "n_paths": n_paths}
            if p in t.index:
                row |= t.loc[p].to_dict()
            else:
                row |= {"tier": 0, "leader": "", "vs_leader": np.nan, "vs_leader_lo": np.nan, "vs_leader_hi": np.nan}
            out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ the measures
def _chunks(P: int, size: int = 200):
    for s in range(0, P, size):
        yield slice(s, min(s + size, P))


def outcome_e01(pi: np.ndarray, m, B: int) -> np.ndarray:
    """(P,) exact expected log growth per year over t >= B, given the true current parameters (and scheduled jumps)."""
    c, sc = m.cfg, m.schedule
    out = np.empty(pi.shape[0])
    for sl in _chunks(pi.shape[0]):
        g = expected_log_growth(pi[sl, B:], sc.mu[sl, B:], sc.sigma[sl, B:], c.market.r, c.market.dt,
                                sc.log_jump[sl, B:], c.oracle.gh_nodes)
        out[sl] = g.mean(axis=1) / c.market.dt
    return out


def outcome_hidden(pi: np.ndarray, m, md: HiddenModel, B: int) -> np.ndarray:
    out = np.empty(pi.shape[0])
    for sl in _chunks(pi.shape[0]):
        out[sl] = score(pi[sl], m.schedule.regime[sl], md, m.cfg)[:, B:].mean(axis=1) / m.cfg.market.dt
    return out


def decision(pi: np.ndarray, ref: np.ndarray, B: int) -> np.ndarray:
    return np.abs(pi[:, B:] - ref[:, B:]).mean(axis=1)


def matched_in_blocks(m, md: HiddenModel, block: int = 125) -> np.ndarray:
    out = np.empty(m.log_ret.shape)
    for s in range(0, m.n_paths, block):
        sub = type("M", (), {"cfg": m.cfg, "log_ret": m.log_ret[s:s + block]})()
        out[s:s + block] = run_matched(sub, md)[0]
    return out


# ------------------------------------------------------------------ the two sources
def diverse_market(name: str, runs: Path, n_boot: int = MCFG.n_boot) -> pd.DataFrame:
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    df = pd.read_parquet(runs / DIVERSE_RUN / f"{name}.parquet").sort_values(["path", "t"], kind="stable")
    paths = np.unique(df.path.to_numpy())
    T = cfg.market.n_steps
    pols = [c[3:] for c in df.columns if c.startswith("pi:")]
    pi = {p: df[f"pi:{p}"].to_numpy(float).reshape(len(paths), T) for p in pols}
    m = simulate(cfg, "test2", paths=paths)
    full = run_oracle(m, FullInfoOracle(cfg)).pi
    if cfg.regime is not None:
        md = HiddenModel.from_config(cfg)
        ref, refname = matched_in_blocks(m, md), "oracle_matched"
        out_fn = lambda a: outcome_hidden(a, m, md, DIVERSE_B)   # noqa: E731
    else:
        ref, refname = full, "oracle_full"
        out_fn = lambda a: outcome_e01(a, m, DIVERSE_B)          # noqa: E731
    values = {"decision": {p: decision(a, ref, DIVERSE_B) for p, a in pi.items()},
              "outcome": {p: out_fn(a) for p, a in pi.items()}}
    refs = {"outcome": {"oracle_full": out_fn(full)}}
    if refname == "oracle_matched":
        refs["outcome"]["oracle_matched"] = out_fn(ref)
        refs["decision"] = {"oracle_full": decision(full, ref, DIVERSE_B)}
    return rank_market(name, cfg.environment, values, refs, DIVERSE_B, len(paths), n_boot)


def hidden_market(name: str, runs: Path, sel: dict, n_boot: int = MCFG.n_boot) -> pd.DataFrame:
    cfg = hr.market_config(name)
    root = runs / "hidden_test4"
    n = hr.CFG["splits"]["test4"]
    m = simulate(cfg, "test4", n)
    md = HiddenModel.from_config(cfg)
    s = sel[name]
    pi = {f"{f}_{s[f]}": hr.load(root, "test4", name, f, s[f], "pi").astype(float) for f in hr.ADAPTIVE}
    ad = list(pi.values())
    pi["EW"] = np.mean(ad, axis=0)
    pi["EW_no_hmm"] = np.mean([a for k, a in pi.items() if not k.startswith(("hmm_online", "EW"))], axis=0)
    pi[f"fixed_{s['fixed_mix']:.3f}"] = np.full(m.log_ret.shape, float(s["fixed_mix"]))
    ref, full = matched_in_blocks(m, md), run_full_info(m, md)
    B = hr.B
    values = {"decision": {p: decision(a, ref, B) for p, a in pi.items()},
              "outcome": {p: outcome_hidden(a, m, md, B) for p, a in pi.items()}}
    refs = {"outcome": {"oracle_full": outcome_hidden(full, m, md, B), "oracle_matched": outcome_hidden(ref, m, md, B)},
            "decision": {"oracle_full": decision(full, ref, B)}}
    return rank_market(name, cfg.environment, values, refs, B, n, n_boot)


# ------------------------------------------------------------------ report
def tier_table(t: pd.DataFrame, measure: str) -> str:
    d = t[(t.measure == measure) & (t.tier > 0)]
    markets = list(dict.fromkeys(d.market))
    pols = sorted(d.policy.unique(), key=lambda p: (d[d.policy == p].tier.mean(), p))
    head = "| Policy | " + " | ".join(markets) + " | tier 1 in |\n|---|" + "---|" * (len(markets) + 1)
    lines = [head]
    for p in pols:
        cells, n1, n = [], 0, 0
        for mk in markets:
            r = d[(d.market == mk) & (d.policy == p)]
            if len(r):
                k = int(r.tier.iloc[0])
                cells.append(f"**{k}**" if k == 1 else str(k))
                n1, n = n1 + (k == 1), n + 1
            else:
                cells.append("")
        lines.append(f"| {p} | " + " | ".join(cells) + f" | {n1} of {n} |")
    return "\n".join(lines)


def detail(t: pd.DataFrame, market: str) -> str:
    out = []
    for meas, d in (("decision", 3), ("outcome", 4)):
        r = t[(t.market == market) & (t.measure == meas)].copy()
        r["k"] = r.tier.replace(0, 99)
        r = r.sort_values(["k", "value"], ascending=[True, meas == "decision"])
        out.append(f"*{meas}* ({MEASURES[meas]}): " + "; ".join(
            f"{'ref' if x.tier == 0 else 'T' + str(int(x.tier))} {x.policy} {x.value:.{d}f}" for x in r.itertuples()))
    return "\n\n".join(out)


def write_report(t: pd.DataFrame, meta: dict) -> str:
    s = [f"""# O3: ranked benchmark of every price-only policy (D-091)

Generated by `scripts/benchmark_o3.py` from `evals/benchmark_o3` (code commit `{meta['code']['commit'][:7]}`,
clean checkout: {meta['code']['clean']}). Sources: the saved allocations of the diverse-agent run on `test2` (11 markets,
2000 paths, scored from day {DIVERSE_B}) and of the E3/E4 run on `test4` (1000 paths, scored from day {hr.B}). Nothing was
re-run or re-tuned; markets and oracles were recomputed from their seeds.

**How to read it.** Each cell is a tier, per market and measure. The best policy leads tier 1; every policy whose paired
95% bootstrap interval for its difference from the leader contains 0 joins tier 1; the rule is repeated on the rest.
Tiers are not comparable across markets, and the two measures are never combined.

- **Decision quality:** {MEASURES['decision']}. pi_ref is the information-matched oracle in E2 to E4, the
  full-information oracle otherwise.
- **Outcome:** {MEASURES['outcome']}, given the full-information state.
- Ranked: policies that see only prices and do not know the model. Oracles are reference lines (`ref`) in the details.
- Settings are those chosen on `train` for each run. Policy names carry them (`rolling_merton_189` = 189-day window;
  `P2:alloc_iu_0.25` = allocator over population P2, D-081). Paths are not shared between the two sources.
- The `runs/` folders these tables come from are local and not in git; the tables are.

## Decision quality: tier per market

{tier_table(t, 'decision')}

## Outcome: tier per market

{tier_table(t, 'outcome')}

## What it shows

"""]
    s.append(SUMMARY + "\n## Values per market (tier, policy, value)\n")
    for mk in dict.fromkeys(t.market):
        s.append(f"\n### {mk} ({t[t.market == mk].environment.iloc[0]})\n\n{detail(t, mk)}\n")
    return "".join(s)


# Hand-written from the tables of the run in evals/benchmark_o3 (code 0708be8); re-check it if the run is repeated.
SUMMARY = """- **No policy leads everywhere.** Which policy is in tier 1 depends on the market, so a single overall rank would hide the
  main finding. That is why the table is per market and the two measures are never combined.
- **Outcome on the 11 `test2` markets:** the cautious disagreement-gated allocator `P2:alloc_gate_0.5` is in tier 1 in 7 of 11,
  all of them markets where the drift falls or a crash comes after day 252, so holding little pays. It is near the bottom in
  E0 (tier 17) and E2a (tier 16), where holding a lot pays. Tier 1 in the other four: `P3:alloc_ew` (E0), `fixed_0.250`
  (e1_vol), `P2:alloc_ew` (E2a) and `vol_target_0.05` (E2b).
- **Single learning agents** (rolling Merton, online HMM, trend) are in the bottom tiers for outcome in every `test2` market.
  On decision quality they lead only in E2b (trend and online HMM) and e1_jump (trend).
- **The two measures disagree.** Decision quality counts every miss linearly; growth barely punishes small misses and
  punishes large ones heavily (the flat top of the growth curve). In E2b, for example, trend_189 is in tier 1 for decision
  quality and tier 11 for outcome. `fixed_0.250` is in tier 1 for decision quality in 4 markets but for outcome in 1.
- **E3 and E4** repeat `docs/7_jumps_and_stochastic_vol.md`: the online HMM is alone in tier 1 in E3 on both measures, and the fixed mix
  1.25 is alone in tier 1 in E4 on both.
- **Quirk:** in e1_jump the full-information oracle's outcome (-0.046 a year) is below every ranked policy, because it knows
  the rules but not that the jump will come (D-004). Oracles are reference lines, not part of the ranking.
"""


def main() -> int:
    runs = ROOT / "runs"
    sel = hr.load_selection()
    parts = []
    for name in DIVERSE_MARKETS:
        print("ranking", name, flush=True)
        parts.append(diverse_market(name, runs))
    for name in hr.MARKETS:
        print("ranking", name, flush=True)
        parts.append(hidden_market(name, runs, sel))
    t = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / "ranking.parquet", index=False)
    meta = {"sources": {"diverse": DIVERSE_RUN, "hidden": "hidden_test4"}, "measures": MEASURES, "code": code_state(),
            "versions": _versions(), "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (ROOT / "docs" / "8_ranked_benchmark.md").write_text(write_report(t, meta), encoding="utf-8")
    print("written", OUT, "and docs/8_ranked_benchmark.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
