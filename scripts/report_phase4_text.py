"""Tables and prose of docs/VALIDATION_PHASE4.md. Called by report_phase4.py; every number
comes from the saved results passed in."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from report_phase4 import LABEL, MLABEL, SCEN, fci, fv, get, regret_of, table

BASE = ["fixed_0.250", "rolling_merton_189", "hmm_online_189"]


def _agents_for(scen: str) -> list[str]:
    return BASE + (["hmm_true"] if scen.startswith("e2") else []) + ["rl", "rl_narrow"]


def gate_section(sel: dict, cfg4) -> str:
    g = sel["gate"]
    c = cfg4.raw["gate"]
    rows = [["mean abs(π − π*) over t ≥ 63", fv(g["policy_error"], 4), f"≤ {c['max_policy_error']}",
             "✓" if g["policy_error"] <= c["max_policy_error"] else "**✗**"],
            ["abs(mean π − mean π*)", fv(g["mean_gap"], 4), f"≤ {c['max_mean_gap']}",
             "✓" if g["mean_gap"] <= c["max_mean_gap"] else "**✗**"],
            ["mean π (agent / oracle)", f"{fv(g['mean_pi'])} / {fv(g['oracle_pi'])}", "", ""],
            ["share of decisions at 1.5 / at 0", f"{fv(g['share_at_upper'])} / {fv(g['share_at_lower'])}", "", ""]]
    return table(["quantity", "value", "criterion", ""], rows)


def selection_section(sel: dict, cfg4) -> str:
    scen = cfg4.raw["tuning"]["scenarios"]
    best = sel["selected"]
    rows = []
    for c in sel["candidates"]:
        cand = c["candidate"]
        mark = "**selected**" if cand == best else ""
        rows.append([cand["window"], f"{cand['learning_rate']:.0e}", f"{c['val_score']:+.5f}"]
                    + [f"{c['per_scenario'][s]:+.4f}" for s in scen] + [mark])
    return table(["L", "lr", "val score"] + scen + [""], rows)


def training_section(man: dict) -> str:
    rows = [[m["kind"], m["seed"], f"{m['timesteps']:,}" if m.get("timesteps") else "–",
             f"{m['episodes']:,}" if m.get("episodes") else "–", "yes" if m.get("resumed") else "no",
             f"`{m['file']}`"] for m in man["models"]]
    return table(["run", "training seed", "timesteps", "episodes", "resumed", "model"], rows)


def timing_section(d: dict, cfg4) -> tuple[str, bool]:
    t = d["timing"]
    if t.empty:
        return "No timing check results.", False
    rows, ok = [], True
    for tau in sorted(t.tau.unique()):
        sub = t[t.tau == tau]
        for _, r in sub.iterrows():
            passed = "" if r.agent != "rl" else ("✓" if r["pass"] else "**✗**")
            ok &= bool(r["pass"]) if r.agent == "rl" else True
            rows.append([tau, "RL, 5 seeds (two-level CI)" if r.agent == "rl" else r.agent,
                         fci(r.estimate, r.lo, r.hi, 4), passed])
    return table(["τ", "agent", "local dip in mean π [95% CI]", "pass"], rows), ok


def main_table(d: dict, scen: str, metrics: list[str], digits: dict | None = None) -> str:
    desc = d["desc"]
    digits = digits or {}
    rows = []
    for a in _agents_for(scen):
        row = [LABEL.get(a, a)]
        for m in metrics:
            mm = regret_of(scen) if m == "REGRET" else m
            e, lo, hi = get(desc, scen, a, mm)
            row.append(fci(e, lo, hi, digits.get(m, 3)))
        rows.append(row)
    head = ["agent"] + [MLABEL[regret_of(scen)] if m == "REGRET" else MLABEL[m] for m in metrics]
    return table(head, rows)


def latency_table(d: dict, scen: str) -> str:
    lat = d["latency"]
    sub = lat[lat.scenario == scen]
    if sub.empty:
        return ""
    rows = []
    for a in BASE + (["hmm_true"] if scen.startswith("e2") else []):
        r = sub[sub.agent == a]
        if not r.empty:
            rows.append([LABEL[a], fv(r.km_median.iloc[0], 0), fv(r.censoring_rate.iloc[0]), int(r.n.iloc[0])])
    rl = sub[sub.agent.str.startswith("rl_s")]
    if not rl.empty:
        rows.append(["RL seeds 0–4", ", ".join(fv(x, 0) for x in rl.km_median),
                     ", ".join(fv(x, 2) for x in rl.censoring_rate), int(rl.n.iloc[0])])
    nr = sub[sub.agent == "rl_narrow"]
    if not nr.empty:
        rows.append([LABEL["rl_narrow"], fv(nr.km_median.iloc[0], 0), fv(nr.censoring_rate.iloc[0]), int(nr.n.iloc[0])])
    return table(["agent", "latency KM median (steps)", "censoring rate", "paths"], rows)


def compare_table(d: dict) -> tuple[str, pd.DataFrame]:
    c = d["compare"]
    rows = []
    for s in SCEN:
        sub = c[c.scenario == s]
        for _, r in sub.iterrows():
            if r.practical_better:
                read = "**RL better**"
            elif r.strict_better:
                read = "RL better, below min effect"
            elif r.practical_worse:
                read = "RL worse"
            elif r.strict_worse:
                read = "RL worse, below min effect"
            else:
                read = "no clear difference"
            d_ = 2 if r.metric in ("cde_post",) else 4 if "regret" in r.metric else 3
            rows.append([s, MLABEL[r.metric], LABEL.get(r.best_baseline, r.best_baseline), fv(r.baseline_estimate, d_),
                         fci(r["diff"], r.lo, r.hi, d_), fv(r.min_effect, d_) if np.isfinite(r.min_effect) else "–",
                         read])
    return table(["scenario", "metric", "best non-learning agent", "its value", "RL − best [95% CI]", "min effect",
                  "reading"], rows), c


def tally(c: pd.DataFrame) -> dict:
    return {"n": len(c), "practical_better": int(c.practical_better.sum()), "strict_better": int(c.strict_better.sum()),
            "practical_worse": int(c.practical_worse.sum()), "strict_worse": int(c.strict_worse.sum())}


def h1_table(d: dict) -> str:
    h = d["h1"]
    rows = []
    for s in SCEN:
        if s == "e0_base" or s == "e1p_ctrl" and False:
            pass
        sub = h[h.scenario == s]
        for b in BASE:
            st = sub[(sub.baseline == b) & (sub.metric == "policy_error_steady")]
            po = sub[(sub.baseline == b) & (sub.metric == "post_err_mean")]
            if st.empty or po.empty:
                continue
            rows.append([s, LABEL[b], fci(st["diff"].iloc[0], st.lo.iloc[0], st.hi.iloc[0]),
                         fci(po["diff"].iloc[0], po.lo.iloc[0], po.hi.iloc[0])])
    return table(["scenario", "RL minus", "Δ steady-state error [95% CI]", "Δ post-shock error per step [95% CI]"], rows)


def spread_table(d: dict, metric_of) -> str:
    sp = d["spread"]
    rows = []
    for s in SCEN:
        sub = sp[sp.scenario == s]
        if sub.empty:
            continue
        row = [s]
        for m in ("policy_error_steady", "REGRET"):
            mm = metric_of(s) if m == "REGRET" else m
            vals = sub[(sub.metric == mm) & sub.agent.str.startswith("rl_s")].sort_values("agent")
            row.append(", ".join(fv(v, 3 if m != "REGRET" else 4) for v in vals.estimate))
            row.append(fv(vals.estimate.max() - vals.estimate.min(), 3 if m != "REGRET" else 4))
        rows.append(row)
    return table(["scenario", "steady error, seeds 0–4", "range", "expected regret, seeds 0–4", "range"], rows)


def narrow_table(d: dict) -> str:
    n = d["narrow"]
    rows = []
    for s in SCEN:
        sub = n[n.scenario == s]
        if sub.empty:
            continue
        row = [s]
        for m in ("policy_error_steady", "post_err_mean", "REGRET"):
            mm = regret_of(s) if m == "REGRET" else m
            r = sub[sub.metric == mm]
            row.append("–" if r.empty else fci(r["diff"].iloc[0], r.lo.iloc[0], r.hi.iloc[0], 4 if m == "REGRET" else 3))
        rows.append(row)
    return table(["scenario", "Δ steady error", "Δ post-shock error per step", "Δ expected regret"], rows)


def behaviour_table(d: dict) -> str:
    desc = d["desc"]
    rows = []
    for s in SCEN:
        row = [s]
        for a in ["rolling_merton_189", "hmm_online_189", "rl", "rl_narrow"]:
            e, _, _ = get(desc, s, a, "at_bound")
            t, _, _ = get(desc, s, a, "turnover")
            row.append(f"{fv(e, 2)} / {fv(t, 3)}")
        rows.append(row)
    return table(["scenario", "rolling Merton 189", "online HMM 189", "RL (5 seeds)", "RL narrow"], rows)


def write_report(d, cfg4, sel, man, res, tests, figs, git) -> str:
    raise NotImplementedError("prose is written once the results exist")
