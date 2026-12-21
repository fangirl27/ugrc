"""Phase 3 experiments: full-information checkpoint (dev), H2 and H3 (test), precursor pair.

    python scripts/run_phase3.py [--workers 2]

Needs configs/phase3_selection.yaml (scripts/tune_phase3.py) and
configs/phase3_ew_calibration.yaml (scripts/calibrate_phase3_ew.py), both fixed on
train/val seeds before this script touches the test split. Test seeds are used once.

Writes, write-once:
  runs/phase3_<split>_<utc>_<scenario>_<hash>/   per-scenario parquet of every agent and
                                                 allocator decision, u, p_bear, signals, labels
  evals/<...>                                    Phase 1/2 evaluation of agents + allocators
  evals/phase3_results_<utc>/                    every table the report uses (parquet) and
                                                 the figure data (npz), plus meta.json
scripts/report_phase3.py turns the results directory into docs/4_combining_and_early_warning_H2_H3.md.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bench.ensemble import SIGNALS
from bench.ensemble.ewstats import Logit, auroc_boot, auroc_boot_stratified, ci, resample_counts
from bench.env import simulate
from bench.experiment import evaluate_phase2, load_scenario, primary_reference, references
from bench.io import _versions, git_state
from bench.metrics._shape import NO_SHOCK
from bench.metrics.config import load_metrics_config
from bench.metrics.early_warning import detection_delay
from bench.metrics.evaluate import write_evaluation
from bench.metrics.regret import expected_step_regret, expected_step_regret_mixture
from bench.metrics.risk import cvar
from bench.metrics.shock import km_median
from bench.metrics.stats import bootstrap, mean_ci
from bench.oracle_matched import RegimeModel
from bench.phase3 import (
    detection_labels, feature_matrix, hmm_true_record, load_best_agent, load_configs, load_phase3_selection,
    oracle_member_record, phase2_selection, population, run_allocator, selected, signals,
)

ROOT = Path(__file__).resolve().parents[1]
MCFG = load_metrics_config(ROOT / "configs" / "metrics.yaml")
CAL = yaml.safe_load((ROOT / "configs" / "phase3_ew_calibration.yaml").read_text(encoding="utf-8"))
H2_METRICS = ("policy_error_steady", "cde_post", "regret_terminal", "regret_exact")
X_NAMES = ("log_rolling_vol", "cusum_mean", "cusum_var", "hmm_p_bear", "disagreement", "disagreement_volnorm")
JUMPS = ("e1_jump", "e1_crash", "e1p_ctrl", "e1p_drift", "e1p_vol")


def _bs():
    return dict(n_boot=MCFG.n_boot, ci=MCFG.ci, seed=MCFG.boot_seed)


def _regret_exact(m, refs, ref, pis, B: int) -> np.ndarray:
    """(P, A) per-path exact expected regret vs the primary reference over t >= B
    (D-012, D-024, D-069)."""
    cfg = m.cfg
    if refs.q is not None:
        md = RegimeModel.from_config(cfg)
        r = expected_step_regret_mixture(pis, ref.pi, refs.q, md.mu, md.sigma, cfg.market.r, cfg.market.dt,
                                         cfg.oracle.gh_nodes)
    else:
        s = m.schedule
        r = expected_step_regret(pis, ref.pi, s.mu, s.sigma, s.log_jump, cfg.market.r, cfg.market.dt,
                                 cfg.oracle.gh_nodes)
    return r[:, B:].sum(axis=1)


# ============================================================================ checkpoint (dev)
def checkpoint(name: str, n: int | None = None) -> dict:
    t0 = time.time()
    al, ew = load_configs()
    sel2, B = phase2_selection()
    sel3 = load_phase3_selection()
    cfg = load_scenario(name)
    m = simulate(cfg, "dev", n or al.n_dev)
    refs = references(m)
    ref_name = primary_reference(cfg)
    ref = refs.rollouts[ref_name]
    pop = population(m, sel2, ew)
    if cfg.regime is not None:
        member = hmm_true_record(m)
    else:
        member = oracle_member_record(refs.rollouts["oracle_full"])
    popc = pop.with_member("member", member)
    rows = []
    allocs = [run_allocator(m, popc, al, f, v) for f, v in selected(sel3)]
    pis = np.stack([member.rollout.pi] + [ro.pi for _, ro in allocs], axis=2)
    reg = _regret_exact(m, refs, ref, pis, B)                      # (P, 1 + n_alloc)
    member_err = float(np.abs(member.rollout.pi - ref.pi).max())
    lw_member = member.rollout.log_wealth[:, -1] - member.rollout.log_wealth[:, B]
    for j, (c, ro) in enumerate(allocs, start=1):
        term = lw_member - (ro.log_wealth[:, -1] - ro.log_wealth[:, B])   # paired regret vs the member, t >= B
        est, lo, hi = mean_ci(term, **_bs())
        e = np.abs(ro.pi - ref.pi)[:, B:].mean(axis=1)
        w_member = c.weights[:, B:, -1].mean()
        rows.append({"scenario": name, "allocator": c.name, "reference": ref_name, "member": member.name,
                     "member_max_err": member_err, "min_path_exact_regret": float(reg[:, j].min()),
                     "mean_exact_regret": float(reg[:, j].mean()),
                     "member_mean_exact_regret": float(reg[:, 0].mean()),
                     "terminal_vs_member": float(est[()]), "terminal_vs_member_lo": float(lo[()]),
                     "terminal_vs_member_hi": float(hi[()]), "policy_error_steady": float(e.mean()),
                     "weight_on_member": float(w_member),
                     "tested": name not in JUMPS,
                     "passes": bool(reg[:, j].min() >= -1e-10) if name not in JUMPS else None})
    print(f"  checkpoint {name:16s} in {time.time() - t0:6.1f}s", flush=True)
    return {"rows": rows}


# ============================================================================ test scenario
def _write_phase3_run(m, pop, allocs, sig, lab, extra: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "runs" / f"phase3_{m.split}_{stamp}_{m.cfg.name}_{m.cfg.short_hash}"
    out.mkdir(parents=True, exist_ok=False)
    P, T = m.n_paths, m.n_steps
    cols = {"path": np.repeat(m.paths, T), "t": np.tile(np.arange(T), P)}
    for f, r in zip(pop.families, pop.records):
        cols[f"pi:{f}"] = r.rollout.pi.ravel()
        cols[f"u:{f}"] = r.u.ravel()
    cols["p_bear"] = pop.p_bear.ravel()
    for c, ro in allocs:
        cols[f"pi:{c.name}"] = ro.pi.ravel()
        cols[f"logw:{c.name}"] = ro.log_wealth[:, :-1].ravel()
        for i, f in enumerate(pop.families):
            cols[f"w:{c.name}:{f}"] = c.weights[:, :, i].ravel()
        cols[f"gate:{c.name}"] = c.gate.ravel()
    for k, v in sig.items():
        cols[f"sig:{k}"] = v.ravel()
    cols["label_detection"] = lab.ravel()
    pd.DataFrame(cols).to_parquet(out / "phase3.parquet", index=False)
    meta = {"run_id": out.name, "created_utc": stamp, "config": m.cfg.to_dict(), "config_hash": m.cfg.hash,
            "split": m.split, "paths": [int(m.paths[0]), int(m.paths[-1])], "n_paths": P,
            "git": git_state(), "versions": _versions(), **extra}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def h2_rows(name: str, ev, agent_names: list[str], alloc_names: list[str], best: str) -> list[dict]:
    """Each allocator against `best`, the agent chosen ex ante on train seeds
    (configs/phase3_selection.yaml, D-074), not the best agent on the test split."""
    pp = ev.per_path
    AGENTS = tuple(agent_names)
    if best not in AGENTS:
        raise ValueError(f"ex-ante best agent {best!r} is not in the population {AGENTS}")
    rows = []
    for metric in H2_METRICS + ("cvar_crash",):
        if metric == "cvar_crash":
            loss = {a: -pp[pp.agent == a].sort_values("path").crash_return.to_numpy() for a in AGENTS + tuple(alloc_names)}
            if not np.isfinite(loss[AGENTS[0]]).any():
                continue
            val = {a: float(cvar(loss[a], MCFG.cvar_alpha, MCFG.min_tail_obs).value[0]) for a in loss}
        else:
            col = "regret_expected_matched" if (metric == "regret_exact" and "regret_expected_matched" in pp) \
                else ("regret_expected" if metric == "regret_exact" else metric)
            per = {a: pp[pp.agent == a].sort_values("path")[col].to_numpy(float) for a in AGENTS + tuple(alloc_names)}
            if not np.isfinite(per[AGENTS[0]]).any():
                continue
            val = {a: float(np.nanmean(per[a])) for a in per}
        best_test = min(AGENTS, key=lambda a: val[a])                 # reported only, never the comparator
        for a in alloc_names:
            if metric == "cvar_crash":
                est, lo, hi = bootstrap(lambda x: cvar(x, MCFG.cvar_alpha, MCFG.min_tail_obs).value[[0]]
                                        - cvar(x, MCFG.cvar_alpha, MCFG.min_tail_obs).value[[1]],
                                        np.stack([loss[a], loss[best]], axis=1), **_bs())
                n = int(np.isfinite(loss[a]).sum())
            else:
                d = per[a] - per[best]
                est, lo, hi = mean_ci(d, **_bs())
                n = int(np.isfinite(d).sum())
            est, lo, hi = (float(np.ravel(x)[0]) for x in (est, lo, hi))
            rows.append({"scenario": name, "metric": metric, "allocator": a, "allocator_value": val[a],
                         "best_agent": best, "best_rule": "ex ante, train", "best_value": val[best],
                         "best_agent_on_test": best_test, "diff": est, "lo": lo, "hi": hi, "n": n,
                         "verdict": "better" if hi < 0 else ("worse" if lo > 0 else "no clear difference"),
                         **{f"value:{fam}": val[ag] for fam, ag in zip(("fixed_mix", "rolling_merton", "hmm_online"),
                                                                        AGENTS)}})
    return rows


def model_scores(sig: dict) -> dict[str, np.ndarray]:
    """(P, T) linear predictor of every calibrated logistic model, NaN where a feature is."""
    F = feature_matrix(sig, X_NAMES)
    out = {}
    for mname, md in CAL["models"].items():
        lg = Logit.from_dict(md)
        idx = [X_NAMES.index(f) for f in lg.features]
        Fi = F[..., idx]
        ok = np.all(np.isfinite(Fi), axis=2)
        sc = np.full(ok.shape, np.nan)
        sc[ok] = lg.score(Fi[ok])
        out["model:" + mname] = sc
    return out


def auc_rows(name: str, cells: dict, P: int, negatives: str, cross_path_only: bool = False) -> list[dict]:
    """AUROC of every score with paired path-bootstrap CIs, comparing positives only
    with negatives at the same t (D-073). cells[k] = (score, label, t, path), 1-D."""
    C = resample_counts(P, MCFG.n_boot, MCFG.boot_seed)
    reps = {k: auroc_boot_stratified(sc, y, st, pth, P, C, cross_path_only) for k, (sc, y, st, pth) in cells.items()}
    rows = []
    for k, r in reps.items():
        lo, hi = ci(r.reps, MCFG.ci)
        row = {"scenario": name, "score": k, "auroc": r.estimate, "lo": lo, "hi": hi, "negatives": negatives}
        ref = "rolling_vol" if not k.startswith("model:") else None
        if ref:
            d = r.reps - reps[ref].reps
            row |= {"vs": ref, "diff": r.estimate - reps[ref].estimate, "diff_lo": ci(d, MCFG.ci)[0],
                    "diff_hi": ci(d, MCFG.ci)[1]}
        else:
            base = "model:base_hmm" if "base_hmm" in k else "model:base"
            if k != base:
                d = r.reps - reps[base].reps
                row |= {"vs": base, "diff": r.estimate - reps[base].estimate, "diff_lo": ci(d, MCFG.ci)[0],
                        "diff_hi": ci(d, MCFG.ci)[1]}
        rows.append(row)
    return rows


def within_cells(scores: dict, lab: np.ndarray) -> dict:
    """E2: positives and negatives from the scenario itself, compared at equal t."""
    P, T = lab.shape
    st, pth = np.tile(np.arange(T), P), np.repeat(np.arange(P), T)
    return {k: (v.ravel(), lab.ravel(), st, pth) for k, v in scores.items()}


def control_cells(pos: dict, ctrl_scores: dict) -> dict:
    """E1: positive cells of the shock scenario against the same (path, t) cells of the
    shock-free control (same Z draws), D-073. auc_rows then compares only pairs from
    different paths (cross_path_only), so no path meets its own counterfactual."""
    p, t = pos["path"], pos["t"]
    n = len(p)
    y = np.r_[np.ones(n, int), np.zeros(n, int)]
    return {k: (np.r_[v, ctrl_scores[k][p, t]], y, np.r_[t, t], np.r_[p, p]) for k, v in pos["vals"].items()}


def alarm_rows(name: str, sig: dict, lab: np.ndarray, event: np.ndarray, B: int, lag: int) -> list[dict]:
    """Alarm statistics at the val thresholds (D-041). A signal whose threshold was
    refused at calibration (null, D-070) gets no alarm statistics."""
    P, T = lab.shape
    rows = []
    for k in SIGNALS:
        thr = CAL["thresholds"].get(k)
        if thr is None:
            rows.append({"scenario": name, "signal": k, "threshold": np.nan,
                         "note": "no threshold: it could not fire at the target false-alarm rate (D-070)"})
            continue
        s = sig[k]
        alarm = np.isfinite(s) & (s > thr)
        neg = lab == 0
        row = {"scenario": name, "signal": k, "threshold": thr,
               "fa_cell_rate": float(alarm[neg].mean()) if neg.any() else np.nan,
               "fa_path_rate": float((alarm & neg).any(axis=1)[neg.any(axis=1)].mean()) if neg.any() else np.nan}
        if (event != NO_SHOCK).any():
            sB = np.where(np.arange(T)[None, :] >= B, s, np.nan)
            dd = detection_delay(sB, event, thr, lag)
            t_, c_ = dd.time[:, 0], dd.censored[:, 0]
            app = dd.applicable[:, 0]
            est, lo, hi = bootstrap(lambda t, c: np.array([km_median(t, c)]), t_[app], c_[app], **_bs())
            row |= {"delay_km_median": float(est[0]), "delay_lo": float(lo[0]), "delay_hi": float(hi[0]),
                    "censoring_rate": float(c_[app].mean()), "n_events": int(app.sum()),
                    "detected_within_h": float(((t_[app] < MCFG.ew_horizon) & ~c_[app]).mean())}
        rows.append(row)
    return rows


def event_profile(sig: dict, tau: np.ndarray, B: int, half: int = 63) -> dict:
    """Mean of each signal at offsets [-half, half) from tau, over paths with the whole window."""
    T = next(iter(sig.values())).shape[1]
    ok = (tau != NO_SHOCK) & (tau - half >= B) & (tau + half <= T)
    idx = tau[ok][:, None] + np.arange(-half, half)[None, :]
    rows = np.nonzero(ok)[0][:, None]
    return {k: np.nanmean(v[rows, idx], axis=0) for k, v in sig.items()} | {"n_paths": int(ok.sum())}


def test_scenario(name: str, split: str = "test", n: int | None = None, write: bool = True) -> dict:
    """split/n/write exist only for the dev-split smoke test; results use test, once."""
    t0 = time.time()
    al, ew = load_configs()
    sel2, B = phase2_selection()
    sel3 = load_phase3_selection()
    cfg = load_scenario(name)
    m = simulate(cfg, split, n or al.n_test)
    refs = references(m)
    pop = population(m, sel2, ew)
    allocs = [run_allocator(m, pop, al, f, v) for f, v in selected(sel3)]
    alloc_names = [c.name for c, _ in allocs]
    ev = evaluate_phase2(m, refs, pop.rollouts + [ro for _, ro in allocs], MCFG, B,
                         extra_meta={"phase": 3, "allocator_config_hash": al.hash, "phase3_selection": sel3,
                                     "phase2_selection": sel2, "split_note": "test, used once"})
    ev_dir = write_evaluation(ev.primary) if write else Path("not-written")
    if write and ev.vs_full is not None:
        write_evaluation(ev.vs_full, run_id=ev_dir.name + "_vs_full")
    sig = signals(m, pop, ew)
    lab, tau, dropped = detection_labels(m, B, MCFG.ew_horizon, ew.detection_lag)
    run_dir = Path("not-written") if not write else _write_phase3_run(m, pop, allocs, sig, lab, {"phase": 3, "allocator_config_hash": al.hash,
                                                            "early_warning_config_hash": ew.hash,
                                                            "phase3_selection": sel3, "burn_in": B,
                                                            "evaluation": ev_dir.name})
    summary = ev.primary.summary.assign(scenario=name, reference=ev.primary.meta["oracle"])
    best = dict(zip(pop.families, [r.name for r in pop.rollouts]))[load_best_agent()]
    h2 = h2_rows(name, ev.primary, [r.name for r in pop.rollouts], alloc_names, best)
    scores = {k: sig[k] for k in SIGNALS} | model_scores(sig)
    has_pos = bool((lab == 1).any())
    auc, pos, negatives = [], None, None
    auc_b2b, counts_b2b = [], None
    if has_pos and cfg.regime is not None:
        negatives = "within scenario, same t (primary event: bull to bear)"
        auc = auc_rows(name, within_cells(scores, lab), m.n_paths, negatives)
        # secondary, reported separately (D-078): recovery switches, bear to bull
        lab2, tau2, drop2 = detection_labels(m, B, MCFG.ew_horizon, ew.detection_lag, "bear_to_bull")
        if (lab2 == 1).any():
            auc_b2b = [r | {"event": "bear_to_bull"}
                       for r in auc_rows(name, within_cells(scores, lab2), m.n_paths, "within scenario, same t")]
        counts_b2b = {"scenario": name, "event": "bear_to_bull", "n_events": int((tau2 != NO_SHOCK).sum()),
                      "dropped_no_usable_change": drop2, "n_pos": int((lab2 == 1).sum()),
                      "n_neg_within": int((lab2 == 0).sum())}
    elif has_pos:                                                     # paired with the control in main()
        negatives = f"control {ew.detection_control}, same t, other paths"
        p_, t_ = np.nonzero(lab == 1)
        pos = {"path": p_, "t": t_, "vals": {k: v[p_, t_] for k, v in scores.items()}, "paths": m.paths}
    alarms = alarm_rows(name, sig, lab, tau, B, ew.detection_lag)
    out = {"name": name, "summary": summary, "h2": h2, "auc": auc, "alarms": alarms, "pos": pos,
           "auc_bear_to_bull": auc_b2b, "counts_bear_to_bull": counts_b2b,
           "control_scores": ({"scores": scores, "paths": m.paths} if name == ew.detection_control else None),
           "counts": {"scenario": name, "dropped_no_usable_change": dropped, "n_pos": int((lab == 1).sum()),
                      "n_neg_within": int((lab == 0).sum()), "auroc_negatives": negatives,
                      "n_events": int((tau != NO_SHOCK).sum()), "run": run_dir.name, "eval": ev_dir.name},
           "profile": event_profile(sig, tau, B) if (tau != NO_SHOCK).any() else None,
           "weights": {c.name: c.weights.mean(axis=0) for c, _ in allocs},
           "gate": {c.name: c.gate.mean(axis=0) for c, _ in allocs if c.name.startswith("alloc_gate")},
           "mean_pi": {**{f: r.rollout.pi.mean(axis=0) for f, r in zip(pop.families, pop.records)},
                       **{c.name: ro.pi.mean(axis=0) for c, ro in allocs},
                       "reference": refs.rollouts[primary_reference(cfg)].pi.mean(axis=0)}}
    if name.startswith("e1p_"):
        a, b = ew.precursor_window
        out["window"] = {k: v[:, a:b].copy() for k, v in sig.items()}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)           # all-NaN columns before warm-up
            out["series"] = {k: np.nanmean(v, axis=0) for k, v in sig.items()}
    print(f"  test {name:16s} in {time.time() - t0:6.1f}s", flush=True)
    return out


# ============================================================================ precursor pair (D-042)
def precursor(results: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    _, ew = load_configs()
    ctrl = results[ew.precursor_control]["window"]
    P, W = ctrl["rolling_vol"].shape
    C = resample_counts(P, MCFG.n_boot, MCFG.boot_seed)
    auc_rows, warn_rows = [], []
    for sc in ew.precursor_scenarios:
        lead = results[sc]["window"]
        reps = {}
        lab = np.concatenate([np.ones(P * W, int), np.zeros(P * W, int)])
        path = np.concatenate([np.repeat(np.arange(P), W)] * 2)
        for k in SIGNALS:
            reps[k] = auroc_boot(np.concatenate([lead[k].ravel(), ctrl[k].ravel()]), lab, path, P, C)
        for k, r in reps.items():
            lo, hi = ci(r.reps, MCFG.ci)
            row = {"scenario": sc, "signal": k, "auroc": r.estimate, "lo": lo, "hi": hi}
            for ref in ("rolling_vol", "cusum_mean"):
                d = r.reps - reps[ref].reps
                row |= {f"diff_{ref}": r.estimate - reps[ref].estimate, f"diff_{ref}_lo": ci(d, MCFG.ci)[0],
                        f"diff_{ref}_hi": ci(d, MCFG.ci)[1]}
            auc_rows.append(row)
            thr = CAL["thresholds"].get(k)
            if thr is None:                                       # refused at calibration (D-070)
                warn_rows.append({"scenario": sc, "signal": k, "warn_rate": np.nan, "control_rate": np.nan,
                                  "diff": np.nan, "lo": np.nan, "hi": np.nan, "note": "no threshold (D-070)"})
                continue
            warn_l = (np.isfinite(lead[k]) & (lead[k] > thr)).any(axis=1)
            warn_c = (np.isfinite(ctrl[k]) & (ctrl[k] > thr)).any(axis=1)
            est, lo2, hi2 = mean_ci(warn_l.astype(float) - warn_c.astype(float), **_bs())
            warn_rows.append({"scenario": sc, "signal": k, "warn_rate": float(warn_l.mean()),
                              "control_rate": float(warn_c.mean()), "diff": float(est), "lo": float(lo2),
                              "hi": float(hi2)})
    return auc_rows, warn_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    al, ew = load_configs()
    sel_doc = yaml.safe_load((ROOT / "configs" / "phase3_selection.yaml").read_text(encoding="utf-8"))
    if sel_doc.get("allocator_config_hash") != al.hash:
        raise SystemExit("configs/phase3_selection.yaml was tuned under another allocator config; "
                         "re-run scripts/tune_phase3.py")
    if CAL.get("early_warning_config_hash") != ew.hash:
        raise SystemExit("configs/phase3_ew_calibration.yaml was calibrated under another early-warning config; "
                         "re-run scripts/calibrate_phase3_ew.py")
    load_best_agent()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "evals" / f"phase3_results_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    git = git_state()
    t0 = time.time()
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    mapper = pool.map if pool else map
    print("checkpoint (dev split)", flush=True)
    ck = list(mapper(checkpoint, ew.phase2_scenarios))
    pd.DataFrame([r for c in ck for r in c["rows"]]).to_parquet(out / "checkpoint.parquet", index=False)
    print("test split", flush=True)
    res = {r["name"]: r for r in mapper(test_scenario, al.eval_scenarios)}
    if pool:
        pool.shutdown()
    pd.concat([r["summary"] for r in res.values()], ignore_index=True).to_parquet(out / "summary.parquet", index=False)
    pd.DataFrame([x for r in res.values() for x in r["h2"]]).to_parquet(out / "h2.parquet", index=False)
    ctrl = res[ew.detection_control]["control_scores"]
    for n_, r in res.items():
        if r["pos"] is not None:
            if not np.array_equal(r["pos"]["paths"], ctrl["paths"]):
                raise RuntimeError(f"{n_} and the control {ew.detection_control} are not on the same paths")
            r["auc"] = auc_rows(n_, control_cells(r["pos"], ctrl["scores"]), len(ctrl["paths"]),
                                f"control {ew.detection_control}, same t, other paths", cross_path_only=True)
    pd.DataFrame([x for r in res.values() for x in r["auc"]]).to_parquet(out / "auroc.parquet", index=False)
    pd.DataFrame([x for r in res.values() for x in r["auc_bear_to_bull"]]).to_parquet(
        out / "auroc_bear_to_bull.parquet", index=False)
    pd.DataFrame([r["counts_bear_to_bull"] for r in res.values() if r["counts_bear_to_bull"]]).to_parquet(
        out / "counts_bear_to_bull.parquet", index=False)
    pd.DataFrame([x for r in res.values() for x in r["alarms"]]).to_parquet(out / "alarms.parquet", index=False)
    pd.DataFrame([r["counts"] for r in res.values()]).to_parquet(out / "counts.parquet", index=False)
    pa, pw = precursor(res)
    pd.DataFrame(pa).to_parquet(out / "precursor_auroc.parquet", index=False)
    pd.DataFrame(pw).to_parquet(out / "precursor_warning.parquet", index=False)
    figs = {}
    for n, r in res.items():
        if r["profile"] is not None:
            for k, v in r["profile"].items():
                figs[f"profile|{n}|{k}"] = np.asarray(v)
        for k, v in r["weights"].items():
            figs[f"weights|{n}|{k}"] = v
        for k, v in r["gate"].items():
            figs[f"gate|{n}|{k}"] = v
        for k, v in r["mean_pi"].items():
            figs[f"mean_pi|{n}|{k}"] = v
        for k, v in r.get("series", {}).items():
            figs[f"series|{n}|{k}"] = v
    np.savez_compressed(out / "figure_data.npz", **figs)
    meta = {"results_id": out.name, "created_utc": stamp, "allocator_config": al.to_dict(),
            "allocator_config_hash": al.hash, "early_warning_config": ew.to_dict(), "early_warning_config_hash": ew.hash,
            "phase3_selection": load_phase3_selection(), "phase2_selection": phase2_selection()[0],
            "burn_in": phase2_selection()[1], "calibration_run": CAL["calibration_run"],
            "h2_best_agent_ex_ante": load_best_agent(),
            "scenario_config_hashes": {s: load_scenario(s).hash for s in al.eval_scenarios},
            "metrics_config_hash": MCFG.hash, "git": git, "versions": _versions(),
            "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {out.name}")


if __name__ == "__main__":
    main()
