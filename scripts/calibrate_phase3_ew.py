"""Phase 3 early-warning calibration, on train and val seeds only (D-041).

    python scripts/calibrate_phase3_ew.py [--workers 2]

  val    alarm threshold per signal: the (1 - rate) quantile over every negative
         detection-mode cell (t >= B), pooled over the eight Phase 2 scenarios.
         Alarms need s > threshold, so a quantile that lands on the signal's
         maximum (or on any atom that holds more than `rate` of the mass) can never
         fire. Each threshold's realised false-alarm rate on those val negatives
         is checked: if it is 0 the threshold is NOT written (stored as null, with
         the reason), and run_phase3.py reports no alarm statistics for that
         signal rather than a delay censored on every path (D-070). The other side
         too: a threshold whose realised rate is more than 2x the target (a large
         atom just below the quantile) is refused the same way (D-079).
         E2 labels use the primary event, the first bull-to-bear switch (D-078).
  train  logistic models (baseline, baseline + D, baseline + D-tilde, and the same
         with hmm_p_bear in the baseline), fitted on the same time-matched design
         the test evaluation uses (D-073): in E1 scenarios the positive cells
         against the same (path, t) cells of the shock-free control; in E2 every
         labelled cell. Pooled over scenarios.
  Labels use the observation lag and the E2 event rule of configs/early_warning.yaml
  (D-071, D-072).

Writes runs/phase3_ewcal_<utc>_<ew hash>/ (meta.json, cell counts) and
configs/phase3_ew_calibration.yaml, which the test-split evaluation reads.
Refuses to overwrite: calibration happens once, before any test-split result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from bench.ensemble import SIGNALS
from bench.ensemble.ewstats import alarm_threshold, fit_logit
from bench.env import simulate
from bench.experiment import load_scenario
from bench.io import _versions, git_state
from bench.metrics.config import load_metrics_config
from bench.phase3 import detection_labels, feature_matrix, load_configs, phase2_selection, population, signals

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "phase3_ew_calibration.yaml"
MCFG = load_metrics_config(ROOT / "configs" / "metrics.yaml")
MAX_FA_FACTOR = 2.0      # D-079: a threshold firing on > 2x the target share of val negatives is refused
FEATURES = ("log_rolling_vol", "cusum_mean", "cusum_var", "hmm_p_bear", "disagreement", "disagreement_volnorm")


def model_specs(ew) -> dict[str, tuple[str, ...]]:
    b, bh = tuple(ew.baseline), tuple(ew.baseline_plus_hmm)
    specs = {"base": b, "base_hmm": bh}
    for a in ew.added:
        specs[f"base+{a}"] = b + (a,)
        specs[f"base_hmm+{a}"] = bh + (a,)
    return specs


def _job(args):
    name, split, n = args
    al, ew = load_configs()
    sel2, B = phase2_selection()
    t0 = time.time()
    cfg = load_scenario(name)
    m = simulate(cfg, split, n)
    pop = population(m, sel2, ew)
    sig = signals(m, pop, ew)
    lab, _, dropped = detection_labels(m, B, MCFG.ew_horizon, ew.detection_lag)
    out = {"name": name, "split": split, "dropped": dropped, "n_pos": int((lab == 1).sum()),
           "n_neg": int((lab == 0).sum()), "neg": {k: sig[k][lab == 0] for k in SIGNALS},
           "regime": cfg.regime is not None, "paths": m.paths}
    if split == "train":
        out["F"], out["lab"] = feature_matrix(sig, FEATURES), lab
    print(f"  done {name:16s} {split:5s} in {time.time() - t0:6.1f}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if OUT.exists():
        sys.exit(f"{OUT.name} already exists; calibration is done once (D-041).")
    al, ew = load_configs()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = ROOT / "runs" / f"phase3_ewcal_{stamp}_{ew.hash[:10]}"
    run.mkdir(parents=True, exist_ok=False)
    git = git_state()
    jobs = [(s, split, n) for split, n in (("train", al.n_train), ("val", al.n_val)) for s in ew.phase2_scenarios]
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(_job, jobs))
    else:
        res = [_job(j) for j in jobs]

    # ---- thresholds on val negatives, pooled
    val = [r for r in res if r["split"] == "val"]
    thresholds, nonfinite, realised, refused = {}, {}, {}, {}
    for k in SIGNALS:
        v = np.concatenate([r["neg"][k] for r in val])
        nonfinite[k] = int((~np.isfinite(v)).sum())
        thresholds[k], realised[k], q = alarm_threshold(v, ew.false_alarm_rate)
        if thresholds[k] is not None and realised[k] > MAX_FA_FACTOR * ew.false_alarm_rate:
            thresholds[k] = None
            refused[k] = (f"realised false-alarm rate on val negatives {realised[k]:.5f} is more than "
                          f"{MAX_FA_FACTOR:g} x the target {ew.false_alarm_rate:.5f} (ties at the quantile)")
            print(f"REFUSED threshold for {k}: {refused[k]}", file=sys.stderr)
        elif thresholds[k] is None:
            refused[k] = (f"the {1 - ew.false_alarm_rate:.6f} quantile of val negatives is {q!r} "
                          f"(signal max {float(np.nanmax(v))!r}); share of val negatives above it = 0, "
                          f"so alarms (s > threshold) could never fire")
            print(f"REFUSED threshold for {k}: {refused[k]}", file=sys.stderr)
    # ---- logistic models on train cells, pooled
    tr = {r["name"]: r for r in res if r["split"] == "train"}
    ctrl = tr[ew.detection_control]
    Xs, ys = [], []
    for nm, r in tr.items():
        lab = r["lab"]
        if r["regime"]:                                   # E2: every labelled cell
            use = lab >= 0
            Xs.append(r["F"][use])
            ys.append(lab[use].astype(float))
        elif (lab == 1).any():                            # E1: positives vs the control's same cells
            if not np.array_equal(r["paths"], ctrl["paths"]):
                raise RuntimeError(f"{nm} and {ew.detection_control} are not on the same paths")
            pos = lab == 1
            Xs += [r["F"][pos], ctrl["F"][pos]]
            ys += [np.ones(int(pos.sum())), np.zeros(int(pos.sum()))]
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    if not np.all(np.isfinite(X)):
        raise RuntimeError("non-finite predictors at t >= B")
    models = {}
    for nm, feats in model_specs(ew).items():
        idx = [FEATURES.index(f) for f in feats]
        models[nm] = fit_logit(X[:, idx], y, feats, ew.ridge).to_dict()
    counts = [{k: r[k] for k in ("name", "split", "dropped", "n_pos", "n_neg")} for r in res]
    meta = {"run_id": run.name, "created_utc": stamp, "early_warning_config": ew.to_dict(),
            "early_warning_config_hash": ew.hash, "burn_in": phase2_selection()[1], "cells": counts,
            "val_nonfinite_negatives": nonfinite, "val_realised_false_alarm_rate": realised,
            "refused_thresholds": refused, "train_cells": int(len(y)), "train_positives": int(y.sum()),
            "git": git, "versions": _versions(), "seconds": round(time.time() - t0, 1)}
    (run / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    doc = {"early_warning_config_hash": ew.hash, "calibration_run": run.name, "git_commit": git["commit"],
           "thresholds": thresholds, "val_realised_false_alarm_rate": realised,
           "refused_thresholds": refused, "models": models}
    OUT.write_text("# Generated by scripts/calibrate_phase3_ew.py on val (thresholds) and train (logistic) seeds.\n"
                   "# Fixed before any test-split result (DECISIONS.md D-041).\n"
                   + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    print(json.dumps(thresholds, indent=1))
    for nm, md in models.items():
        print(nm, np.round(md["coef"], 3), md["n_iter"])
    print(f"{time.time() - t0:.0f}s, train cells {len(y)}, positives {int(y.sum())}")


if __name__ == "__main__":
    main()
