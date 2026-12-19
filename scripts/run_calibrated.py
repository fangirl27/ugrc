"""H4 in markets calibrated to 24 real indices (D-093).

    python scripts/run_calibrated.py --calibrate         fit every index, write configs/calibrated_markets.yaml and
                                                          the map figure; runs no agent, refused once the file exists
    python scripts/run_calibrated.py [--workers 6] [--minutes 60]     the run on `calib`, once

Stop the run at any time and start it again with the same command: finished pieces are kept in runs/calibrated_calib/.
The run needs a clean, committed checkout (calibration included), the frozen data file of the manifest, unchanged src,
configs and scripts while it lasts, and is refused once finished. Results go to evals/calibrated_final/.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench import boundary as bd
from bench import calibrated as cb
from bench.diverse import code_state
from bench.io import _versions
from run_boundary import run_pieces

RUNS, OUT = ROOT / "runs" / f"calibrated_{cb.SPLIT}", ROOT / "evals" / "calibrated_final"
FIG = ROOT / "paper" / "figures" / "calibrated_map.png"


def map_figure(cal: dict) -> None:
    """The 24 indices on the H4 map, with the H4 boundary (D-093 section 4; descriptive)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Calibri", "font.size": 11})
    fig, ax = plt.subplots(figsize=(8, 5.5))
    tau, d = np.geomspace(0.05, 5, 60), np.geomspace(0.1, 10, 60)
    m = bd.market_config(bd.CELLS[0]).market
    mean, top = (bd.CFG["markets"]["mean_drift"] - m.r) / m.sigma, 1.5 * m.sigma
    G = np.array([[max(bd.predicted_gain(di, ti, W / 252, mean, top) for W in bd.GRID["rolling_merton"])
                   for ti in tau] for di in d])
    ax.contour(tau, d, G, levels=[0.0], colors="#191919", linewidths=1.6)
    ax.plot([], [], color="#191919", lw=1.6, label="H4 boundary: predicted gain 0 (Sharpe 0.25, equal lengths)")
    for t, c in cal.items():
        col = "#257de0" if c["prediction"] >= cb.CFG["too_close"] else (
            "#e0632d" if c["prediction"] <= -cb.CFG["too_close"] else "#8a8f98")
        ax.scatter(c["tau"], c["d"], s=34, color=col, edgecolor="white", linewidth=1.0, zorder=3)
        ax.annotate(t.lstrip("^").replace(".SS", ""), (c["tau"], c["d"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7, color="#3d3d3d")
    for col, lab in (("#257de0", "predicted win"), ("#e0632d", "predicted lose"), ("#8a8f98", "too close")):
        ax.scatter([], [], s=34, color=col, label=lab)
    ax.set(xscale="log", yscale="log", xlabel="τ, mean regime length (years)", ylabel="d, drift gap / pooled volatility",
           xlim=(0.05, 5), ylim=(0.1, 10))
    ax.grid(color="#eceef1", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=250)


def calibrate() -> int:
    if cb.CALIBRATION.exists():
        sys.exit(f"refused: {cb.CALIBRATION.relative_to(ROOT)} exists; the calibration is made once (D-093)")
    sha = cb.check_data()
    cal = cb.calibrate(cb.excess_returns())
    doc = {"decision": "D-093", "config_hash": cb.CFG_HASH, "data_sha256": sha,
           "boundary_config_hash": bd.CFG_HASH, "markets": cal}
    cb.CALIBRATION.write_text("# Written by scripts/run_calibrated.py --calibrate (D-093). Final once written.\n"
                              + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    map_figure(cal)
    for t, c in cal.items():
        print(f"{t:>10}  d {c['d']:5.2f}  tau {c['tau']:5.2f}  d2tau {c['d2tau']:5.2f}  Sharpe {c['sharpe']:+.2f}  "
              f"vol {c['sigma'][0]:.2f}/{c['sigma'][1]:.2f}  prediction {c['prediction']:+.4f}  {c['cell']}")
    win = sum(c["prediction"] >= cb.CFG["too_close"] for c in cal.values())
    lose = sum(c["prediction"] <= -cb.CFG["too_close"] for c in cal.values())
    print(f"{win} predicted win, {lose} predicted lose, {len(cal) - win - lose} too close. No agent was run.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--map", action="store_true", help="redraw the map figure from the saved calibration")
    a = ap.parse_args()
    if a.calibrate:
        return calibrate()
    if a.map:
        map_figure(cb.load_calibration())
        return 0
    state = code_state()
    att = RUNS / "attempt.json"
    if (OUT / "meta.json").exists():
        sys.exit("refused: the calibrated run has already been made; it is used once")
    if not state["clean"]:
        sys.exit("refused: commit everything first")
    sha = cb.check_data()
    cal = cb.load_calibration()
    if att.exists() and json.loads(att.read_text(encoding="utf-8"))["trees"] != state["trees"]:
        sys.exit("refused: src, configs or scripts changed since this run was started")
    RUNS.mkdir(parents=True, exist_ok=True)
    if not att.exists():
        att.write_text(json.dumps(state, indent=2), encoding="utf-8")
    everything = cb.pieces()
    todo = [p for p in everything if not cb.piece_file(RUNS, p).exists()]
    if not run_pieces(RUNS, todo, a.workers, a.minutes, len(everything), work=cb.run_piece):
        print("Not finished. Run the same command again to go on.")
        return 3
    g = cb.gains(RUNS, cal)
    v = cb.verdicts(g)
    OUT.mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT / "gains.csv", index=False)
    (OUT / "verdicts.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    meta = {"decision": "D-093", "split": cb.SPLIT, "config_hash": cb.CFG_HASH, "data_sha256": sha, "code": state,
            "versions": _versions(), "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(v, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
