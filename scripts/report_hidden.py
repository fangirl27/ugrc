"""Tables for docs/7_jumps_and_stochastic_vol.md from evals/hidden_final (D-089). Prints markdown; changes nothing.

    python scripts/report_hidden.py [results_dir] > tables.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evals" / "hidden_final"
NAME = {"fixed_mix": "fixed mix", "rolling_merton": "rolling Merton", "trend": "trend", "bocpd": "BOCPD",
        "hmm_online": "online HMM", "EW": "EW (average of the four)", "EW_no_hmm": "EW without the HMM",
        "hmm_true": "hmm_true (true model)", "oracle_matched": "information-matched oracle",
        "oracle_full": "full-information oracle"}
ADAPTIVE = ("rolling_merton", "trend", "bocpd", "hmm_online")


def ci(e, lo, hi, d=4) -> str:
    return f"{e:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def market_table(t: pd.DataFrame, mk: str) -> str:
    r = t[t.market == mk].set_index("policy")
    out = ["| Policy | Setting | Score per year | vs fixed mix | vs information-matched | Share of its gain |",
           "|---|---|---|---|---|---|"]
    for p in NAME:
        x = r.loc[p]
        out.append(f"| {NAME[p]} | {x.setting} | {ci(x.score, x.score_lo, x.score_hi)} | "
                   f"{ci(x.vs_fixed, x.vs_fixed_lo, x.vs_fixed_hi)} | {ci(x.vs_matched, x.vs_matched_lo, x.vs_matched_hi)} | "
                   f"{x.share_of_matched_gain:.2f} |")
    return "\n".join(out)


def extras(t: pd.DataFrame, mk: str) -> str:
    r = t[t.market == mk].set_index("policy")
    v = r.loc["value_of_information"]
    lines = [f"- Value of information (full minus information-matched): {ci(v.score, v.score_lo, v.score_hi)} a year; "
             f"the information-matched oracle gets {v.share_of_matched_gain:.0%} of the full-information gain over the fixed mix."]
    for p in ("EW", "EW_no_hmm"):
        x = r.loc[f"{p}_minus_best_single"]
        lines.append(f"- {NAME[p]} minus the best single agent ({NAME[x.setting]}): {ci(x.score, x.score_lo, x.score_hi)} a year.")
    return "\n".join(lines)


def guesses(t: pd.DataFrame) -> str:
    r = t.set_index(["market", "policy"])
    share = r.loc[("e4_stochvol", "value_of_information"), "share_of_matched_gain"]
    a = f"(a) E4, information-matched share of the full-information gain > 0.80: {share:.2f}, **{'right' if share > 0.8 else 'wrong'}**."
    beat = {p: bool(r.loc[("e3_regime_jump", p), "vs_fixed_lo"] > 0) for p in ADAPTIVE}
    ok = all(v for p, v in beat.items() if p != "hmm_online")
    b = (f"(b) E3, every adaptive agent except possibly the online HMM beats the fixed mix (interval above 0): "
         + ", ".join(f"{NAME[p]} {'yes' if v else 'no'}" for p, v in beat.items()) + f"; **{'right' if ok else 'wrong'}**.")
    return a + "\n\n" + b


def main(out: Path = OUT) -> int:
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    chk = json.loads((out / "checks.json").read_text(encoding="utf-8"))
    t = pd.read_parquet(out / "results.parquet")
    print(f"Run: commit `{meta['code']['commit'][:7]}`, clean = {meta['code']['clean']}, {meta['n_paths']} `{meta['split']}` "
          f"paths per market, finished {meta['created_utc']}.\n")
    print("## Checks (D-089 section 7)\n")
    print("| Market | K1: full information never beaten on a path | K2: hmm_true = information-matched |\n|---|---|---|")
    for mk, c in chk.items():
        print(f"| {mk} | {'pass' if c['K1']['passed'] else 'FAIL'} (smallest margin {c['K1']['min_full_minus_policy_per_path']:.2e}) | "
              f"{'pass' if c['K2']['passed'] else 'FAIL'} (largest difference {c['K2']['max_abs_diff']:.1e}) |")
    for mk in meta["settings"]:
        print(f"\n## {mk}\n\nScores are expected log growth per year, days 504 to 2015, mean over paths with 95% paired "
              f"bootstrap intervals.\n")
        print(market_table(t, mk))
        print()
        print(extras(t, mk))
    print("\n## Guesses written before the run (D-089 section 8)\n")
    print(guesses(t))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT))
