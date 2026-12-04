"""The H4 experiment with LLM agents (D-086), one stage at a time. WITHDRAWN by D-087: kept as future work, and the
final stage is refused because test3 now belongs to scripts/run_boundary.py.

    python scripts/run_phase5.py --stage pilot1  --exchange <dir>   LLM agent, e2b, 5 dev paths
    python scripts/run_phase5.py --stage pilot2  --exchange <dir>   all three LLM agents, e2a and e2b, 5 dev paths
    python scripts/run_phase5.py --stage repeats --exchange <dir>   LLM agent, e2b, 10 dev paths, asked twice
    python scripts/run_phase5.py --stage final   --exchange <dir>   test3, ONCE: the result
    python scripts/run_phase5.py --stage <any> --mock               plumbing check: fake model, dev paths, temporary output

One call is one round: every rollout goes as far as its answers allow and writes the requests it still needs to
<dir>/requests/. Put the raw replies in <dir>/responses/<key>.txt, each answered in a fresh context that sees only
that request, and run the same command again. When nothing is pending the stage is written to evals/.
<dir> must be outside the repository.

Exit codes: 0 stage finished, 3 answers pending, 1 refused.

Order is enforced: pilot2 and repeats need pilot1 with at most 5% fallbacks; the final run needs all three, the same
model and prompt, a clean checkout, and is refused once finished. An unfinished final run goes on only with unchanged
src, configs and scripts. The answer cache (llm_cache/) and evals/ may change while it runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from bench import h4
from bench.agents import load_agents_config
from bench.env import simulate
from bench.experiment import load_scenario, primary_reference, references
from bench.io import _versions
from bench.llm import mock
from bench.llm.agent import LLMAgent
from bench.llm.backends import FileExchangeBackend, MockBackend, PendingResponses
from bench.llm.cache import DEFAULT_ROOT, LLMCache
from bench.llm.config import Phase5Config, load_phase5_config
from bench.llm.trace import failure_summary, write_llm_run
from bench.phase3 import detection_labels, load_configs, phase2_selection
from bench.portfolio import run_agent

STAGES = ("pilot1", "pilot2", "repeats", "final")
MAX_FALLBACK = 0.05
MOCK_POLICY = {"llm": mock.merton_via_tools(), "llm_notools": mock.constant(0.6), "llm_hybrid": mock.hybrid_via_tools()}


def plan(stage: str, cfg: Phase5Config) -> tuple[str, int, list[tuple[str, str, int]]]:
    """(split, paths, [(scenario, LLM agent, replicate)])."""
    e = cfg.experiment
    if stage == "pilot1":
        return e.pilot.split, e.pilot.n_paths, [("e2b_regime", "llm", 0)]
    if stage == "repeats":
        return e.pilot.split, e.repeat_paths, [("e2b_regime", "llm", 0), ("e2b_regime", "llm", 1)]
    s = e.pilot if stage == "pilot2" else e.final
    return s.split, s.n_paths, [(sc, a, 0) for sc in e.scenarios for a in h4.LLM_AGENTS]


def tag(cfg: Phase5Config) -> str:
    """Same tag = same prompts, agent settings and model, so the stages belong to one experiment."""
    return hashlib.sha256("|".join([cfg.agent_hash, cfg.llm.model, cfg.llm.model_version]).encode()).hexdigest()[:10]


def stage_dir(evals: Path, stage: str, cfg: Phase5Config) -> Path:
    return evals / ("phase5_final" if stage == "final" else f"phase5_{stage}_{tag(cfg)}")


def finished(d: Path) -> dict | None:
    f = d / "meta.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def code_state(root: Path = ROOT) -> dict:
    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"),
            "clean": git("status", "--porcelain", "--", ".", ":(exclude)llm_cache", ":(exclude)evals") == "",
            "trees": {d: git("rev-parse", f"HEAD:{d}") for d in ("src", "configs", "scripts")}}


def check_order(stage: str, cfg: Phase5Config, evals: Path) -> None:
    """Raise unless the earlier stages allow this one (D-086 section 9)."""
    if finished(stage_dir(evals, stage, cfg)):
        raise RuntimeError(f"{stage} has already finished" + ("; test3 is used once" if stage == "final" else ""))
    for s in {"pilot1": (), "pilot2": ("pilot1",), "repeats": ("pilot1",), "final": ("pilot1", "pilot2", "repeats")}[stage]:
        m = finished(stage_dir(evals, s, cfg))
        if m is None:
            raise RuntimeError(f"{stage} needs a finished {s} with the same model and prompt")
        if s == "pilot1" and not m["max_fallback_rate"] <= MAX_FALLBACK:
            raise RuntimeError(f"pilot1 fell back in {m['max_fallback_rate']:.1%} of decisions (limit {MAX_FALLBACK:.0%}); "
                               "see D-086 section 9, step 2")


def final_guard(cfg: Phase5Config, state: dict, attempt: dict | None) -> None:
    if not state["clean"]:
        raise RuntimeError("commit everything before running test3")
    if attempt and (attempt["tag"] != tag(cfg) or attempt["n_paths"] != cfg.experiment.final.n_paths
                    or attempt["code"]["trees"] != state["trees"]):
        raise RuntimeError("the model, size, code or configs changed since test3 was started; it may only go on unchanged")


def rollouts(cfg: Phase5Config, markets: dict, jobs, backend_for, cache: LLMCache) -> tuple[dict, list[str]]:
    """Every rollout as far as it goes. Returns the finished ones and the keys still awaiting an answer."""
    hmm = load_agents_config(ROOT / "configs" / "agents.yaml").hmm
    done, pending = {}, []
    for sc, name, rep in jobs:
        acfg = cfg.with_agent(**h4.LLM_AGENTS[name])
        ag = LLMAgent(acfg, backend_for(name), cache, hmm, replicate=rep)
        ag.set_path_ids(markets[sc].paths)
        try:
            done[sc, name, rep] = (run_agent(markets[sc], ag), ag, acfg)
        except PendingResponses as e:
            pending += e.keys
            print(f"  {sc} {ag.name}: day {ag._t}, {len(e.keys)} request(s) pending", flush=True)
    return done, sorted(set(pending))


def analyse(stage: str, cfg: Phase5Config, markets: dict, done: dict) -> dict[str, pd.DataFrame]:
    _, B = phase2_selection()
    s = cfg.agent
    T = {"failures": pd.DataFrame([{"scenario": sc, "agent": a, "replicate": r} | failure_summary(ag.trace.frames())
                                   for (sc, a, r), (_, ag, _) in done.items()])}
    if stage == "repeats":
        a, b = (done["e2b_regime", "llm", r][0].pi for r in (0, 1))
        T["repeats"] = pd.DataFrame([{"scenario": "e2b_regime", "agent": "llm"} | h4.repeat_spread(a, b, B)])
    if stage in ("pilot1", "repeats"):
        return T
    _, ew = load_configs()
    parts = {k: [] for k in ("per_path", "agents", "correlations", "detection")}
    for sc, m in markets.items():
        pi = {a: done[sc, a, 0][0].pi for a in h4.LLM_AGENTS} | h4.run_classical(m)
        ref = references(m).rollouts[primary_reference(m.cfg)].pi
        lab = detection_labels(m, B, h4.MCFG.ew_horizon, ew.detection_lag)[0]
        parts["per_path"].append(h4.per_path_table(sc, m.paths, pi, ref, B, s.decision_interval, s.first_decision))
        parts["agents"].append(h4.agent_table(sc, pi, ref, B, m.cfg.portfolio.pi_max))
        parts["correlations"].append(h4.error_correlations(sc, pi, ref, B))
        parts["detection"].append(h4.detection_table(sc, pi, lab, s.decision_interval, s.first_decision))
    T |= {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    T["comparisons"] = h4.comparison_table(T["per_path"])
    return T


def run_stage(stage: str, cfg: Phase5Config, split: str, evals: Path, runs: Path, backend_for, cache: LLMCache,
              state: dict) -> list[str]:
    """One round of a stage. Returns the pending keys; with none left the results are written."""
    t0 = time.time()
    _, n, jobs = plan(stage, cfg)
    out = stage_dir(evals, stage, cfg)
    markets = {sc: simulate(load_scenario(sc), split, n) for sc in dict.fromkeys(j[0] for j in jobs)}
    done, pending = rollouts(cfg, markets, jobs, backend_for, cache)
    if pending:
        return pending
    T = analyse(stage, cfg, markets, done)
    out.mkdir(parents=True, exist_ok=True)
    for k, df in T.items():
        df.to_parquet(out / f"{k}.parquet", index=False)
    if stage == "final":                              # a pilot never gets a verdict
        v = h4.verdict(T["comparisons"], dict(cfg.experiment.min_effect))
        (out / "verdict.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
        print(f"H4: {v['verdict']}")
    names = [write_llm_run(markets[sc], ro, ag.trace, acfg, ag.name, ag.backend.kind, rep, root=runs / out.name).name
             for (sc, _, rep), (ro, ag, acfg) in done.items()]
    f = T["failures"]
    meta = {"stage": stage, "split": split, "n_paths": n, "tag": tag(cfg), "model": cfg.llm.model,
            "model_version": cfg.llm.model_version, "prompt_version": cfg.agent.prompt_version, "config_hash": cfg.hash,
            "agent_hash": cfg.agent_hash, "backend": next(iter(done.values()))[1].backend.kind,
            "model_calls": int(f.n_model_calls.sum()), "max_fallback_rate": float(f.fallback_rate.max()), "runs": names,
            "code": state, "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "versions": _versions(),
            "seconds_last_round": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")        # last: marks the stage finished
    print(f.drop(columns=["mean_tool_calls_per_decision"]).round(3).to_string(index=False))
    print(f"{stage} finished: {meta['model_calls']} model calls, {meta['seconds_last_round']}s -> {out}")
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--exchange", type=Path, help="directory for requests and replies, outside the repository")
    g.add_argument("--mock", action="store_true", help="fake model on dev paths, temporary output")
    a = ap.parse_args()
    cfg = load_phase5_config()
    if a.mock:
        tmp = Path(tempfile.mkdtemp(prefix="phase5_mock_"))
        run_stage(a.stage, cfg, "dev", tmp / "evals", tmp / "runs", lambda k: MockBackend(MOCK_POLICY[k]),
                  LLMCache(tmp / "cache"), {"mock": True})
        print("mock run: these numbers mean nothing")
        return 0
    if a.stage == "final":
        sys.exit("refused: D-087 withdrew this experiment and gave test3 to scripts/run_boundary.py")
    ex = a.exchange.resolve()
    if ex == ROOT or ROOT in ex.parents:
        sys.exit("refused: the exchange directory must be outside the repository (D-063)")
    evals, state, split = ROOT / "evals", code_state(), plan(a.stage, cfg)[0]
    try:
        check_order(a.stage, cfg, evals)
        if a.stage == "final":
            out = stage_dir(evals, "final", cfg)
            f = out / "attempt.json"
            final_guard(cfg, state, json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)
            if not f.exists():
                out.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"tag": tag(cfg), "n_paths": cfg.experiment.final.n_paths, "code": state}, indent=2),
                             encoding="utf-8")
    except RuntimeError as e:
        sys.exit(f"refused: {e}")
    be = FileExchangeBackend(ex, cfg.llm.model, cfg.llm.model_version)
    pending = run_stage(a.stage, cfg, split, evals, ROOT / "runs", lambda k: be, LLMCache(DEFAULT_ROOT), state)
    if pending:
        print(f"{len(pending)} request(s) pending in {ex / 'requests'}. Answer them, then run the same command again.")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
