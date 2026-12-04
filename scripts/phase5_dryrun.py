"""Dry run of the Phase 5 LLM agent with a mock model (no real model is called).

Checks the whole path (prompts, tools, validator, cache, trace, run logging) on dev paths and
prints the failure summary. Refuses the test split. The mock cache goes to a temporary directory
unless --cache is given.

    python scripts/phase5_dryrun.py --scenario e2b_regime --n-paths 5 --policy merton
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench.agents import load_agents_config  # noqa: E402
from bench.config import load_config  # noqa: E402
from bench.env import simulate  # noqa: E402
from bench.llm import mock  # noqa: E402
from bench.llm.agent import LLMAgent  # noqa: E402
from bench.llm.backends import MockBackend  # noqa: E402
from bench.llm.cache import LLMCache  # noqa: E402
from bench.llm.config import load_phase5_config  # noqa: E402
from bench.llm.trace import failure_summary, write_llm_run  # noqa: E402
from bench.portfolio import run_agent  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="e2b_regime")
    ap.add_argument("--split", default="dev", choices=["train", "val", "dev"])
    ap.add_argument("--n-paths", type=int, default=5)
    ap.add_argument("--policy", default="merton", choices=["merton", "constant", "flaky", "hostile"])
    ap.add_argument("--mode", default=None, choices=["direct", "hybrid"])
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=str(ROOT / "runs" / "phase5_dryrun"))
    a = ap.parse_args()

    cfg = load_phase5_config()
    if a.mode:
        cfg = cfg.with_agent(mode=a.mode)
    market = simulate(load_config(ROOT / "configs" / f"{a.scenario}.yaml"), a.split, a.n_paths)
    inner = mock.hybrid_via_tools() if cfg.agent.mode == "hybrid" else mock.merton_via_tools()
    fn = {"merton": inner, "constant": mock.constant(1.0), "flaky": mock.flaky(inner, 5),
          "hostile": mock.hostile()}[a.policy]
    cache_root = a.cache or tempfile.mkdtemp(prefix="phase5_dryrun_cache_")
    agent = LLMAgent(cfg, MockBackend(fn), LLMCache(cache_root), load_agents_config(ROOT / "configs" / "agents.yaml").hmm)
    agent.set_path_ids(market.paths)
    rollout = run_agent(market, agent)
    run_dir = write_llm_run(market, rollout, agent.trace, cfg, agent.name, "mock", root=a.out)
    print(f"run written to {run_dir}")
    for k, v in failure_summary(agent.trace.frames()).items():
        print(f"  {k}: {v}")
    print(f"  mean terminal log wealth: {rollout.terminal_utility.mean():.4f}")


if __name__ == "__main__":
    main()
