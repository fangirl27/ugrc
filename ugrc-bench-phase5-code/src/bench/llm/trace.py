"""Run logging for LLM agents: three tables plus metadata, written once.

decisions   one row per (path, decision step): previous and decided allocation, whether the
            fallback was used and why, turns, tool calls, invalid replies, the submitted arguments
turns       one row per model call: cache key, the exact request, the raw reply, valid or not and why
tool_calls  one row per tool call: arguments, result, error or not

The run directory is created with exist_ok=False, like every other run in this repository, so an
earlier run is never overwritten. A run is written only after a rollout finished; a rollout that
stopped for missing answers writes nothing (its requests and answers live in the cache).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bench.env.gbm import MarketPaths
from bench.io import REPO_ROOT, _versions, git_state, policy_frame
from bench.llm.config import Phase5Config
from bench.portfolio import Rollout

DECISION_COLS = ["path", "t", "pi_prev", "pi_decided", "fallback", "fallback_reason", "n_turns", "n_tool_calls",
                 "n_tool_errors", "n_invalid", "terminal_tool", "rationale", "note", "final_args"]
TURN_COLS = ["path", "t", "turn", "key", "from_cache", "valid", "error", "reply", "request"]
TOOL_COLS = ["path", "t", "turn", "tool", "args", "result", "is_error"]


@dataclass
class TraceBuffer:
    decisions: list[dict] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)

    def frames(self) -> dict[str, pd.DataFrame]:
        return {"decisions": pd.DataFrame(self.decisions, columns=DECISION_COLS),
                "turns": pd.DataFrame(self.turns, columns=TURN_COLS),
                "tool_calls": pd.DataFrame(self.tool_calls, columns=TOOL_COLS)}


def failure_summary(frames: dict[str, pd.DataFrame]) -> dict:
    d, t, c = frames["decisions"], frames["turns"], frames["tool_calls"]
    n = len(d)
    return {
        "n_decisions": int(n),
        "n_model_calls": int(len(t)),
        "fallback_rate": float(d.fallback.mean()) if n else float("nan"),
        "invalid_reply_rate": float((~t.valid.astype(bool)).mean()) if len(t) else float("nan"),
        "tool_error_rate": float(c.is_error.astype(bool).mean()) if len(c) else float("nan"),
        "mean_turns_per_decision": float(d.n_turns.mean()) if n else float("nan"),
        "mean_tool_calls_per_decision": float(d.n_tool_calls.mean()) if n else float("nan"),
    }


def write_llm_run(market: MarketPaths, rollout: Rollout, trace: TraceBuffer, cfg: Phase5Config, agent_name: str,
                  backend_kind: str, replicate: int = 0, root: str | Path = REPO_ROOT / "runs" / "phase5",
                  extra: dict | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(root) / f"{stamp}_{agent_name}_{market.cfg.name}_{market.split}_{cfg.short_hash}"
    run_dir.mkdir(parents=True, exist_ok=False)
    frames = trace.frames()
    for name, df in frames.items():
        df.to_parquet(run_dir / f"{name}.parquet", index=False)
    policy_frame(market, [rollout]).to_parquet(run_dir / "policies.parquet", index=False)
    meta = {
        "run_id": run_dir.name, "created_utc": stamp, "agent": agent_name, "replicate": replicate,
        "scenario": market.cfg.name, "split": market.split, "paths": [int(p) for p in market.paths],
        "market_config_hash": market.cfg.hash, "phase5_config": cfg.to_dict(), "phase5_config_hash": cfg.hash,
        "agent_hash": cfg.agent_hash, "backend": backend_kind, "model": cfg.llm.model,
        "model_version": cfg.llm.model_version, "temperature": cfg.llm.temperature,
        "temperature_controlled": cfg.llm.temperature_controlled, "failure_summary": failure_summary(frames),
        "git": git_state(), "versions": _versions(), **(extra or {}),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run_dir


def load_llm_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    out = {"meta": json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))}
    for name in ("decisions", "turns", "tool_calls", "policies"):
        out[name] = pd.read_parquet(run_dir / f"{name}.parquet")
    return out
