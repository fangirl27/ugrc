"""LLM agent and hybrid agent as ordinary benchmark agents.

`LLMAgent.decide(view)` sees only a MarketView. Every `decision_interval` steps (from
`first_decision` on) it runs one decision per path: a short conversation with the model in which
the model may call the plain-Python tools (bench.llm.tools) and ends by calling the terminal tool.
Between decisions the allocation is held. Before the first decision it holds warmup_pi, like every
Phase 2 agent.

In direct mode the submitted allocation is the action. In hybrid mode the model submits a market
view (mu, sigma) and an allowed range, and an exact optimiser sets the action (final_allocation).

Failure handling, all counted in the trace: an invalid reply (bench.llm.protocol) is shown back to
the model once (max_retries); a decision that still has no valid terminal call within max_turns
model calls falls back to holding the previous allocation.

Answers come from the cache when present. A request with no answer yet goes to the backend; if
the backend cannot answer now, the decide call finishes every other path it can and then raises
PendingResponses with all missing keys. Running the same rollout again after the answers exist
replays everything from the cache and continues, so a rollout needs no state between runs.

The agent keeps per-path memory of its own notes, so it must be rolled forward from t = 0.
It exposes no `belief`, so Phase 3's observables give it the no-estimate uncertainty
(u = (pi_max - pi_min) / 2, D-075).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from bench.agents.config import HMMOnlineSettings
from bench.llm import prompts
from bench.llm.backends import Backend, PendingResponses
from bench.llm.cache import LLMCache
from bench.llm.config import AgentSettings, Phase5Config
from bench.llm.protocol import ProtocolError, TurnSpec, parse_turn, turn_spec
from bench.llm.request import LLMRequest
from bench.llm.tools import ToolBox, final_allocation
from bench.llm.trace import TraceBuffer
from bench.views import MarketView


def agent_name(a: AgentSettings, replicate: int = 0) -> str:
    name = f"llm_{a.mode}"
    if not a.use_tools:
        name += "_notools"
    if not a.use_memory:
        name += "_nomemory"
    if not a.use_uncertainty:
        name += "_nouncertainty"
    return name + (f"_rep{replicate}" if replicate else "")


@dataclass(frozen=True)
class _Blocked:
    key: str


@dataclass(frozen=True)
class _Decided:
    pi: float
    note: str


class LLMAgent:
    def __init__(self, cfg: Phase5Config, backend: Backend, cache: LLMCache, hmm: HMMOnlineSettings,
                 replicate: int = 0, gh_nodes: int = 64, xtol: float = 1e-12):
        self.cfg, self.s = cfg, cfg.agent
        self.backend, self.cache, self.hmm = backend, cache, hmm
        self.replicate, self.gh_nodes, self.xtol = int(replicate), gh_nodes, xtol
        self.name = agent_name(self.s, self.replicate)
        self.path_ids: np.ndarray | None = None
        self._pi: np.ndarray | None = None
        self._t = -1
        self._notes: list[list[tuple[int, float, str]]] = []
        self.trace = TraceBuffer()

    def set_path_ids(self, ids) -> None:
        """Global path indices, used only to label the trace. They never reach a prompt."""
        self.path_ids = np.asarray(ids, dtype=np.int64)

    def reset(self, n_paths: int) -> None:
        self._pi = np.full(n_paths, self.s.warmup_pi)
        self._t = -1
        self._notes = [[] for _ in range(n_paths)]
        self.trace = TraceBuffer()

    # ------------------------------------------------------------------ rollout interface
    def decide(self, view: MarketView) -> np.ndarray:
        t, P = view.t, view.n_paths
        if t == 0:
            self.reset(P)
        elif self._pi is None or self._pi.shape[0] != P or t != self._t + 1:
            raise ValueError("LLMAgent must be rolled forward from t = 0, one step at a time "
                             "(it remembers its own notes)")
        self._t = t
        s = self.s
        if t < s.first_decision or t % s.decision_interval != 0:
            return self._pi.copy()
        spec = turn_spec(s, view.pi_min, view.pi_max)
        new_pi, blocked = self._pi.copy(), []
        for p in range(P):
            res = self._decide_path(p, t, view, spec)
            if isinstance(res, _Blocked):
                blocked.append(res.key)
            else:
                new_pi[p] = res.pi
        if blocked:
            raise PendingResponses(blocked)
        self._pi = new_pi
        return self._pi.copy()

    # ------------------------------------------------------------------ one decision
    def _path_id(self, p: int) -> int:
        return int(self.path_ids[p]) if self.path_ids is not None else p

    def _request(self, system: str, messages: list[tuple[str, str]], digest: str) -> LLMRequest:
        return LLMRequest(system=system, messages=tuple(messages), model=self.backend.model,
                          model_version=self.backend.model_version, temperature=self.cfg.llm.temperature,
                          prompt_version=self.s.prompt_version, agent_hash=self.cfg.agent_hash, obs_digest=digest,
                          replicate=self.replicate)

    def _decide_path(self, p: int, t: int, view: MarketView, spec: TurnSpec):
        s = self.s
        pid = self._path_id(p)
        prices = np.asarray(view.prices[p, : t + 1], float)
        returns = np.diff(np.log(prices))
        digest = hashlib.sha256(np.ascontiguousarray(returns, dtype="<f8").tobytes()).hexdigest()
        toolbox = ToolBox(prices, view.r, view.dt, view.pi_min, view.pi_max, s, self.hmm, self.gh_nodes, self.xtol)
        system = prompts.system_prompt(s, spec, view.r, view.dt, view.pi_min, view.pi_max)
        pi_prev = float(self._pi[p])
        messages = [("user", prompts.last_turn(prompts.user_prompt(s, t, returns, pi_prev, self._notes[p]), 0,
                                               s.max_turns))]
        turn = retries = n_tool_calls = n_tool_errors = n_invalid = 0
        last_error = ""
        while True:
            if turn >= s.max_turns:
                return self._fallback(pid, p, t, pi_prev, turn, n_tool_calls, n_tool_errors, n_invalid,
                                      last_error or "turn budget exhausted without a decision")
            req = self._request(system, messages, digest)
            key = req.key
            entry = self.cache.get(key)
            from_cache = entry is not None
            if entry is None:
                text = self.backend.complete(req)
                if text is None:
                    return _Blocked(key)
                self.cache.put(req, text, self.backend.kind, {"model": req.model, "model_version": req.model_version})
            else:
                text = entry["response_text"]
            error, calls, args_out, alloc = "", None, None, None
            try:
                calls = parse_turn(text, spec)
                final = next((c for c in calls if c.name == spec.terminal), None)
                if final is not None:
                    args_out = final.args
                    alloc = (final.args["allocation"] if s.mode == "direct" else
                             self._hybrid_allocation(final.args, view))
            except ProtocolError as e:
                error = str(e)
            self.trace.turns.append({"path": pid, "t": t, "turn": turn, "key": key, "from_cache": from_cache,
                                     "valid": not error, "error": error, "reply": text,
                                     "request": json.dumps(req.wire(), sort_keys=True)})
            if error:
                n_invalid += 1
                last_error = f"invalid reply: {error}"
                if retries >= s.max_retries:
                    return self._fallback(pid, p, t, pi_prev, turn + 1, n_tool_calls, n_tool_errors, n_invalid,
                                          last_error)
                retries += 1
                messages += [("assistant", text), ("user", prompts.last_turn(prompts.invalid_message(error),
                                                                              turn + 1, s.max_turns))]
                turn += 1
                continue
            if alloc is not None:
                note = str(args_out.get("note", ""))
                self.trace.decisions.append({
                    "path": pid, "t": t, "pi_prev": pi_prev, "pi_decided": float(alloc), "fallback": False,
                    "fallback_reason": "", "n_turns": turn + 1, "n_tool_calls": n_tool_calls,
                    "n_tool_errors": n_tool_errors, "n_invalid": n_invalid, "terminal_tool": spec.terminal,
                    "rationale": str(args_out.get("rationale", "")), "note": note,
                    "final_args": json.dumps(args_out, sort_keys=True)})
                self._notes[p].append((t, float(alloc), note))
                return _Decided(float(alloc), note)
            results = []
            for c in calls:
                res = toolbox.call(c.name, c.args)
                is_error = "error" in res
                n_tool_calls += 1
                n_tool_errors += is_error
                self.trace.tool_calls.append({"path": pid, "t": t, "turn": turn, "tool": c.name,
                                              "args": json.dumps(c.args, sort_keys=True),
                                              "result": json.dumps(res, sort_keys=True), "is_error": is_error})
                results.append({"name": c.name, "args": c.args, "result": res})
            messages += [("assistant", text), ("user", prompts.last_turn(prompts.tool_results_message(results),
                                                                          turn + 1, s.max_turns))]
            turn += 1
            last_error = ""          # a valid tool turn clears the stale error from an earlier invalid reply

    def _hybrid_allocation(self, args: dict, view: MarketView) -> float:
        try:
            return final_allocation(args, view.r, view.dt, view.pi_min, view.pi_max, self.gh_nodes, self.xtol)
        except ValueError as e:
            raise ProtocolError(f"the optimiser could not evaluate this view ({e})") from None

    def _fallback(self, pid, p, t, pi_prev, n_turns, n_tool_calls, n_tool_errors, n_invalid, reason) -> _Decided:
        self.trace.decisions.append({
            "path": pid, "t": t, "pi_prev": pi_prev, "pi_decided": pi_prev, "fallback": True,
            "fallback_reason": reason, "n_turns": n_turns, "n_tool_calls": n_tool_calls,
            "n_tool_errors": n_tool_errors, "n_invalid": n_invalid, "terminal_tool": "", "rationale": "",
            "note": "", "final_args": ""})
        return _Decided(pi_prev, "")
