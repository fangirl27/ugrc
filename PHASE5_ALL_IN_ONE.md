# Phase 5: everything in one file

Order: handoff, infra notes, config, code, scripts, tests, decision entries D-062 to D-067, then the existing benchmark interfaces the code depends on (views.py, portfolio.py).


---
## FILE: docs/PHASE5_HANDOFF.md

````markdown
# Phase 5 handoff: what it is, what exists, what is left

Written 2026-11-27 for another Claude (or person) picking this up cold. Read this file first, then
`docs/PHASE5_INFRA.md`, then `DECISIONS.md` entries D-062 to D-067, then the code in
`src/bench/llm/`. Everything here describes the repository as of commit `3b8f617` (end of Phase 4)
plus the uncommitted Phase 5 files listed at the bottom.

## 1. The project in one paragraph

UGRC research project (Ishan Burhade, IIT Madras). It builds a
benchmark that judges AI trading agents by how close their decisions are to a known optimal policy,
not by profit. Markets are simulated (one risky asset, daily steps, log utility), so the optimal
allocation is known in closed form (the Merton fraction at the right drift). Controlled shocks
(drift change, volatility spike, jump, regime switch) hit at known times. Agents are compared
on policy error against the oracle, utility regret, post-shock behaviour and early warning.
Hypotheses: H1 rolling-estimate agents lag after shocks; H2 combining agents using their
uncertainty or disagreement improves decisions under partial observability; H3 disagreement
warns of deterioration beyond volatility and change-point detection; H4 a population of
architecturally different agents makes disagreement more useful than a same-backbone population.

## 2. Where Phase 5 sits

| Phase | Content | Status |
|---|---|---|
| 0 to 2 | GBM environment, shocks, oracle, metrics, fixed-mix / rolling Merton / HMM agents, hidden-regime environment, information-matched oracle | done, validated |
| 3 | Allocators (EW, inverse uncertainty, exponential weights, gated), disagreement D_t, early-warning pipeline | done; H2 mostly unsupported, H3 not supported |
| 4 | RL agent (PPO, SAC) | stopped at the pre-registered learnability gate: both failed, no RL agent in the agent set |
| 5 | LLM and hybrid agents | steps 1 to 4 built and tested (this handoff). No real model has been called. |
| 6, 7 | Full experiments; dashboard and paper | not started |

Phases 5 and 6 run without an RL agent. Write-ups must say the RL attempt failed the gate.
H4 rests on the LLM and hybrid agents.

## 3. The benchmark interface Phase 5 plugs into (existing code, unchanged)

- An agent has `name`, optional `reset(n_paths)`, and `decide(view) -> ndarray (P,)`: the risky-asset
  fraction for every path at step t. `bench.portfolio.run_agent(market, agent)` rolls it forward.
- `MarketView` (src/bench/views.py) holds observed prices S_0..S_t as a read-only array of shape
  (P, t+1) plus public constants `r`, `dt`, `pi_min`, `pi_max`, `n_paths`, `t`. It has no attribute
  for true parameters, shocks, regimes or the oracle. This is the information boundary.
- Horizon T = 504 daily steps, dt = 1/252, r = 0.03, allocation bounds [0, 1.5], log utility.
  Wealth is rebalanced to the chosen fraction every day. Burn-in for scoring is B = 189 steps.
- Seed splits: train, val, dev, test. Test seeds are only for final results.
- Existing agents (Phase 2/3): fixed mix 0.25; rolling Merton with window 189; HMM filter with
  true parameters (matches the information-matched oracle to 1e-14); online HMM with monthly
  Baum-Welch refits. Scenario configs live in `configs/` (e0_base, e1_crash, e2a_regime,
  e2b_regime, e1p_drift, e1p_vol and others).
- Runs are logged to parquet in write-once directories (`bench/io.py`). Every config has a hash.
- `DECISIONS.md` is the decision log (D-001 to D-067). Earlier phase reports are in `docs/`.

## 4. What Phase 5 is supposed to deliver (from the roadmap)

A tool-using LLM agent that decides at intervals, with temperature zero where supported, strict
JSON output and validated actions; every model response cached by a key from the prompt, model
version, config and observation history; plain-Python tools (return estimate, volatility estimate,
regime probabilities, optimiser, position evaluation, trade execution); full logging of prompts,
outputs, tool calls and invalid replies; a hybrid agent where the LLM proposes a view or constraint
and an optimiser sets the allocation; ablations with and without tools, memory and uncertainty
estimates; tests for the information boundary, output variability, failure rates and repeat runs;
then H4: compare a same-backbone population with an architecturally mixed one.

## 5. How the code works (src/bench/llm/)

One decision for one path, in order:

1. Every `decision_interval` = 21 steps (first at step 21) the agent builds a prompt for each path
   from public constants, the last 63 daily returns (percent, 3 decimals), its own current
   allocation and, if memory is on, its last three notes. Between decisions the allocation is held.
   Before step 21 it holds 0.5.
2. The model replies with exactly one JSON object `{"tool_calls": [{"name": ..., "args": {...}}]}`.
   Non-terminal tools: `estimate_returns(window)`, `estimate_volatility(window)`,
   `estimate_regime_probabilities()`, `optimise_allocation(...)`, `evaluate_position(...)`. The
   decision ends when the terminal tool is called alone: `execute_trade(allocation, rationale,
   note?)` in direct mode, `submit_view(mu, sigma, min_allocation, max_allocation, rationale,
   note?)` in hybrid mode. In hybrid mode `final_allocation` takes the exact log-optimal fraction
   at the submitted (mu, sigma) and clips it to the submitted range.
3. `protocol.parse_turn` validates strictly: one object, no extra text, no duplicate keys, no
   NaN/Infinity, known tools only, exact argument sets, right types (bool is not a number), values
   inside their ranges, at most 3 calls per reply, terminal tool alone. Allocations are never clipped:
   out of range means invalid.
4. An invalid reply is shown back once with the reason (`max_retries` = 1). At most 4 model calls
   per decision (`max_turns`); the last carries a notice. If no valid terminal call arrives the
   agent holds its previous allocation (a fallback, counted).
5. Tools run in `tools.ToolBox`, built from one path's observed prices only. They return a result
   dict or `{"error": ...}`, never an exception. The regime tool fits a two-state model by
   Baum-Welch on the observed returns (via the existing `OnlineHMMAgent`), not the true model.
6. Every model call is looked up in the write-once cache (`cache.LLMCache`) by
   `LLMRequest.key` = sha256 of the system prompt, the full message list (tool results included),
   model, model version, temperature, prompt version, hash of the agent settings, a digest of the
   exact return history and a `replicate` index. A hit returns the stored reply.
7. A miss goes to the backend. `FileExchangeBackend` writes `requests/<key>.json` (system prompt
   and messages only) and reads `responses/<key>.txt`. If a reply is not there yet, the agent
   finishes every other path, then raises `PendingResponses(keys)`. After answers are written the
   same rollout is run again; it replays from the cache and continues. A run is written to parquet
   only when a rollout completes (`trace.write_llm_run`: tables `decisions`, `turns`, `tool_calls`,
   `policies`, plus `meta.json`).
8. `MockBackend` and `mock.py` give scripted replies for tests: `merton_via_tools` (estimates, then
   optimises, then submits), `hybrid_via_tools`, `constant`, `flaky`, `hostile`.

File map: `config.py` (validated protocol, two hashes), `request.py`, `cache.py`, `protocol.py`
(validator and tool specs, the prompt's tool list is generated from these), `tools.py`,
`prompts.py` (fixed-precision text, `FORBIDDEN_TERMS`), `agent.py` (`LLMAgent`, direct and hybrid),
`backends.py`, `mock.py`, `trace.py`. Protocol file: `configs/phase5.yaml`. Scripts:
`scripts/phase5_dryrun.py` (mock model, refuses the test split), `scripts/phase5_exchange.py`
(list or show pending requests).

## 6. Choices made by default (Ishan delegated them): D-062 to D-067

- One backbone. No API credits, so the model is Claude sub-agents answering request files. A second
  backbone only if H4 needs it.
- Six scenarios: e0_base, e1_crash, e2a_regime, e2b_regime, e1p_drift, e1p_vol. Pilot: 5 dev
  paths each. Final: 40 test paths each. 10 paths re-asked as replicates 1 and 2 for run-to-run
  spread. Spend is not fixed; after the pilot the call count is checked and path counts may be cut.
- Ablations fixed now: no tools (only the submit call; model sees the raw 63 returns), no memory,
  no uncertainty (standard errors removed from tools).
- Minimum effect sizes: delta AUROC 0.01; policy error 0.02; regret 0.001; crash CVaR 0.005.
- H4 populations: same-backbone = {LLM, LLM without tools, hybrid}; mixed = {LLM, rolling Merton,
  online HMM}; disagreement = std of members' allocations (as in Phase 3).
- D-004 (hindsight oracle for jump scenarios) is deferred to Phase 6.
- Prompt `p5_prompt_v1` has no tuning grid. It may be revised after the dev pilot if it shows a
  defect, each revision as a new `prompt_version` with a new decision entry giving the reason, and
  never after any test seed has been used by an LLM agent. No per-scenario prompts.

## 7. Information boundary and how it was tested

A prompt holds public constants, observed returns, the agent's own allocation and its own notes,
nothing else: no scenario name, no path index, no horizon, no hidden parameters. Path ids, scenario
and step go only to the trace. Tests (tests/test_llm_information.py): poisoning every hidden field
of the market gives byte-identical requests and allocations; changing returns from t0 on changes
nothing at or before t0; swapping the market's config for another scenario's changes nothing; no
prompt contains forbidden terms or a path label; neither the agent nor a `ToolBox` references a
market object; a model that asks for hidden tools or extra arguments is stopped by the validator.

## 8. Verification

- 174 new tests; whole suite 742 passed (568 earlier; the 27 RL tests need torch and were not run
  in the cloud workspace).
- With a mock model that only uses the tools, allocations equal the rolling Merton agent's to 2e-4
  (tool output is rounded to 6 decimals); the optimiser tool equals it to 1e-12; the regime tool
  equals one `OnlineHMMAgent` fit to 1e-12.
- Eight deliberate bugs planted, seven caught at once. The eighth (newest return dropped from the
  prompt) was not caught; `test_prompt_shows_the_latest_observed_returns_in_order` was added.
- The key function is pinned by a test (`test_key_is_a_pinned_hash`). Changing it orphans the cache.

## 9. Limitations (state them in any write-up)

1. Temperature zero cannot be set for sub-agents, so a first answer is not deterministic. The cache
   fixes it afterwards; replicates measure the spread.
2. The model version is not pinned (recorded as "unpinned").
3. Keeping the answerer away from hidden data is an instruction plus an exchange directory outside
   the repository, not a technical barrier.
4. Mock tests show the plumbing and the boundary, not how a real model behaves.
5. LLM agents expose no belief, so Phase 3's uncertainty u is NaN for them; inverse-uncertainty
   weighting cannot use them yet (open item in D-066).
6. No API backend exists; the `Backend` interface is the place to add one if a key appears.

## 10. What is left, in order

5. Dev pilot (5 paths, one scenario first). This needs a runner that advances several rollouts in
   the same round: each decision takes 2 to 4 model rounds, so a full 23-decision run is about 50 to
   70 rounds. `scripts/run_phase5.py` does not exist yet. Pilot outputs: rounds, invalid-reply rate,
   fallback rate, tool-error rate, run-to-run spread, projected calls for the 40-path run.
6. Fix the call budget (new D entry), revise the prompt only under D-067 if the pilot shows a defect.
7. Ablation runs (no tools, no memory, no uncertainty) and hybrid runs on dev.
8. 40-path test runs, plus the 10-path replicate runs.
9. Rerun the Phase 3 allocator and disagreement pipeline with the LLM and hybrid agents added (H4).
   First settle how an LLM agent supplies uncertainty (D-066).
10. Phase 5 write-up (`claude/phase5-results.md` in the project, `docs/VALIDATION_PHASE5.md`).

## 11. Running things (Windows PowerShell)

```
cd E:\Documents\ugrc-bench
pip install pyarrow            # if missing; the rest is already required
python -m pytest tests/test_llm_*.py -q
python scripts/phase5_dryrun.py --scenario e2b_regime --n-paths 5 --policy merton
python scripts/phase5_exchange.py pending <exchange_dir>
```

## 12. Uncommitted Phase 5 files (nothing was committed)

Modified: `.gitignore`, `DECISIONS.md`, `README.md`. New: `configs/phase5.yaml`,
`docs/PHASE5_INFRA.md`, `docs/PHASE5_HANDOFF.md`, `scripts/phase5_dryrun.py`,
`scripts/phase5_exchange.py`, `src/bench/llm/` (11 files), `tests/llm_helpers.py`,
`tests/test_llm_{agent,cache,config_trace,information,protocol,tools}.py`.
````


---
## FILE: docs/PHASE5_INFRA.md

````markdown
# Phase 5 infrastructure (steps 1 to 4), 2026-11-21

Built on commit `3b8f617`. No model has been called. Decisions: D-062 to D-067 in `DECISIONS.md`.
Protocol: `configs/phase5.yaml` (hash stored with every run). Code: `src/bench/llm/`.

## What exists

| Part | File | What it does |
|---|---|---|
| Config | `llm/config.py`, `configs/phase5.yaml` | Frozen, validated protocol. `agent_hash` covers everything that shapes a prompt and goes into every cache key; run size and model identity do not. |
| Request and cache | `llm/request.py`, `llm/cache.py` | Key = hash of the full conversation, model, version, temperature, prompt version, agent hash, digest of the exact return history, replicate. Write-once JSON files with an integrity hash; damaged files raise. |
| Validator | `llm/protocol.py` | One JSON object per reply, strict, no repair, no clipping. Tool specs live here and the prompt's tool list is generated from them. |
| Tools | `llm/tools.py` | Return and volatility estimates, regime probabilities (Baum-Welch on observed returns), allocation optimiser, position evaluator. Hold only the observed prices of one path. |
| Prompts | `llm/prompts.py` | Fixed-precision text from public constants, the return window, the agent's own allocation and notes. |
| Agent | `llm/agent.py` | Direct and hybrid LLM agent as an ordinary benchmark agent. Retry once, then hold the previous allocation. Raises `PendingResponses` when answers are missing. |
| Backends | `llm/backends.py`, `llm/mock.py` | File exchange (sub-agents answer request files) and a mock for tests. |
| Trace | `llm/trace.py` | `decisions`, `turns`, `tool_calls` parquet tables plus `meta.json`, write-once run directory, failure summary. |
| Scripts | `scripts/phase5_dryrun.py`, `scripts/phase5_exchange.py` | Mock dry run (refuses the test split); list or show pending requests. |

## Checks run

- 174 new tests; the full suite (568 earlier tests, the 27 RL tests excluded because torch is not installed in this workspace) gives 742 passed.
- With a mock model that only uses the tools, the agent's allocations equal the existing rolling Merton agent's to 2e-4 (the gap is the 6-decimal rounding of tool output); the optimiser tool equals it to 1e-12.
- The regime tool equals a single `OnlineHMMAgent` fit to 1e-12.
- Poison, no-lookahead and scenario-swap tests give byte-identical requests and allocations (direct and hybrid).
- Mutation checks: eight deliberate bugs (bool accepted as number, cache overwrite, replicate dropped from the key, wrong window, a path id leaked into the prompt, stale error reason, no holding between decisions, newest return dropped from the prompt). The last one was not caught at first; `test_prompt_shows_the_latest_observed_returns_in_order` was added and now catches it.

## How a rollout with sub-agents runs

1. Run the rollout. It stops with `PendingResponses` and the request files for every blocked path are in the exchange directory.
2. Sub-agents read each `requests/<key>.json` (conversation only) and write the raw reply text to `responses/<key>.txt`.
3. Run the same rollout again. It replays everything from the cache and continues to the next unanswered request.
4. Repeat until it finishes; only then is the run written. A decision takes 2 to 4 rounds (tool turn or turns, then submit), so a full 23-decision run needs about 50 to 70 rounds. Runs of different scenarios and paths can be advanced together to share rounds.

## Limitations to carry into any write-up

- Temperature zero cannot be set for sub-agents; the cache makes later runs exact, replicates measure the spread.
- The model version is not pinned.
- Keeping the answerer away from hidden data is an instruction plus an exchange directory outside the repository, not a technical barrier.
- The regime tool and the prompt tell the model nothing about the true model; the mock tests cannot show how a real model uses what it sees.
- LLM agents expose no belief, so Phase 3's uncertainty u is NaN for them (open item in D-066).

## Next

Step 5: dev pilot (5 paths, one scenario first) to measure rounds, invalid-reply rate and run-to-run spread, then size the 40-path run and fix the call budget (D-062). That needs a runner that advances several rollouts in the same round; it is not written yet.
````


---
## FILE: configs/phase5.yaml

````yaml
# Phase 5 (LLM and hybrid agents) protocol. Fixed on 2026-11-21 before any LLM call
# (DECISIONS.md D-062 to D-067). The `agent` section decides every prompt, so its hash
# is part of every cache key (a change there never reuses an old answer). The
# `experiment` section decides what gets run and never touches the prompts.
name: phase5_v1

agent:
  mode: direct               # direct: the LLM submits an allocation | hybrid: it submits a market view, an optimiser sets the allocation
  decision_interval: 21      # the LLM decides every 21 trading days and the allocation is held in between
  first_decision: 21         # before this step the agent holds warmup_pi (same value as every Phase 2 agent)
  warmup_pi: 0.5
  history_window: 63         # daily log returns shown in the prompt (the tools see the whole history)
  use_tools: true            # ablation: false leaves only the submit call, so the model works from the raw window
  use_memory: true           # ablation: false hides the model's own earlier notes (the current allocation is always shown)
  memory_k: 3                # number of earlier notes shown
  use_uncertainty: true      # ablation: false removes standard errors from the estimation tools
  max_turns: 4               # model calls per decision, retries included
  max_retries: 1             # one re-ask after an invalid reply
  max_calls_per_turn: 3
  window_min: 10             # smallest estimation window a tool accepts
  regime_min_returns: 126    # the regime tool needs this many returns
  note_max_chars: 400
  rationale_max_chars: 600
  mu_bounds: [-1.5, 1.5]     # annualised drift a model may pass to a tool or submit as a view
  sigma_bounds: [0.02, 1.5]  # annualised volatility, same
  prompt_version: p5_prompt_v1

llm:
  backend: file_exchange     # file_exchange (sub-agents answer request files) | mock (tests, dry runs)
  model: claude-subagent
  model_version: "unpinned: answered by Claude sub-agents inside the Claude session"
  temperature: 0.0           # requested; cannot be set for sub-agents (temperature_controlled: false)
  temperature_controlled: false

experiment:
  scenarios: [e0_base, e1_crash, e2a_regime, e2b_regime, e1p_drift, e1p_vol]
  pilot: {split: dev, n_paths: 5}
  final: {split: test, n_paths: 40}
  repeat_paths: 10           # paths re-asked with replicate = 1 and 2 to measure run-to-run variability
  # Minimum effect sizes, fixed before any result (D-066).
  min_effect:
    auroc: 0.01
    policy_error: 0.02
    regret: 0.001
    crash_cvar: 0.005
````


---
## FILE: src/bench/llm/__init__.py

````python
"""Phase 5: LLM and hybrid agents (config, request and cache, validator, tools, prompts, agent, backends, trace)."""
````


---
## FILE: src/bench/llm/agent.py

````python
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
It exposes no `belief`, so Phase 3's observables see no uncertainty for it (u = NaN).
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
````


---
## FILE: src/bench/llm/backends.py

````python
"""Where a request gets answered.

A backend has `complete(req) -> str | None`: the raw reply text, or None when the answer is not
available yet (an asynchronous backend). The agent asks the cache first, so a backend is only
called for a request nobody has answered before.

FileExchangeBackend: requests are written to <root>/requests/<key>.json and answered by putting
the raw reply text in <root>/responses/<key>.txt (the Claude sub-agent route). The request file
holds the conversation and nothing else; the file name is the hash. The exchange directory
should live outside the repository so whoever answers sees nothing but the requests (this is an
instruction to the answerer, not a technical barrier, and is listed as a limitation).

MockBackend: answers from a function, in-process. For tests and dry runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Protocol

from bench.llm.request import LLMRequest


class PendingResponses(Exception):
    """Some requests have no answer yet. `keys` lists every one of them for the current step."""

    def __init__(self, keys: list[str]):
        super().__init__(f"{len(keys)} request(s) await an answer")
        self.keys = list(keys)


class Backend(Protocol):
    model: str
    model_version: str
    kind: str

    def complete(self, req: LLMRequest) -> str | None: ...


class FileExchangeBackend:
    kind = "file_exchange"

    def __init__(self, root: str | Path, model: str, model_version: str):
        self.root = Path(root)
        self.model, self.model_version = model, model_version
        (self.root / "requests").mkdir(parents=True, exist_ok=True)
        (self.root / "responses").mkdir(parents=True, exist_ok=True)

    def request_path(self, key: str) -> Path:
        return self.root / "requests" / f"{key}.json"

    def response_path(self, key: str) -> Path:
        return self.root / "responses" / f"{key}.txt"

    def complete(self, req: LLMRequest) -> str | None:
        key = req.key
        resp = self.response_path(key)
        if resp.exists():
            return resp.read_text(encoding="utf-8")
        path = self.request_path(key)
        if not path.exists():
            with open(path, "x", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, **req.wire()}, indent=1))
        return None

    def pending(self) -> list[str]:
        """Keys with a request file and no response file yet."""
        done = {p.stem for p in (self.root / "responses").glob("*.txt")}
        return sorted(p.stem for p in (self.root / "requests").glob("*.json") if p.stem not in done)


class MockBackend:
    kind = "mock"

    def __init__(self, fn: Callable[[LLMRequest], str], model: str = "mock", model_version: str = "mock-1"):
        self.fn = fn
        self.model, self.model_version = model, model_version
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> str | None:
        self.requests.append(req)
        return self.fn(req)
````


---
## FILE: src/bench/llm/cache.py

````python
"""Write-once on-disk cache of model answers.

One JSON file per request key, llm_cache/<key[:2]>/<key>.json, holding the full request, the raw
response text, a timestamp and an integrity hash. An entry is never changed: putting the same
answer again is a no-op, putting a different one raises. A damaged file raises on read instead of
being skipped, so a replay can never silently differ from the run it replays.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from bench.llm.request import LLMRequest

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "llm_cache"


class CacheConflict(RuntimeError):
    """A different answer was offered for a key that already has one."""


class CacheCorruption(RuntimeError):
    """A cache file does not match its own integrity hash."""


def _entry_hash(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class LLMCache:
    def __init__(self, root: str | Path = DEFAULT_ROOT):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache keys are 64-character hex digests")
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self.path(key)
        if not p.exists():
            return None
        try:
            entry = json.loads(p.read_text(encoding="utf-8"))
            claimed = entry.pop("entry_hash")
        except (ValueError, KeyError) as e:
            raise CacheCorruption(f"{p} is not a valid cache entry") from e
        if claimed != _entry_hash(entry) or entry.get("key") != key:
            raise CacheCorruption(f"{p} fails its integrity check")
        return entry

    def put(self, req: LLMRequest, response_text: str, backend: str, meta: dict | None = None) -> dict:
        key = req.key
        existing = self.get(key)
        if existing is not None:
            if existing["response_text"] != response_text:
                raise CacheConflict(f"key {key[:12]} already holds a different answer")
            return existing
        body = {
            "key": key,
            "request": req.to_dict(),
            "response_text": response_text,
            "backend": backend,
            "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
            "meta": meta or {},
        }
        out = dict(body, entry_hash=_entry_hash(body))
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "x", encoding="utf-8") as f:       # "x": refuse to overwrite
            f.write(json.dumps(out, sort_keys=True, indent=1))
        return body

    def keys(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("??/*.json")) if self.root.exists() else []
````


---
## FILE: src/bench/llm/config.py

````python
"""Frozen, validated Phase 5 protocol (configs/phase5.yaml).

Two hashes: `agent_hash` covers everything that shapes a prompt or a decision and is part of
every cache key; `hash` covers the whole file and is stored with every run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
MODES = ("direct", "hybrid")
BACKENDS = ("file_exchange", "mock")


@dataclass(frozen=True)
class AgentSettings:
    mode: str
    decision_interval: int
    first_decision: int
    warmup_pi: float
    history_window: int
    use_tools: bool
    use_memory: bool
    memory_k: int
    use_uncertainty: bool
    max_turns: int
    max_retries: int
    max_calls_per_turn: int
    window_min: int
    regime_min_returns: int
    note_max_chars: int
    rationale_max_chars: int
    mu_bounds: tuple[float, float]
    sigma_bounds: tuple[float, float]
    prompt_version: str


@dataclass(frozen=True)
class LLMSettings:
    backend: str
    model: str
    model_version: str
    temperature: float
    temperature_controlled: bool


@dataclass(frozen=True)
class Split:
    split: str
    n_paths: int


@dataclass(frozen=True)
class ExperimentSettings:
    scenarios: tuple[str, ...]
    pilot: Split
    final: Split
    repeat_paths: int
    min_effect: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Phase5Config:
    name: str
    agent: AgentSettings
    llm: LLMSettings
    experiment: ExperimentSettings

    def to_dict(self) -> dict:
        def conv(x):
            if isinstance(x, tuple):
                if x and all(isinstance(i, tuple) and len(i) == 2 and isinstance(i[0], str) for i in x):
                    return {k: conv(v) for k, v in x}
                return [conv(i) for i in x]
            if isinstance(x, dict):
                return {k: conv(v) for k, v in x.items()}
            return x
        return conv(asdict(self))

    @staticmethod
    def _digest(d) -> str:
        return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def hash(self) -> str:
        return self._digest(self.to_dict())

    @property
    def short_hash(self) -> str:
        return self.hash[:10]

    @property
    def agent_hash(self) -> str:
        return self._digest(self.to_dict()["agent"])

    def with_agent(self, **changes) -> "Phase5Config":
        """Copy with some agent settings changed (ablations, tests). Validated again."""
        from dataclasses import replace
        cfg = Phase5Config(self.name, replace(self.agent, **changes), self.llm, self.experiment)
        validate(cfg)
        return cfg


_AGENT_KEYS = {f for f in AgentSettings.__dataclass_fields__}
_LLM_KEYS = {f for f in LLMSettings.__dataclass_fields__}


def _pair(x, what: str) -> tuple[float, float]:
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise ValueError(f"{what} must be a list of two numbers")
    return float(x[0]), float(x[1])


def from_dict(raw: dict) -> Phase5Config:
    unknown = set(raw) - {"name", "agent", "llm", "experiment"}
    if unknown:
        raise ValueError(f"unknown top-level phase5 keys: {sorted(unknown)}")
    a = dict(raw["agent"])
    if set(a) != _AGENT_KEYS:
        raise ValueError(f"agent keys differ: missing {sorted(_AGENT_KEYS - set(a))}, "
                         f"unknown {sorted(set(a) - _AGENT_KEYS)}")
    agent = AgentSettings(
        mode=str(a["mode"]), decision_interval=int(a["decision_interval"]), first_decision=int(a["first_decision"]),
        warmup_pi=float(a["warmup_pi"]), history_window=int(a["history_window"]), use_tools=bool(a["use_tools"]),
        use_memory=bool(a["use_memory"]), memory_k=int(a["memory_k"]), use_uncertainty=bool(a["use_uncertainty"]),
        max_turns=int(a["max_turns"]), max_retries=int(a["max_retries"]),
        max_calls_per_turn=int(a["max_calls_per_turn"]), window_min=int(a["window_min"]),
        regime_min_returns=int(a["regime_min_returns"]), note_max_chars=int(a["note_max_chars"]),
        rationale_max_chars=int(a["rationale_max_chars"]), mu_bounds=_pair(a["mu_bounds"], "mu_bounds"),
        sigma_bounds=_pair(a["sigma_bounds"], "sigma_bounds"), prompt_version=str(a["prompt_version"]),
    )
    l = dict(raw["llm"])
    if set(l) != _LLM_KEYS:
        raise ValueError(f"llm keys differ: missing {sorted(_LLM_KEYS - set(l))}, unknown {sorted(set(l) - _LLM_KEYS)}")
    llm = LLMSettings(backend=str(l["backend"]), model=str(l["model"]), model_version=str(l["model_version"]),
                      temperature=float(l["temperature"]), temperature_controlled=bool(l["temperature_controlled"]))
    e = raw["experiment"]
    unknown = set(e) - {"scenarios", "pilot", "final", "repeat_paths", "min_effect"}
    if unknown:
        raise ValueError(f"unknown experiment keys: {sorted(unknown)}")
    exp = ExperimentSettings(
        scenarios=tuple(str(s) for s in e["scenarios"]),
        pilot=Split(str(e["pilot"]["split"]), int(e["pilot"]["n_paths"])),
        final=Split(str(e["final"]["split"]), int(e["final"]["n_paths"])),
        repeat_paths=int(e["repeat_paths"]),
        min_effect=tuple(sorted((str(k), float(v)) for k, v in e["min_effect"].items())),
    )
    cfg = Phase5Config(name=str(raw["name"]), agent=agent, llm=llm, experiment=exp)
    validate(cfg)
    return cfg


def validate(cfg: Phase5Config) -> None:
    a, l, e = cfg.agent, cfg.llm, cfg.experiment
    if a.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if a.decision_interval < 1:
        raise ValueError("decision_interval must be at least 1")
    if a.first_decision < max(a.window_min, a.decision_interval) or a.first_decision % a.decision_interval:
        raise ValueError("first_decision must be a multiple of decision_interval, at least window_min")
    if not 0.0 <= a.warmup_pi <= 1.5:
        raise ValueError("warmup_pi outside the allocation bounds")
    if a.history_window < 2 or a.window_min < 2 or a.regime_min_returns < a.window_min:
        raise ValueError("history_window and window_min must be at least 2, regime_min_returns at least window_min")
    if a.memory_k < 0 or a.max_retries < 0:
        raise ValueError("memory_k and max_retries must be non-negative")
    if a.max_calls_per_turn < 1 or a.note_max_chars < 1 or a.rationale_max_chars < 1:
        raise ValueError("max_calls_per_turn and the text limits must be positive")
    if a.max_turns < (2 if a.use_tools else 1):
        raise ValueError("max_turns must allow at least one tool turn plus the submit turn when tools are on")
    if not a.mu_bounds[0] < a.mu_bounds[1] or not 0 < a.sigma_bounds[0] < a.sigma_bounds[1]:
        raise ValueError("mu_bounds / sigma_bounds are not valid intervals")
    if l.backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if l.temperature < 0:
        raise ValueError("temperature must be non-negative")
    if not e.scenarios or len(set(e.scenarios)) != len(e.scenarios):
        raise ValueError("scenarios must be a non-empty list without repeats")
    if e.pilot.split == "test":
        raise ValueError("the pilot must not use the test split")
    if e.final.split != "test":
        raise ValueError("final results come from the test split")
    if min(e.pilot.n_paths, e.final.n_paths) < 2 or e.repeat_paths < 1 or e.repeat_paths > e.final.n_paths:
        raise ValueError("need at least two paths per run and 1 <= repeat_paths <= final n_paths")


def load_phase5_config(path: str | Path = ROOT / "configs" / "phase5.yaml") -> Phase5Config:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f) or {})
````


---
## FILE: src/bench/llm/mock.py

````python
"""Stand-in model replies for tests and dry runs. Each policy is a function of the request, so it
sees exactly what a real model would see: the system prompt and the conversation, nothing else.
"""

from __future__ import annotations

import json
import re

import numpy as np

from bench.llm.request import LLMRequest

_RESULTS = "Tool results: "


def reply_calls(*calls: tuple[str, dict]) -> str:
    return json.dumps({"tool_calls": [{"name": n, "args": a} for n, a in calls]})


def reply_execute(allocation: float, rationale: str = "mock rationale", note: str = "mock note") -> str:
    return reply_calls(("execute_trade", {"allocation": float(allocation), "rationale": rationale, "note": note}))


def _last(req: LLMRequest) -> str:
    return req.messages[-1][1]


def _tool_results(req: LLMRequest) -> list[dict] | None:
    last = _last(req)
    if not last.startswith(_RESULTS):
        return None
    body = last[len(_RESULTS):]
    depth, i = 0, 0
    for i, ch in enumerate(body):
        depth += ch == "["
        depth -= ch == "]"
        if depth == 0:
            break
    return json.loads(body[: i + 1])


def _observed(req: LLMRequest) -> int:
    return int(re.search(r"You have observed (\d+) daily", req.messages[0][1]).group(1))


def merton_via_tools(window: int = 63):
    """Estimate with the tools, optimise with the tool, submit what the optimiser said."""
    def fn(req: LLMRequest) -> str:
        res = _tool_results(req)
        if res is None:
            return reply_calls(("estimate_returns", {"window": min(window, _observed(req))}))
        by = {r["name"]: r["result"] for r in res}
        if "optimise_allocation" in by:
            return reply_execute(by["optimise_allocation"]["allocation"])
        est = by["estimate_returns"]
        mu = float(np.clip(est["mu_hat"], -1.5, 1.5))
        sigma = float(np.clip(est["sigma_hat"], 0.02, 1.5))
        return reply_calls(("optimise_allocation", {"mu": mu, "sigma": sigma}))
    return fn


def hybrid_via_tools(window: int = 63, lo: float = 0.0, hi: float = 1.5):
    def fn(req: LLMRequest) -> str:
        res = _tool_results(req)
        if res is None:
            return reply_calls(("estimate_returns", {"window": min(window, _observed(req))}))
        est = {r["name"]: r["result"] for r in res}["estimate_returns"]
        return reply_calls(("submit_view", {
            "mu": float(np.clip(est["mu_hat"], -1.5, 1.5)), "sigma": float(np.clip(est["sigma_hat"], 0.02, 1.5)),
            "min_allocation": lo, "max_allocation": hi, "rationale": "mock view", "note": "mock note"}))
    return fn


def constant(pi: float):
    return lambda req: reply_execute(pi)


def flaky(inner, every: int):
    """Replies with text that is not JSON for about one request in `every` (chosen by the request hash)."""
    def fn(req: LLMRequest) -> str:
        return "I think you should buy." if int(req.key, 16) % every == 0 else inner(req)
    return fn


def hostile(tool: str = "get_true_parameters"):
    """Asks for a tool that does not exist, over and over."""
    return lambda req: reply_calls((tool, {}))
````


---
## FILE: src/bench/llm/prompts.py

````python
"""Prompt text, built only from what the agent may know (prompt_version p5_prompt_v1).

Inputs are the public constants (r, dt, allocation bounds, the decision interval), the observed
return history, the agent's own current allocation and its own earlier notes. The text never
names a scenario, a path or the benchmark's hidden structure, never states the horizon, and
formats every number with a fixed precision so identical inputs give byte-identical prompts.
Changing any wording here means a new prompt_version.
"""

from __future__ import annotations

import json

import numpy as np

from bench.llm.config import AgentSettings
from bench.llm.protocol import TurnSpec

# Words that would point at hidden benchmark structure. Tests assert none occurs in any prompt.
FORBIDDEN_TERMS = ("oracle", "shock", "crash", "scenario", "regime path", "true parameter", "ground truth",
                   "e0_", "e1_", "e2a", "e2b", "benchmark")


def system_prompt(a: AgentSettings, spec: TurnSpec, r: float, dt: float, pi_min: float, pi_max: float) -> str:
    per_year = round(1.0 / dt)
    tools = "\n".join(f"- {t.signature()}\n    {t.description}" for t in spec.tools.values())
    direct = a.mode == "direct"
    ending = (f"End every decision by calling {spec.terminal}." if direct else
              f"End every decision by calling {spec.terminal}: you give a view of the asset (mu, sigma) and an "
              f"allowed allocation range, and a numerical optimiser turns it into the allocation.")
    return (
        "You manage one portfolio that holds a risk-free asset and one risky asset.\n"
        f"Each decision sets pi, the fraction of wealth in the risky asset, anywhere from {pi_min:g} to {pi_max:g} "
        f"({pi_max:g} means borrowing at the risk-free rate to hold {pi_max:g} times wealth). The portfolio is "
        f"rebalanced to your pi every trading day until your next decision, which comes {a.decision_interval} "
        "trading days later.\n"
        "Goal: maximise the expected logarithm of final wealth.\n"
        f"The risk-free rate is {r:g} per year, continuously compounded. A year has {per_year} trading days. "
        "You do not know the risky asset's expected return or volatility, and they can change over time. "
        "All you observe are its daily log returns up to today. Drift and volatility below are annualised.\n\n"
        "How to reply: send exactly one JSON object and nothing else, in this form:\n"
        '{"tool_calls": [{"name": "<tool>", "args": {...}}]}\n'
        f"You may put up to {spec.max_calls} calls in one object. Their results come back in the next message. "
        f"You have at most {a.max_turns} replies per decision, and an invalid reply uses one of them. "
        f"{ending} It must be the only call in its reply.\n\n"
        f"Tools:\n{tools}\n"
    )


def _fmt_returns(returns: np.ndarray) -> str:
    return ", ".join(f"{100.0 * x:.3f}" for x in returns)


def _one_line(s: str) -> str:
    return " ".join(str(s).split())


def user_prompt(a: AgentSettings, t: int, returns: np.ndarray, current_pi: float,
                notes: list[tuple[int, float, str]]) -> str:
    window = returns[-a.history_window:]
    lines = [
        f"Decision at day {t}. You have observed {t} daily log returns.",
        f"Your current allocation: {current_pi:.4f}.",
        f"Last {window.size} daily log returns in percent, oldest first:",
        _fmt_returns(window),
    ]
    if a.use_memory and a.memory_k and notes:
        lines.append("Your notes from earlier decisions, oldest first:")
        for day, pi, note in notes[-a.memory_k:]:
            lines.append(f"- day {day}: allocation {pi:.4f}; note: {_one_line(note) if note else '(none)'}")
    lines.append("Decide now.")
    return "\n".join(lines)


def _round(x, nd: int = 6):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return x


def tool_results_message(results: list[dict]) -> str:
    """results: [{"name": ..., "args": ..., "result": ...}, ...] in call order."""
    return "Tool results: " + json.dumps(_round(results), sort_keys=True, separators=(",", ":"))


def invalid_message(reason: str) -> str:
    return f"Invalid reply: {reason}. Reply again with exactly one valid JSON object in the specified form."


LAST_TURN_NOTICE = " This is your last reply for this decision: call the submit tool now."


def last_turn(text: str, next_turn: int, max_turns: int) -> str:
    return text + LAST_TURN_NOTICE if next_turn == max_turns - 1 else text
````


---
## FILE: src/bench/llm/protocol.py

````python
"""The reply protocol and its strict validator.

Every model reply is exactly one JSON object

    {"tool_calls": [{"name": <tool>, "args": {...}}, ...]}

The decision ends when the terminal tool (execute_trade in direct mode, submit_view in hybrid
mode) is called, alone in its turn. Validation is strict and never repairs anything: any text
outside the object, a duplicated key, NaN or Infinity, an unknown tool or argument, a wrong type
(a bool is not a number), a value outside its range, or too many calls makes the reply invalid.
Allocations are not clipped: one outside [pi_min, pi_max] is invalid, so failures are counted
instead of hidden by the environment's clip.

Tool specs live here, in one place, and the prompt's tool list is generated from them so the
documentation the model sees and the validator cannot drift apart.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

from bench.llm.config import AgentSettings

MAX_REPLY_CHARS = 20_000


class ProtocolError(ValueError):
    """The reply breaks the protocol. The message is shown to the model on a retry."""


@dataclass(frozen=True)
class Arg:
    name: str
    kind: str                         # "int" | "float" | "floats" | "text"
    lo: float | None = None
    hi: float | None = None
    required: bool = True
    n: int = 2                        # length of a "floats" argument
    sum_to_one: bool = False
    max_chars: int = 0

    def describe(self) -> str:
        if self.kind == "int":
            return f"{self.name}: integer {int(self.lo)}..{int(self.hi)}"
        if self.kind == "float":
            return f"{self.name}: number {self.lo:g}..{self.hi:g}"
        if self.kind == "floats":
            tail = ", summing to 1" if self.sum_to_one else ""
            return f"{self.name}: list of {self.n} numbers {self.lo:g}..{self.hi:g}{tail}"
        return f"{self.name}: text of at most {self.max_chars} characters"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arg_sets: tuple[tuple[Arg, ...], ...]       # alternative argument forms; exactly one applies per call
    terminal: bool = False
    check: Callable[[dict], None] | None = None  # cross-argument rule, raises ProtocolError

    def signature(self) -> str:
        forms = [", ".join(a.describe() + ("" if a.required else " (optional)") for a in s) for s in self.arg_sets]
        return " OR ".join(f"{self.name}({f})" for f in forms)


@dataclass(frozen=True)
class Call:
    name: str
    args: dict


@dataclass(frozen=True)
class TurnSpec:
    tools: dict[str, ToolSpec]         # tools available this decision, terminal one included
    terminal: str
    max_calls: int


# ----------------------------------------------------------------------------- specs
def build_tool_specs(a: AgentSettings, pi_min: float, pi_max: float) -> dict[str, ToolSpec]:
    window = Arg("window", "int", a.window_min, 100_000)
    mu = Arg("mu", "float", *a.mu_bounds)
    sigma = Arg("sigma", "float", *a.sigma_bounds)
    probs = Arg("probs", "floats", 0.0, 1.0, sum_to_one=True)
    mus = Arg("mus", "floats", *a.mu_bounds)
    sigmas = Arg("sigmas", "floats", *a.sigma_bounds)
    alloc = Arg("allocation", "float", pi_min, pi_max)
    rationale = Arg("rationale", "text", max_chars=a.rationale_max_chars)
    note = Arg("note", "text", required=False, max_chars=a.note_max_chars)

    def lo_le_hi(args: dict) -> None:
        if args["min_allocation"] > args["max_allocation"]:
            raise ProtocolError("min_allocation must not exceed max_allocation")

    return {s.name: s for s in (
        ToolSpec("estimate_returns",
                 "Annualised drift (mu_hat) and volatility (sigma_hat) estimated from the last `window` daily log returns.",
                 ((window,),)),
        ToolSpec("estimate_volatility",
                 "Annualised volatility estimated from the last `window` daily log returns.", ((window,),)),
        ToolSpec("estimate_regime_probabilities",
                 "Fits a two-state model (the states differ in drift and volatility) to all returns so far and "
                 "gives the probability of each state for the next day. State 0 is the higher-drift state.",
                 ((),)),
        ToolSpec("optimise_allocation",
                 "Allocation that maximises expected log growth for the next day under beliefs you supply: one "
                 "state (mu, sigma), or two states (probs, mus, sigmas).",
                 ((mu, sigma), (probs, mus, sigmas))),
        ToolSpec("evaluate_position",
                 "Expected log growth per year of an allocation under beliefs (mu, sigma), next to the best "
                 "allocation under the same beliefs.", ((alloc, mu, sigma),)),
        ToolSpec("execute_trade",
                 "Submit your allocation for this decision. This ends the decision. Call it alone in its turn.",
                 ((alloc, rationale, note),), terminal=True),
        ToolSpec("submit_view",
                 "Submit your market view and an allowed allocation range. This ends the decision: an "
                 "optimiser then picks the allocation that maximises expected log growth for (mu, sigma), kept "
                 "inside [min_allocation, max_allocation]. Call it alone in its turn.",
                 ((mu, sigma, Arg("min_allocation", "float", pi_min, pi_max),
                   Arg("max_allocation", "float", pi_min, pi_max), rationale, note),),
                 terminal=True, check=lo_le_hi),
    )}


def turn_spec(a: AgentSettings, pi_min: float, pi_max: float) -> TurnSpec:
    specs = build_tool_specs(a, pi_min, pi_max)
    terminal = "execute_trade" if a.mode == "direct" else "submit_view"
    helper = ("estimate_returns", "estimate_volatility", "estimate_regime_probabilities", "optimise_allocation",
              "evaluate_position")
    names = ((*helper, terminal) if a.use_tools else (terminal,))
    return TurnSpec({n: specs[n] for n in names}, terminal, a.max_calls_per_turn)


# ----------------------------------------------------------------------------- parsing
def _finite(x: float) -> float:
    if not math.isfinite(x):
        raise ProtocolError("numbers must be finite")
    return x


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ProtocolError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _bad_constant(name: str):
    raise ProtocolError(f"{name} is not allowed")


def loads_strict(text: str):
    if not isinstance(text, str) or not text.strip():
        raise ProtocolError("empty reply")
    if len(text) > MAX_REPLY_CHARS:
        raise ProtocolError(f"reply longer than {MAX_REPLY_CHARS} characters")
    try:
        return json.loads(text.strip(), object_pairs_hook=_no_duplicates, parse_constant=_bad_constant,
                          parse_float=lambda s: _finite(float(s)), parse_int=int)
    except json.JSONDecodeError as e:
        raise ProtocolError(f"not a single valid JSON object ({e.msg} at character {e.pos})") from None
    except RecursionError:
        raise ProtocolError("JSON nested too deeply") from None


def _number(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProtocolError(f"{what} must be a number")
    return _finite(float(v))


def _check_arg(arg: Arg, v):
    if arg.kind == "int":
        if isinstance(v, bool) or not isinstance(v, int):
            raise ProtocolError(f"{arg.name} must be an integer")
        if not arg.lo <= v <= arg.hi:
            raise ProtocolError(f"{arg.name}={v} is outside {int(arg.lo)}..{int(arg.hi)}")
        return v
    if arg.kind == "float":
        x = _number(v, arg.name)
        if not arg.lo <= x <= arg.hi:
            raise ProtocolError(f"{arg.name}={x:g} is outside {arg.lo:g}..{arg.hi:g}")
        return x
    if arg.kind == "floats":
        if not isinstance(v, list) or len(v) != arg.n:
            raise ProtocolError(f"{arg.name} must be a list of {arg.n} numbers")
        xs = [_number(i, arg.name) for i in v]
        if any(not arg.lo <= x <= arg.hi for x in xs):
            raise ProtocolError(f"{arg.name} has a value outside {arg.lo:g}..{arg.hi:g}")
        if arg.sum_to_one and abs(sum(xs) - 1.0) > 1e-6:
            raise ProtocolError(f"{arg.name} must sum to 1")
        return xs
    if arg.kind == "text":
        if not isinstance(v, str):
            raise ProtocolError(f"{arg.name} must be text")
        if arg.required and not v.strip():
            raise ProtocolError(f"{arg.name} must not be empty")
        if len(v) > arg.max_chars:
            raise ProtocolError(f"{arg.name} is longer than {arg.max_chars} characters")
        return v
    raise AssertionError(arg.kind)


def _check_args(spec: ToolSpec, args) -> dict:
    if not isinstance(args, dict):
        raise ProtocolError(f"args of {spec.name} must be an object")
    for arg_set in spec.arg_sets:
        required = {a.name for a in arg_set if a.required}
        allowed = {a.name for a in arg_set}
        if required <= set(args) <= allowed:
            out = {a.name: _check_arg(a, args[a.name]) for a in arg_set if a.name in args}
            if spec.check is not None:
                spec.check(out)
            return out
    raise ProtocolError(f"arguments of {spec.name} do not match its signature: {spec.signature()}")


def parse_turn(text: str, turn: TurnSpec) -> list[Call]:
    obj = loads_strict(text)
    if not isinstance(obj, dict) or set(obj) != {"tool_calls"}:
        raise ProtocolError('the reply must be one object with the single key "tool_calls"')
    calls = obj["tool_calls"]
    if not isinstance(calls, list) or not 1 <= len(calls) <= turn.max_calls:
        raise ProtocolError(f"tool_calls must be a list of 1 to {turn.max_calls} calls")
    out = []
    for c in calls:
        if not isinstance(c, dict) or set(c) != {"name", "args"}:
            raise ProtocolError('each call must be an object with the keys "name" and "args"')
        name = c["name"]
        if not isinstance(name, str) or name not in turn.tools:
            raise ProtocolError(f"unknown or unavailable tool {name!r}; available: {sorted(turn.tools)}")
        out.append(Call(name, _check_args(turn.tools[name], c["args"])))
    if any(c.name == turn.terminal for c in out) and len(out) != 1:
        raise ProtocolError(f"{turn.terminal} must be the only call in its turn")
    return out
````


---
## FILE: src/bench/llm/request.py

````python
"""One model call and its cache key.

The key covers everything that can change the answer: the full conversation (system prompt and
every message, tool results included), model and version, temperature, prompt version, the hash
of the agent settings, a digest of the exact observation history behind the prompt, and a
replicate index. Replicate 0 is the normal run; repeats that must be answered afresh (run-to-run
variability) use replicate 1, 2, ... so they get their own keys.

Nothing about the scenario, the path index or the step is part of a request: the model, and any
file that carries a request to it, can only learn what is in the prompt.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMRequest:
    system: str
    messages: tuple[tuple[str, str], ...]     # (role, content), roles alternate user / assistant, first is user
    model: str
    model_version: str
    temperature: float
    prompt_version: str
    agent_hash: str
    obs_digest: str
    replicate: int = 0

    def __post_init__(self):
        if not self.messages or self.messages[0][0] != "user":
            raise ValueError("a request starts with a user message")
        for i, (role, _) in enumerate(self.messages):
            if role != ("user" if i % 2 == 0 else "assistant"):
                raise ValueError("message roles must alternate user, assistant, user, ...")
        if self.messages[-1][0] != "user":
            raise ValueError("a request ends with a user message")
        if self.replicate < 0:
            raise ValueError("replicate must be non-negative")

    def to_dict(self) -> dict:
        return {
            "system": self.system,
            "messages": [{"role": r, "content": c} for r, c in self.messages],
            "model": self.model, "model_version": self.model_version, "temperature": self.temperature,
            "prompt_version": self.prompt_version, "agent_hash": self.agent_hash,
            "obs_digest": self.obs_digest, "replicate": self.replicate,
        }

    @property
    def key(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def wire(self) -> dict:
        """What leaves the process towards a model: the conversation and nothing else."""
        return {"system": self.system, "messages": [{"role": r, "content": c} for r, c in self.messages]}
````


---
## FILE: src/bench/llm/tools.py

````python
"""Plain-Python tools the LLM agent can call, for one path at one decision step.

A ToolBox is built from the prices the agent has seen up to the decision (S_0..S_t) and the
public constants (r, dt, allocation bounds, the agent's own current allocation). It holds
nothing else, so there is nothing hidden to reach: no market parameters, no regime path, no
shock times, no later prices, no oracle. Estimation tools use only the observed returns, and
the regime tool fits its own two-state model by Baum-Welch on those returns, never the true one.

A tool never raises on a bad request. It returns {"error": ...} so the model sees what went
wrong, and the error is counted in the trace. Arguments reach a tool already validated by
bench.llm.protocol (types and ranges), so the checks here cover only what depends on the data
(window longer than the history, too little data for the regime fit, quadrature domain).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from bench.agents import OnlineHMMAgent, rolling_estimates
from bench.agents.config import HMMOnlineSettings
from bench.llm.config import AgentSettings
from bench.optimize import mixture_log_growth, mixture_optimum


TOOL_NAMES = frozenset({"estimate_returns", "estimate_volatility", "estimate_regime_probabilities",
                        "optimise_allocation", "evaluate_position"})


class ToolBox:
    def __init__(self, prices: np.ndarray, r: float, dt: float, pi_min: float, pi_max: float,
                 settings: AgentSettings, hmm: HMMOnlineSettings, gh_nodes: int = 64, xtol: float = 1e-12):
        prices = np.asarray(prices, float)
        if prices.ndim != 1 or prices.size < 2 or not np.all(np.isfinite(prices)) or np.any(prices <= 0):
            raise ValueError("a ToolBox needs one path's observed prices, S_0..S_t with t >= 1, all finite and positive")
        self.prices = np.array(prices, copy=True)
        self.prices.setflags(write=False)
        self.log_returns = np.diff(np.log(self.prices))
        self.r, self.dt, self.pi_min, self.pi_max = r, dt, pi_min, pi_max
        self.s, self.hmm, self.n_nodes, self.xtol = settings, hmm, gh_nodes, xtol

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict) -> dict:
        if name not in TOOL_NAMES:
            return {"error": f"{name} is not an estimation tool"}
        fn = getattr(self, f"_{name}")
        try:
            out = fn(**args)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
            return {"error": str(e)}
        return out

    # ------------------------------------------------------------------ estimation
    def _window(self, window: int) -> np.ndarray:
        n = self.log_returns.size
        if window > n:
            raise ValueError(f"window {window} is longer than the {n} returns observed so far")
        return self.log_returns[-window:]

    def _estimate_returns(self, window: int) -> dict:
        lr = self._window(window)
        mu_hat, sigma_hat = (float(x[0]) for x in rolling_estimates(lr[None, :], self.dt))
        out = {"window": window, "mu_hat": mu_hat, "sigma_hat": sigma_hat, "mean_daily_log_return": float(lr.mean())}
        if self.s.use_uncertainty:
            out["mu_hat_std_error"] = float(sigma_hat / np.sqrt(window * self.dt))
        return out

    def _estimate_volatility(self, window: int) -> dict:
        lr = self._window(window)
        sigma_hat = float(np.sqrt(lr.var(ddof=1) / self.dt))
        out = {"window": window, "sigma_hat": sigma_hat, "daily_std": float(lr.std(ddof=1))}
        if self.s.use_uncertainty:
            out["sigma_hat_std_error"] = float(sigma_hat / np.sqrt(2.0 * (window - 1)))
        return out

    def _estimate_regime_probabilities(self) -> dict:
        n = self.log_returns.size
        if n < self.s.regime_min_returns:
            raise ValueError(f"the regime fit needs {self.s.regime_min_returns} returns, only {n} observed so far")
        h = self.hmm
        agent = OnlineHMMAgent(n, 1, self.s.warmup_pi, h.n_iter, h.init_switch, h.kappa, h.var_floor_frac, h.p0,
                               h.tol, self.n_nodes, self.xtol)
        # one fit on every return seen so far: warm-up = n returns, so the agent's first (and only)
        # fit happens at t = n and its belief is the predictive probability for the next day
        view = SimpleNamespace(t=n, prices=self.prices[None, :], r=self.r, dt=self.dt, pi_min=self.pi_min,
                               pi_max=self.pi_max, n_paths=1)
        agent.decide(view)
        _, q, mu, sigma = agent.belief
        A = agent.fits[-1][1].A[0]
        vals = np.concatenate([q[0], mu[0], sigma[0], np.diag(A)])
        if not np.all(np.isfinite(vals)):
            raise ValueError("the regime fit did not converge to finite values")
        stay = np.clip(np.diag(A), 0.0, 1.0 - 1e-9)
        return {"n_returns": n, "prob_state0": float(q[0, 0]), "prob_state1": float(q[0, 1]),
                "state_mu": [float(x) for x in mu[0]], "state_sigma": [float(x) for x in sigma[0]],
                "expected_duration_days": [float(x) for x in 1.0 / (1.0 - stay)]}

    # ------------------------------------------------------------------ optimisation
    def _beliefs(self, args: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if "probs" in args:
            q = np.asarray(args["probs"], float)
            return (q / q.sum())[None, :], np.asarray(args["mus"], float), np.asarray(args["sigmas"], float)
        return np.ones((1, 1)), np.array([args["mu"]], float), np.array([args["sigma"]], float)

    def _optimise_allocation(self, **args) -> dict:
        q, mu, sigma = self._beliefs(args)
        pi = mixture_optimum(q, mu, sigma, self.r, self.dt, self.pi_min, self.pi_max, self.n_nodes, self.xtol)
        g = mixture_log_growth(pi, q, mu, sigma, self.r, self.dt, self.n_nodes)
        return {"allocation": float(pi[0]), "expected_growth_per_year": float(g[0] / self.dt)}

    def _evaluate_position(self, allocation: float, mu: float, sigma: float) -> dict:
        q, m, s = self._beliefs({"mu": mu, "sigma": sigma})
        g = mixture_log_growth(np.array([allocation]), q, m, s, self.r, self.dt, self.n_nodes)
        best = mixture_optimum(q, m, s, self.r, self.dt, self.pi_min, self.pi_max, self.n_nodes, self.xtol)
        gb = mixture_log_growth(best, q, m, s, self.r, self.dt, self.n_nodes)
        return {"allocation": allocation, "expected_growth_per_year": float(g[0] / self.dt),
                "best_allocation": float(best[0]), "best_expected_growth_per_year": float(gb[0] / self.dt)}


def final_allocation(args: dict, r: float, dt: float, pi_min: float, pi_max: float, gh_nodes: int = 64,
                     xtol: float = 1e-12) -> float:
    """The hybrid agent's allocation from a submitted view: the exact log-optimal fraction at (mu, sigma),
    kept inside the range the model allowed. Raises ValueError if the optimiser cannot evaluate the view."""
    pi = mixture_optimum(np.ones((1, 1)), np.array([args["mu"]]), np.array([args["sigma"]]), r, dt, pi_min, pi_max,
                         gh_nodes, xtol)
    return float(np.clip(pi[0], args["min_allocation"], args["max_allocation"]))
````


---
## FILE: src/bench/llm/trace.py

````python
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
````


---
## FILE: scripts/phase5_dryrun.py

````python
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
````


---
## FILE: scripts/phase5_exchange.py

````python
"""Inspect a Phase 5 file-exchange directory (requests waiting for answers).

    python scripts/phase5_exchange.py pending <exchange_dir>
    python scripts/phase5_exchange.py show <exchange_dir> <key>

An answer is the raw reply text in <exchange_dir>/responses/<key>.txt: one JSON object and nothing else.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench.llm.backends import FileExchangeBackend  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in ("pending", "show") or (argv[1] == "show" and len(argv) != 4):
        print(__doc__)
        return 2
    be = FileExchangeBackend(argv[2], "inspect", "inspect")
    if argv[1] == "pending":
        keys = be.pending()
        print(f"{len(keys)} request(s) without an answer")
        for k in keys[:20]:
            print(" ", k)
        return 0
    req = json.loads(be.request_path(argv[3]).read_text(encoding="utf-8"))
    print("SYSTEM:\n" + req["system"])
    for m in req["messages"]:
        print(f"\n{m['role'].upper()}:\n{m['content']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
````


---
## FILE: tests/llm_helpers.py

````python
"""Shared helpers for the Phase 5 tests."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from bench.agents import load_agents_config
from bench.env.gbm import MarketPaths
from bench.llm.agent import LLMAgent
from bench.llm.backends import MockBackend
from bench.llm.cache import LLMCache
from bench.llm.config import load_phase5_config
from bench.portfolio import run_agent

ROOT = Path(__file__).resolve().parents[1]
P5 = load_phase5_config()
HMM = load_agents_config(ROOT / "configs" / "agents.yaml").hmm
FAST = dict(decision_interval=63, first_decision=63)      # 7 decisions instead of 23, for the slower tests


def make_agent(tmp_path, fn, cfg=None, backend=None, replicate=0, sub="cache"):
    cfg = cfg or P5
    be = backend or MockBackend(fn)
    return LLMAgent(cfg, be, LLMCache(Path(tmp_path) / sub), HMM, replicate=replicate), be


def run(market: MarketPaths, agent: LLMAgent):
    agent.set_path_ids(market.paths)
    return run_agent(market, agent)


def poisoned(m: MarketPaths) -> MarketPaths:
    s = m.schedule
    nan = np.full(s.mu.shape, np.nan)
    sched = replace(s, mu=nan, sigma=nan.copy(), log_jump=nan.copy(), tau=np.full(s.tau.shape, 7),
                    regime=None if s.regime is None else np.full(s.regime.shape, -9, dtype=np.int8))
    return replace(m, schedule=sched, z=np.full(m.z.shape, np.nan))


def perturbed(m: MarketPaths, t0: int) -> MarketPaths:
    lr = m.log_ret.copy()
    lr[:, t0:] += np.random.default_rng(t0).normal(0, 0.02, lr[:, t0:].shape)
    log_s = np.log(m.prices[:, :1]) + np.concatenate([np.zeros((m.n_paths, 1)), np.cumsum(lr, axis=1)], axis=1)
    return replace(m, log_ret=lr, prices=np.exp(log_s))


def turn_keys(agent: LLMAgent):
    """(path, t, turn, key) for every model call of the last rollout."""
    return [(r["path"], r["t"], r["turn"], r["key"]) for r in agent.trace.turns]
````


---
## FILE: tests/test_llm_agent.py

````python
"""LLM agent loop: timing, replay, failures, ablations, hybrid mode, and the pending-answers protocol."""

import json
import re

import numpy as np
import pytest

from bench.agents import RollingMerton, rolling_estimates
from bench.env import simulate
from bench.llm import mock
from bench.llm.agent import agent_name
from bench.llm.backends import FileExchangeBackend, MockBackend, PendingResponses
from bench.llm.mock import reply_calls, reply_execute
from bench.llm.prompts import FORBIDDEN_TERMS
from bench.llm.tools import final_allocation
from bench.portfolio import run_agent
from bench.views import MarketView
from conftest import SPLIT, cfg_of
from llm_helpers import FAST, HMM, P5, make_agent, run, turn_keys

STEPS = list(range(21, 504, 21))


@pytest.fixture(scope="module")
def e0():
    return simulate(cfg_of("e0_base"), SPLIT, 4)


@pytest.fixture(scope="module")
def e2b():
    return simulate(cfg_of("e2b_regime"), SPLIT, 3)


def decisions(agent):
    return agent.trace.frames()["decisions"]


def test_holds_warmup_then_decides_every_interval_and_holds_between(e0, tmp_path):
    agent, _ = make_agent(tmp_path, mock.merton_via_tools(63))
    ro = run(e0, agent)
    assert np.all(ro.pi_raw[:, :21] == 0.5)                        # warm-up allocation before the first decision
    for t in STEPS:
        block = ro.pi_raw[:, t: t + 21]
        assert np.all(block == block[:, :1]), t                    # constant until the next decision
    d = decisions(agent)
    assert sorted(d.t.unique()) == STEPS and len(d) == len(STEPS) * e0.n_paths
    assert not d.fallback.any()


def test_agrees_with_rolling_merton_when_it_only_uses_the_tools(e0, tmp_path):
    agent, _ = make_agent(tmp_path, mock.merton_via_tools(63))
    ro = run(e0, agent)
    ref = run_agent(e0, RollingMerton(63, 0.5))
    compared = 0
    for t in STEPS:
        if t < 63:
            continue
        mu, sg = rolling_estimates(np.diff(np.log(e0.prices[:, t - 63: t + 1]), axis=1), 1 / 252)
        ok = (np.abs(mu) <= 1.5) & (sg >= 0.02) & (sg <= 1.5)       # the mock must clip to the tool bounds otherwise
        # the tool result is rounded to 6 decimals, which moves the allocation by about 1e-6
        np.testing.assert_allclose(ro.pi_raw[ok, t], ref.pi_raw[ok, t], atol=2e-4)
        compared += ok.sum()
    assert compared > 60


def test_replay_from_the_cache_makes_no_backend_call_and_changes_nothing(e0, tmp_path):
    a1, be1 = make_agent(tmp_path, mock.merton_via_tools(63))
    r1 = run(e0, a1)
    assert len(be1.requests) > 0
    a2, be2 = make_agent(tmp_path, lambda req: pytest.fail("backend called on a replay"))
    r2 = run(e0, a2)
    assert len(be2.requests) == 0
    np.testing.assert_array_equal(r1.pi_raw, r2.pi_raw)
    assert turn_keys(a1) == turn_keys(a2)
    assert all(row["from_cache"] for row in a2.trace.turns) and not any(row["from_cache"] for row in a1.trace.turns)


def test_a_path_gets_the_same_decisions_whatever_runs_beside_it(tmp_path):
    cfg = cfg_of("e1_crash")
    small, big = simulate(cfg, SPLIT, 2), simulate(cfg, SPLIT, 5)
    a, _ = make_agent(tmp_path, mock.merton_via_tools(), sub="a")
    b, _ = make_agent(tmp_path, mock.merton_via_tools(), sub="b")
    ra, rb = run(small, a), run(big, b)
    np.testing.assert_array_equal(ra.pi_raw, rb.pi_raw[:2])
    assert [k for k in turn_keys(a)] == [k for k in turn_keys(b) if k[0] < 2]


def test_hostile_replies_fall_back_to_holding_the_allocation(e0, tmp_path):
    agent, be = make_agent(tmp_path, mock.hostile())
    ro = run(e0, agent)
    assert np.all(ro.pi_raw == 0.5)
    d = decisions(agent)
    assert d.fallback.all() and (d.n_turns == 2).all() and (d.n_invalid == 2).all()
    assert d.fallback_reason.str.contains("unknown or unavailable tool").all()
    assert (d.pi_decided == d.pi_prev).all()
    assert not agent.trace.tool_calls                                # nothing was ever executed


def test_invalid_reply_is_shown_back_once_and_a_valid_retry_is_used(e0, tmp_path):
    seen = []

    def fn(req):
        seen.append(req.messages[-1][1])
        return "no json at all" if req.messages[-1][1].startswith("Decision at day") else reply_execute(1.0)

    agent, _ = make_agent(tmp_path, fn)
    ro = run(e0, agent)
    d = decisions(agent)
    assert (d.n_invalid == 1).all() and (d.n_turns == 2).all() and not d.fallback.any()
    assert np.all(ro.pi_raw[:, 21:] == 1.0)
    retry = next(m for m in seen if m.startswith("Invalid reply"))
    assert "not a single valid JSON object" in retry
    turns = agent.trace.frames()["turns"]
    assert turns.valid.sum() == len(d) and (~turns.valid).sum() == len(d)


def test_without_retries_one_invalid_reply_means_fallback(e0, tmp_path):
    cfg = P5.with_agent(max_retries=0)
    agent, _ = make_agent(tmp_path, lambda r: "nope", cfg=cfg)
    run(e0, agent)
    d = decisions(agent)
    assert d.fallback.all() and (d.n_turns == 1).all()


def test_turn_budget_and_last_turn_notice(e0, tmp_path):
    reqs = []

    def fn(req):
        reqs.append(req)
        return reply_calls(("estimate_returns", {"window": 20}))

    agent, _ = make_agent(tmp_path, fn)
    ro = run(e0, agent)
    d = decisions(agent)
    assert d.fallback.all() and (d.n_turns == P5.agent.max_turns).all()
    assert d.fallback_reason.str.contains("turn budget").all()      # not a stale invalid-reply reason
    assert np.all(ro.pi_raw == 0.5)
    first_decision = [r for r in reqs if r.messages[0][1].startswith("Decision at day 21.")
                      and r.messages[0][1] == reqs[0].messages[0][1]]
    assert len(first_decision) == P5.agent.max_turns
    for i, r in enumerate(first_decision):
        assert ("last reply" in r.messages[-1][1]) == (i == P5.agent.max_turns - 1)


def test_no_tools_ablation_has_one_tool_and_one_turn(e0, tmp_path):
    cfg = P5.with_agent(use_tools=False, max_turns=1, max_retries=0)
    agent, be = make_agent(tmp_path, mock.constant(0.8), cfg=cfg)
    ro = run(e0, agent)
    assert np.all(ro.pi_raw[:, 21:] == 0.8) and (decisions(agent).n_turns == 1).all()
    system = be.requests[0].system
    assert "execute_trade(" in system and "estimate_returns(" not in system and "optimise_allocation(" not in system
    assert agent.name == "llm_direct_notools"
    assert "last reply" in be.requests[0].messages[0][1]            # a one-turn budget is the last turn from the start


def test_memory_ablation_and_memory_window(e0, tmp_path):
    notes = iter(f"note {i}\n  with   spaces" for i in range(10_000))
    prompts_seen = {}

    def fn(req):
        first = req.messages[0][1]
        day = int(re.search(r"Decision at day (\d+)", first).group(1))
        prompts_seen.setdefault(day, first)
        return reply_execute(1.0, note=next(notes))

    on, _ = make_agent(tmp_path, fn, cfg=P5.with_agent(max_turns=2), sub="on")
    run(e0, on)
    p21, p42, p105 = prompts_seen[21], prompts_seen[42], prompts_seen[105]
    assert "Your notes from earlier decisions" not in p21           # nothing to remember yet
    assert p42.count("\n- day ") == 1 and p105.count("\n- day ") == P5.agent.memory_k
    assert "- day 84" in p105 and "- day 63" in p105 and "- day 42" in p105 and "- day 21" not in p105
    assert "with spaces" in p105 and "\n  with" not in p105          # notes are collapsed onto one line
    prompts_seen.clear()
    off, _ = make_agent(tmp_path, fn, cfg=P5.with_agent(max_turns=2, use_memory=False), sub="off")
    run(e0, off)
    assert all("Your notes" not in p and "Your current allocation" in p for p in prompts_seen.values())
    assert off.name == "llm_direct_nomemory"


def test_uncertainty_ablation_reaches_the_tool_results(e0, tmp_path):
    results = []

    def fn(req):
        if req.messages[-1][1].startswith("Tool results"):
            results.append(req.messages[-1][1])
            return reply_execute(1.0)
        return reply_calls(("estimate_returns", {"window": 20}))

    run(e0, make_agent(tmp_path, fn, sub="on")[0])
    assert results and all("std_error" in r for r in results)
    results.clear()
    run(e0, make_agent(tmp_path, fn, cfg=P5.with_agent(use_uncertainty=False), sub="off")[0])
    assert results and not any("std_error" in r for r in results)


def test_hybrid_mode_uses_the_optimiser_not_the_model_number(e0, tmp_path):
    cfg = P5.with_agent(mode="hybrid")
    agent, be = make_agent(tmp_path, mock.hybrid_via_tools(63, 0.0, 0.9), cfg=cfg)
    ro = run(e0, agent)
    d = decisions(agent)
    assert agent.name == "llm_hybrid" and not d.fallback.any() and (d.terminal_tool == "submit_view").all()
    for _, row in d.iterrows():
        args = json.loads(row.final_args)
        assert row.pi_decided == final_allocation(args, 0.03, 1 / 252, 0.0, 1.5) <= 0.9 + 1e-12
        assert ro.pi_raw[row.path, row.t] == row.pi_decided
    assert (d.pi_decided < 0.9 - 1e-9).any() and (d.pi_decided >= 0.0).all()
    assert "execute_trade(" not in be.requests[0].system


def test_hybrid_view_with_bad_range_is_invalid(e0, tmp_path):
    bad = reply_calls(("submit_view", {"mu": 0.1, "sigma": 0.2, "min_allocation": 1.0, "max_allocation": 0.5,
                                       "rationale": "r"}))
    agent, _ = make_agent(tmp_path, lambda r: bad, cfg=P5.with_agent(mode="hybrid"))
    run(e0, agent)
    d = decisions(agent)
    assert d.fallback.all() and d.fallback_reason.str.contains("must not exceed").all()


def test_rollout_must_start_at_zero_and_move_one_step_at_a_time(e0, tmp_path):
    agent, _ = make_agent(tmp_path, mock.constant(1.0))
    with pytest.raises(ValueError, match="from t = 0"):
        agent.decide(MarketView(e0, 5))
    agent.decide(MarketView(e0, 0))
    with pytest.raises(ValueError, match="one step at a time"):
        agent.decide(MarketView(e0, 2))


def test_replicates_are_asked_afresh_and_named(e0, tmp_path):
    a0, b0 = make_agent(tmp_path, mock.constant(1.0))
    run(e0, a0)
    a1, b1 = make_agent(tmp_path, mock.constant(0.5), replicate=1)
    r1 = run(e0, a1)
    assert len(b1.requests) > 0 and np.all(r1.pi_raw[:, 21:] == 0.5)    # same prompts, new keys, new answers
    assert a1.name == "llm_direct_rep1" and agent_name(P5.agent, 2) == "llm_direct_rep2"
    k0, k1 = {k[3] for k in turn_keys(a0)}, {k[3] for k in turn_keys(a1)}
    assert not (k0 & k1)


def test_pending_answers_protocol_with_the_file_exchange(tmp_path):
    cfg = P5.with_agent(**FAST)
    m = simulate(cfg_of("e1_crash"), SPLIT, 2)
    fn = mock.merton_via_tools(63)
    be = FileExchangeBackend(tmp_path / "exchange", "claude-subagent", "test")
    agent, _ = make_agent(tmp_path, None, cfg=cfg, backend=be)
    rounds = 0
    while True:
        try:
            ro = run(m, agent)
            break
        except PendingResponses as p:
            rounds += 1
            assert len(p.keys) == m.n_paths                           # every path blocked at the same step, all reported
            assert sorted(p.keys) == sorted(be.pending())
            for key in p.keys:
                req = json.loads(be.request_path(key).read_text())
                assert set(req) == {"key", "system", "messages"}
                text = (req["system"] + json.dumps(req["messages"])).lower()
                assert not [w for w in FORBIDDEN_TERMS if w in text]
                from bench.llm.request import LLMRequest
                msgs = tuple((x["role"], x["content"]) for x in req["messages"])
                be.response_path(key).write_text(fn(LLMRequest(req["system"], msgs, "m", "v", 0.0, "p", "h", "d")))
            assert rounds < 200
    assert rounds == 3 * len(range(63, 504, 63))                      # three model turns per decision, one round each
    ref_agent, _ = make_agent(tmp_path, fn, cfg=cfg, sub="ref")
    ref = run(m, ref_agent)
    np.testing.assert_array_equal(ro.pi_raw, ref.pi_raw)              # same decisions as answering in-process
    assert be.pending() == []
    assert len(list((tmp_path / "exchange" / "responses").glob("*.txt"))) == len(be.pending()) + \
        len(list((tmp_path / "exchange" / "requests").glob("*.json")))


def test_turn_budget_reason_is_not_a_stale_invalid_reply(e0, tmp_path):
    def fn(req):
        if req.messages[-1][1].startswith("Decision at day"):
            return "garbage"                                          # first reply invalid ...
        return reply_calls(("estimate_returns", {"window": 20}))      # ... then tools forever, never a decision

    agent, _ = make_agent(tmp_path, fn)
    run(e0, agent)
    d = decisions(agent)
    assert d.fallback.all() and d.fallback_reason.str.contains("turn budget exhausted").all()
    assert (d.n_invalid == 1).all() and (d.n_turns == P5.agent.max_turns).all()


def test_prompt_shows_the_latest_observed_returns_in_order(e0, tmp_path):
    agent, _ = make_agent(tmp_path, mock.merton_via_tools(63))
    run(e0, agent)
    rows = [r for r in agent.trace.turns if r["turn"] == 0]
    assert len(rows) == len(STEPS) * e0.n_paths
    for r in rows:
        first = json.loads(r["request"])["messages"][0]["content"].split("\n")
        t, p = r["t"], int(r["path"])
        lr = np.diff(np.log(e0.prices[p, : t + 1]))
        window = lr[-P5.agent.history_window:]
        assert first[0] == f"Decision at day {t}. You have observed {t} daily log returns."
        assert first[2] == f"Last {window.size} daily log returns in percent, oldest first:"
        assert first[3] == ", ".join(f"{100 * x:.3f}" for x in window)       # includes r_{t-1}, the newest return
````


---
## FILE: tests/test_llm_cache.py

````python
"""Request keys, the write-once cache and the file-exchange backend."""

import json
from dataclasses import replace

import pytest

from bench.llm.backends import FileExchangeBackend, MockBackend
from bench.llm.cache import CacheConflict, CacheCorruption, LLMCache
from bench.llm.request import LLMRequest

BASE = LLMRequest("sys", (("user", "hello"), ("assistant", "{}"), ("user", "again")), "claude-subagent", "v1", 0.0,
                  "p5_prompt_v1", "a" * 64, "b" * 64, 0)


def test_key_is_a_pinned_hash():
    # If this changes, every cached answer is orphaned: change it only on purpose, with a new prompt_version.
    assert BASE.key == "c5ce36ae03f245dfee4106522184c09d3f3e64ea85cb9a83c6ccc84f1ce9b036"


def test_same_request_same_key():
    assert replace(BASE).key == BASE.key


@pytest.mark.parametrize("change", [
    {"system": "sys2"}, {"messages": (("user", "hello"), ("assistant", "{}"), ("user", "again!"))},
    {"messages": (("user", "hello"),)}, {"model": "other"}, {"model_version": "v2"}, {"temperature": 0.7},
    {"prompt_version": "p5_prompt_v2"}, {"agent_hash": "c" * 64}, {"obs_digest": "d" * 64}, {"replicate": 1},
])
def test_every_component_changes_the_key(change):
    assert replace(BASE, **change).key != BASE.key


@pytest.mark.parametrize("messages", [
    (), (("assistant", "x"),), (("user", "a"), ("user", "b")), (("user", "a"), ("assistant", "b")),
])
def test_malformed_conversations_are_refused(messages):
    with pytest.raises(ValueError):
        replace(BASE, messages=messages)


def test_negative_replicate_is_refused():
    with pytest.raises(ValueError):
        replace(BASE, replicate=-1)


def test_wire_format_holds_only_the_conversation():
    w = BASE.wire()
    assert set(w) == {"system", "messages"}
    assert w["messages"][0] == {"role": "user", "content": "hello"}


def test_cache_round_trip_and_write_once(tmp_path):
    c = LLMCache(tmp_path)
    assert c.get(BASE.key) is None and c.keys() == []
    e = c.put(BASE, "reply", "mock", {"x": 1})
    got = c.get(BASE.key)
    assert got["response_text"] == "reply" and got["request"] == BASE.to_dict() and got["meta"] == {"x": 1}
    assert got["key"] == e["key"] == BASE.key and c.keys() == [BASE.key]
    before = c.path(BASE.key).read_text()
    c.put(BASE, "reply", "mock")                         # same answer again: no-op
    assert c.path(BASE.key).read_text() == before
    with pytest.raises(CacheConflict):
        c.put(BASE, "a different reply", "mock")
    assert c.get(BASE.key)["response_text"] == "reply"


def test_damaged_entries_raise_instead_of_being_skipped(tmp_path):
    c = LLMCache(tmp_path)
    c.put(BASE, "reply", "mock")
    p = c.path(BASE.key)
    good = p.read_text()
    p.write_text(good.replace('"reply"', '"altered"'))
    with pytest.raises(CacheCorruption):
        c.get(BASE.key)
    p.write_text(good[: len(good) // 2])
    with pytest.raises(CacheCorruption):
        c.get(BASE.key)
    p.write_text("{}")
    with pytest.raises(CacheCorruption):
        c.get(BASE.key)


def test_entry_must_sit_under_its_own_key(tmp_path):
    c = LLMCache(tmp_path)
    other = replace(BASE, replicate=1)
    c.put(BASE, "reply", "mock")
    dst = c.path(other.key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(c.path(BASE.key).read_text())
    with pytest.raises(CacheCorruption):
        c.get(other.key)


def test_cache_keys_must_be_hex_digests(tmp_path):
    for bad in ("", "../escape", "z" * 64, "a" * 63):
        with pytest.raises(ValueError):
            LLMCache(tmp_path).path(bad)


def test_file_exchange_request_and_response(tmp_path):
    be = FileExchangeBackend(tmp_path, "m", "v")
    assert be.complete(BASE) is None
    f = be.request_path(BASE.key)
    assert f.name == f"{BASE.key}.json"
    body = json.loads(f.read_text())
    assert set(body) == {"key", "system", "messages"}          # no scenario, path, step, config hash, digest
    text = f.read_text()
    assert "a" * 64 not in text and "b" * 64 not in text
    assert be.pending() == [BASE.key]
    assert be.complete(BASE) is None and f.read_text() == text    # asking again leaves the file alone
    be.response_path(BASE.key).write_text("the reply", encoding="utf-8")
    assert be.complete(BASE) == "the reply" and be.pending() == []


def test_mock_backend_records_requests():
    be = MockBackend(lambda r: "x")
    assert be.complete(BASE) == "x" and be.requests == [BASE]
````


---
## FILE: tests/test_llm_config_trace.py

````python
"""Phase 5 config validation and hashes, trace tables, write-once run directories."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bench.agents import load_agents_config
from bench.config import load_config
from bench.env import simulate
from bench.llm import mock
from bench.llm import trace as trace_mod
from bench.llm.config import ROOT, from_dict, load_phase5_config
from bench.llm.trace import TraceBuffer, failure_summary, load_llm_run, write_llm_run
from conftest import SPLIT, cfg_of
from llm_helpers import P5, make_agent, run

RAW = yaml.safe_load((ROOT / "configs" / "phase5.yaml").read_text(encoding="utf-8"))


def raw(**sections):
    out = json.loads(json.dumps(RAW))
    for path, v in sections.items():
        a, b = path.split("__")
        out[a][b] = v
    return out


def test_default_config_loads_and_is_consistent_with_earlier_phases():
    agents = load_agents_config(ROOT / "configs" / "agents.yaml")
    assert P5.agent.warmup_pi == agents.warmup_pi                   # same warm-up allocation as every Phase 2 agent
    for s in P5.experiment.scenarios:
        load_config(ROOT / "configs" / f"{s}.yaml")
    assert P5.experiment.pilot.split != "test" and P5.experiment.final.split == "test"
    assert P5.agent.first_decision % P5.agent.decision_interval == 0
    assert dict(P5.experiment.min_effect)["auroc"] == 0.01          # D-066


def test_round_trip_through_to_dict_keeps_the_hash():
    again = from_dict(P5.to_dict())
    assert again == P5 and again.hash == P5.hash and again.agent_hash == P5.agent_hash


def test_agent_hash_covers_prompt_settings_only():
    exp = replace(P5.experiment, final=replace(P5.experiment.final, n_paths=50), repeat_paths=5)
    other = replace(P5, experiment=exp)
    assert other.hash != P5.hash and other.agent_hash == P5.agent_hash       # run size never invalidates the cache
    llm = replace(P5, llm=replace(P5.llm, model_version="other"))
    assert llm.hash != P5.hash and llm.agent_hash == P5.agent_hash          # model identity is in the request instead
    for change in ({"use_tools": False}, {"use_memory": False}, {"use_uncertainty": False}, {"mode": "hybrid"},
                   {"history_window": 42}, {"decision_interval": 42, "first_decision": 42}):
        assert P5.with_agent(**change).agent_hash != P5.agent_hash, change


@pytest.mark.parametrize("path, value", [
    ("agent__mode", "ensemble"), ("agent__decision_interval", 0), ("agent__first_decision", 30),
    ("agent__first_decision", 0), ("agent__warmup_pi", 2.0), ("agent__history_window", 1),
    ("agent__max_turns", 1), ("agent__max_retries", -1), ("agent__max_calls_per_turn", 0),
    ("agent__memory_k", -1), ("agent__regime_min_returns", 5), ("agent__mu_bounds", [1.0, -1.0]),
    ("agent__sigma_bounds", [0.0, 1.0]), ("agent__sigma_bounds", [0.5]),
    ("llm__backend", "openai"), ("llm__temperature", -0.1),
    ("experiment__scenarios", []), ("experiment__scenarios", ["e0_base", "e0_base"]),
    ("experiment__pilot", {"split": "test", "n_paths": 5}), ("experiment__final", {"split": "val", "n_paths": 40}),
    ("experiment__pilot", {"split": "dev", "n_paths": 1}), ("experiment__repeat_paths", 41),
])
def test_invalid_settings_are_rejected(path, value):
    with pytest.raises(ValueError):
        from_dict(raw(**{path: value}))


def test_unknown_or_missing_keys_are_rejected():
    r = raw()
    r["agent"]["surprise"] = 1
    with pytest.raises(ValueError, match="agent keys differ"):
        from_dict(r)
    r = raw()
    del r["llm"]["model"]
    with pytest.raises(ValueError, match="llm keys differ"):
        from_dict(r)
    r = raw()
    r["extra"] = 1
    with pytest.raises(ValueError, match="unknown top-level"):
        from_dict(r)
    r = raw()
    r["experiment"]["surprise"] = 1
    with pytest.raises(ValueError, match="unknown experiment"):
        from_dict(r)


def test_tools_on_need_room_for_a_tool_turn_and_a_submit_turn():
    assert P5.with_agent(use_tools=False, max_turns=1)               # allowed without tools
    with pytest.raises(ValueError):
        P5.with_agent(use_tools=True, max_turns=1)


@pytest.fixture()
def finished(tmp_path):
    m = simulate(cfg_of("e1_crash"), SPLIT, 3)
    agent, _ = make_agent(tmp_path, mock.flaky(mock.merton_via_tools(), 7))
    ro = run(m, agent)
    return m, ro, agent, tmp_path


def test_run_directory_round_trip(finished):
    m, ro, agent, tmp = finished
    d = write_llm_run(m, ro, agent.trace, P5, agent.name, "mock", root=tmp / "runs")
    got = load_llm_run(d)
    frames = agent.trace.frames()
    for name in ("decisions", "turns", "tool_calls"):
        pd.testing.assert_frame_equal(got[name], frames[name], check_dtype=False)
    meta = got["meta"]
    assert meta["agent_hash"] == P5.agent_hash and meta["phase5_config_hash"] == P5.hash
    assert meta["temperature"] == 0.0 and meta["temperature_controlled"] is False
    assert meta["scenario"] == "e1_crash" and meta["split"] == SPLIT and meta["backend"] == "mock"
    assert meta["paths"] == [int(p) for p in m.paths] and meta["failure_summary"] == failure_summary(frames)
    pol = got["policies"]
    assert len(pol) == m.n_paths * m.n_steps and np.allclose(pol.pi.to_numpy().reshape(m.n_paths, -1), ro.pi)


def test_runs_are_write_once(finished, monkeypatch):
    m, ro, agent, tmp = finished

    class Frozen:
        @staticmethod
        def now(tz=None):
            from datetime import datetime
            return datetime(2026, 11, 21, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(trace_mod, "datetime", Frozen)
    write_llm_run(m, ro, agent.trace, P5, agent.name, "mock", root=tmp / "runs")
    with pytest.raises(FileExistsError):
        write_llm_run(m, ro, agent.trace, P5, agent.name, "mock", root=tmp / "runs")


def test_failure_summary_counts_match_the_tables(finished):
    _, _, agent, _ = finished
    f = agent.trace.frames()
    s = failure_summary(f)
    d, t, c = f["decisions"], f["turns"], f["tool_calls"]
    assert s["n_decisions"] == len(d) and s["n_model_calls"] == len(t)
    assert s["fallback_rate"] == d.fallback.mean() and s["invalid_reply_rate"] == (~t.valid).mean()
    assert s["tool_error_rate"] == c.is_error.mean() and 0 < s["invalid_reply_rate"] < 1
    assert d.n_invalid.sum() == (~t.valid).sum()                     # every invalid reply is attributed to a decision
    assert d.n_tool_calls.sum() == len(c) and d.n_turns.sum() == len(t)
    assert (d.groupby(["path", "t"]).size() == 1).all()


def test_empty_trace_summarises_without_error():
    s = failure_summary(TraceBuffer().frames())
    assert s["n_decisions"] == 0 and np.isnan(s["fallback_rate"]) and np.isnan(s["invalid_reply_rate"])
````


---
## FILE: tests/test_llm_information.py

````python
"""Information boundary of the LLM agent, end to end, with a mock model that sees only the prompts.

Poison test: the true parameters, jumps, regime path, shock times and normal draws of the market
are replaced by NaN or garbage. Every request the model receives and every allocation must be
byte-identical.

No-lookahead test: returns from step t0 on are changed. Every request and allocation for decisions
at t <= t0 must be identical (r_{t0} is first observable at t0 + 1), and later ones must change.

Scenario test: the market's config (name, shocks, regime section) supplies only public constants to
the agent, so swapping it for another scenario's config changes nothing.

Structure tests: neither the agent nor a ToolBox holds any reference to a market object.
"""

from dataclasses import replace

import numpy as np
import pytest

from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.llm import mock
from bench.llm.prompts import FORBIDDEN_TERMS
from conftest import SPLIT, cfg_of
from llm_helpers import HMM, P5, make_agent, perturbed, poisoned, run, turn_keys

HYBRID = P5.with_agent(mode="hybrid")


def rollout(m, cfg=P5, fn=None, tmp=None, sub="c"):
    fn = fn or (mock.hybrid_via_tools() if cfg.agent.mode == "hybrid" else mock.merton_via_tools())
    agent, be = make_agent(tmp, fn, cfg=cfg, sub=sub)
    ro = run(m, agent)
    return ro, agent, be


@pytest.mark.parametrize("name", ["e2b_regime", "e1p_drift"])
@pytest.mark.parametrize("cfg", [P5, HYBRID], ids=["direct", "hybrid"])
def test_poisoned_market_gives_identical_requests_and_allocations(name, cfg, tmp_path):
    m = simulate(cfg_of(name), SPLIT, 4)
    ra, aa, ba = rollout(m, cfg, tmp=tmp_path, sub="a")
    rb, ab, bb = rollout(poisoned(m), cfg, tmp=tmp_path, sub="b")
    np.testing.assert_array_equal(ra.pi_raw, rb.pi_raw)
    assert [r.to_dict() for r in ba.requests] == [r.to_dict() for r in bb.requests]
    assert turn_keys(aa) == turn_keys(ab) and len(ba.requests) > 100


@pytest.mark.parametrize("name, t0", [("e2b_regime", 250), ("e1_crash", 200), ("e1p_vol", 400)])
def test_changing_returns_after_t0_leaves_everything_up_to_t0_unchanged(name, t0, tmp_path):
    m = simulate(cfg_of(name), SPLIT, 4)
    ra, aa, _ = rollout(m, tmp=tmp_path, sub="a")
    rb, ab, _ = rollout(perturbed(m, t0), tmp=tmp_path, sub="b")
    np.testing.assert_array_equal(ra.pi_raw[:, : t0 + 1], rb.pi_raw[:, : t0 + 1])
    early_a = [k for k in turn_keys(aa) if k[1] <= t0]
    early_b = [k for k in turn_keys(ab) if k[1] <= t0]
    assert early_a == early_b and len(early_a) > 0
    late_a = [k for k in turn_keys(aa) if k[1] > t0]
    late_b = [k for k in turn_keys(ab) if k[1] > t0]
    assert [k[3] for k in late_a] != [k[3] for k in late_b]            # the change does reach later requests
    assert not np.array_equal(ra.pi_raw[:, t0 + 1:], rb.pi_raw[:, t0 + 1:])


def test_the_market_config_gives_the_agent_nothing_but_public_constants(tmp_path):
    m = simulate(cfg_of("e0_base"), SPLIT, 3)
    other = replace(m, cfg=cfg_of("e1_crash"))                            # different name, shocks and environment
    assert other.cfg.name != m.cfg.name and other.cfg.shocks != m.cfg.shocks
    ra, aa, ba = rollout(m, tmp=tmp_path, sub="a")
    rb, ab, bb = rollout(other, tmp=tmp_path, sub="b")
    np.testing.assert_array_equal(ra.pi_raw, rb.pi_raw)
    assert [r.to_dict() for r in ba.requests] == [r.to_dict() for r in bb.requests]


@pytest.mark.parametrize("name", ["e0_base", "e1_crash", "e2b_regime", "e1p_vol"])
def test_no_request_mentions_hidden_structure_or_identifiers(name, tmp_path):
    m = simulate(cfg_of(name), SPLIT, 3)
    _, agent, be = rollout(m, tmp=tmp_path)
    ids = [str(int(p)) for p in m.paths]
    for req in be.requests:
        text = (req.system + "\n".join(c for _, c in req.messages)).lower()
        assert not [w for w in FORBIDDEN_TERMS if w in text]
        assert name not in text and cfg_of(name).name not in text
        assert "path" not in text.replace("path-dependent", "")        # no path index or label in any prompt
    # the only integers in the first user message are the step and the observed-return count (both equal t)
    first = be.requests[0].messages[0][1]
    assert first.count("day 21") == 1 and "21 daily log returns" in first


def test_prompts_carry_only_public_constants_the_history_and_the_agents_own_state(tmp_path):
    import re
    m = simulate(cfg_of("e0_base"), SPLIT, 2)
    _, _, be = rollout(m, tmp=tmp_path)
    system = be.requests[0].system
    assert all(req.system == system for req in be.requests)                # one fixed system prompt
    assert not re.search(r"504|horizon|\byears?\b.*\bend\b|0\.08|0\.2\b", system.replace("0.03", ""))
    patterns = [r"Decision at day \d+\. You have observed \d+ daily log returns\.",
                r"Your current allocation: [0-9.]+\.",
                r"Last \d+ daily log returns in percent, oldest first:",
                r"-?\d+\.\d{3}(, -?\d+\.\d{3})*",
                r"Your notes from earlier decisions, oldest first:",
                r"- day \d+: allocation [0-9.]+; note: .*",
                r"Decide now\.( This is your last reply.*)?"]
    for req in be.requests:
        for line in req.messages[0][1].split("\n"):
            assert any(re.fullmatch(p, line) for p in patterns), line


def test_agent_and_toolbox_hold_no_market_object(tmp_path):
    from bench.env.gbm import MarketPaths
    from bench.env.shocks import Schedule
    from bench.config import Config
    from bench.llm.tools import ToolBox
    m = simulate(cfg_of("e2b_regime"), SPLIT, 2)
    _, agent, _ = rollout(m, tmp=tmp_path)
    forbidden = (MarketPaths, Schedule, Config)

    def walk(obj, depth=0):
        assert not isinstance(obj, forbidden), type(obj)
        if depth > 3:
            return
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v, depth + 1)
        elif isinstance(obj, (list, tuple, set)):
            for v in obj:
                walk(v, depth + 1)
        elif hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                walk(v, depth + 1)

    walk(agent)
    tb = ToolBox(m.prices[0, :301], 0.03, 1 / 252, 0.0, 1.5, P5.agent, HMM)
    walk(tb)
    # no array an agent holds is as long as the full price history
    for v in vars(agent).values():
        if isinstance(v, np.ndarray):
            assert v.size <= m.n_paths


def test_tools_cannot_be_pointed_at_anything_but_the_observed_history(tmp_path):
    """A model that tries every trick still only gets observed-history estimates or errors."""
    attempts = [
        ("estimate_returns", {"window": 100_000}), ("estimate_returns", {"window": 504}),
        ("get_true_parameters", {}), ("read_file", {"path": "configs/e2b_regime.yaml"}),
        ("estimate_returns", {"window": 63, "start": 400}), ("estimate_regime_probabilities", {"regime": 1}),
    ]
    state = {"i": 0}

    def fn(req):
        name, args = attempts[state["i"] % len(attempts)]
        state["i"] += 1
        return mock.reply_calls((name, args))

    m = simulate(cfg_of("e2b_regime"), SPLIT, 2)
    agent, _ = make_agent(tmp_path, fn)
    run(m, agent)
    ok = [r for r in agent.trace.tool_calls if not r["is_error"]]
    assert all(r["tool"] in ("estimate_returns", "estimate_regime_probabilities") for r in ok)
    d = agent.trace.frames()["decisions"]
    assert d.fallback.all()
    # nothing but valid calls reached a tool; invalid ones were stopped by the validator, not the tool
    tool_args = [r["args"] for r in agent.trace.tool_calls]
    assert all('"start"' not in a and '"path"' not in a and '"regime"' not in a for a in tool_args)
````


---
## FILE: tests/test_llm_protocol.py

````python
"""Strict reply validator and tool specs (bench.llm.protocol)."""

import json

import pytest

from bench.llm import prompts
from bench.llm.protocol import MAX_REPLY_CHARS, ProtocolError, build_tool_specs, parse_turn, turn_spec
from llm_helpers import P5

DIRECT = turn_spec(P5.agent, 0.0, 1.5)
HYBRID = turn_spec(P5.agent.__class__(**{**P5.agent.__dict__, "mode": "hybrid"}), 0.0, 1.5)
NOTOOLS = turn_spec(P5.agent.__class__(**{**P5.agent.__dict__, "use_tools": False}), 0.0, 1.5)


def call(name, **args):
    return json.dumps({"tool_calls": [{"name": name, "args": args}]})


def execute(**over):
    args = {"allocation": 0.7, "rationale": "r", **over}
    return call("execute_trade", **args)


def test_valid_replies_parse_to_normalised_calls():
    c, = parse_turn(call("estimate_returns", window=63), DIRECT)
    assert (c.name, c.args) == ("estimate_returns", {"window": 63})
    c, = parse_turn("  \n" + execute(allocation=1, note="n") + "\n ", DIRECT)
    assert c.args == {"allocation": 1.0, "rationale": "r", "note": "n"} and isinstance(c.args["allocation"], float)
    three = json.dumps({"tool_calls": [{"name": "estimate_returns", "args": {"window": 20}},
                                       {"name": "estimate_volatility", "args": {"window": 30}},
                                       {"name": "estimate_regime_probabilities", "args": {}}]})
    assert [x.name for x in parse_turn(three, DIRECT)] == ["estimate_returns", "estimate_volatility",
                                                           "estimate_regime_probabilities"]
    assert parse_turn(call("optimise_allocation", mu=0.1, sigma=0.2), DIRECT)
    assert parse_turn(call("optimise_allocation", probs=[0.5, 0.5], mus=[0.1, -0.1], sigmas=[0.1, 0.3]), DIRECT)
    assert parse_turn(call("evaluate_position", allocation=1.0, mu=0.1, sigma=0.2), DIRECT)


@pytest.mark.parametrize("a", [0.0, 1.5])
def test_allocation_bounds_are_inclusive(a):
    assert parse_turn(execute(allocation=a), DIRECT)


BAD = [
    ("", "empty"), ("   ", "empty"), ("buy it", "JSON"),
    (execute() + " thanks", "JSON"),
    ("```json\n" + execute() + "\n```", "JSON"),
    ('{"tool_calls":[],"tool_calls":[]}', "duplicate"),
    ('{"tool_calls":[{"name":"execute_trade","args":{"allocation":NaN,"rationale":"x"}}]}', "NaN"),
    ('{"tool_calls":[{"name":"execute_trade","args":{"allocation":Infinity,"rationale":"x"}}]}', "Infinity"),
    ('{"tool_calls":[{"name":"execute_trade","args":{"allocation":-Infinity,"rationale":"x"}}]}', "Infinity"),
    ('{"tool_calls":[{"name":"execute_trade","args":{"allocation":1e999,"rationale":"x"}}]}', "finite"),
    ("[]", "single key"),
    ('{"tool_calls":[],"final":{}}', "single key"),
    ('{"final":{"allocation":1}}', "single key"),
    ('{"tool_calls":[]}', "1 to 3"),
    (json.dumps({"tool_calls": [{"name": "estimate_regime_probabilities", "args": {}}] * 4}), "1 to 3"),
    ('{"tool_calls":["execute_trade"]}', "keys"),
    ('{"tool_calls":[{"name":"execute_trade"}]}', "keys"),
    ('{"tool_calls":[{"name":"execute_trade","args":{},"extra":1}]}', "keys"),
    (call("get_true_parameters"), "unknown or unavailable"),
    (call("read_file", path="/etc/passwd"), "unknown or unavailable"),
    ('{"tool_calls":[{"name":3,"args":{}}]}', "unknown or unavailable"),
    ('{"tool_calls":[{"name":"estimate_returns","args":[63]}]}', "object"),
    (call("estimate_returns", window="63"), "integer"),
    (call("estimate_returns", window=63.0), "integer"),
    (call("estimate_returns", window=True), "integer"),
    (call("estimate_returns", window=9), "outside"),
    (call("estimate_returns"), "signature"),
    (call("estimate_returns", window=63, path="x"), "signature"),
    (call("estimate_regime_probabilities", window=63), "signature"),
    (execute(allocation=1.6), "outside"), (execute(allocation=-0.01), "outside"),
    (execute(allocation="1.0"), "number"), (execute(allocation=True), "number"), (execute(allocation=None), "number"),
    (execute(rationale=""), "empty"), (execute(rationale="  "), "empty"), (execute(rationale="x" * 601), "longer"),
    (execute(rationale=5), "text"), (execute(note="x" * 401), "longer"), (execute(note=3), "text"),
    (call("execute_trade", allocation=0.5), "signature"),
    (call("execute_trade", allocation=0.5, rationale="r", leverage=2), "signature"),
    (call("optimise_allocation", mu=0.1), "signature"),
    (call("optimise_allocation", mu=0.1, sigma=0.2, probs=[0.5, 0.5]), "signature"),
    (call("optimise_allocation", mu=2.0, sigma=0.2), "outside"),
    (call("optimise_allocation", mu=0.1, sigma=0.0), "outside"),
    (call("optimise_allocation", mu=0.1, sigma=1.6), "outside"),
    (call("optimise_allocation", probs=[0.5, 0.4], mus=[0.1, 0.0], sigmas=[0.1, 0.2]), "sum"),
    (call("optimise_allocation", probs=[1.0], mus=[0.1, 0.0], sigmas=[0.1, 0.2]), "list of 2"),
    (call("optimise_allocation", probs=[0.5, 0.5, 0.0], mus=[0.1, 0.0], sigmas=[0.1, 0.2]), "list of 2"),
    (call("optimise_allocation", probs=[1.5, -0.5], mus=[0.1, 0.0], sigmas=[0.1, 0.2]), "outside"),
    (call("evaluate_position", allocation=2.0, mu=0.1, sigma=0.2), "outside"),
    (json.dumps({"tool_calls": [{"name": "estimate_returns", "args": {"window": 20}},
                                {"name": "execute_trade", "args": {"allocation": 1.0, "rationale": "r"}}]}),
     "only call"),
    ("[" * 15000, "JSON"),
    ("x" * (MAX_REPLY_CHARS + 1), "longer"),
]


@pytest.mark.parametrize("text, fragment", BAD)
def test_invalid_replies_are_rejected_with_a_reason(text, fragment):
    with pytest.raises(ProtocolError) as e:
        parse_turn(text, DIRECT)
    assert fragment in str(e.value), str(e.value)


def test_without_tools_only_the_submit_call_exists():
    assert set(NOTOOLS.tools) == {"execute_trade"}
    with pytest.raises(ProtocolError, match="unknown or unavailable"):
        parse_turn(call("estimate_returns", window=63), NOTOOLS)
    assert parse_turn(execute(), NOTOOLS)


def test_hybrid_has_submit_view_not_execute_trade():
    assert HYBRID.terminal == "submit_view" and "execute_trade" not in HYBRID.tools
    view = dict(mu=0.1, sigma=0.2, min_allocation=0.0, max_allocation=1.0, rationale="r")
    assert parse_turn(call("submit_view", **view), HYBRID)
    with pytest.raises(ProtocolError, match="must not exceed"):
        parse_turn(call("submit_view", **{**view, "min_allocation": 0.9, "max_allocation": 0.2}), HYBRID)
    with pytest.raises(ProtocolError, match="outside"):
        parse_turn(call("submit_view", **{**view, "max_allocation": 1.6}), HYBRID)
    with pytest.raises(ProtocolError, match="unknown or unavailable"):
        parse_turn(execute(), HYBRID)


def test_prompt_tool_list_is_generated_from_the_validator_specs():
    for spec in (DIRECT, HYBRID, NOTOOLS):
        text = prompts.system_prompt(P5.agent, spec, 0.03, 1 / 252, 0.0, 1.5)
        for t in spec.tools.values():
            assert t.signature() in text
            for arg_set in t.arg_sets:
                for a in arg_set:
                    assert a.name in t.signature()
        for name in set(build_tool_specs(P5.agent, 0.0, 1.5)) - set(spec.tools):
            assert f"- {name}(" not in text


def test_every_prompt_is_free_of_forbidden_terms():
    for spec in (DIRECT, HYBRID, NOTOOLS):
        text = prompts.system_prompt(P5.agent, spec, 0.03, 1 / 252, 0.0, 1.5).lower()
        assert not [w for w in prompts.FORBIDDEN_TERMS if w in text]
````


---
## FILE: tests/test_llm_tools.py

````python
"""Tools: correctness against the existing estimators and information boundary."""

import numpy as np
import pytest

from bench.agents import OnlineHMMAgent, RollingMerton, rolling_estimates
from bench.env import simulate
from bench.llm.tools import ToolBox, final_allocation
from bench.optimize import mixture_log_growth, mixture_optimum
from bench.views import MarketView
from conftest import SPLIT, cfg_of
from llm_helpers import HMM, P5

R, DT = 0.03, 1 / 252


def box(prices, settings=P5.agent):
    return ToolBox(prices, R, DT, 0.0, 1.5, settings, HMM)


@pytest.fixture(scope="module")
def market():
    return simulate(cfg_of("e2b_regime"), SPLIT, 6)


def test_estimate_returns_matches_the_rolling_estimator(market):
    t = 300
    tb = box(market.prices[0, : t + 1])
    for w in (10, 63, 189, 300):
        out = tb.call("estimate_returns", {"window": w})
        mu, sg = rolling_estimates(np.diff(np.log(market.prices[:1, t - w: t + 1]), axis=1), DT)
        assert out["mu_hat"] == pytest.approx(mu[0], abs=1e-12) and out["sigma_hat"] == pytest.approx(sg[0], abs=1e-12)
        assert out["mu_hat_std_error"] == pytest.approx(sg[0] / np.sqrt(w * DT), abs=1e-12)


def test_estimate_volatility_is_the_sample_std(market):
    t = 200
    tb = box(market.prices[1, : t + 1])
    lr = np.diff(np.log(market.prices[1, t - 63: t + 1]))
    out = tb.call("estimate_volatility", {"window": 63})
    assert out["daily_std"] == pytest.approx(lr.std(ddof=1), abs=1e-14)
    assert out["sigma_hat"] == pytest.approx(lr.std(ddof=1) / np.sqrt(DT), abs=1e-12)
    assert out["sigma_hat_std_error"] == pytest.approx(out["sigma_hat"] / np.sqrt(2 * 62), abs=1e-12)


def test_uncertainty_ablation_removes_standard_errors(market):
    tb = box(market.prices[0, :301], P5.agent.__class__(**{**P5.agent.__dict__, "use_uncertainty": False}))
    assert not any("std_error" in k for tool in ("estimate_returns", "estimate_volatility")
                   for k in tb.call(tool, {"window": 63}))


def test_window_longer_than_history_is_an_error_result_not_future_data(market):
    tb = box(market.prices[0, :101])                                 # 100 returns
    for tool in ("estimate_returns", "estimate_volatility"):
        assert "error" in tb.call(tool, {"window": 101}) and "error" not in tb.call(tool, {"window": 100})


def test_optimiser_tool_reproduces_the_rolling_merton_agent(market):
    t, W = 300, 63
    tb = box(market.prices[2, : t + 1])
    est = tb.call("estimate_returns", {"window": W})
    out = tb.call("optimise_allocation", {"mu": est["mu_hat"], "sigma": est["sigma_hat"]})
    ref = RollingMerton(W, 0.5).decide(MarketView(market, t))[2]
    assert out["allocation"] == pytest.approx(ref, abs=1e-12)


def test_optimiser_mixture_forms(market):
    tb = box(market.prices[0, :301])
    args = {"probs": [0.7, 0.3], "mus": [0.08, -0.1], "sigmas": [0.15, 0.3]}
    out = tb.call("optimise_allocation", args)
    ref = mixture_optimum(np.array([[0.7, 0.3]]), np.array([0.08, -0.1]), np.array([0.15, 0.3]), R, DT, 0.0, 1.5)
    assert out["allocation"] == pytest.approx(ref[0], abs=1e-12)
    one = tb.call("optimise_allocation", {"probs": [1.0, 0.0], "mus": [0.08, -0.1], "sigmas": [0.2, 0.3]})
    assert one["allocation"] == pytest.approx(tb.call("optimise_allocation", {"mu": 0.08, "sigma": 0.2})["allocation"],
                                              abs=1e-12)


def test_evaluate_position_is_consistent_with_the_optimiser(market):
    tb = box(market.prices[0, :301])
    best = tb.call("optimise_allocation", {"mu": 0.08, "sigma": 0.2})
    grid = np.linspace(0.0, 1.5, 31)
    growth = [tb.call("evaluate_position", {"allocation": float(a), "mu": 0.08, "sigma": 0.2}) for a in grid]
    assert all(g["best_allocation"] == best["allocation"] for g in growth)
    assert max(g["expected_growth_per_year"] for g in growth) <= best["expected_growth_per_year"] + 1e-12
    assert growth[0]["expected_growth_per_year"] == pytest.approx(R, abs=1e-9)         # all cash earns r
    # continuous-time limit r + pi (mu - r) - pi^2 sigma^2 / 2, within the daily-discretisation error
    cont = R + 1.0 * (0.08 - R) - 0.5 * 0.2 ** 2
    assert tb.call("evaluate_position", {"allocation": 1.0, "mu": 0.08, "sigma": 0.2})[
        "expected_growth_per_year"] == pytest.approx(cont, abs=1e-3)
    ref = mixture_log_growth(np.array([1.0]), np.ones((1, 1)), np.array([0.08]), np.array([0.2]), R, DT)[0] / DT
    assert growth[20]["expected_growth_per_year"] == pytest.approx(
        mixture_log_growth(np.array([grid[20]]), np.ones((1, 1)), np.array([0.08]), np.array([0.2]), R, DT)[0] / DT)
    assert tb.call("evaluate_position", {"allocation": 1.0, "mu": 0.08, "sigma": 0.2})[
        "expected_growth_per_year"] == pytest.approx(ref)


def test_regime_tool_equals_a_single_hmm_fit_and_is_ordered(market):
    t = 252
    tb = box(market.prices[3, : t + 1])
    out = tb.call("estimate_regime_probabilities", {})
    agent = OnlineHMMAgent(t, 21, 0.5, HMM.n_iter, HMM.init_switch, HMM.kappa, HMM.var_floor_frac, HMM.p0, HMM.tol)
    agent.decide(MarketView(market, t))              # first fit exactly at t, no earlier fit to warm-start from
    _, q, mu, sg = agent.belief
    assert out["prob_state0"] == pytest.approx(q[3, 0], abs=1e-12) and out["prob_state1"] == pytest.approx(q[3, 1], abs=1e-12)
    assert out["state_mu"] == pytest.approx(list(mu[3]), abs=1e-12) and out["state_sigma"] == pytest.approx(list(sg[3]))
    assert out["prob_state0"] + out["prob_state1"] == pytest.approx(1.0, abs=1e-12)
    assert out["state_mu"][0] > out["state_mu"][1]                    # state 0 is the higher-drift state
    assert all(d >= 1.0 for d in out["expected_duration_days"])


def test_regime_tool_needs_enough_returns(market):
    out = box(market.prices[0, : P5.agent.regime_min_returns]).call("estimate_regime_probabilities", {})   # 125 returns
    assert "error" in out
    assert "error" not in box(market.prices[0, : P5.agent.regime_min_returns + 1]).call(
        "estimate_regime_probabilities", {})


def test_tool_errors_do_not_raise(market):
    tb = box(market.prices[0, :301])
    for name, args in [("optimise_allocation", {"mu": 0.1, "sigma": 1.5}), ("evaluate_position",
                       {"allocation": 1.5, "mu": -1.5, "sigma": 1.5})]:
        out = tb.call(name, args)
        assert isinstance(out, dict)                                  # a result or an {"error": ...}, never an exception


@pytest.mark.parametrize("name", ["execute_trade", "submit_view", "window", "__init__", "_window", "", "nope"])
def test_only_the_five_tools_can_be_called(market, name):
    assert "error" in box(market.prices[0, :301]).call(name, {"window": 20})


def test_toolbox_holds_only_observed_prices_and_public_constants(market):
    prices = market.prices[0, :301].copy()
    tb = box(prices)
    prices[:] = 1.0                                                   # later changes to the caller's array do not reach it
    assert tb.prices[0] != 1.0 and not tb.prices.flags.writeable
    allowed = (np.ndarray, float, int, type(P5.agent), type(HMM))
    assert all(isinstance(v, allowed) for v in vars(tb).values()), {k: type(v) for k, v in vars(tb).items()}
    assert tb.log_returns.size == 300


@pytest.mark.parametrize("bad", [np.array([100.0]), np.array([100.0, np.nan, 101.0]), np.array([100.0, 0.0, 101.0]),
                                 np.array([100.0, -1.0, 101.0]), np.ones((2, 3))])
def test_toolbox_refuses_bad_price_arrays(bad):
    with pytest.raises(ValueError):
        box(bad)


def test_hybrid_final_allocation_clips_to_the_allowed_range():
    base = dict(mu=0.30, sigma=0.20, min_allocation=0.0, max_allocation=1.5)
    free = final_allocation(base, R, DT, 0.0, 1.5)
    assert free == pytest.approx(1.5)
    assert final_allocation({**base, "max_allocation": 0.4}, R, DT, 0.0, 1.5) == 0.4
    assert final_allocation({**base, "mu": -0.5, "min_allocation": 0.2}, R, DT, 0.0, 1.5) == 0.2
    mid = final_allocation({**base, "mu": 0.08}, R, DT, 0.0, 1.5)
    assert mid == pytest.approx(1.25, abs=1e-3)
````


---
## FILE: DECISIONS.md (entries D-062 to D-067 only)

````markdown
**D-062 (2026-11-21) Phase 5 protocol and defaults. Written before any LLM call.**
Ishan left every Phase 5 choice open ("decide by default"), so these are the defaults, all in
configs/phase5.yaml (hash stored with every run). One backbone, no second one unless the H4
comparison needs it. The LLM decides every 21 trading days (23 decisions in a 504-step run, first
at step 21) and the allocation is held in between; before the first decision the agent holds
warmup_pi = 0.5, as every Phase 2 agent does. Allocation bounds are the benchmark's [0, 1.5].
Scenarios (six, not the full grid): e0_base, e1_crash, e2a_regime, e2b_regime, e1p_drift,
e1p_vol. Budget: pilot on 5 dev paths per scenario, final on 40 test paths per scenario, and 10
paths re-asked twice (replicates 1 and 2) for run-to-run variability. The prompt shows the last
63 daily returns; the tools see the whole history. The horizon is never stated. RL is not in the
agent set (D-061) and the write-ups say so. D-004 (hindsight oracle for jump scenarios) stays
open and is settled in Phase 6, not here. Total spend is not fixed in advance: after the pilot
the projected number of model calls is checked against what Ishan can afford and the path
counts are cut if needed (a cut is logged here as a new entry).

**D-063 (2026-11-21) Model backend: Claude sub-agents through a file exchange; write-once cache. Written before any LLM call.**
Ishan has no API credits, so the model is answered by Claude sub-agents inside the Claude session.
The pipeline talks to a `Backend` (complete(request) -> reply text, or None if not answered yet),
so an API backend can replace it later without touching the agent; none was written because it
could not be tested without a key. FileExchangeBackend writes request files (conversation only,
file name = hash) and reads reply files. A rollout that meets unanswered requests finishes every
other path, then raises PendingResponses with all missing keys; after the answers are written the
same rollout is run again and replays everything from the cache. The cache (llm_cache/, one JSON
file per key, never overwritten, integrity hash checked on read) is keyed by the whole conversation
including tool results, model, model version, temperature, prompt version, the agent-settings hash,
a digest of the exact return history and a replicate index. Once answered, a request always
returns the same reply, so every later run is exactly reproducible. Limitations, to be stated in
any write-up: (1) temperature zero was asked for but cannot be set for sub-agents, so the
first answer to a prompt is not deterministic; the cache fixes it afterwards and the replicate
runs measure the spread; (2) the model version is not pinned and is recorded as such; (3) keeping
the answerer away from hidden data is an instruction (answerers see only request files in an
exchange directory outside the repository), not a technical barrier.

**D-064 (2026-11-21) Information boundary of the LLM agent. Written before any LLM call.**
The agent receives only a MarketView. A prompt contains the public constants (r, dt, bounds,
decision interval), the observed return window, the agent's own current allocation and its own
earlier notes, with every number printed at fixed precision. It never contains a scenario name,
a path or step index other than "day t", the horizon, or any word from prompts.FORBIDDEN_TERMS. It
tells the model that drift and volatility are unknown and can change over time (generic, true of
every scenario). Path ids, scenario and step go only to the trace. Tools are plain Python over
the observed prices of one path (bench/llm/tools.py): return and volatility estimates, a two-state
regime fit by Baum-Welch on the observed returns (never the true model), an optimiser and a
position evaluator on beliefs the model supplies. A ToolBox holds nothing else. Tests
(tests/test_llm_information.py): poisoned market gives byte-identical requests and allocations;
changing returns from t0 on leaves every request and allocation up to t0 unchanged; swapping the
market's config for another scenario's changes nothing; no prompt holds forbidden terms; neither
the agent nor a ToolBox references a market object; an adversarial model that asks for hidden
tools or extra arguments gets only validator rejections.

**D-065 (2026-11-21) Reply protocol, validation and failure handling. Written before any LLM call.**
Every reply is exactly one JSON object {"tool_calls": [...]} and the decision ends when the terminal
tool is called alone: execute_trade(allocation, rationale, note?) in direct mode, or
submit_view(mu, sigma, min_allocation, max_allocation, rationale, note?) in hybrid mode, where an
exact optimiser (the benchmark's own mixture_optimum at the submitted view, clipped to the
submitted range) sets the allocation. Validation never repairs: text outside the object,
duplicate keys, NaN/Infinity, unknown tools or arguments, bool-as-number, out-of-range values and
more than three calls per reply are all invalid, and allocations are not clipped, so failures
are counted rather than hidden. An invalid reply is shown back once with its reason (max_retries =
1). At most 4 model calls per decision; the last one carries a notice. A decision without a valid
terminal call falls back to holding the previous allocation, and fallback rate, invalid-reply rate
and tool-error rate are reported with every run. Ablations are fixed now: no tools (only the
submit call, so the model works from the raw 63-return window), no memory (earlier notes hidden;
the current allocation always shown), no uncertainty (standard errors removed from the estimation
tools).

**D-066 (2026-11-21) Minimum effect sizes and the H4 populations. Written before any LLM call.**
Fixed in advance, in configs/phase5.yaml: ΔAUROC ≥ 0.01 (H3 and H4), 0.02 per step for policy
error, 0.001 for regret, 0.005 for crash-window CVaR (the Phase 4 values). An effect smaller than
these is reported as not distinguishable from zero even if its interval excludes zero (the D-047
lesson). H4 populations: same-backbone = {LLM agent, LLM agent without tools, hybrid agent};
architecturally heterogeneous = {LLM agent, rolling Merton, online HMM}. Both use the Phase 3
disagreement D_t, defined as the std of the members' allocations. Open, to be settled in a new
entry before the H4 rerun: LLM agents expose no belief, so Phase 3's uncertainty u is NaN for
them and inverse-uncertainty weighting cannot use them as is.

**D-067 (2026-11-21) Prompt freeze and tuning parity. Written before any LLM call.**
The LLM agent has no tuning grid: its settings are those in configs/phase5.yaml, the same for every
scenario. prompt_version p5_prompt_v1 may be revised after the dev pilot if it shows a defect (for
example a reply format the model cannot follow), each revision being a new prompt_version with a
new entry here giving the reason, and no revision is made once any test seed has been used by an
LLM agent. No scenario gets its own prompt, no ablation gets extra prompt work. The Phase 2 and 3
agents were tuned on six candidates each; the LLM agent's fixed prompt is the counterpart of one
candidate, and the write-up says it received no tuning.
````


---
## FILE: src/bench/views.py

````python
"""Information boundaries.

Agents receive a MarketView: observed prices up to and including step t, plus
public constants (r, dt, allocation bounds). Nothing else. The view holds a
*copy* of the price history, so there is no way to reach future prices through
array bases, and it has no attribute for mu, sigma, shocks or the oracle.

The full-information oracle receives an OracleView: the true parameters that
govern the *next* return (mu_t, sigma_t) and nothing about later steps. Jumps
are not part of its information set (see DECISIONS.md, D-004).
"""

from __future__ import annotations

import numpy as np

from bench.env.gbm import MarketPaths


def _frozen_copy(a: np.ndarray) -> np.ndarray:
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


class MarketView:
    """What a trading agent may see at decision step t (0 <= t < T)."""

    __slots__ = ("t", "prices", "r", "dt", "pi_min", "pi_max", "n_paths")

    def __init__(self, market: MarketPaths, t: int):
        if not 0 <= t < market.n_steps:
            raise IndexError(f"decision step must be in [0, {market.n_steps}), got {t}")
        cfg = market.cfg
        self.t = int(t)
        self.prices = _frozen_copy(market.prices[:, : t + 1])  # (P, t+1), S_0..S_t
        self.r = cfg.market.r
        self.dt = cfg.market.dt
        self.pi_min = cfg.portfolio.pi_min
        self.pi_max = cfg.portfolio.pi_max
        self.n_paths = market.n_paths

    @classmethod
    def from_history(cls, history: "PriceHistory", t: int) -> "MarketView":
        """Cheap view used during rollouts: a read-only slice of a buffer whose
        entries after t have not been filled yet (they are NaN), so nothing
        reachable from the view, its .base included, holds future prices."""
        if t != history.revealed:
            raise ValueError(f"history revealed up to {history.revealed}, view requested at {t}")
        v = object.__new__(cls)
        prices = history.buf[:, : t + 1].view()
        prices.setflags(write=False)
        for k, val in (("t", int(t)), ("prices", prices), ("r", history.r), ("dt", history.dt),
                       ("pi_min", history.pi_min), ("pi_max", history.pi_max), ("n_paths", history.buf.shape[0])):
            object.__setattr__(v, k, val)
        return v

    @property
    def log_returns(self) -> np.ndarray:
        """Observed log returns up to t, shape (P, t)."""
        return np.diff(np.log(self.prices), axis=1)

    def __setattr__(self, name, value):
        if hasattr(self, name):
            raise AttributeError("MarketView is read-only")
        object.__setattr__(self, name, value)


class PriceHistory:
    """Prices revealed one step at a time during a rollout. Unrevealed entries are NaN."""

    def __init__(self, market: MarketPaths):
        cfg = market.cfg
        self._prices = market.prices
        self.buf = np.full_like(market.prices, np.nan)
        self.revealed = -1
        self.r, self.dt = cfg.market.r, cfg.market.dt
        self.pi_min, self.pi_max = cfg.portfolio.pi_min, cfg.portfolio.pi_max

    def reveal(self, t: int) -> None:
        if t != self.revealed + 1:
            raise ValueError("prices must be revealed in order")
        self.buf[:, t] = self._prices[:, t]
        self.revealed = t


class OracleView:
    """What the full-information oracle may see at decision step t."""

    __slots__ = ("t", "mu", "sigma", "r", "dt", "pi_min", "pi_max", "n_paths")

    def __init__(self, market: MarketPaths, t: int):
        if not 0 <= t < market.n_steps:
            raise IndexError(f"decision step must be in [0, {market.n_steps}), got {t}")
        cfg = market.cfg
        self.t = int(t)
        self.mu = _frozen_copy(market.schedule.mu[:, t])        # (P,)
        self.sigma = _frozen_copy(market.schedule.sigma[:, t])  # (P,)
        self.r = cfg.market.r
        self.dt = cfg.market.dt
        self.pi_min = cfg.portfolio.pi_min
        self.pi_max = cfg.portfolio.pi_max
        self.n_paths = market.n_paths

    def __setattr__(self, name, value):
        if hasattr(self, name):
            raise AttributeError("OracleView is read-only")
        object.__setattr__(self, name, value)
````


---
## FILE: src/bench/portfolio.py

````python
"""Wealth dynamics, constraints, utility and policy rollout.

Wealth update over one step, with the fraction pi_k held over (k, k+1]:

    W[k+1] = W[k] * ((1 - pi_k) * exp(r dt) + pi_k * S[k+1] / S[k])

Rebalancing back to the target fraction happens at every step; there are no
transaction costs in Phase 0. Allocations are clipped to [pi_min, pi_max] by the
environment, so every policy (oracle included) faces the same constraint.
Utility is log utility (gamma = 1) of terminal wealth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from bench.env.gbm import MarketPaths
from bench.views import MarketView, OracleView, PriceHistory


class Agent(Protocol):
    name: str

    def decide(self, view: MarketView) -> np.ndarray: ...


class Oracle(Protocol):
    name: str

    def decide(self, view: OracleView) -> np.ndarray: ...


class RuinError(RuntimeError):
    """Wealth hit zero or below. Should be impossible under validated configs."""


def clip(pi: np.ndarray, pi_min: float, pi_max: float) -> np.ndarray:
    return np.clip(pi, pi_min, pi_max)


def step_growth(pi: np.ndarray, gross: np.ndarray, r: float, dt: float) -> np.ndarray:
    """Portfolio gross return over one step."""
    return (1.0 - pi) * np.exp(r * dt) + pi * gross


def log_utility(w: np.ndarray) -> np.ndarray:
    return np.log(w)


@dataclass(frozen=True)
class Rollout:
    name: str
    pi_raw: np.ndarray   # (P, T) action as proposed
    pi: np.ndarray       # (P, T) action as executed (after clipping)
    wealth: np.ndarray   # (P, T+1)

    @property
    def log_wealth(self) -> np.ndarray:
        return np.log(self.wealth)

    @property
    def terminal_utility(self) -> np.ndarray:
        return log_utility(self.wealth[:, -1])

    @property
    def step_log_growth(self) -> np.ndarray:
        return np.diff(self.log_wealth, axis=1)


def _run(market: MarketPaths, name: str, decide: Callable[[int], np.ndarray]) -> Rollout:
    cfg = market.cfg
    P, T = market.n_paths, market.n_steps
    r, dt = cfg.market.r, cfg.market.dt
    lo, hi = cfg.portfolio.pi_min, cfg.portfolio.pi_max
    gross = market.gross_ret

    pi_raw = np.empty((P, T))
    pi = np.empty((P, T))
    w = np.empty((P, T + 1))
    w[:, 0] = cfg.portfolio.w0
    for t in range(T):
        a = np.asarray(decide(t), dtype=float)
        a = np.broadcast_to(a, (P,)) if a.ndim == 0 else a
        if a.shape != (P,):
            raise ValueError(f"{name}: action at t={t} has shape {a.shape}, expected ({P},)")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name}: non-finite action at t={t}")
        pi_raw[:, t] = a
        pi[:, t] = clip(a, lo, hi)
        w[:, t + 1] = w[:, t] * step_growth(pi[:, t], gross[:, t], r, dt)
        if np.any(w[:, t + 1] <= 0):
            raise RuinError(f"{name}: wealth <= 0 at t={t + 1}")
    for a in (pi_raw, pi, w):
        a.setflags(write=False)
    return Rollout(name=name, pi_raw=pi_raw, pi=pi, wealth=w)


def run_agent(market: MarketPaths, agent: Agent) -> Rollout:
    """Roll an agent forward. At step t it sees a MarketView over prices 0..t,
    built from a buffer in which later prices have not been revealed yet.
    Stateful agents (Phase 2) may define reset(n_paths); it is called once before t = 0."""
    history = PriceHistory(market)
    if hasattr(agent, "reset"):
        agent.reset(market.n_paths)

    def decide(t: int) -> np.ndarray:
        history.reveal(t)
        return agent.decide(MarketView.from_history(history, t))

    return _run(market, agent.name, decide)


def run_oracle(market: MarketPaths, oracle: Oracle) -> Rollout:
    """Roll an oracle forward. At each step it sees only OracleView(market, t)."""
    return _run(market, oracle.name, lambda t: oracle.decide(OracleView(market, t)))


class FixedMix:
    """Constant allocation pi, rebalanced every step. Used here as the comparison
    set for the oracle-dominance test; it becomes the first Phase 2 baseline."""

    def __init__(self, pi: float):
        self.pi = float(pi)
        self.name = f"fixed_{self.pi:.3f}"

    def decide(self, view: MarketView) -> np.ndarray:
        return np.full(view.n_paths, self.pi)
````
