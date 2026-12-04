# Phase 5 handoff: what it is, what exists, what is left

> **Withdrawn by D-087 (2026-12-04): H4 no longer uses LLM agents. This code is kept as future work.**
>
> **Partly superseded by D-086 (2026-12-04)** in `DECISIONS.md`: scenarios, seeds (`test3`), H4 criteria and order of
> work changed, and `scripts/run_phase5.py` now exists. The code description below still holds.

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
