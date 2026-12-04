# Phase 5 infrastructure (steps 1 to 4), 2026-11-21

> **Withdrawn by D-087 (2026-12-04): H4 no longer uses LLM agents. This code is kept as future work.**
>
> **Partly superseded by D-086 (2026-12-04)** in `DECISIONS.md`: scenarios, seeds (`test3`), H4 criteria and order of
> work changed, and `scripts/run_phase5.py` now exists. The code description below still holds.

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
