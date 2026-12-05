# ugrc-bench

Ground-truth evaluation of heterogeneous financial agents under controlled market
shocks. UGRC project, Ishan Burhade and Rajavi Gujarathi, IIT Madras.

**Status (2026-12-05).** Phases 0 to 4 are finished, and so is a pre-registered follow-up with more diverse
agents. H4 is now a question that needs no LLM: when does adapting to a changing market pay (D-087)? Its single final run
is finished, and all three of its claims are supported (D-088). Two new markets, E3 (jumps inside hidden regimes) and
E4 (stochastic volatility), with exact oracles, are built and the existing agents were run on them once (D-089, D-090). The live simulator (O1), the ranked benchmark (O3) and the
live dashboard (O5) are built (D-091).

| Part | Result | Report |
|---|---|---|
| Phase 3: allocators (H2), disagreement (H3) | H2 mostly unsupported, H3 not supported | `docs/VALIDATION_PHASE3.md` |
| Diverse agents, run once on fresh seeds (D-081 to D-084) | H2 not supported, H3 not supported, diversity not shown to help | `docs/VALIDATION_DIVERSE.md` |
| Phase 4: RL agents (PPO, SAC) | both failed the pre-registered learnability gate; not used | `DECISIONS.md`, D-048 to D-061 |
| H4: when does adapting pay? (D-087, D-088) | H4a, H4b, H4c supported; H4c only at the minimum, and mostly because of the weak HMM | `docs/VALIDATION_BOUNDARY.md` |
| E3 and E4: existing agents on two new markets (D-089) | oracles checked; E3: only the HMM and BOCPD beat the fixed mix; E4: no agent does | `docs/VALIDATION_HIDDEN.md` |
| O3: ranked benchmark, tiers per market (D-091) | no policy is best everywhere | `docs/BENCHMARK.md` |
| LLM agents (the old H4) | withdrawn before any model was called; code kept as future work | `DECISIONS.md`, D-086, D-087 |

The LLM agent, tools, strict validator, write-once cache, trace logger and file-exchange backend are in
`src/bench/llm/`; `configs/phase5.yaml` fixes the protocol (D-062 to D-067, amended by D-086).

Phase 4 closed with a negative result. Neither PPO nor SAC passed the pre-registered
learnability gate (recover the constant optimal allocation in E0), so no RL agent joins the agent set
and no test seed was used by RL; see D-048 to D-061. Phase 3 complete
before that. GBM simulator (E0), scheduled shocks (E1),
full-information oracle, write-once logging (Phase 0); metrics and evaluation module
(Phase 1); hidden-regime environment (E2), information-matched oracle, and the
non-learning agents: fixed mix, rolling Merton, regime filter with true parameters
and with online re-estimation (Phase 2); allocators, disagreement and early-warning
signals, and the precursor scenario family (Phase 3). See `docs/VALIDATION.md`,
`docs/VALIDATION_PHASE1.md`, `docs/VALIDATION_PHASE2.md` and `docs/VALIDATION_PHASE3.md` for the checkpoint
numbers and `DECISIONS.md` for every modelling choice.
`docs/VALIDATION.md`, `docs/VALIDATION_PHASE1.md` and `docs/VALIDATION_PHASE4.md` are not in this copy of the
repository (D-085); the first two can be regenerated with the scripts below.

## Setup (Windows, VS Code)

```powershell
cd <the folder you cloned into>
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

With Anaconda, `conda create -n ugrc python=3.11` and `conda activate ugrc` work
in place of the venv lines. In VS Code, pick that interpreter
(Ctrl+Shift+P → "Python: Select Interpreter") and the Testing tab will find the tests.

Keep the install editable (`-e`): the code reads `configs/` from the repository folder.

## Usage

```powershell
# simulate, roll out oracle + Merton reference + fixed mixes, save a run
python scripts/run_phase0.py --config configs/e1_drift.yaml --n-paths 1000

# regenerate docs/VALIDATION.md and docs/figures/
python scripts/validate_phase0.py

# regenerate docs/VALIDATION_PHASE1.md (takes a few minutes)
python scripts/validate_phase1.py

# Phase 2: tune on train/val seeds (once; writes configs/phase2_selection.yaml)
python scripts/tune_phase2.py --workers 2

# Phase 2: correctness checks, test-seed evaluation, docs/VALIDATION_PHASE2.md
python scripts/validate_phase2.py --workers 2

# Phase 3, in this order. The first two run once and refuse to overwrite their output.
python scripts/tune_phase3.py --workers 2            # allocators on train/val -> configs/phase3_selection.yaml
python scripts/calibrate_phase3_ew.py --workers 2    # thresholds (val), logistic models (train)
python scripts/run_phase3.py --workers 2             # checkpoint (dev), H2/H3 and precursor (test)
python scripts/report_phase3.py                      # docs/VALIDATION_PHASE3.md from the latest results

# Phase 4 (RL; needs the rl extra: pip install -e ".[dev,rl]")
python scripts/tune_phase4.py --workers 2            # learnability gate, then selection (stopped at the gate)
python scripts/diagnose_phase4_gate.py               # gate diagnostics on dev seeds -> docs/phase4_gate_*.json
# train_phase4.py, run_phase4.py and report_phase4.py exist for a future attempt; they were not run (D-061)

# Diverse-agent follow-up (D-081), in this order. Finished: these refuse to overwrite or rerun test2.
python scripts/tune_diverse.py --workers 2           # -> configs/diverse_selection.yaml
python scripts/calibrate_diverse.py --workers 2      # -> configs/diverse_calibration.yaml
python scripts/run_diverse.py --split dev --workers 2
python scripts/run_diverse.py --split test2 --workers 2
python scripts/report_diverse.py --split test2       # docs/VALIDATION_DIVERSE.md

# H4 (D-087). Stop at any time and run the same command again; --minutes 60 ends a session by itself
python scripts/run_boundary.py --stage tune          # settings on train -> configs/boundary_selection.yaml (commit it)
python scripts/run_boundary.py --stage dev           # practice run
python scripts/run_boundary.py --stage final         # test3, once (done: evals/boundary_final)

# E3 and E4 (D-089). Same resumable pieces as H4
python scripts/run_hidden.py --stage tune            # settings on train -> configs/hidden_selection.yaml (commit it)
python scripts/run_hidden.py --stage final           # test4, once (done: evals/hidden_final)

# O3 ranked benchmark and O5 live dashboard (D-091)
python scripts/benchmark_o3.py                       # evals/benchmark_o3 and docs/BENCHMARK.md (needs the local runs/)
python scripts/dashboard.py                          # then open http://localhost:8050

# LLM and hybrid agents (withdrawn by D-087, future work): no extra packages needed
python scripts/phase5_dryrun.py --scenario e2b_regime --n-paths 5 --policy merton   # mock model, checks the plumbing
python scripts/phase5_exchange.py pending <exchange_dir>                            # requests waiting for an answer

python scripts/run_phase5.py --stage pilot1 --mock                                  # any stage with a fake model
python scripts/run_phase5.py --stage pilot1 --exchange <dir outside the repository> # one round; repeat until finished
# then pilot2 and repeats; the final stage is refused (test3 belongs to D-087)

# skip the slow Monte Carlo tests while iterating
pytest -m "not slow"
```

Scoring agents against the oracle:

```python
from bench.metrics import load_metrics_config
from bench.metrics.evaluate import evaluate, write_evaluation

ev = evaluate(market, oracle_rollout, [agent_a, agent_b], load_metrics_config("configs/metrics.yaml"))
ev.summary          # agent x metric, estimate with paired bootstrap 95% CI
ev.per_path         # every metric per (agent, path)
write_evaluation(ev)  # write-once under evals/
```

## Layout

```
configs/            YAML configs; _base.yaml holds shared defaults; metrics.yaml the metric parameters;
                    agents.yaml the Phase 2 agents and tuning protocol; phase2_selection.yaml its result;
                    allocator.yaml, early_warning.yaml and their generated phase3_*.yaml results;
                    e1p_*.yaml the precursor family (ramp shocks)
src/bench/
  config.py         frozen, validated config + hash
  rng.py            seed addressing by (split, path, stream)
  env/gbm.py        exact-increment GBM simulator
  env/shocks.py     drift / vol / jump scheduler
  env/regime.py     hidden two-state Markov regime (E2)
  env/hidden.py     jumps inside the regimes (E3), stochastic-volatility chain (E4)
  oracle.py         full-information oracle, Merton reference, exact expectations
  optimize.py       vectorised log-optimal fraction under a mixture of lognormals
  filters.py        regime filters (offline log-space, online), Baum-Welch
  oracle_matched.py information-matched oracle, filtered-Merton reference
  hidden_model.py   E2-E4 as one hidden chain: both oracles and the exact score
  hidden_run.py     the E3/E4 agent run of D-089 (scripts/run_hidden.py)
  live.py           live simulator: one path, one day at a time, shocks triggered while it runs (O1)
  agents/           fixed mix, rolling Merton, true-parameter and online HMM filter agents
  experiment.py     Phase 2 protocol: references, tuning, selection, evaluation
  ensemble/         Phase 3: agent observables (u, P(bear)), allocators, signals, AUROC bootstrap, logistic fit
  phase3.py         Phase 3 protocol: population, allocator candidates, selection, signals, labels
  boundary.py       H4 experiment (D-087): markets, prediction, pieces of work, pass rules
  h4.py             withdrawn LLM version of H4: groups, measures, pass rules (D-086)
  diverse.py        diverse-agent follow-up: populations, signals, verdict rules, test2 guard
  rl/               Phase 4: training scenarios, observation, SB3 vector env, RL agent adapter, training runs
  phase4.py         Phase 4 protocol: gate, val selection, two-level bootstrap analysis
  llm/              Phase 5: config, request + write-once cache, strict reply validator, tools, prompts,
                    agent (direct and hybrid), file-exchange and mock backends, run trace logger
  portfolio.py      wealth update, clipping, rollouts, FixedMix
  views.py          MarketView (agents) and OracleView (oracle) information boundaries
  io.py             write-once parquet runs
  metrics/
    config.py       frozen metric parameters (configs/metrics.yaml) + hash
    policy.py       policy error, cumulative decision error
    regret.py       paired terminal / window regret, exact expected regret
    shock.py        max post-shock deviation, censored latency + Kaplan-Meier, recovery quality
    risk.py         drawdown, CVaR, crash-window return, exposure, turnover
    disagreement.py inter-agent disagreement
    early_warning.py labels, AUROC, detection delay, lead time, false alarms
    stats.py        paired bootstrap over paths
    evaluate.py     score rollouts against the oracle, write-once evals/
    probes.py       test-only path-dependent policy for validating regret
scripts/            one set per phase, see Usage
tests/              test suites of all phases
docs/               validation reports, Phase 5 notes and figures
models/phase4/      the two learnability-gate models (PPO, SAC) with checksums
DECISIONS.md        decision log
```

## Model

Single risky asset, risk-free rate r, daily steps (Δt = 1/252), log utility.

- Price: `S[k+1] = S[k] * exp((μ_k − σ_k²/2)Δt + σ_k√Δt·Z_k + J_k)`
- Wealth: `W[k+1] = W[k] * ((1 − π_k)e^{rΔt} + π_k S[k+1]/S[k])`, π_k ∈ [0, 1.5]
- Oracle: `π*_k = argmax_π E[log((1 − π)e^{rΔt} + πe^X)]` at the true (μ_k, σ_k)
- E2: (μ_k, σ_k) = (μ_{s_k}, σ_{s_k}) for a hidden two-state Markov chain s_k
- E3: E2 plus at most one jump a day, probability rate_{s_k}Δt, log size normal; compensated, so each regime keeps its mean return
- E4: constant μ; σ_k² from a 15-state Markov chain built from CIR (no leverage effect)
- Information-matched oracle: `π*_k = argmax_π Σ_i q_k(i) E_i[log(...)]`, with
  `q_k(i) = P(s_k = i | prices up to k)` under the true model

This is a synthetic benchmark. Nothing here is evidence of live-market performance.
