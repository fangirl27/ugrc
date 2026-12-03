# ugrc-bench

Ground-truth evaluation of heterogeneous financial agents under controlled market
shocks. UGRC project, Ishan Burhade and Rajavi Gujarathi, IIT Madras.

**Status: Phase 5 infrastructure built (D-062 to D-067), no model has been called yet.** The LLM agent,
tools, strict validator, write-once cache, trace logger and file-exchange backend are in `src/bench/llm/`
with tests; `configs/phase5.yaml` fixes the protocol. Next: the dev pilot (see `docs/PHASE5_INFRA.md`).

Phase 4 closed with a negative result. Neither PPO nor SAC passed the pre-registered
learnability gate (recover the constant optimal allocation in E0), so no RL agent joins the agent set
and no test seed was used by RL; see `docs/VALIDATION_PHASE4.md` and D-048 to D-061. Phase 3 complete
before that. GBM simulator (E0), scheduled shocks (E1),
full-information oracle, write-once logging (Phase 0); metrics and evaluation module
(Phase 1); hidden-regime environment (E2), information-matched oracle, and the
non-learning agents: fixed mix, rolling Merton, regime filter with true parameters
and with online re-estimation (Phase 2); allocators, disagreement and early-warning
signals, and the precursor scenario family (Phase 3). See `docs/VALIDATION.md`,
`docs/VALIDATION_PHASE1.md`, `docs/VALIDATION_PHASE2.md` and `docs/VALIDATION_PHASE3.md` for the checkpoint
numbers and `DECISIONS.md` for every modelling choice. Phase 4 (RL): `docs/VALIDATION_PHASE4.md`.

## Setup (Windows, VS Code)

```powershell
cd E:\Documents\ugrc-bench
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

With Anaconda, `conda create -n ugrc python=3.11` and `conda activate ugrc` work
in place of the venv lines. In VS Code, pick that interpreter
(Ctrl+Shift+P → "Python: Select Interpreter") and the Testing tab will find the tests.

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

# Phase 5 (LLM and hybrid agents): no extra packages needed
python scripts/phase5_dryrun.py --scenario e2b_regime --n-paths 5 --policy merton   # mock model, checks the plumbing
python scripts/phase5_exchange.py pending <exchange_dir>                            # requests waiting for an answer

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
  oracle.py         full-information oracle, Merton reference, exact expectations
  optimize.py       vectorised log-optimal fraction under a mixture of lognormals
  filters.py        regime filters (offline log-space, online), Baum-Welch
  oracle_matched.py information-matched oracle, filtered-Merton reference
  agents/           fixed mix, rolling Merton, true-parameter and online HMM filter agents
  experiment.py     Phase 2 protocol: references, tuning, selection, evaluation
  ensemble/         Phase 3: agent observables (u, P(bear)), allocators, signals, AUROC bootstrap, logistic fit
  phase3.py         Phase 3 protocol: population, allocator candidates, selection, signals, labels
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
scripts/            run_phase0.py, validate_phase0.py, validate_phase1.py, tune_phase2.py, validate_phase2.py
tests/              Phase 0, 1 and 2 test suites
docs/               VALIDATION.md, VALIDATION_PHASE1.md, VALIDATION_PHASE2.md and figures
models/phase4/      the two learnability-gate models (PPO, SAC) with checksums
DECISIONS.md        decision log
```

## Model

Single risky asset, risk-free rate r, daily steps (Δt = 1/252), log utility.

- Price: `S[k+1] = S[k] * exp((μ_k − σ_k²/2)Δt + σ_k√Δt·Z_k + J_k)`
- Wealth: `W[k+1] = W[k] * ((1 − π_k)e^{rΔt} + π_k S[k+1]/S[k])`, π_k ∈ [0, 1.5]
- Oracle: `π*_k = argmax_π E[log((1 − π)e^{rΔt} + πe^X)]` at the true (μ_k, σ_k)
- E2: (μ_k, σ_k) = (μ_{s_k}, σ_{s_k}) for a hidden two-state Markov chain s_k
- Information-matched oracle: `π*_k = argmax_π Σ_i q_k(i) E_i[log(...)]`, with
  `q_k(i) = P(s_k = i | prices up to k)` under the true model

This is a synthetic benchmark. Nothing here is evidence of live-market performance.
