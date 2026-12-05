# Phase 4 validation: reinforcement-learning agent

Written on 2026-10-23. Numbers come from `docs/phase4_gate_result_ppo.json`, `docs/phase4_gate_result_sac.json` and
`docs/phase4_gate_diagnostics.json` (`scripts/diagnose_phase4_gate.py`, dev split only).
Configs: `configs/phase4.yaml` v1 (PPO, hash `aaf7c1ff9a`) and v2 (SAC, hash `8f77ea011f`). Decisions: DECISIONS.md D-048 to D-061.

**Test suite:** `595 passed in 266.40s (0:04:26)` (568 from Phase 3, 27 new in `tests/test_rl.py`).
**Result: negative.** Neither PPO nor SAC passed the pre-registered learnability gate, so Phase 4 stopped before any
selection, final training or test-split run. No RL agent joins the agent set, and every test seed is still unused by RL.

## Summary

- **What was built and verified.** A vectorised training environment that is the benchmark itself, plus an adapter that
  runs a trained policy as an ordinary agent. Summed rewards equal log W_T to 1e−10. A constant action reproduces the
  fixed mix exactly. The training environment and the evaluation agent see bit-identical observations, and a policy
  produces the same allocations in both. The agent passes the poison and no-lookahead tests. These pieces work and stay
  in the repo.
- **The gate.** Before comparing an RL agent with anything, it had to learn the simplest case: e0_base at fixed
  parameters, where the optimal allocation is the constant π* = 1.25. The criterion was mean |π − π*| ≤ 0.20 and
  |mean π − π*| ≤ 0.10 on 500 dev paths, fixed in advance (D-055). Each algorithm got 20 million steps (about 40,000
  episodes).
- **PPO failed** (D-059). Policy error 0.402, mean allocation 0.865. Its exploration noise collapsed within the first 2
  million steps, after which the mean barely moved.
- **SAC failed** (D-061). Policy error 0.314, but mean allocation 1.196, so it finds the right level on average. Its
  policy error never met the limit at any of its ten checkpoints (0.205 to 0.517) and did not settle.
- **Why.** Both policies move almost like white noise from day to day around their average level. Lag-1 autocorrelation
  of π within a path is 0.005 (SAC) and −0.019 (PPO), and the mean daily change in π is 0.41 and 0.31. The oracle's is 0.
  In E0 the 63 returns in the observation window are independent noise, and both networks respond to that noise.

## 1. What Phase 4 built

| piece | file | what the tests check |
|---|---|---|
| Training distribution | `src/bench/rl/scenarios.py` | Every draw is a validated Config. All seven scenario types occur. Every test scenario lies inside the ranges (no held-out types, D-051). Training seeds use disjoint train-split paths. |
| Observation | `src/bench/rl/features.py` | Window returns match a hand computation and are zero-padded. No price after t is read: a buffer that is NaN after t gives the same observation. |
| Environment | `src/bench/rl/env.py` | A constant action reproduces FixedMix. Rewards telescope to log W_T (1e−10). It is deterministic, and episodes reset at T = 504. |
| Agent adapter | `src/bench/rl/agent.py` | The environment trajectory and the `run_agent` rollout of the same policy agree: identical observations and identical allocations. Poison test (true parameters, regime, shock times set to NaN) and no-lookahead test (returns after t0 changed) pass for a linear policy, an untrained PPO policy and an untrained SAC policy. |
| Training runs | `src/bench/rl/train.py` | PPO and SAC both train, checkpoint, resume after a cut and load. A finished run is never retrained. |
| Protocol | `src/bench/phase4.py`, `scripts/*phase4*.py` | Gate, selection, final runs, test evaluation, two-level bootstrap and report. Only the gate and the diagnostics have been run; the rest is exercised on dev data in tests only. |

Design, fixed before the first run (D-048 to D-058):
- **Action:** a ∈ [−1, 1] mapped to π ∈ [0, 1.5].
- **Reward:** 100 × the one-step log-wealth change, with γ = 0. Log utility makes the problem myopic.
- **Observation:** the last L returns, how much of the window is filled, the previous allocation, and time.
- **Training:** every scenario type, with random parameters drawn for each episode.
- **Tuning budget:** six candidates (L ∈ {21, 63, 189} × learning rate ∈ {1e−4, 3e−4}), the same budget every other family got.
- **Steps:** 20 million per run.
- **Effect sizes:** minimums fixed in advance, so the D-047 problem cannot recur.

## 2. The learnability gate

Same candidate (L = 63, learning rate 3e−4), seed 200 and dev paths for both algorithms; scored over t ≥ 63.

| quantity | PPO (v1) | SAC (v2) | criterion |
|---|---|---|---|
| mean abs(π − π*) | 0.402 **✗** | 0.314 **✗** | ≤ 0.20 |
| abs(mean π − π*) | 0.385 **✗** | 0.054 ✓ | ≤ 0.10 |
| mean π (π* = 1.250) | 0.865 | 1.196 | |
| within-path std of π (oracle: 0) | 0.268 | 0.431 | |
| mean daily abs(Δπ) | 0.307 | 0.408 | |
| exact expected regret, t ≥ 63 | 0.0077 | 0.0066 | |
| training steps | 20,004,864 | 20,000,000 | |

![Gate checkpoints](figures/phase4_gate.png)

PPO's mean allocation creeps from 0.81 to 0.87 over 18 million steps after its exploration has gone. SAC's
policy error moves between 0.205 and 0.517 from one checkpoint to the next, and its mean between 0.86 and 1.42. At no
checkpoint does it settle near the oracle.

## 3. Why both fail

The objective is nearly flat near the optimum. With μ = 0.08 and σ = 0.20, the expected log growth of π = 0.87 is only
0.003 per year below that of π = 1.25. One day's difference between two allocations is about 10⁻⁵, against daily return
noise of about 10⁻². Everything an RL agent learns about the drift has to come through that ratio, the same ratio that
makes the rolling Merton agent noisy (D-022).

The two algorithms fail in different ways:

- **PPO** learns its exploration noise. Log growth is concave in π, so exploring costs expected reward, and the noise
  is pushed down. The policy std in action space fell from 0.37 to 0.019 in 2 million steps and to 0.005 by the end.
  After that the score-function gradient on the mean is too noisy to move it. It stays biased low, at 0.87.
- **SAC** keeps exploring (its entropy temperature adjusts) and its critic is a direct regression of the one-step reward
  on (observation, action). It gets the average level right, at 1.20. But the policy is a function of a
  63-dimensional window of independent returns, and it picks up structure that is not there. Its allocation is
  uncorrelated with the trailing 21-day return (−0.005) and with yesterday's return (−0.025). It is also uncorrelated
  with its own value the day before (0.005). So the movement is not a sensible signal, such as momentum. It is the
  network's reaction to noise.

PPO also leans slightly on yesterday's return (correlation 0.18), a weak one-day momentum effect.

## 4. Context: the Phase 2 agents on the same dev paths

On the gate's paths (e0_base, dev, t ≥ 63):

| agent | policy error | exact expected regret | share of decisions at a bound | within-path std of π |
|---|---|---|---|---|
| SAC gate policy | 0.314 | 0.0066 | 0.00 | 0.431 |
| PPO gate policy | 0.402 | 0.0077 | 0.01 | 0.268 |
| fixed mix 1.00 | 0.250 | 0.0022 | 0.00 | 0 |
| fixed mix 0.25 (selected, D-029) | 1.000 | 0.0350 | 0.00 | 0 |
| rolling Merton 63 | 0.705 | 0.0259 | 0.94 | 0.689 |
| rolling Merton 189 (selected) | 0.696 | 0.0229 | 0.64 | 0.527 |
| online HMM 189 (selected) | 0.689 | 0.0226 | 0.63 | 0.475 |

The gate policies lose less than the data-driven agents here, but this is **not a benchmark result**. They were trained
on e0_base at its exact parameters. That prior is worth a lot, and it is exactly what the narrow-train diagnostic (D-057)
was meant to measure and keep out of the RL result. A fair comparison needs an agent trained on the randomised
distribution and evaluated on test seeds, which the protocol only allows after the gate.

The gate was set at 0.20, slightly below the fixed mix at 1.0 (0.25). That bar was fixed before any run and asks
whether the algorithm can recover a known constant optimum. Both algorithms miss it. The table only shows that
the data-driven baselines would miss it by more.

## 5. Consequences for the project

- **Agent set.** Phases 5 and 6 go ahead without an RL agent. H1 to H4 are tested on the Phase 2 agents, the
  allocators, and the LLM and hybrid agents. Any statement about "learned policies" has to say that the RL attempt
  failed the gate, rather than leave RL out silently.
- **H4.** The idea from Phase 3 was that a member that is not bang-bang might make disagreement informative. Both RL
  gate policies are not bang-bang (at a bound 0 to 1% of the time, against 63 to 94% for the data-driven agents), but
  they would add day-to-day noise rather than information. The H4 question now rests on the LLM and hybrid agents.
- **Test seeds.** No RL agent has seen any val or test seed. If RL is revisited, it starts clean.
- **What a new attempt would need** (a new pre-registered design, not a continuation):
  - an observation that cannot react to single-day noise, such as a few rolling statistics instead of the raw window;
  - a longer budget or a decaying learning rate for SAC;
  - the same gate, unchanged.

## 6. Process record

- Ishan chose no held-out shock types (2026-10-23). The training distribution covers every type, and a test confirms
  every test scenario lies inside it.
- The budget of 20 million steps came from a throughput measurement on a throwaway seed (PPO 12,600 to 16,300
  steps/s, SAC 5,900 to 7,400 transitions/s on one CPU thread). Only timing was looked at.
- After the PPO gate failed, Ishan chose SAC, with the rule that a second failure ends Phase 4 (D-060). Only the
  algorithm changed; the gate, budget, grid, observation and reward are identical.
- One commit (`50f574c`) carried a broken `configs/phase4.yaml`, from a text replacement that overwrote the budget
  section. The first SAC launch crashed on it before training started. The next commit (`3da2608`) repaired the file
  and added a validation check. The SAC gate ran on the repaired config (hash `8f77ea011f`).
- The gate models are in `models/phase4/` with checksums in `models/phase4/manifest_gate.json`. Training logs and
  checkpoints are under `runs/phase4/` (not in git; copied to Ishan's laptop).
- The PPO gate run took 22 minutes, the SAC gate run 50 minutes.

Reproduce the diagnostics with `python scripts/diagnose_phase4_gate.py` (needs `pip install -e ".[dev,rl]"`).
Rerunning the gates themselves is `python scripts/tune_phase4.py` under each config version. It stops at the gate,
as it did here.

This is a synthetic benchmark. Nothing here says anything about RL in live markets. The failure is specific to this
design: raw return window, γ = 0, 64-64 networks, 20 million steps.
