# Decision log

One entry per modelling or process decision, written when the decision is made.
Never edit an old entry to change its meaning; add a new one that supersedes it.
Entries for work that is not part of the paper were removed on 2026-12-21; the complete log is in the git history.

---

**D-001 (2026-10-20) Oracle = exact discrete log-optimum, not the Merton formula.**
With daily rebalancing, the closed-form Merton fraction (μ−r)/σ² is only the
continuous-time limit. The oracle maximises the exact one-step expected log growth
E[log((1−π)e^{rΔt} + πe^X)] over [π_min, π_max] (concave, solved by root-finding on
the derivative). Merton is logged next to it as `merton_ref`. Measured gap at base
parameters: −3.7e−5 in π, halving with Δt (O(Δt)). Reason: "oracle ≥ every fixed
allocation" then holds exactly instead of up to a tolerance.

**D-002 (2026-10-20) Expectation by 64-node Gauss–Hermite quadrature.**
Weights renormalised to sum to 1; log1p/expm1 used so daily-sized returns keep full
precision. Converged to 1e−15 against 160 nodes. Formal caveat: for π > 1 the
lognormal has mass where wealth would turn negative, so the untruncated expectation
is −∞. That mass is below 1e−30 here; the quadrature integrates over |Z| < ~11.
Any future change of π_max or σ should recheck this.

**D-003 (2026-10-20) Base parameters and constraints.**
r = 0.03, μ = 0.08, σ = 0.20, Δt = 1/252, T = 504 steps (2 years), W₀ = 1, S₀ = 100,
π ∈ [0, 1.5] (long-only, up to 1.5× leverage), no transaction costs in Phase 0.
Base Merton fraction 1.25 is interior, so both bounds are reachable after shocks.

**D-004 (2026-10-20) Shock semantics and the oracle's information set.**
Drift and vol shocks are persistent step changes from τ: μ_k, σ_k for k ≥ τ govern
the return over (k, k+1]. A jump adds log(1 + value) to the single return over
(τ, τ+1]. The full-information oracle at step t knows (μ_t, σ_t) and nothing later:
not future parameters, not shock times, not jumps. Consequence (measured in
VALIDATION.md): in e1_jump, all-cash beats the oracle in expectation, because the
oracle holds 1.25 through the −10% jump. Dominance holds on all other steps. Regret
in jump scenarios is distance from the best non-anticipating policy.
Open question for Phase 1/2: whether to add a hindsight oracle for jump scenarios,
or report jump scenarios only through post-shock metrics.

**D-005 (2026-10-20) Seeds.**
Every draw is SeedSequence(entropy=master, spawn_key=(split, path, stream)).
Splits: train 0, val 1, test 2, dev 3. Phase 0 validation and all unit tests use dev
only; test seeds stay untouched until final reporting. Streams: 0 diffusion,
1 shock times, 2+ reserved for agents. Master seed 20261020 is frozen.

**D-006 (2026-10-20) Default E1 shock set.**
Drift 0.08 → −0.10, vol 0.20 → 0.40, jump −10%, all at τ = 252; plus drift with
τ ~ Uniform{150, …, 350} per path. Chosen before any agent results exist.

**D-007 (2026-10-20) Information boundary for agents.**
Agents receive a read-only `MarketView`: prices 0..t, r, Δt, π bounds. During a
rollout the view slices a buffer whose unrevealed entries are NaN, so nothing
reachable from the view, including array bases, holds future prices. The
environment clips every action to the bounds and logs both raw and executed actions.

**D-008 (2026-10-20) Logging.**
Each run writes `runs/<utc timestamp>_<config>_<split>_<config hash>/` with
market, shocks and policies parquet files plus meta.json (config, hash, seeds, git
commit and dirty flag, package versions). Existing directories are never written to.
`runs/` is git-ignored.

---

## Phase 1: metrics (2026-10-20)

Section 5.2 of the proposal (the metric definitions the Phases doc points to) was not
in the project when Phase 1 was built. The definitions below follow the Phase 1 list in
the Phases doc. **Reconcile them with Section 5.2 before any agent results exist**, and
record any change as a new entry.

**D-009 (2026-10-20) Metric parameters live in `configs/metrics.yaml`, fixed now.**
ε = 0.10, k = 10 steps, post-shock horizon H = 126 steps, recovery windows early
[0, 21) and late [105, 126) after τ, CVaR α = 0.95 with min 10 tail observations,
crash window [0, 21), early-warning horizon h = 21, 2000 paired bootstrap replicates,
95% percentile intervals, bootstrap seed 20261021. Kept out of the market configs so
Phase 0 config hashes did not change (tested). Its own hash is stored with every
evaluation. Reason for ε: 8% of the base allocation 1.25, well above the O(dt)
oracle–Merton gap (4e−5) and well below the post-shock moves (0.94 to 1.25).

**D-010 (2026-10-20) Array and timing conventions.**
Agents (paths, time, agents); oracle (paths, time), broadcast, never stacked with the
agents; wealth has T+1 entries. τ is per path, −1 = no shock. Decision τ is the first
made under the new parameters (the oracle switches there), so post-shock windows are
offsets from τ, half-open [τ+a, τ+b). A window that does not fit inside the run makes
the metric NaN, not a truncated value, so paths with different τ stay comparable.

**D-011 (2026-10-20) Policy error and cumulative decision error.**
e_t = |π_t − π*_t|. CDE = Σ e_t over the window, in allocation × steps (post-shock
CDE over [τ, τ+H)). NaN decisions make the elementwise error NaN and any CDE window
containing one NaN; the mean error skips NaN and reports the count. (Rollouts already
refuse non-finite actions, so NaN can only arrive from external data.)

**D-012 (2026-10-20) Regret: paired Monte Carlo is the headline, exact expectation alongside.**
Paired: log W_T(oracle) − log W_T(agent) on identical paths. Exact: Σ_t
[g(π*_t; θ_t) − g(π_t; θ_t)] with g the one-step expected log growth from oracle.py.
Since π_t depends only on information up to t, both have the same expectation; the
exact one integrates out return noise (12× to 3,000× lower variance for a
path-dependent probe policy, 2_metrics.md §3). It uses true parameters, so it
is computed by the evaluator only and never fed to agents or the allocator. Jump
scenarios: regret can be negative (D-004); no hindsight oracle added, the D-004 open
question still stands.

**D-013 (2026-10-20) Adaptation latency is a censored time-to-event.**
L = min{t − τ : e_s ≤ ε for all s in [t, t+k)}, t ≥ τ. A NaN step never counts as
within ε. No such t with t + k ≤ T: right-censored at T − k − τ (we know L > that).
Censored paths are kept; summaries are the censoring rate and the Kaplan–Meier
median (∞ when more than half never recover), never a mean over recovered paths
only. Not applicable (NaN) without a shock or when τ + k > T.

**D-014 (2026-10-20) Recovery quality.**
RQ = 1 − mean e(late window) / mean e(early window). 1 = error gone, 0 = no
improvement, < 0 = worse. Status per path: ok, no_shock, window_incomplete, missing,
no_initial_error (early error ≤ 1e−12: RQ NaN instead of 0/0, late error still
reported). Status counts are reported with every summary. Note that any nonzero early
error counts, so `merton_ref` gets RQ = 0 in e1_vol from its 2.6e−5 O(dt) gap.

**D-015 (2026-10-20) Risk metrics.**
Max drawdown from log wealth, max over t of 1 − W_t / running peak. CVaR uses the
exact empirical estimator (fractional weight on the boundary observation), equal to
(1/(1−α))∫_α^1 VaR_u du of the empirical distribution; flagged unstable below 10 tail
observations but still reported. Crash-window loss = −(simple wealth return over
decision steps [τ, τ+21)); terminal loss = −(W_T/W_0 − 1); CVaR is across paths, per
agent. Turnover counts changes in target allocation only, not drift between rebalances.

**D-016 (2026-10-20) Disagreement, early warning, bootstrap.**
Disagreement D_t from executed agent allocations only: population std across agents
(range and mean pairwise |Δπ| available), NaN agents left out, NaN with fewer than two,
exactly 0 when all agree. Early-warning labels have two modes: precursor
(positive on [τ−h, τ)) and detection (positive on [τ, τ+h)); per the Project
instructions H3 is judged on detection mode and detection delay unless a scenario has
precursors. AUROC is Mann–Whitney with half credit for ties; detection delay is
censored like latency; lead time NaN when there is no warning. Thresholds are inputs
and must be fixed on train/val seeds. Bootstrap resamples paths once per replicate and
applies the same resample to every agent (paired); percentile intervals.

---

## Phase 2: agents, hidden regimes, information-matched oracle (2026-10-21)

All entries below were written before any agent result on train, val or test seeds.

**D-017 (2026-10-21) Phase 1 metric definitions stand for Phase 2.**
Section 5.2 of the proposal is not in the project. Ishan decided to go ahead with the
Phase 1 definitions (D-009 to D-016) and asked for whatever is best for the project.
Reviewed them against what Phase 2 measures and kept every definition and parameter
unchanged: policy error against the reference is the core quantity; censored latency
with a Kaplan–Meier median and recovery quality cover H1; paired and exact regret
cover utility; CVaR and drawdown cover tail risk. Phase 2 only adds two metrics
(D-024) and a burn-in rule (D-025); no Phase 1 number changes meaning. Supersedes
the "reconcile with Section 5.2" note above the Phase 1 entries.

**D-018 (2026-10-21) Hidden-regime environment E2 and its parameters.**
Two states, bull 0 and bear 1; regime s_k governs return k over (k, k+1], like θ_k
in E1. s_0 ~ p0 = (1, 0) (start in bull); P(leave state i) = 1/d_i per step with
expected durations d = (252, 63) steps. Within a regime the exact GBM increment of
D-001 applies. T = 504, π ∈ [0, 1.5], r = 0.03 as in D-003.
E2a: μ = (0.08, 0.00), σ = (0.20, 0.20), only the drift differs.
E2b: μ = (0.08, −0.10), σ = (0.15, 0.30), drift and volatility differ.
Full-information optima: E2a bull 1.24996, bear 0; E2b bull 1.5 (Merton 2.22,
clipped), bear 0. The bear state therefore mostly tests whether an agent gets out,
not how finely it sizes. In continuous time a regime-dependent σ would be revealed
at once by quadratic variation; with daily observations it is not, so E2b is
genuinely partially observed only because of the discretisation. The config
requires market.μ, market.σ to equal the starting state's values so the two
sections cannot disagree.

**D-019 (2026-10-21) Regime seed stream; same Brownian draws as E0/E1.**
New stream Stream.REGIME = 2 for the regime uniforms; agents now start at stream 3
(supersedes "2+ reserved for agents" in D-005). Diffusion draws Z are untouched, so
path i of E2a, E2b, E0 and E1 shares the same Z, and path i of E2a and E2b shares the
same regime path: comparisons across environments are paired too.

**D-020 (2026-10-21) Shock time in E2 = first switch out of the starting state.**
τ = first k ≥ 1 with s_k ≠ s_0; −1 when the path never switches (about 13.5% of paths,
(1 − 1/252)^503). H1 post-shock metrics use this τ only. Later switches stay in the
logged data for further analysis. Paths with τ inside the burn-in are excluded from
post-shock metrics (D-025), and counted.

**D-021 (2026-10-21) Information-matched oracle.**
It sees the observed prices up to t and the true model (μ_i, σ_i, P, p0), never the
regime path. With log utility the problem stays myopic under partial information
(the allocation does not change what is observed), so the optimal price-only policy
maximises, at each t, Σ_i q_t(i) g(π; μ_i, σ_i) with q_t(i) = P(s_t = i | r_0..r_{t−1})
and g the exact one-step expected log growth of D-001/D-002. Solved by safeguarded
Newton (bench/optimize.py), tested against the scalar Brent solver to 1e−10 and against
a fine grid. The continuous-time "Merton at the filtered drift" is logged as
`merton_filtered_ref` (exact only for equal σ and dt → 0), never used as the oracle.
Two filter implementations on purpose: the oracle runs an offline log-space forward
filter over the whole path; the true-parameter filter agent (`hmm_true`) runs an
online probability-space filter through MarketView. Both are checked against brute
force enumeration of all 2^T regime paths and for calibration under the true model.
Checkpoint criterion: `hmm_true` must match `oracle_matched` within 1e−8 on every test
path. Implementation note: all reductions in the solver and filters are plain sums
(no einsum or BLAS), so a cell's result never depends on which other cells share the
batch. Without this, the exact non-anticipation test failed at the 1e−16 level.

**D-022 (2026-10-21) Rolling plug-in Merton agent.**
From the last W log returns: σ̂² = s²/Δt (ddof 1), μ̂ = r̄/Δt + σ̂²/2, which inverts the
exact log-return moments. These go into the same exact objective as the oracle,
single state. Before W returns exist, π = 0.5 (warm-up allocation, shared by every
agent that needs data). No shrinkage: with σ = 0.2 the drift estimate is too noisy
for daily data. That is the agent's real behaviour and gets reported, not tuned
away. A shrinkage variant would be a separate agent with its own tuning budget.

**D-023 (2026-10-21) Online-estimated HMM agent (`hmm_online_W`), re-estimated per path.**
Ishan chose online per-path re-estimation over a single pooled fit. After W returns,
and then every 21 steps, it re-fits a 2-state Gaussian HMM by Baum–Welch to every
return seen so far on that path (expanding window). Between re-fits it filters daily
with the current estimates. At each re-fit, per path, it keeps the best of three EM
starts by EM objective: the previous fit (warm start), a drift split (m̄ ± 0.25 sd,
equal variances) and a volatility split (m̄ ± 0.05 sd, variances 0.5× and 2×), with
switch probability 0.02. Other settings: 20 EM iterations max, early stop when the
objective gains less than 1e−8; A by MAP with pseudo-count 1 per transition; state
variance floored at 10% of the path's sample variance; prior on the first state
(0.5, 0.5), since the agent does not know the start; states ordered so state 0 has
the higher drift. Its allocation uses the oracle's mixture objective at the
estimated parameters. All settings are in configs/agents.yaml. Only the warm-up W is
tuned.

**D-024 (2026-10-21) Evaluation reference and two added metrics.**
The primary reference is `oracle_matched` in E2 and `oracle_full` in E0/E1 (where the
full-information oracle is the non-anticipating benchmark of D-004). E2 is also
evaluated against `oracle_full`, so that regret splits path by path into the value
of information (full − matched) and the agent's own shortfall (matched − agent).
Added: (a) steady-state policy error, the mean |π − π*| over t ≥ B (D-025);
(b) information-matched expected regret Σ_t [G(π*_t; q_t) − G(π_t; q_t)] with G the
mixture objective at the true model. Every term is ≥ 0, and the expectation equals
the paired regret against `oracle_matched` (tested). It uses the true model, so the
evaluator computes it and nothing else ever sees it.

**D-025 (2026-10-21) Common burn-in B = largest warm-up among the selected agents.**
No agent is scored while it is still holding its warm-up allocation. Steady-state
policy error uses t ≥ B, and post-shock metrics use only paths with τ ≥ B. The same B
applies to every agent. B follows from the train-seed selection (D-026), so it is
fixed before any test result. In E1, τ = 252 ≥ B for every grid value. In
e1_drift_random and E2, the excluded paths are counted and reported.

**D-026 (2026-10-21) Equal-budget tuning and pre-registered selection.**
Each tunable family gets the same six candidates: fixed mix c ∈ {0.25, …, 1.5};
rolling Merton W ∈ {21, 42, 63, 126, 189, 252}; online HMM warm-up W from the same
set. `hmm_true` has nothing to tune. Score: mean terminal log wealth on 500 train
paths per scenario, averaged with equal weight over the eight scenarios (e0_base,
the five E1 configs incl. e1_crash, e2a, e2b). It never uses an oracle. Selection
is the per-family argmax on train, with ties going to the smaller value. A
selection per scenario would let an agent know which scenario it is in. Val seeds
(500 per scenario) re-rank the grid as a check only; disagreement is reported, not
acted on. Test seeds (2000 per scenario) are used once, after the selection is
written to configs/phase2_selection.yaml.

**D-027 (2026-10-21) Leverage domain for plug-in estimates (extends D-002).**
Under the quadrature convention of D-002, an allocation that makes wealth ≤ 0 at a
node of a state with positive weight has expected log growth −∞. With the true
parameters of every config this never happens for π ≤ 1.5. A plug-in agent whose
estimated volatility is very large (for example an HMM state fitted to a −10% jump)
can hit it. The optimiser then searches only [π_min, π_dom), where
π_dom = (1 + a)/(a − b_min), instead of raising. The oracles are unaffected (tested).

**D-028 (2026-10-21) Crash scenario; jump scenarios still judged on post-shock metrics.**
e1_crash = −10% jump plus σ 0.20 → 0.40, both at τ = 252. The full-information
oracle learns the new σ at τ but not the jump (D-004). The D-004 open question
stays open, so jump and crash results are read through the post-shock metrics.
Their regret is reported with the caveat that it is measured against the best
non-anticipating policy, and can be negative.

**D-029 (2026-10-21) Tuning result and burn-in, fixed before any test-seed run.**
Train selection (run `runs/phase2_tuning_*`, recorded in configs/phase2_selection.yaml):
fixed mix c = 0.25, rolling Merton W = 189, online HMM warm-up W = 189, so B = 189.
Val agrees for the fixed mix and rolling Merton. For the online HMM, val prefers
W = 42, but the HMM scores span only 0.027 to 0.032 on train and 0.020 to 0.026 on
val, i.e. the warm-up barely matters. The train choice stands (D-026). The fixed mix
lands at the bottom of its grid because four of the eight scenarios favour c = 0.25
on their own (e1_drift, e1_drift_random, e1_jump, e1_crash), while e0_base favours
1.25, e2a 1.0, e2b 0.75 and e1_vol 0.5. That is a property of the pooled scenario
suite, not evidence that 0.25 is a good allocation in general.

**D-030 (2026-10-21) Validation report regenerated after a formatting-only change.**
The first full run of scripts/validate_phase2.py (commit 4f14e4f) passed every check.
Its report then needed two presentation fixes. The H1 table compared rolling Merton
with `hmm_true`, which equals the E2 reference to ~1e−13, so those rows only restated
the rolling agent's own error; they are removed. The E2a paragraph now quotes
computed numbers instead of fixed prose. No agent, setting, selection, metric or
seed changed. The rerun recomputes the same deterministic test-seed results, and
both sets of runs/ and evals/ directories are kept (write-once). A third run fixed only figure
labelling (reference name moved into the panel title, zero line kept visible); the
numbers in all three runs are identical.

---

## Phase 3: allocator, disagreement and early warning (2026-10-22)

All entries below were written before any Phase 3 result on train, val, dev or test seeds.

**D-031 (2026-10-22) Starting point.**
Phase 3 starts from commit 330a993. That commit is the Phase 2 report regenerated on
Ishan's laptop: same checks, same selection, last-digit floating-point differences
only (checkpoint max |Δπ| 7.0e−13 in E2b against 9.8e−14 before, both far below 1e−8).
The 456 Phase 2 tests pass in the cloud workspace used for Phase 3. Agents, their
selection (fixed 0.25, rolling W = 189, online HMM warm-up 189) and B = 189 are not
changed or re-tuned in Phase 3.

**D-032 (2026-10-22) Ramp shocks: `drift_ramp` and `vol_ramp`.**
A ramp with value x_end, start τ_r and length L sets the parameter over [τ_r, τ_r + L)
to x_start + (x_end − x_start)(k − τ_r + 1)/L, so the last ramp step reaches x_end, and
x_end persists afterwards like a step shock until a later shock of the same parameter.
x_start is the base value of the config: a ramp needs a fixed τ, and no other shock to
the same parameter may come before it (validated). The full-information oracle sees the
ramp step by step through μ_t, σ_t like any other schedule (D-004), never ahead of time.
Configs without ramps serialise exactly as before, so every Phase 0–2 config hash is
unchanged (tested).

**D-033 (2026-10-22) Precursor scenario family.**
In E2 the regime is memoryless, so no causal signal can predict a switch (D-016); H3 is
judged there on detection. Ishan chose to add a scenario pair where prediction is
possible in principle. Three configs share one crash (−10% jump, σ → 0.40) at τ = 315
and identical post-crash parameters, and differ only in the 63 steps before it:
- e1p_ctrl: no lead-in (control).
- e1p_drift: μ falls linearly 0.08 → −0.40 over [252, 315), σ flat at 0.20; μ returns to
  0.08 at the crash so the post-crash state equals the control.
- e1p_vol: σ rises linearly 0.20 → 0.30 over [252, 315), μ flat.
Why τ = 315 and not 252: the lead-in must start after the burn-in B = 189 with room
for pre-lead-in negatives, and [315, 441) keeps the 126-step post-shock window inside T.
Why −0.40: the lead-in has to be visible in prices, or the test is empty. The mean
drift shortfall over a linear ramp to μ_end is (0.08 − μ_end)/2, which over 63 days
moves log price by (0.08 − μ_end)/2 × 0.25 against diffusion noise σ√0.25 = 0.10. A ramp
to 0 gives 0.1 noise sd, invisible to anything. A ramp to −0.40 gives 0.6 sd, a slow
slide that a mean-change detector can just about see. The volatility ramp is the
opposite case, easy for a volatility estimator by design: it is the control for "does
disagreement only track volatility". Both values were fixed from these environment
calculations alone. Path i shares its diffusion draws Z across all three configs
(and with E0–E2), so the comparison is paired.

**D-034 (2026-10-22) Allocator: population, timing, information.**
Population: the three Phase 2 agents at their selected settings. `hmm_true` is left out:
it is the information-matched oracle, not a feasible agent (it knows the true model).
At step t an allocator sees, per agent: the executed allocation π_i,t, the agent's own
uncertainty u_i,t (D-035), and the agent's realised log growth up to t,
log W_i,t − log W_i,0, which is a function of the agent's past allocations and prices up
to t. Nothing else: no oracle output, no true parameters, no regime, no shock time. The
allocator executes its combined allocation on its own wealth, with the same clipping
and wealth update as every agent (D-007). It is checked by a poison test (true
parameters, regime path and shock times replaced by NaN, outputs identical) and a
no-lookahead test (prices after t0 changed, every output at t ≤ t0 identical).

**D-035 (2026-10-22) Agent uncertainty u_i,t.**
One definition for every agent: the standard deviation of the clipped continuous-time
Merton allocation clip((μ − r)/σ², π_min, π_max) under the agent's own belief about the
next step's (μ, σ). The Merton map is used only for this spread (its gap to the exact
discrete optimum is O(Δt), 4e−5 at base parameters).
- Rolling Merton: μ ~ N(μ̂, σ̂²/(W Δt)) (sampling distribution of the drift estimate),
  σ = σ̂. Computed by 32-node Gauss–Hermite quadrature.
- Online HMM (and `hmm_true` in the checkpoint): the discrete mixture over states with
  weights q_t(i) at the state estimates (μ_i, σ_i). Regime uncertainty only; parameter
  uncertainty is not captured, which is stated in the report.
- Fixed mix: no belief, so no u (NaN). Agents in warm-up: NaN.
- The full-information member in the E0/E1 checkpoint: 0 (it knows θ_t).
u is floored at 0.01 before any inverse is taken.

**D-036 (2026-10-22) Allocator definitions.**
- EW: π_t = mean_i π_i,t.
- IU (κ): agents without u_i,t keep a 1/N share each; the remaining share is split
  ∝ max(u_i,t, 0.01)^(−κ) among agents with u. If no agent has u, IU = EW.
- EXP (η): w_i,t ∝ exp(η S_i,t), S_i,t = Σ_{s<t} λ^(t−1−s) g_i,s with g_i,s = log W_i,s+1 −
  log W_i,s (observable at t) and λ = 2^(−1/63), half-life 63 steps, fixed. η = 1 with no
  forgetting would be capital-weighting the agents' sub-portfolios.
- Gated (c): π_t = π_EW,t · clip(1 − D_t / c, 0, 1), with D_t the primary disagreement
  signal of D-039. c is an allocator setting, tuned like the others; the signal itself is
  fixed and not tuned. D_t is NaN only while fewer than two agents have acted, which
  cannot happen for this population, but the gate is open (factor 1) if it does.
Combined allocations of in-bound allocations stay in [π_min, π_max]; they are clipped
anyway by the environment.

**D-037 (2026-10-22) Allocator tuning, same budget and protocol as the agents.**
IU, EXP and gated each get six candidates (configs/allocator.yaml); EW has none.
Score: mean terminal log wealth on 500 train paths per scenario, averaged with equal
weight over the eight Phase 2 scenarios. Never uses an oracle. Selection is the argmax
on train; ties go to the first grid value. Val (500 per scenario) re-ranks as a check
only. The selection is written to configs/phase3_selection.yaml before any test or
dev-split allocator result. Precursor scenarios are never used for tuning.

**D-038 (2026-10-22) Full-information checkpoint.**
On the dev split (2000 paths), the population is extended by an agent that already
plays the reference policy: the full-information oracle policy (named
`oracle_member`) in E0 and E1, `hmm_true` in E2. The selected allocators run on that
population (same settings; the member's u = 0, floored). Criterion: no allocator beats
the optimal member. Exactly, the per-path expected regret of each allocator against the
reference is ≥ 0 up to 1e−10 on every path, in every scenario without a jump
(e0_base, e1_drift, e1_vol, e1_drift_random, e2a, e2b), because the reference
maximises expected one-step log growth at every step. In jump scenarios (e1_jump,
e1_crash) the reference ignores the jump (D-004), so an allocator can beat it there by
holding less at τ; those are reported, not tested. Also reported: paired terminal
regret with a CI, and how much weight each allocator puts on the optimal member.

**D-039 (2026-10-22) Disagreement signal for H3 and the gate.**
D_t = population std (D-016) of the executed allocations of the two data-driven agents,
rolling Merton and online HMM; with two agents that is |π_1 − π_2|/2. The fixed mix is
left out because its allocation never moves: including it adds a term that grows when
the learning agents are bullish and shrinks when they move toward 0.25, so in a crash
it would push D_t down, a mechanical anti-signal. The three-agent version is reported
as a pre-declared secondary, with that caveat. Volatility-normalised disagreement
D̃_t = D_t σ̂_t² (σ̂_t from D-040) converts allocation spread into spread of implied
excess drift.

**D-040 (2026-10-22) Baseline signals.**
All signals at step t use returns r_0 … r_{t−1}, the same information as π_t.
- Rolling volatility σ̂_t: annualised std (ddof 1) of r_{t−21} … r_{t−1}.
- CUSUM: z_s = (r_s − m̂_s)/ŝ_s with m̂, ŝ the mean and std of the up-to-189 returns before
  r_s (at least 21, else NaN). Mean: C_t = max(0, C_{t−1} − z_{t−1} − 0.5), downward
  shifts. Variance: V_t = max(0, V_{t−1} + z_{t−1}² − 1 − 0.5). Never reset; the running
  statistic is the score. k = 0.5 is the textbook choice for a one-sd shift, not tuned.
- hmm_p_bear: the online HMM agent's filtered probability of its lower-drift state.
  This is observable (the agent computes it from prices) and is the strongest honest
  baseline: if disagreement does not beat it, H3 fails on the most relevant comparison.

**D-041 (2026-10-22) H3 detection analysis.**
Labels: D-016 detection mode with h = 21 and the shock time of D-020/D-025: positives
[τ, τ + h), negatives t < τ, cells with t < B never scored, and paths with τ < B dropped
(counted). No-shock paths are all negative. Per scenario and per signal: AUROC (cells
pooled over paths), with paired path-bootstrap CIs (2000 replicates, the same
resamples for every signal so differences are paired); AUROC of each signal minus that
of rolling volatility. Alarm thresholds per signal: the (1 − 1/252) quantile over all
negative cells of the val split pooled over the eight Phase 2 scenarios (one threshold
per signal everywhere). With it: detection delay (censored, KM median and censoring
rate), and false-alarm rates (per negative cell and per path) on test. Logistic
increment: logistic regression fitted on train cells (pooled, standardised, ridge 1e−6)
with baseline predictors (log σ̂, CUSUM mean, CUSUM variance), then with D_t added, and
with D̃_t added; and the same again with hmm_p_bear in the baseline. Scored once on
test: test-set AUROC of each model per scenario, and the paired ΔAUROC with a CI. H3 is
supported in a scenario only if adding disagreement raises test AUROC with a CI above 0.

**D-042 (2026-10-22) Precursor analysis (time-matched).**
For e1p_drift and e1p_vol, per signal: AUROC with positives = cells (p, t), t ∈ [252, 315),
of the lead-in scenario and negatives = the same (p, t) cells of e1p_ctrl. Same path
index, same t, same Z: only the lead-in differs, so time trends cannot create a
spurious AUROC. Path bootstrap resamples path indices jointly across both scenarios.
Also: warning rate (share of paths with an alarm in the lead-in window, val
thresholds of D-041) minus the control's alarm rate over the same window, paired CI.
Expected by design: rolling volatility wins in e1p_vol. Disagreement shows precursor
value only if it beats rolling volatility and CUSUM in e1p_drift, or adds to them.

**D-043 (2026-10-22) H2 evaluation.**
Test split, 2000 paths per scenario, all eleven scenarios, agents and allocators on the
same paths, reference as in D-024. Per scenario and per metric, each allocator is
compared with the best agent on that metric by test point estimate. That hindsight
choice favours the agents, so it is a conservative benchmark for the allocator.
Metrics: steady-state policy error (t ≥ B), post-shock CDE, crash-window CVaR95,
terminal regret (paired) and expected regret (exact; information-matched in E2).
Differences are per-path paired with bootstrap CIs; CVaR differences resample paths
jointly. "Allocator better" requires the CI of (allocator − best agent) to lie below 0.
Concavity note: log growth is concave in π, so averaging allocations beats the average
agent automatically; only the comparison with the best agent is informative.

**D-044 (2026-10-22) Implementation note on D-035, before any result.**
The rolling agent's uncertainty is computed with the exact clipped-normal moments
(closed form) instead of 32-node quadrature, which is inaccurate for a function with
kinks at the bounds. Tested against 2 million Monte Carlo draws. The unused
`gh_nodes` key is removed from configs/allocator.yaml. The definition of u is unchanged.

**D-045 (2026-10-22) Allocator tuning result, fixed before any test-seed or dev-split allocator run.**
Train selection (run `runs/phase3_tuning_20261022T133459Z_1af54b0159`, recorded in
configs/phase3_selection.yaml): IU κ = 0.25, EXP η = 1, gated c = 0.1. Val agrees for IU
and EXP; for the gate it prefers c = 0.2 (scores 0.0508 vs 0.0506, a negligible gap), and
the train choice stands (D-037). All three choices sit at the cautious end of their grids:
the smallest κ and η keep the allocators closest to equal weights, and the smallest c
gates exposure hardest. That mirrors D-029: the pooled score favours low exposure. For
reference only, the fixed mix 0.25 alone scores higher on train (0.0629) than every
allocator candidate (best: gated c = 0.1, 0.0618), so the pooled objective cannot be
beaten by combining these agents. The H2 comparison on test is per scenario and per
metric (D-043), so this does not decide H2.

**D-046 (2026-10-22) Calibration result, fixed before any test-split run.**
Run `runs/phase3_ewcal_*` (configs/phase3_ew_calibration.yaml): thresholds from val
negatives and six logistic models from 466,687 train cells (57,979 positive). The
threshold for D_t is 0.75, its largest possible value (|1.5 − 0|/2: one agent at each
bound). More than 1/252 of calm-market cells already sit there, so under the
registered rule (alarm when the signal exceeds the threshold, D-016) D_t can never
alarm, and its detection delay will be censored on every path. That is a property of
the signal, not of the rule: the two learning agents are often at opposite bounds
for long stretches in calm markets. It is reported as such and the rule is not
changed. The same applies in part to the three-agent version (threshold 0.656). The
AUROC analysis does not use thresholds and is unaffected. On train, the disagreement
coefficients in the logistic models are close to zero (−0.005 and +0.003 on
standardised predictors).

**D-047 (2026-10-22) Reading of the H3 criterion, written after the test results.**
D-041 called H3 supported in a scenario if adding disagreement raises test AUROC with a
95% CI above 0. It set no minimum effect size. On test, the volatility-normalised
disagreement D̃_t meets that criterion in 7 of 10 scenarios with increments between
+0.00001 and +0.00024 AUROC; raw D_t never does (its increments are ≤ 0). With 2000 paths
and up to 294,000 scored cells per scenario, a CI can exclude 0 for effects far too small
to matter. The Phase 3 report therefore states both: the strict criterion is met for D̃_t
in those scenarios, and the effect is negligible, so H3 is judged not supported in any
practical sense. This entry is post hoc and is labelled as such. For later phases, a
minimum effect size should be fixed in advance (for example ΔAUROC ≥ 0.01).

---

## Phase 3 corrections (2026-12-02)

Written after the Phase 3 test results existed, so every entry below is post hoc and is
labelled as such. The Phase 3 tuning and calibration files of D-045/D-046 are moved to
configs/superseded/ and must be regenerated (scripts/tune_phase3.py, then
scripts/calibrate_phase3_ew.py) before scripts/run_phase3.py is run again on fresh results;
run_phase3.py now refuses to run if either file's config hash does not match.

**D-068 (2026-12-02, settled 2026-12-03) hmm_p_bear is the probability of the higher-volatility state.**
filters._order labels the online HMM's states by drift, and in e2b the fit often separates
volatility instead, so "state 1" was not reliably the bear state. hmm_p_bear is now the
probability of the state with the higher fitted sigma, falling back to the lower Merton
ratio when the sigmas are equal (ensemble/observe.py, bear_probability). _order is
unchanged, so agent decisions are unchanged. Dev check (150 paths, t ≥ B, AUROC vs the
true regime): e2b old 0.617, lower (mu − r)/sigma² 0.610, higher sigma 0.837; e2a 0.524 /
0.517 / 0.504. The Merton-ratio rule was tried first and rejected: the estimated drifts are
far apart (median |mu0 − mu1| ≈ 0.5 a year), so the ratio follows the noisy drift and picks
state 1 in 89% of cells. In e2a, where the regimes differ only in drift, no rule beats
chance; that is reported, not corrected.

**D-069 (2026-12-02) Regret over t ≥ B.** Terminal regret, exact expected regret (full
and information-matched) and the checkpoint's exact and terminal regret now count decision steps t ≥ B only, like the steady policy
error (evaluate(..., regret_start=B)). The warm-up was 21–61% of whole-run regret and
changed which agent was best in e2a.

**D-070 (2026-12-02) Thresholds that cannot fire are refused.** The calibration checks
the realised false-alarm rate of each threshold on the val negatives. If it is 0 (the
quantile lands on the signal's maximum, as for D_t = 0.75 in D-046), the threshold is
stored as null with the reason, and run_phase3.py reports no alarm statistics for that
signal instead of a delay censored on every path.

**D-071 (2026-12-02) Detection labels start at tau + 1.** r_tau is first observed at
step tau + 1, so positives are [tau + 1, tau + 1 + h), negatives t < tau + 1, and
detection delay is counted from tau + 1 (early_warning.yaml detection_lag = 1).

**D-072 (2026-12-02) E2 detection event: first switch at or after B.** Before, the event was the first
switch overall, and paths whose first switch fell in the burn-in (≈ 53%) were dropped,
ignoring later switches. Now the event is the first switch k ≥ B. Cells within h of
the last pre-B switch are left unscored, and paths with no switch at or after B are
negative from B on.

**D-073 (2026-12-02) Time-matched negatives for H3 AUROC.** All E1 shocks of a scenario share
one tau, so pooled within-path negatives confound the signal with calendar time
(shock-free check: pre-clip D 0.58, D 0.54). Now, in E1 scenarios positives are
compared with the shock-free control e0_base (same paths, same Z) at the same t on
other paths. Same-path pairs are excluded because a resampled path enters c_p² times
and would bias the bootstrap. In E2, positives are compared with negatives at the same t on
other paths of the scenario. The logistic models are fitted on train with the same design.

**D-074 (2026-12-02) H2 comparator chosen ex ante.** D-043 compared each allocator with the
best agent per scenario and metric on the test split. The comparator is now one agent
family, the one with the highest train score (mean terminal log wealth, scenarios equally
weighted, as for every other selection), written to phase3_selection.yaml as
best_agent. The best agent on test is still reported, but it is not used as the comparator.

**D-075 (2026-12-02) One uncertainty measure for every agent.** u is the std of
clip((M − r)/S², pi_min, pi_max), with M ~ N(m_hat, se²) the agent's next-step drift
estimate. Rolling Merton: unchanged. Online HMM: m_hat = Σ q_i mu_i, S² = Σ q_i sigma_i²,
se² = Σ q_i² sigma_i²/(n_i dt), where n_i is the expected number of returns the fit assigns
to state i. True-parameter HMM: se = 0, so u = 0. An agent with no data-based estimate (the fixed
mix, and any learner in warm-up) has u = (pi_max − pi_min)/2, the se → ∞ limit, instead
of NaN, so inverse-uncertainty weighting can move it off 1/N.

**D-076 (2026-12-02) Grid edges.** The gate selection c = 0.1 was the smallest grid value. The
grid is widened to [0.025, 0.05, 0.1, 0.2, 0.5, 1.5] (still six candidates).
tune_phase3.py refuses to write a selection that sits on the non-equal-weight end of
its grid (largest kappa or eta, smallest c) unless --allow-edge is passed, and records
the flag. The equal-weight ends (smallest kappa or eta, largest c) are not flagged,
because EW itself is the limit there and is evaluated separately.

**D-077 (2026-12-03) No-data uncertainty pre-registered, with a sensitivity check.** The
no-data u of D-075 is fixed at (pi_max − pi_min)/2 = 0.75 before any test result, as the
se → ∞ limit of the measure. scripts/sensitivity_phase3_u.py reruns IU on the dev split
(never test) at u ∈ {0, 0.375, 0.75} with the selected kappa, as a check, not a
re-selection. Result (evals/phase3_u_sensitivity_20261203T134453Z): IU's weight on the
fixed mix is about 0.57 / 0.35 / 0.31; u = 0 lowers exact regret in the E1 and E2
scenarios and raises it in e0_base. IU's H2 verdicts depend on this value, and the
report says so.

**D-078 (2026-12-03) E2 detection direction.** The primary E2 event is the first
bull → bear switch (into state 1) at or after B, since H3 is about deterioration.
Bear → bull is scored separately (auroc_bear_to_bull.parquet, counts_bear_to_bull.parquet).
For each direction, the h cells after a switch of the other kind are left unscored, so
they are neither positives nor negatives. E2 labels mark a change, not a state: a signal
that is high throughout the bear regime but does not react to the switch gets no credit.
Results in evals/phase3_results_20261203T052021Z predate this decision (any-direction
events); using it needs a recalibration and a new test run, which is post hoc.

**D-079 (2026-12-03) Upper false-alarm guard.** calibrate_phase3_ew.py also refuses a
threshold whose realised val false-alarm rate exceeds 2 × the target (MAX_FA_FACTOR),
in addition to D-070's refusal of thresholds that can never fire. With the inverted-CDF
quantile and the strict s > threshold alarm rule the realised val rate cannot exceed the
target, so the guard cannot trigger on val; it protects against a future change of
quantile method or alarm rule. Test-split false-alarm rates are reported, not guarded.

**Notes (2026-12-03).** Agent decisions (allocations and wealth
of every agent, 4 scenarios, 60 dev paths) are bit-identical before and after the
D-075 belief change; the change only adds se_mu to the belief.

**D-080 (2026-12-03) Second test rerun of Phase 3, post hoc.** D-078 and D-079 were applied by
recalibrating (runs/phase3_ewcal_20261203T135913Z_d4da95909b) and running the test split again
(evals/phase3_results_20261203T140613Z). The test split had already been used by the original
Phase 3 run and by the first rerun after the D-068 to D-076 corrections
(evals/phase3_results_20261203T052021Z), so this run is post hoc and the report says so. The
first rerun and its calibration (configs/superseded/phase3_ew_calibration_20261203_anydir.yaml)
are kept. No dev pass was run between calibration and test. This entry was written after the
results were seen. The checkpoint, H2 and summary tables of the two reruns are identical. H3
changes in E2 and slightly through the new thresholds and models; its verdict does not: no
disagreement increment has a CI above 0 in any scenario, in either rerun.
Earlier statements corrected here, not edited in place: the header of
configs/phase3_ew_calibration.yaml ("Fixed before any test-split result"), D-077 ("before any
test result") and "test, used once" in the metadata of the rerun evaluations. The calibration
and the no-data u do not use test data, but both were fixed after earlier test results existed.

---

## Follow-up to Phase 3: a more diverse agent population (2026-12-03)

**D-081 (2026-12-03) Diverse agents for H2 and H3. Written before any of the new agents was built or run.**
Approved by Rajavi on 2026-12-03 with these choices: the P3 comparison population is kept, success is
required in both E2 scenarios, and the fixed constants stand. Section numbers below are those of this entry.

**1. Why, and what we already know**

Phase 3 (tag `phase3-frozen`) found H2 mostly unsupported and H3 not supported, with three agents:
fixed mix, rolling Merton, online HMM. Both learners estimate drift from the same past returns and
often sit at the allocation bounds, so their disagreement may be mostly estimation noise.

**Question:** does a population with different decision rules change the H2 and H3 verdicts?

This follow-up was designed *after* seeing the Phase 3 test results. It is therefore confirmatory
only for the rules below and only on seeds never used before (section 4). The Phase 3 results stay
the original result and are reported next to these, whatever the outcome.

**2. The three new agents**

All see only a `MarketView` (prices up to t, r, dt, bounds). All hold `warmup_pi` = 0.5 during warm-up and
are clipped to [0, 1.5]. Each has one tuned setting with six candidates, the same budget as D-026.

**A. Volatility targeting (`vol_target`).** π_t = clip(v / σ̂_t, 0, 1.5), with σ̂_t the annualised std
(ddof 1) of the last 21 log returns. No drift estimate.
- Tuned: v ∈ {0.05, 0.075, 0.10, 0.15, 0.20, 0.25}. Warm-up 21.
- Belief: none, so u = 0.75 (the no-data value of D-075 and D-077).

**B. Trend following (`trend`).** π_t = 1.5 × the share of three moving averages that S_t is above.
The averages cover the last L/3, 2L/3 and L prices, S_t included, so π_t ∈ {0, 0.5, 1, 1.5}.
- Tuned: L ∈ {21, 42, 63, 105, 126, 189}. Warm-up L. The grid stops at 189 so that B stays 189.
- Belief: none, so u = 0.75.

**C. Bayesian change-point (`bocpd`).** Bayesian online change-point detection (Adams and MacKay, 2007)
on log returns, with unknown mean and variance in each segment and a constant hazard 1/H.
- Prior for every segment (normal-inverse-gamma): s0² = sample variance of the first 21 returns;
  mean r·dt, which is the Merton fraction 0.5 at s0², equal to the warm-up allocation; κ0 = 1008
  pseudo-observations, so the prior sd of annual drift is half the annual volatility; α0 = 11;
  β0 = (α0 − 1)·s0². No true parameter is used.
- The first 21 returns set the prior only; the filter starts at the 22nd. No run-length truncation.
- Allocation: the posterior over run lengths is collapsed to a mean drift and a mean variance, and
  the same exact optimiser as rolling Merton (`mixture_optimum`, one state) is applied.
- Belief: `("gaussian", mu_hat, se_mu, sigma)`, with se_mu² the total posterior variance of the mean
  (within and between run lengths). u then follows D-075 unchanged.
- Tuned: H ∈ {42, 63, 126, 252, 504, 1008}. Warm-up 21.
- It also gives a signal, `bocpd_recent` = P(current run length < 21). This is a **baseline** for H3,
  not part of the disagreement signal.

**3. Populations**

| Name | Members | Purpose |
|---|---|---|
| P1 | fixed mix, rolling Merton, online HMM (Phase 3 settings) | the original, confirmed on fresh seeds |
| P2 | P1 + `vol_target`, `trend`, `bocpd` | the diverse population (primary) |
| P3 | fixed mix, rolling Merton W = 63, 126, 189, online HMM warm-up 126, 189 | same size as P2, similar rules |

P3 separates "more agents" from "more diverse agents". Its members are fixed here, not tuned.

P1 agents, allocators, thresholds and logistic models are the frozen Phase 3 ones. Disagreement D_t
is defined as in D-039: the population std of the executed allocations of every member except
the fixed mix (five agents in P2 and in P3). It is not tuned. Burn-in B = 189 for all populations.

**4. Seeds and order of work**

1. Add a split `test2` (key 4) to `bench/rng.py`. Keys 0 to 3 are unchanged, so no existing path moves.
   No code has drawn from `test2` before. Tuning and calibration scripts must refuse it.
2. Build the agents, with unit tests and the existing poison and no-lookahead tests.
3. Tune the three agents on train (500 paths per scenario, the eight Phase 2 scenarios, mean terminal
   log wealth, ties to the first grid value). Val re-ranks as a check only.
4. Tune the IU, EXP and gated allocators for P2 and P3 with the Phase 3 grids and protocol. A selection
   at a grid edge is kept and reported; no grid is changed.
5. Calibrate thresholds (val) and logistic models (train) for P2 and P3, with the D-070 and D-079 guards.
6. Run the whole pipeline on dev, to find bugs. Only bug fixes may follow, each logged; a dev result
   is never a reason to change an agent, grid, signal or criterion.
7. Commit the code and all selections, then run `test2` **once**: 2000 paths, the eleven Phase 3 scenarios.
   If the run dies, it may be repeated with identical code and configs, and that is logged.

**5. Success criteria**

Minimum effects: ΔAUROC 0.01, policy error 0.02, crash CVaR 0.005. "Beats" below
means the point estimate is better by at least the minimum effect **and** the CI excludes 0.
Bootstrap: paths, paired, 2000 replicates, as in Phase 3.

*H2 (primary: P2, scenarios e2a_regime and e2b_regime)*

Comparator: the single P2 agent with the highest train score, fixed before `test2` (the D-074 rule).

H2 is **supported** if one allocator, IU or gated, does all of this in **both** scenarios:
1. beats the comparator on steady-state policy error (t ≥ B), and
2. beats the comparator on crash-window CVaR95, and
3. beats equal weighting (EW) on steady-state policy error.

Condition 3 is there because EW uses neither uncertainty nor disagreement: without it, a gain is
just averaging. Two allocators are tried, so their CIs are 97.5% (Bonferroni).
If 1 and 2 hold but 3 does not, the verdict is "combining helps, the signals do not". Anything
else is "not supported", with the parts that held listed.

*H3 (primary: P2, signal D_t)*

- **Detection** (e2a_regime and e2b_regime, first bull → bear switch, labels as in D-071, D-072, D-078).
  Baseline logistic model: log rolling volatility, CUSUM mean, CUSUM variance, `hmm_p_bear`,
  `bocpd_recent`. Passes if adding D_t beats that baseline on AUROC in **both** scenarios (95% CI).
- **Early warning** (e1p_drift against e1p_ctrl, time-matched as in D-042). Passes if D_t's AUROC beats
  each of rolling volatility, CUSUM mean and `bocpd_recent` (95% CI for each difference).

H3 is **supported** if both pass, **partly supported** if one does, and **not supported** otherwise.

*Diversity (secondary)*

P2 against P3 and P2 against P1, paired on the same paths: EW policy error, and the ΔAUROC from adding
D_t to that same five-signal baseline. Claiming that diversity helps requires P2 to beat **P3**,
not only P1.

*Reported, but never used for a verdict*

All other scenarios, metrics and allocators; volatility-normalised disagreement; bear → bull; alarm
delays; IU at no-data u = 0 and 0.375 (dev split only); how often each agent is at a bound; and
correlations between the agents' policy errors.

**6. Limits known in advance**

- All agents see one price series, so D_t is a function of the same data as the detectors. It can only
  add information that those particular detectors miss.
- The tuning score favours low exposure (D-045). It may pick v = 0.05, which makes `vol_target` close to
  the fixed mix of 0.25 at σ = 0.20. That is kept and reported.
- The fixed mix has low crash losses mainly because it holds little. H2 condition 2 may fail for
  that reason alone.
- In E2 the crash CVaR used about 675 of 2000 paths in Phase 3 (those with a usable first switch), so
  its worst 5% is about 34 paths and its CIs are wide.
- In e2a only the drift changes, and no Phase 3 signal beat chance there. Requiring both E2 scenarios
  makes H3 detection a strict test.
- `vol_target` and `trend` have no belief, so IU treats them like the fixed mix (u = 0.75). Phase 3
  showed that IU depends on this value.

**D-082 (2026-12-03) Implementation choices for D-081. Written before any agent was tuned or scored.**
These settle points D-081 left open. No new agent has been run on train, val, test or test2; dev paths
were used only with placeholder settings, to test the code.
- Code: src/bench/diverse.py, scripts/tune_diverse.py, calibrate_diverse.py and run_diverse.py. P1 run
  through it equals the Phase 3 pipeline exactly on dev paths (agents, allocators and signals, tested).
- Thresholds that Phase 3 already set stay frozen. Only bocpd_recent and the P2 and P3 disagreement
  signals get new ones.
- The five-signal logistic baseline is fitted once and shared by the three populations, each of which
  adds its own D_t. The frozen Phase 3 models are scored beside them on P1.
- H2: the 97.5% level applies to every IU and gated comparison in P2; all other intervals are 95%.
- Diversity: "helps" is decided separately for policy error and for detection. Each needs P2 to beat P3
  by the minimum effect, with a 95% CI excluding 0, in both E2 scenarios.
- Correlations between agents are those of the signed allocation errors over cells t >= B.
- The full-information checkpoint (D-038) is not repeated: outside the jump scenarios it holds by
  construction for any allocation, because the reference maximises each step's expected log growth.
- test2 is guarded in code: the checkout must be clean, a full dev run must have finished, and a finished
  test2 run blocks any other. An unfinished one can be repeated only with unchanged src, configs
  and scripts (compared by git tree hash).
- ewstats.py now multiplies matrices through SciPy's BLAS, because this NumPy build has none. The entries
  are integers and halves, so the results are bit-identical (tested).

**D-083 (2026-12-04) Diverse-agent dev run finished; nothing changed because of it. Written before test2 was run.**
- Tuning and calibration were done once (commit 9f04d4a). All three new agents were selected at a grid edge
  (vol_target 0.05, trend 189, bocpd 42), and so was the P3 gated allocator (0.025). Kept, per D-081.
- No threshold exists for the raw disagreement of P3: its alarm could never fire (D-070 guard).
- The full dev run (evals/diverse_dev_20261203T223728Z) found no bugs. Its verdicts were H2 not supported, H3 not
  supported, diversity not shown to help. No agent, grid, signal, criterion or pipeline code was changed after it.
- Added after it: scripts/report_diverse.py, which only reads saved results and recomputes the verdicts
  independently. It was written on the dev results and is used unchanged for test2.

**D-084 (2026-12-04) test2 was run once and finished (commit 96355fc, clean). The diverse-agent follow-up is closed.**
Results: evals/diverse_test2_20261204T003204Z, report docs/5_diverse_agents_H2_H3.md. No restart was needed, and every
pass/fail part equals the dev run's.
- **H2: not supported.** IU beats the comparator (vol_target) on policy error in both E2 scenarios, but has higher crash
  CVaR and does not beat equal weighting by the minimum effect. The gate lowers crash CVaR by holding about 14% in
  the risky asset, and has higher policy error than both.
- **H3: not supported.** Adding D_t of P2 to the five-signal baseline changes AUROC by −0.00027 (e2a) and +0.00001
  (e2b). Its early-warning AUROC is 0.480, below all three baselines.
- **Diversity: not shown to help.** Against P3, the policy error of equal weighting is 0.071 lower in e2a and 0.054
  higher in e2b. No detection gain. Crash CVaR is lower in both, which is reported but was not a registered criterion.
- The scope is these agents, one simulated asset and these scenarios.

**D-087 (2026-12-04) H4: when does adapting pay? Written before its final run.**
Approved on 2026-12-04 by Rajavi, Ishan and the supervisor (reported by Rajavi).
Section numbers below are those of this entry.

**1. What changes and why**

- H4 becomes a question about **when adapting to a changing market pays at all**.
- **This idea came after the H2 and H3 results were known** and was motivated by them. H2 and H3 stay closed (D-084)
  with their verdicts unchanged.
- `test3` has never been used. It becomes the single final run of this one.

**2. The question**

An adaptive agent estimates the market from recent returns. A short window is noisy and a long one is out of date. A
fixed allocation has neither problem, but ignores the change. So adapting should pay only when the change is large
and lasts long enough. We calculate where that boundary lies **before** the experiment and test whether agents follow it.

**3. Markets**

Two hidden regimes with the same volatility and different drift. Both have the same expected length.

- d = difference in Sharpe ratio between the regimes: 0.5, 1, 1.5, 2, 3
- tau = expected regime length in years: 0.25, 0.5, 1, 2, 4
- That gives 25 markets. In all of them r = 0.03, volatility = 0.20, average drift = 0.08, so the average Sharpe ratio
  is 0.25 and the best fixed allocation is 1.25. Bull drift = 0.08 + 0.1 d, bear drift = 0.08 - 0.1 d.
- The starting regime is random (50/50). Allocations stay in [0, 1.5]. No trading costs.
- 2016 daily steps (8 years). Scoring starts at B = 504, after the longest window has filled.

**4. The prediction, fixed in advance**

Work in units of allocation x volatility, so the best position in a regime equals its Sharpe ratio. A rolling estimate
over a window of W years is the average Sharpe ratio over that window plus normal noise with standard deviation
1/sqrt(W). Clipping it to the allowed range and averaging over regime histories gives the expected yearly log growth.
Subtracting the growth of the best fixed allocation gives the **predicted gain** G(d, tau), at the best window in the grid.

**Without allocation limits** the answer is one number. With a = 2W/tau, adapting pays when

    d^2 * tau  >  4 / max over a of [ (1 - exp(-a))/a - exp(-a) ]  =  13.4      (best window about 0.9 tau)

**With limits this is no longer one number.** The limits cut off the worst estimation errors, so adapting pays earlier,
and the boundary also depends on d, the average Sharpe ratio and the limits. The experiment therefore uses G
itself and not d^2 * tau.

Predicted gain per year, with the best window in days:

| d \ tau | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| 0.5 | -0.0127 (504) | -0.0121 (504) * | -0.0109 (504) | -0.0090 (504) | -0.0070 (504) |
| 1 | -0.0089 (63) | -0.0059 (63) * | -0.0018 (126) x | +0.0037 (378) * | +0.0105 (504) |
| 1.5 | -0.0011 (63) x | +0.0055 (63) | +0.0137 (126) * | +0.0241 (252) | +0.0360 (378) |
| 2 | +0.0095 (63) | +0.0209 (63) * | +0.0342 (126) | +0.0497 (252) | +0.0670 (378) |
| 3 | +0.0392 (21) | +0.0623 (63) | +0.0858 (126) | +0.1102 (126) * | +0.1375 (252) |

- `x`: too close to call (|G| < 0.002). Run and reported, never used for a verdict.
- `*`: already seen in the dev trial of section 7. Run and reported, never used for a verdict.
- The **17 other markets decide**: 5 where adapting should lose and 12 where it should win.

The table must be reproduced by project code, with a test against the closed form, before the final run.
If that code disagrees with the table by more than 0.001 in any market, the difference is explained and logged first.

**5. Agents, tuning and score**

| Agent | Values tried |
|---|---|
| Fixed allocation | 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5 |
| Rolling Merton, window | 21, 63, 126, 252, 378, 504 |
| Trend, longest average | 21, 63, 126, 252, 378, 504 |
| BOCPD, expected segment length | 42, 63, 126, 252, 504, 1008 |
| Online HMM, warm-up | 252 (not tuned, it is slow and refits on all data anyway) |

- Values are chosen **separately in each market** on 500 `train` paths, by the score below. So every agent gets its
  best chance. This differs from Phases 2 and 3, where one value served every scenario.
- **Score:** expected yearly log growth given the true drift at each step, averaged over steps t >= B. This uses the
  simulator's ground truth and removes most of the luck in realised returns. It is also the tuning score, which is
  an advantage no real investor has; it is the same for all agents.
- **Ensemble (EW):** the equal-weighted average of the four adaptive agents.
- **Best single agent:** the adaptive agent with the best `train` score in that market.
- **Information-matched oracle:** knows the true model but not the regime. It shows how much of the gain is available
  at all, and so splits each agent's shortfall into "not knowable from prices" and "lost by the agent".

**6. Hypotheses and pass rules**

Every comparison is on the same `test3` paths, with a paired bootstrap over paths (2000 replicates, 95%).
A market is **correct** for an agent if its interval against the fixed allocation lies wholly on the predicted side of 0.

**H4a. The boundary exists where calculated.** Rolling Merton is correct in at least 11 of the 12 "win" markets and
all 5 "lose" markets.

**H4b. The boundary carries over to agents it was not calculated for.** Judged for trend and for BOCPD: each is correct
in at least 10 of the 12 "win" markets **and** at least 4 of the 5 "lose" markets. Both limits are needed, because
always answering "win" would already get 12 of 17 right. Supported if both agents pass, partly supported if one
does, otherwise not supported.

**H4c. Combining agents does not help where adapting pays most.** In the 10 deciding markets with G >= 0.01, EW is worse
than the best single agent by at least 0.002 a year, with the interval below 0, in at least 8.

H4a and H4b are the main claims. H4c is secondary. Each gets its own verdict and there is no combined one.

**Reported, never used for a verdict**

- The online HMM against the boundary. The trial suggests it does **not** follow it: it also has to learn the whole
  model, so it needs a stronger signal.
- EW against the best single agent where adapting loses, and EW without the HMM.
- Predicted against measured gain for rolling Merton in all 25 markets (size, not only sign).
- Disagreement as a warning signal: the gain in detection AUROC from adding it to the five-signal baseline (D-081), in
  each market.
- Where `e2a_regime` and `e2b_regime` fall. Their regimes have unequal lengths, and `e2b` also changes volatility, so
  the calculation must be extended first.

**7. What has already been looked at**

A trial on 6 of the 25 markets with the real agents, on 400 `dev` paths: 200 to choose settings, 200 to measure. It
used nearly the same grids (rolling and trend had 42 instead of 378). Gain over the fixed allocation, per year, with 95% half-widths:

| d, tau | Predicted | Rolling Merton | Trend | BOCPD | HMM | EW minus best single | AUROC gain from disagreement |
|---|---|---|---|---|---|---|---|
| 0.5, 0.5 | -0.0121 | -0.0121 ± 0.0013 | -0.0081 ± 0.0011 | -0.0102 ± 0.0013 | -0.0107 ± 0.0017 | +0.0010 ± 0.0005 | -0.008 |
| 1, 0.5 | -0.0059 | -0.0058 ± 0.0021 | -0.0022 ± 0.0020 | -0.0056 ± 0.0024 | -0.0092 ± 0.0025 | +0.0002 ± 0.0008 | +0.002 |
| 1, 2 | +0.0037 | +0.0031 ± 0.0040 | +0.0063 ± 0.0034 | +0.0040 ± 0.0044 | -0.0027 ± 0.0038 | -0.0006 ± 0.0012 | +0.001 |
| 1.5, 1 | +0.0137 | +0.0136 ± 0.0049 | +0.0163 ± 0.0045 | +0.0103 ± 0.0054 | -0.0006 ± 0.0050 | -0.0031 ± 0.0017 | +0.001 |
| 2, 0.5 | +0.0209 | +0.0201 ± 0.0041 | +0.0234 ± 0.0038 | +0.0123 ± 0.0048 | -0.0029 ± 0.0047 | -0.0063 ± 0.0014 | +0.003 |
| 3, 2 | +0.1102 | +0.1039 ± 0.0161 | +0.1104 ± 0.0148 | +0.0950 ± 0.0167 | +0.0397 ± 0.0157 | -0.0205 ± 0.0027 | +0.012 |

What this changed:

- **H4c was turned round.** The first idea was that combining and disagreement start to help as the signal grows. The
  trial showed the opposite for combining, so H4c states what the trial suggested and tests it on other markets.
- **Disagreement became exploratory.** Every interval for its AUROC gain included 0.
- **The HMM was taken out of H4b**, because it was already seen not to follow the boundary.
- These 6 markets were removed from all verdicts.

Before that, a rough simulation outside the project code (own random numbers) compared a rolling rule with a fixed
allocation in 30 similar markets. It suggested one threshold in d^2 * tau; section 4 shows why that was wrong.

**8. Seeds, size and cost**

- `train`: 500 paths per market for choosing settings. `test3`: 1000 paths per market, once.
- Expected 95% half-width at 1000 paths: about 0.001 to 0.002 in most markets and 0.007 in the strongest.
- Estimated time: 12 to 15 hours in total on the laptop with 6 processes, about half for choosing settings (`train`) and
  half for the final run (`test3`). Nearly all of it is BOCPD and the HMM. The practice run on `dev` is extra. No API or GPU.
- **Both parts can be run in sessions of any length.** Work is cut into small pieces (one market, one agent setting, a
  block of paths; aimed at 10 to 15 minutes each) and each finished piece is saved. Running the same command again skips them.
  Every path has its own seed, so the pieces must give exactly the result of one long run; a test checks this.
- For `test3`, the code and configs must be unchanged between sessions, and **no result is computed or shown until every
  piece is finished**. So nobody can stop early, or change anything, because of a partial result.

**9. Order of work**

1. Project code for the markets, the prediction, the score and the pass rules, with tests. `dev` seeds only.
2. Choose settings on `train` and freeze them in a config file.
3. A full practice run on `dev` with a smaller number of paths. Only bug fixes are allowed after it, each logged.
4. Commit everything, then run `test3` once, with the same guard as `test2`.
5. Report the result whatever it is.

A literature review comes **before** step 4. It can change how the paper describes the contribution, but not the rules.

**10. Limits known in advance**

- **H4a is close to a check of the calculation**, since rolling Merton is the rule it was made for. The scientific weight is
  in H4b and H4c.
- That estimation error can beat optimisation is well known (for example DeMiguel, Garlappi and Uppal, 2009), and so is
  theory for trend-following rules. The possible contribution is the boundary measured against a known optimum,
  across several kinds of agent and for ensembles. Three quick searches found no such study; this is not a review.
- One simulated asset, two regimes, equal volatility, equal regime lengths, normal returns, no trading costs.
  Trading costs would move the boundary against the adaptive agents.
- Settings are chosen with the true drift, so real agents would do worse than these.
- The boundary depends on the allocation limits and the average Sharpe ratio. Only one value of each is tested.
- The experiment can make a low signal a likely reason for the H2 and H3 failures. It cannot prove it.

**11. Details fixed while writing the code, before any setting was chosen**

- The score uses the continuous-time growth r + pi (mu - r) - pi^2 sigma^2 / 2 with the true drift, as the prediction does.
- The prediction is computed without simulation, from the exact distribution of the time a two-state chain spends in
  each state. The verdicts use the table in section 4, which is copied into `configs/boundary.yaml`.
- "Adaptive agent with the best `train` score" compares the four agents at their chosen settings. Ties go to the first value.
- Work is split into blocks of 125 paths: 4 blocks per market on `train`, 8 on `test3`. The practice run uses 1 block (125
  `dev` paths) in all 25 markets.
- Path i has the same random draws in every market, so markets are comparable but not independent of each other.

**D-088 (2026-12-05) H4 final run on test3: H4a, H4b and H4c supported. Written after the result.**
- `test3` was run once (commit 7b753d4, clean, settings identical to the practice run), 1000 paths per market, with no restart.
  Results: `evals/boundary_final`, report `docs/6_adaptation_boundary_H4.md`. The verdicts were recounted from `gains.parquet` and agree.
- **H4a supported:** rolling Merton correct in 12 of 12 "win" and 5 of 5 "lose" markets.
- **H4b supported:** trend and BOCPD each correct in 12 of 12 and 5 of 5.
- **H4c supported, at the minimum:** EW worse than the best single agent in 8 of the 10 strong markets. The two misses have tau = 4.
- Read with this, which the report states: the average of the three agents without the online HMM (reported, not registered) meets
  the H4c rule in only 5 of the 10 strong markets. Much of the cost of averaging comes from including the weak HMM.
- The practice run on dev had H4a and H4c "not supported" (4 of 5 "lose", 7 of 10). Nothing was changed after it (D-087 section 9).
- The literature review (`docs/LITERATURE_H4.md`) was done before this run. Three papers it marks as must-read were seen as abstracts
  only and are still to be read before the contribution is described in a paper.

**D-089 (2026-12-05) Two new markets, E3 (jumps inside hidden regimes) and E4 (stochastic volatility), and one run of the existing agents on them. Written before any code for them and before any run.**

**1. Why.** The proposal lists E3 and E4. Until now every market had normal daily returns and a volatility that was either fixed or
switched with a two-state regime. E3 adds sudden jumps whose frequency depends on a hidden regime. E4 lets volatility move all the
time. Several assets and correlation shocks stay future work: they need a different simulator, oracle and agents.

**2. E3, `configs/e3_regime_jump.yaml`.** The two regimes of `e2b_regime` (bull mu 0.08, sigma 0.15, mean length 252 days; bear
mu -0.10, sigma 0.30, mean length 63 days; start in bull), plus jumps. On each day, given the regime i governing that day's return, a
jump happens with probability p_i = rate_i dt, independently of everything else, and its log size is normal (mean m_i, sd s_i).
Rates are 1 a year in bull and 6 a year in bear; m = -0.03 in both; s = 0.02 in bull and 0.03 in bear. At most one jump a day: this is
a Poisson jump process up to terms of order (rate dt)^2, chosen because it makes both oracles exact. The jumps are compensated, as in
Merton's jump-diffusion: the drift of the normal part is lowered so that each regime's expected daily return is exactly that of
`e2b_regime` (mu_i). Jumps change the shape of the risk, not the mean. (Changed while writing the code, before any run: with the jumps
on top of mu, as first written, the stock's average return was below the risk-free rate, so the best fixed policy was all cash.) The jump draws use a new seed stream (64), so the normal draws Z are unchanged.

**3. E4, `configs/e4_stochvol.yaml`.** Constant drift mu = 0.08. The variance v follows a Markov chain with 15 states built from the
CIR model dv = kappa (theta - v) dt + xi sqrt(v) dW with theta = 0.04, kappa = 4, xi = 0.4 (Feller condition holds). The states are 15
equal-probability bins of the CIR stationary gamma distribution; each state's variance is its bin's mean. Moves go only to the
neighbouring bins, at the rates of the standard reversible (finite-volume) discretisation of the CIR Fokker-Planck equation; the
one-day transition matrix is the matrix exponential of these rates. So the chain spends exactly 1/15 of the time in each bin, and its
autocorrelation is exp(-kappa lag), as for CIR. (A first version, the exact one-day CIR move from each state's variance summed over
the bins, was dropped while writing the code, before any run: it put 18% of the time in the top bin instead of 6.7%.) The chain starts
from its stationary distribution. Day k's return is normal with the variance of the state on day k. **Simplification:** no
correlation between price and volatility moves (no leverage effect), and the chain is a 15-state approximation of CIR. The simulated
market *is* this chain, so the oracles are exact for it. The state path uses the regime seed stream (2).

**4. The two oracles.** Both markets are hidden Markov chains with normal or normal-mixture daily returns. E3 is written as a
four-state chain (regime x jump today or not), each state with a normal return. Then:
- **Full information** knows the regime (E3) or the variance state (E4) governing the next return, not whether a jump comes. It
  maximises the exact expected log growth of the next step: a two-part mixture in E3, one normal in E4 (64-node Gauss-Hermite).
- **Information-matched** sees prices only and knows the true model. It runs the exact forward filter over the 4 (E3) or 15 (E4)
  states and maximises the expected log growth under its beliefs. The filter and the optimiser are the existing ones (D-021, D-027).
- **hmm_true** is the existing filter agent given the same true model. It must reproduce the information-matched oracle.

**5. The run.** Agents: fixed mix, rolling Merton, trend, BOCPD, online HMM (window 252), as in H4, with the H4 grids
(`configs/boundary.yaml`), plus hmm_true, EW (average allocation of the four adaptive agents) and EW without the HMM. 2016 days per
path (8 years); scoring starts at day 504. Settings: per market and family, the grid value with the best mean score on 500 `train`
paths (ties: the smaller value), chosen once. Then 1000 paths of a new split `test4` (key 6), run once, with a clean checkout and
unchanged code (the H4 guards). The "best single agent" is the adaptive agent with the best `train` score.

**6. Score.** For each day t >= 504, the exact expected log growth of that day's allocation given the full-information state
(regime or variance state), from the same Gauss-Hermite rule, in units per year; averaged per path. H4 used the continuous-time
formula, which ignores jumps, so it is not used here. Differences are paired by path with 95% bootstrap intervals (2000 replicates,
the seed of `configs/metrics.yaml`).

**7. Correctness checks.** If one fails, the result is reported as a bug, not as a finding.
- K1: the full-information oracle scores at least as well as every other policy on every path (it maximises the score day by day).
- K2: hmm_true's allocation equals the information-matched oracle's to within 1e-8 on every day of every path.

**8. What is reported (descriptive; no hypothesis, no verdict).** Per market and policy: mean yearly score; the difference from
the fixed mix and from the information-matched oracle, with intervals; the share of the information-matched oracle's gain over the
fixed mix that the policy captures (ratio of means); the value of information (full minus information-matched); EW and EW without
the HMM against the best single agent. Guesses written now so the report can say whether they were right: (a) in E4 the
information-matched oracle captures more than 80% of the full-information gain over the fixed mix, because volatility can be read
from prices; (b) in E3 every adaptive agent except possibly the online HMM beats the fixed mix.

**9. Not changed.** Every existing config, hash, seed and result. E0 to E2 code paths behave as before (tests).

**D-090 (2026-12-05) E3/E4 run on test4: both checks pass; result reported. Written after the result.**
- Settings chosen on `train` (commit 90c2af6); `test4` run once at that commit, clean, 1000 paths per market. Results
  `evals/hidden_final`, report `docs/7_jumps_and_stochastic_vol.md`.
- K1 and K2 pass in both markets.
- E3: information-matched oracle +0.029 a year over the fixed mix; online HMM +0.008, BOCPD +0.002, rolling Merton -0.007, trend -0.006.
- E4: information-matched oracle +0.005 a year over the fixed mix; every adaptive agent -0.010 to -0.013.
- Both guesses of D-089 section 8 were wrong (E4 share 0.75; in E3 rolling Merton and trend lost to the fixed mix).
- Before the run, two design changes were made while writing the code and recorded in D-089 itself: compensated jumps in E3 and
  the reversible CIR chain in E4. Nothing was changed after the run.

**D-091 (2026-12-05) The remaining outcomes O1, O3 and O5 of the proposal. Written before any code for them.**

**1. O1, live simulator (`src/bench/live.py`).** The proposal asks for markets E0 to E4 "with scheduled or interactively triggered
shocks, and computing both oracles at every step". E0 to E4 and scheduled shocks exist. Added: `LiveMarket`, which runs one path
one day at a time and accepts shocks while it runs.
- Same draws as the batch simulator: the path's random numbers and its hidden-state path come from the same seed streams, so with
  no live shock the live returns equal `simulate()` exactly (tested). The hidden chain never depends on actions or shocks.
- Live shocks, applied from the next return on: **drift** (add a number to the drift of every state), **volatility** (multiply the
  volatility of every state), **jump** (add log(1 + x) to the next return only). On E0 a live drift or volatility shock at day tau
  gives exactly the E1 market with that scheduled shock (tested).
- Both oracles at every day. **Full information** knows the hidden state and every live shock already applied, never a future one.
  **Information-matched** sees prices and knows the market's *configured* model, but not the live shocks (they are outside that
  model). In E0/E1 it is the configured single-state model.
- Agents see prices only, through the existing `MarketView`. Their allocations equal those of the batch rollout on the same path
  (tested). Demo settings are fixed in `configs/live.yaml`; they are not tuned and are not results.
- Every live session can be replayed from (config, path, list of (day, shock)).

**2. O3, ranked benchmark (`scripts/benchmark_o3.py`, `docs/8_ranked_benchmark.md`, `evals/benchmark_o3/`).** Built only from results that
already exist; nothing is re-run or re-tuned.
- Markets: the 11 markets of the diverse-agent run on `test2` (E0, five E1, two E2, three E1 precursor markets; 2000 paths, scoring
  from day 189) and E3, E4 on `test4` (1000 paths, scoring from day 504). Allocations are read from the saved runs; markets and
  oracles are recomputed from their seeds.
- Ranked: every policy that sees only prices and does not know the model: fixed mix, rolling Merton, online HMM, volatility target,
  trend, BOCPD and the twelve allocators of the diverse run; in E3/E4 the five agents and the two EW averages. The oracles and
  hmm_true are shown as reference lines, not ranked.
- Two measures, ranked separately, never combined: **decision quality** = mean |pi - pi_ref| over the scored days, pi_ref the
  information-matched oracle in E2 to E4 and the full-information oracle otherwise (lower is better); **outcome** = exact expected
  log growth per year over the scored days, given the full-information state (higher is better).
- Tiers, per market and measure: the best policy leads tier 1; every policy whose paired 95% bootstrap interval (2000 replicates,
  seed of `configs/metrics.yaml`) for its difference from the leader contains 0 joins tier 1. The rule is repeated on the policies
  left, giving tier 2, 3, and so on. Also reported: in how many markets each policy is in tier 1, per measure.
- Caveat stated in the report: the `runs/` folders these come from are local and not in git; the tables are.

**3. O5, live dashboard (`scripts/dashboard.py`).** A local web page on top of O1, served by Python's own HTTP server (no new
package; the chart library is the Plotly copy already installed). It shows the price, the full-information and
information-matched allocations, every agent's allocation and its distance from the full-information oracle, the EW exposure and
the disagreement (population standard deviation of the agents' allocations), with play, pause, speed, market choice and buttons
that trigger live shocks. It is a demonstration; nothing it shows is a result.

**D-092 (2026-12-09) Robustness of the H4 boundary: fat-tailed noise and unequal regime lengths. Written before any run of these
markets.**

Why. The H4 map was computed for rolling Merton in the very market family it was tested in, so H4a partly checks our own
calculation. H4b (trend, BOCPD) was independent of the calculation but not of the market model. This test asks whether the
boundary is a property of the signal-to-noise ratio, or of the particular simulator.

1. **Markets** (`src/bench/boundary_robust.py`, `configs/boundary_robust.yaml`). Two new families of the same 25 (d, tau) cells:
   - **fat**: the H4 markets with Student-t return noise, 4 degrees of freedom, scaled to variance 1 (same regime paths as H4
     for the same path index). Prediction: the H4 map, unchanged.
   - **unequal**: bull regimes last 1.5 tau and bear regimes 0.5 tau. The regime drifts are moved so the long-run mean drift
     stays 8% and the gap stays d sigma, so the best constant allocation is 1.25 as in H4. Prediction recomputed by
     `predict_general`: the same formula as H4 (clipped normal estimate, best window of the H4 grid), with the distribution
     of the window average taken from 200,000 simulated regime-chain windows per end state (seed 92; no prices simulated).
     For equal lengths this reproduces the H4 map to within 0.0007 a year (the small gap is daily versus continuous time).
     The unequal map moves the boundary: e.g. (d, tau) = (1, 2) and (1.5, 0.5) change from "win" to "lose".
2. **Agents.** Rolling Merton, trend and BOCPD at their H4 settings for the same (d, tau) (`configs/boundary_selection.yaml`);
   nothing is re-tuned. HMM and the oracle are not run. Comparison: the best constant allocation of the true model (1.25 in
   every cell), not tuned.
3. **Data.** New split `test5`, 1000 paths per market, scoring from day 504 of 2016, used once. Exact expected log growth
   given the true state, as in H4; paired bootstrap 95% intervals (settings of `configs/metrics.yaml`).
4. **Deciding markets.** Every cell with |prediction| >= 0.002 (no cell was seen before): fat 16 win and 7 lose, unequal 13 win
   and 10 lose.
5. **Pass rule.** Correct = the interval lies wholly on the predicted side of 0. An agent passes a family if it is wrong in at
   most 1 "win" and at most 1 "lose" market. Family verdict: supported if all three agents pass, partly supported if 1 or 2,
   not supported if none. Reported, not part of a verdict: correlation and mean absolute error between prediction and result.
6. **Procedure.** `scripts/run_boundary_robust.py` refuses to run on an uncommitted checkout, refuses changed code during a run,
   and refuses a second run. No dev run of the verdict: the code was only checked on dev for timing and noise statistics.
   Whatever the result, it is reported.
7. **Practice run (added 2026-12-09, before it).** One practice run on 250 `dev` paths per market (`--dev`), before the code is
   committed, to see that everything runs end to end. Its verdicts do not count and nothing in sections 1 to 5 may be changed
   because of it; any change would need a new entry saying why.

**D-093 (2026-12-19) H4 in markets calibrated to 24 real indices. Written before any market data was downloaded for it and
before any run.**

Why. Every H4 result so far (D-087, D-092) uses markets whose parameters we chose. This test asks whether the boundary
also holds in markets built to look like real ones: regime parameters estimated from the history of 24 equity indices,
including the feature D-087 left out, a different volatility in each regime. A single real history has no known
regimes or best allocation and far too little data to score an agent (the standard error of an estimated Merton
fraction is about 5 / sqrt(years) at a 20% volatility), so real data is used to set the parameters and the scoring is done on simulated paths, where the
answer is known. This is a calibrated simulation, not a test on real returns, and is reported as such.

1. **Data** (`scripts/fetch_market_data.py`, `configs/calibrated.yaml`). Daily closes from Yahoo Finance (yfinance) for
   24 indices, downloaded once and committed with a SHA-256 checksum before any fit:
   - US: ^GSPC, ^DJI, ^IXIC, ^RUT. India: ^NSEI, ^BSESN. Europe: ^FTSE, ^GDAXI, ^FCHI, ^STOXX50E, ^AEX, ^IBEX, ^SSMI.
     Asia-Pacific: ^N225, ^HSI, ^KS11, ^TWII, 000001.SS, ^STI, ^JKSE, ^AXJO. Americas: ^GSPTSE, ^BVSP, ^MXX.
   - Risk-free: ^IRX (13-week US T-bill), daily rate = value / 100 / 252, the previous day's quote carried forward.
   - Window: from the later of the first date and 1960-01-04 to 2026-12-18. Cleaning: duplicate dates and missing or
     non-positive closes are dropped; nothing else. Price indices: dividends are not included.
2. **Calibration (whole history of each index).** A 2-state Gaussian HMM with a separate variance per state is fitted to
   daily log excess returns (`bench.filters.baum_welch`; kappa 1.0, variance floor 10% of the sample variance as in
   `configs/agents.yaml`; 10 starts: switch probabilities 0.002, 0.005, 0.01, 0.02, 0.05, each with an initial daily drift
   gap of 0.05 and 0.2 daily volatilities; best posterior kept). From the fit: excess drift mu_i and volatility sigma_i of
   each regime, expected lengths 1 / (1 - A_ii). Fitting a variance per regime is required: a one-variance fit on index
   data explains crash days with a regime of one or two days.
3. **Markets.** One market per index, E2-type (`RegimeConfig`): regime drifts mu_i + r and volatilities sigma_i from the
   fit, the fitted expected lengths, r = 0.03, normal returns, 2016 days, scoring from day 504 as in H4, the stationary
   distribution as p0. New split `calib`, 1000 paths per market, used once.
4. **Map (descriptive, not part of a verdict).** Each index placed on the H4 map with d = (mu_0 - mu_1) / sigma_pool and
   tau = mean of the two lengths, sigma_pool = sqrt(stationary mean of sigma_i^2), with the H4 boundary drawn.
5. **Prediction.** `predict_general` of D-092 with each market's own average Sharpe ratio (stationary mean drift over
   sigma_pool), limit 1.5 sigma_pool and unequal lengths, at the best window of the H4 rolling-Merton grid (200,000
   chain windows per end state, seed 93). The formula assumes one volatility and gets sigma_pool, so markets with very
   different regime volatilities are a test of that assumption. Deciding markets: |prediction| >= 0.002 a year.
6. **Agents and comparison.** Rolling Merton, trend and BOCPD at the H4 settings (`configs/boundary_selection.yaml`) of
   the H4 cell nearest to (d, tau) in log distance; nothing is tuned. Comparison: the best constant allocation of the
   true model, the clip to [0, 1.5] of the allocation that maximises the stationary mixture of expected log growth
   (`bench.optimize.mixture_optimum`). Score: exact expected log growth given the true state, as in H4 (D-089 for
   regime-dependent volatility); paired bootstrap 95% intervals (`configs/metrics.yaml`).
7. **Pass rule.** Correct = the interval lies wholly on the predicted side of 0. Per agent: supported if at least 75% of
   its deciding markets are correct, not supported otherwise; a side (win or lose) with fewer than 3 deciding markets
   is reported but not judged, and the verdict says so. Overall: supported if all three agents are, partly supported if
   1 or 2, not supported if none. Reported, not part of a verdict: correlation and mean absolute error between
   prediction and result; growth of the information-matched oracle and the share of its gain over the fixed allocation
   each agent captures; the equal-weight average of the three agents against the best single one.
8. **Not tested here.** H1 needs shock markets (E1), and H2 and H3 need the allocator and warning machinery of Phases 3
   and the diverse population; they are not part of this test.
9. **Procedure.** The run refuses an uncommitted checkout, a data file whose checksum differs from the manifest, changed
   code during a run, and a second run. Before it, code is checked only on H4 markets (the calibrated market builder
   must reproduce an H4 market when given its parameters) and the calibration and predictions may be inspected; no
   agent is run on `calib`. Whatever the result, it is reported.
10. **Known limits.** Gaussian returns within a regime (fat tails were D-092); two regimes only; no dividends; the
    fitted regimes are short (earlier exploratory fits gave mean lengths of about 1 to 5 months), below the shortest
    H4 length of 3 months, so the H4 settings come from the edge of the grid.

**D-095 (2026-12-19) The D-093 run stopped on a configuration check; fixed and continued.**

The first D-093 run (commit 326e731) finished 176 of 192 pieces, all 8 blocks of 22 markets, and then stopped with an
error before any piece of ^BVSP or ^MXX was written. Cause: `calibrated.market_config` always copied regime 0 into
`market.mu` and `market.sigma`, but `config.validate` requires them to equal the regime that is likelier at the start
(larger p0). For ^BVSP the regime with the lower drift lasts longer (127 against 29 days), so validation refused the
market. The fix copies the likelier regime instead. In E2 markets these two fields are only checked, never used to
make paths (a new test shows that changing them leaves prices and schedules unchanged), and for the 22 finished
markets the likelier regime is regime 0, so their configuration is the same as before. The finished pieces are kept;
nothing in D-093 sections 1 to 8 changes. The first attempt's record is kept as `runs/calibrated_calib/attempt_1.json`
and the run is continued from the fixed commit. No result of the run had been computed or seen: it stopped inside the
piece stage, before any gain or verdict.
