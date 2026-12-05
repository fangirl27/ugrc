# Paper outline for QRD 2027 (Conference on Quant, Risk & Data, IIT Bombay)

Written 2026-12-05. Old H4 (LLM agents) and the RL work are left out of the paper's results; see section 8.

## The conference, in short

- 5–6 March 2027 (workshops 4 March), VMCC, IIT Bombay, in person only. Organised by the IITB–Citadel Securities
  Quantitative Research Lab with RTQF, IISc Bangalore. Site: https://www.qrdconference.com/
- **Paper deadline: 20 December 2026.** Submit a 200–300-word abstract and a full manuscript PDF (max 20 MB).
  No page limit or template is stated. Acceptance 20 January 2027; revised paper 31 January 2027.
- Poster route instead: 350–500-word structured abstract by 10 January 2027.
- Talks are for unpublished work only; preprints are allowed (declare them).
- Form choices: primary theme **4** (Portfolio Optimisation, Asset Pricing, and Quantitative Investment Strategies),
  secondary theme **2** (Financial Econometrics, Statistical Learning, and Time Series Analysis). Give the GitHub link
  and replication steps. Generative AI disclosure is required: choose "Used in research methods, code or analysis".
- Optional journal follow-up: Applied Stochastic Models in Business and Industry (separate review).

In the paper the hypotheses are simply H1 to H4 (H4 = the adaptation boundary). There is no "old H4".

## 1. Abstract (200–300 words)

- Problem: realised returns mix skill with luck.
- What we built: a simulated benchmark with an exact answer key.
- Main result: the adaptation boundary, predicted in advance, confirmed in 17 of 17 deciding markets for three kinds of player.
- Negative results: smart allocators (H2) and disagreement as an early warning (H3).

## 2. Introduction

- Why judging strategies by profit is misleading.
- Idea: a market where the best decision is known exactly at every step.
- Contributions:
  - the benchmark;
  - the pre-registered protocol;
  - negative results for H2 and H3;
  - the predicted, limit-aware adaptation boundary (H4);
  - the ranked benchmark (O3);
  - open code and a live demo.

## 3. Related work (use the wording in `docs/LITERATURE_H4.md`)

- Merton portfolio choice and the difficulty of estimating drift.
- Portfolio choice under regime switching.
- When adapting pays: Blanchet-Scalliet et al. (JBF 2007; 2006 "validity domains" chapter), Zakamulin and Giner
  (JAM 2024), Bel Hadj Ayed et al. (2016).
- Tu (2010), which partly disagrees: prepare an answer.
- Forecast combination: why the simple average is hard to beat.
- Early warning and change-point detection (BOCPD, CUSUM).
- Existing finance benchmarks, and what is different here: the exact answer key.
- Do not claim to be first to show adapting needs a strong signal. Claim the pre-registered, limit-aware boundary,
  tested on several kinds of player.

## 4. The benchmark

- **Markets:**
  - E0, constant parameters;
  - E1, one scheduled shock;
  - E2a and E2b, hidden regimes;
  - E3, regimes with compensated jumps;
  - E4, stochastic volatility (reversible finite-volume CIR chain).
- **Objective:** log utility, with the Merton fraction as reference (1.25 in E0).
- **Oracles:**
  - full information;
  - information-matched (forward filter under the true model, prices only).
- **Exactness checks:**
  - hmm_true equals the information-matched oracle to about 1e-12;
  - the full-information oracle is never beaten on any path.
- **Scores:**
  - policy error;
  - regret as exact expected log growth (up to ~3,000× less noisy than realised returns);
  - adaptation latency (Kaplan–Meier);
  - AUROC for alarms;
  - paired bootstrap 95% intervals.
- **Protocol:**
  - pre-registration in `DECISIONS.md`;
  - separate seed splits (train, val, dev, test, test2, test3, test4);
  - equal tuning budgets;
  - config hashes and clean-checkout guards.

## 5. Players and allocators

- **Players:** fixed mix, rolling Merton, online HMM, volatility target, trend follower, BOCPD.
- **Allocators:** equal weight (EW), inverse uncertainty (IU), exponential weights (EXP), disagreement gate.
- **Populations:** P1 (original three), P2 (diverse six), P3 (six of the original kinds), which separate
  "more players" from "more different players".

## 6. Results

1. **Weak-signal fact first.** Daily noise is about 40× the daily drift, so learning the drift takes decades
   (about 64 years for a 2.5%-a-year error). This explains what follows.
2. **H1, dispersion and lag after shocks:** mixed. Keep it short.
3. **H2, allocators:** not supported. Plain averaging helps a little where all players are poor; IU, EXP and the gate add nothing.
4. **H3, disagreement as early warning:** not supported.
   - Volatility alarms score AUROC 0.85–1.00 where volatility changes; disagreement scores 0.52–0.55.
   - Every signal is near 0.5 where only the drift changes.
   - Before the warning-sign crash, disagreement scores about 0.50.
5. **More diverse players** (fresh `test2`, run once): H2 and H3 unchanged.
6. **H4, adaptation boundary (main result):**
   - The boundary was computed before the run, with 0–1.5 position limits.
   - 25 markets, 1,000 fresh `test3` games each.
   - H4a: 12/12 and 5/5. H4b: 12/12 and 5/5 for both trend and BOCPD.
   - H4c: 8 of 10. Caveat: without the weak HMM, only 5 of 10.
7. **E3 and E4:**
   - In E3 the online HMM is the best agent (+0.8% a year over the fixed mix).
   - In E4 every adaptive agent loses 1.0–1.3% a year to the fixed mix.
   - Averaging costs in E3 and helps in E4, as H4 predicts.
8. **Ranked benchmark (O3):** no policy leads everywhere; decision quality and outcome disagree.

Figures:
- the H4 map with measured results;
- predicted vs measured gain;
- the cost of averaging across the map;
- the H3 alarm comparison;
- the E3/E4 bar chart.

## 7. Discussion

- One explanation: the signal is weak relative to the noise.
- Practical lessons:
  - adaptive strategies need a strong, lasting signal;
  - averaging cannot fix noisy members.
- The benchmark lets anyone plug in an agent and have every decision marked.

## 8. Limitations and honesty notes

- One asset, Gaussian returns, no trading costs.
- Equal-length regimes in H4; no leverage effect in E4.
- Settings were tuned with the true score.
- Phase 3 test data was reused after corrections, so those numbers are post hoc (D-080).
- H4 was inspired by the H2/H3 failures, though it was tested on fresh data under rules written first.
- The E3/E4 design fixes were made before any scoring (D-089).
- Keep one sentence: "Reinforcement-learning and LLM agents were also explored and are not reported here."
  The public repo and decision log show them, and leaving them unmentioned could read as hiding.

## 9. Reproducibility and demo

- Open code, fixed seeds, saved results in `evals/`.
- Live simulator and dashboard as a demonstration, not a result.

## 10. Conclusion and future work

- Several assets and correlation shocks.
- Trading costs.
- Calibration to real bull and bear markets (start from Maheu, McCurdy and Song).

## To do before 20 December

- [ ] Read the three must-read papers through the library.
- [ ] Hand-check the possible slip in Bel Hadj Ayed et al. (2016), Proposition 5 vs equation (15).
- [ ] Agree the storyline with the professor.
- [ ] Add plotly to `pyproject.toml` so the repo installs cleanly for reviewers.
