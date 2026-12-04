# Literature review for H4: when does adapting pay?

Written 2026-12-05, before the final run, as D-087 section 9 requires. It changes how the contribution is described.
It does **not** change any prediction, market, agent or pass rule.

**How far to trust this.** About 15 web searches. Each entry says how it was read:
**[text]** = the main parts of the paper, **[abstract]** = abstract or catalogue page only, **[search]** = only what a search
result said about it. Read every [abstract] and [search] paper yourselves before citing it.

## 1. Verdict

**The basic idea is not new. The experiment, as a whole, was not found in print.**

| Part of H4 | Already known? |
|---|---|
| Adapting pays only if the signal is strong and lasting enough | **Yes**, including formulas when positions are unlimited |
| Limits on positions reduce the damage from estimation error | **Yes**, also with log utility and hidden regimes |
| Short windows are noisy, long ones out of date | **Yes**, a standard topic in forecasting |
| Averaging can lose to the best single model | **Yes** in forecasting. Less studied for trading agents |
| A boundary against the *best fixed allocation*, *with limits*, calculated and registered before the experiment | Not found |
| The same boundary tested on agents of other kinds (H4b) | Not found |
| The loss from averaging, measured across a map of signal strength (H4c) | Not found |

"Not found" is weaker than "new". The two papers in section 2 marked **must read** could change this table.

## 2. The closest work

**Bel Hadj Ayed, Loeper and Abergel (2016), "Robustness of mathematical models and technical analysis strategies"**,
[arXiv:1605.00173](https://arxiv.org/abs/1605.00173). **[text]** The closest paper we could read.

- Log utility, hidden trend that drifts back to its mean (not two regimes), positions without limits.
- Gives the long-run growth of a trend rule with the wrong settings, and the condition for that growth to be positive, in
  terms of signal-to-noise ratio and how fast the trend fades. This is our section 4 idea without limits.
- Compares it with a moving-average rule, which they find more robust to wrong settings.
- Not in it: position limits, a comparison with the best fixed allocation, two regimes, change-point or HMM agents, averaging.
- **Possible slip in the paper.** Proposition 5 prints the condition SNR/lambda > 2m/(2 - m). Their own equation (15) gives
  SNR/lambda > m/(2(2 - m)), so 1/2 and not 2 when m = 1. Cite equation (15), and have someone check this by hand.

**Bel Hadj Ayed, Loeper, El Aoud and Abergel, "Performance analysis of the optimal strategy under partial information"**,
[arXiv:1510.03596](https://arxiv.org/abs/1510.03596) (journal version 2017). **[text]**
Growth of the *best* rule when the trend is hidden, and how much is lost compared with seeing it. This is our comparison
of the full-information and information-matched oracles, for their model. No limits, no wrong settings, no fixed-allocation benchmark.

**Blanchet-Scalliet, Diop, Gibson, Talay and Tanré. MUST READ, two papers:**
"Technical analysis compared to mathematical models based methods under parameters mis-specification", *Journal of Banking and
Finance* 31(5), 2007, 1351–1373 ([record](https://econpapers.repec.org/RePEc:eee:jbfina:v:31:y:2007:i:5:p:1351-1373)), and "Technical
analysis techniques versus mathematical models: boundaries of their validity domains", 2006
([record](https://ideas.repec.org/h/spr/sprchp/978-3-540-31186-7_2.html)). **[abstract]**
The drift changes at one unknown time. Trading rules based on change detection are compared with a moving average when the
settings are wrong. The second title says "boundaries", so check exactly what they map and against what.

**Zakamulin and Giner. MUST READ:** "Optimal trend-following rules in two-state regime-switching models", *Journal of Asset
Management* 25(4), 2024, 327–348 ([record](https://ideas.repec.org/a/pal/assmgt/v25y2024i4d10.1057_s41260-024-00357-0.html)). **[abstract]**
The same kind of market as ours. They show the exponential moving average is the best trend rule when regimes follow a
Markov chain. Check whether they give a condition for beating buy-and-hold or a fixed allocation.

**Sass (2007), "Utility maximization with convex constraints and partial information"**, *Acta Applicandae Mathematicae*
([link](https://link.springer.com/article/10.1007/s10440-007-9124-z)). **[search]**
Hidden Markov drift with limits such as no short-selling. Reports that limits can clearly improve otherwise risky strategies. So
"limits help" is known, and we can only claim *how far they move the boundary* in our markets.

## 3. Wider background

| Topic | Work | How it relates |
|---|---|---|
| Estimation error beats optimisation | DeMiguel, Garlappi and Uppal (2009), [*Review of Financial Studies* 22(5)](https://ideas.repec.org/a/oup/rfinst/v22y2009i5p1915-1953.html) **[search]** | Computes how long a window must be before optimising beats equal weights. The same question as ours in a market that does not change |
| Limits act like shrinkage | Jagannathan and Ma (2003), [NBER w8922](https://www.nber.org/papers/w8922) **[search]** | Known for many assets and their covariances |
| Windows when the world changes | Pesaran and Timmermann (2007), [*Journal of Econometrics* 137(1)](https://econpapers.repec.org/RePEc:eee:econom:v:137:y:2007:i:1:p:134-161) **[search]** | The noise against staleness trade-off; also averages forecasts from several windows |
| Regimes matter for investors | Tu (2010), [*Management Science* 56(7)](https://pubsonline.informs.org/doi/10.1287/mnsc.1100.1181) **[search]** | **Partly disagrees with us:** ignoring regimes costs over 2% a year even with parameter uncertainty. Explain the difference (model, several assets, changing volatility) |
| Regime models forecast poorly | Bessec and Othman (2005), [record](https://econpapers.repec.org/RePEc:bpj:sndecm:v:9:y:2005:i:2:n:6) **[search]** | Simulation study that blames misjudging the regime. Supports our HMM finding |
| Regime-based investing that worked | Nystrup, Madsen and Lindström (2018), *Journal of Portfolio Management* 44(2) **[search]** | A positive result on real data, to set against ours |
| Averaging forecasts | [Solving the Forecast Combination Puzzle](https://arxiv.org/abs/2308.05263); Elliott and Liao, as quoted in a search result **[search]** | Why simple averages are hard to beat, and why dropping weak members helps |
| Combining portfolio rules | [Tu and Zhou (2011)](https://guofuzhou.github.io/TZ_JFE_10.pdf) **[search]** | Combining helps when estimation error is large. Fits H4c, which says averaging stops helping when the signal is strong |
| Averaging trading agents | [FinRL contest study](https://arxiv.org/abs/2501.10709) **[search]** | Their ensembles beat some members but not always the best one |
| Known truth in simulated markets | [Deep RL for trading with partial information](https://arxiv.org/abs/2511.00190) **[search]** | Also uses an oracle that sees the hidden regime |

**Disagreement between agents as a warning signal:** one search found nothing on this in finance. That is too little to
say nobody has studied it.

## 4. What we learned about our own calculation

The threshold d^2 * tau > 13.4 in D-087 section 4 is for a **flat rolling window without limits**, not for adapting in
general. For an exponential average, the same calculation gives:

    gain = v k / (2 (k + lambda)) - k / 4        v = d^2 / 4,  lambda = 2 / tau,  k = speed of the average

This is positive for some k exactly when d^2 * tau > **4**. It agrees with equation (15) of Bel Hadj Ayed et al.

So the boundary depends on the rule, even without limits, and smoother weights move it in favour of adapting. This
gives H4b a sharper reading: if trend starts to win earlier than rolling Merton, that is expected.
In the paper, write "13.4 for a flat window" and never "adapting pays above 13.4". The registered table was made for the
flat window with limits and is unaffected.

## 5. How to describe the contribution

Suggested wording:

> It is known that trend-following and regime-based strategies need a strong, lasting signal to overcome estimation error. We
> measure where that boundary lies for a long-only investor with a leverage limit, against the best fixed allocation and a
> known optimum. We fix the predicted boundary before the experiment, and test whether it carries over to agents it was
> not calculated for and what it implies for averaging agents.

**Do not claim:** to be the first to show adapting needs a strong signal, the first threshold of this kind, or the first to show that limits
help.

**Can be claimed if the must-read papers do not contradict it:** a registered prediction tested on several kinds of agent, and the
cost of averaging across the map. The earlier H2 and H3 results are the motivation.

## 6. Still to do

1. Get the three must-read papers through the IIT Madras library and answer: which benchmark, which limits, what is mapped?
2. Check the possible slip in section 2 by hand.
3. Find published estimates of bull and bear markets (mean, volatility, length) to place real markets on the map. Maheu, McCurdy
   and Song ([working paper](https://www.economics.utoronto.ca/public/workingPapers/tecipa-402.pdf)) is a starting point. One search gave
   no usable numbers.
4. Follow the references of the closest papers, and the papers that cite them. This review has not done that.
