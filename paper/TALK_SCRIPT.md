# Talk script: When Does Adapting Pay? (QRD 2027)

**How to use this file**

- The <span style="color:#1d5aa8"><b>blue boxes</b></span> are for **you and Ishan only**. They explain what is going on in that slide in plain words. Don't read them out.
- The **"Say"** part under each box is what you speak. It is written for an audience that does not know this topic, like your professor.
- The time next to each slide title is a rough target. The whole talk is about 20 minutes.
- Best viewed in VS Code's Markdown preview (Ctrl+Shift+V), so the boxes show in colour.

---

## Slide 1 · Title (0:30)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> Just the title. The whole project in one line: we built a fake stock market on the computer where we always know the right answer, and used it to test investing strategies.
</div>

**Say:**

Good morning. I'm Rajavi, and this is Ishan. We worked on this with Dr. Jayganthan at IIT Madras.

Our question is simple: if the market keeps changing, is it worth changing your investments to follow it? Or are you better off just sticking to one plan?

To answer it, we built a computer market where we always know the right decision. So we can check every decision an investor makes.

## Slide 2 · Profit cannot tell skill from luck (1:00)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> The problem we're solving. Stock prices jump around so much every day that the real "trend" is tiny in comparison.
<ul>
<li><b>40×</b>: the daily random jumps are about 40 times bigger than the daily trend.</li>
<li><b>64 years</b>: that's how much data you'd need just to know the trend reasonably well.</li>
<li><b>0.3%</b>: even a quite wrong decision only loses a little, so mistakes are hard to spot.</li>
</ul>
So if someone made money, you can't tell if they were smart or lucky.
</div>

**Say:**

Imagine a fund made 12% last year. Was the manager smart, or just lucky? Surprisingly, you usually can't tell.

Stock prices are very noisy. On a normal day, the random up-and-down movement is about forty times bigger than the actual trend. To measure the trend properly, you would need about sixty-four years of data.

On top of that, even a fairly wrong decision only costs about 0.3% a year. So bad decisions hide easily.

That means profit alone is a bad way to judge an investing strategy.

## Slide 3 · Our idea: a market with an answer key (0:50)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> Our solution. Normally people test strategies on old market data, but nobody knows what the "correct" move was. In our computer market we set all the rules, so we know the correct move every single day. It's like an exam where we have the answer key.
</div>

**Say:**

Normally, people test strategies on past market data. The problem is, nobody knows what the right move actually was on any day.

So we flipped it. We built our own market on the computer. Since we set the rules, we know the correct move every day. Now we can grade every decision, like marking an exam with an answer key, instead of just looking at the final profit.

## Slide 4 · Players see prices only; the scorer sees everything (1:00)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> How the system is wired.
<ul>
<li><b>Market simulator</b>: our computer market. It makes the prices.</li>
<li><b>Players</b>: the investing strategies we test. They only see prices, like a real investor.</li>
<li><b>Allocators</b>: ways of combining several players into one decision (like asking a group and averaging).</li>
<li><b>Oracles</b>: "perfect" reference investors that know more than the players. Used as the answer key.</li>
<li><b>Scoring</b>: compares each player to the answer key.</li>
</ul>
The dashed line = secret info (the hidden truth). Players never get it, so they can't cheat.
</div>

**Say:**

Here is how it works. Our market produces prices. The strategies we test, we call them players, only see those prices, just like a real investor.

We also combine players in different ways, a bit like asking a group of people and taking a vote.

The secret information, like whether the market is really in a good or bad phase, never reaches the players. Only our answer key and our scorer see it. So every decision gets checked fairly.

## Slide 5 · The markets we built (0:50)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> A list of the different market "worlds" we tested in, from easy to hard.
<ul>
<li><b>E0</b>: a calm market that never changes.</li>
<li><b>E1</b>: one sudden event: a crash, or the market getting worse or wilder.</li>
<li><b>E2</b>: the market secretly switches between good times ("bull") and bad times ("bear").</li>
<li><b>E3</b>: same, plus sudden drops.</li>
<li><b>E4</b>: how wild the market is keeps changing.</li>
<li><b>H4 grid</b>: 25 versions used for our main test.</li>
</ul>
The investor can put 0% to 150% of their money in stocks (150% means borrowing a bit).
</div>

**Say:**

We built many market "worlds", from easy to hard.

The easiest one never changes. Then we added sudden events like a crash. Then markets that secretly switch between good times and bad times. And then harder ones with sudden drops, or with wildness that keeps changing.

In all of them, the investor decides each day how much of their money to put in stocks, anywhere from nothing up to one-and-a-half times their money.

## Slide 6 · Two answer keys (1:00)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> We use two "perfect" investors (oracles) as the answer key.
<ul>
<li><b>Oracle 1</b> knows everything, even whether we're in good or bad times. Nobody real can do this.</li>
<li><b>Oracle 2</b> knows the rules of the market but only sees prices. It's the best a real person could possibly do.</li>
</ul>
Comparing them tells us how much a strategy lost because the info was impossible to know, vs. how much it lost because the strategy was bad.<br>
<b>12–3,000×</b>: our way of scoring is far less "noisy" (less luck) than just looking at profit.
</div>

**Say:**

We use two perfect investors as our answer key.

The first one knows everything, even whether the market is in good or bad times. That's impossible in real life, but it shows the best case.

The second one knows how the market works but only sees prices. That's the best any real investor could ever do.

This lets us split a strategy's mistakes into two parts: the part nobody could have avoided, and the part that was the strategy's own fault.

And because we score the decision itself, not the luck, our score is hundreds to thousands of times more reliable than just looking at profit.

## Slide 7 · Who we tested, and our rules (1:00)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> The six strategies, in simple words:
<ul>
<li><b>Fixed mix</b>: always keep the same % in stocks.</li>
<li><b>Rolling Merton</b>: look at the last few months and use a textbook formula.</li>
<li><b>Online HMM</b>: tries to guess if we're in good or bad times.</li>
<li><b>Volatility target</b>: invest less when the market is wild.</li>
<li><b>Trend</b>: follow the recent direction of prices.</li>
<li><b>BOCPD</b>: watches for the moment the market "changes" and restarts.</li>
</ul>
<b>Protocol</b> = we wrote down our predictions and rules <i>before</i> testing, so we couldn't fiddle the results afterwards.
</div>

**Say:**

We tested six kinds of strategy. Some are very simple, like always keeping the same amount in stocks. Some follow the trend. Some try to guess whether we're in good times or bad times, and some watch for the moment the market changes.

We also tried four ways of combining them, like a simple average, or giving more weight to the more confident ones.

And importantly, we wrote down our predictions and rules before running the tests, so we couldn't adjust anything after seeing the results.

## Slide 8 · Even the right model is fooled by noise (1:30)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> One simulated E2b run (2 years, hidden bull/bear switching).
<ul>
<li>Top: price. Grey shading = the hidden bear period.</li>
<li>Bottom: the fraction of wealth in stocks each day (0 to 1.5).</li>
<li>Black = full-information oracle; grey dashed = information-matched oracle; colours = our learning agents.</li>
<li><b>Merton fraction</b> π* = (μ − r)/σ²: the textbook optimal share in stocks for a log-utility investor. With μ = 8%, r = 3%, σ = 20% it is 0.05/0.04 = 1.25.</li>
<li><b>Why ±5:</b> one year of data estimates μ with error σ/√1 = 20%. Divide by σ² = 0.04 and the error in π* is 0.20/0.04 = 5. The estimate can land anywhere from "short a lot" to "lever up a lot", so agents hit the 0 or 1.5 limit.</li>
</ul>
</div>

**Say:**

Before the results, here is one picture that explains most of them.

First, the basic idea of what "the right decision" is. For an investor who wants to maximise long-run growth, which is log utility, the classic answer is Merton's rule: the share of wealth in stocks should be the excess return divided by the variance, (μ − r)/σ². In our base market that is 1.25, so slightly leveraged.

The catch is that you have to know μ, the expected return. *Point at the grey area.* This run has a hidden bear phase. The black line is the oracle that sees the hidden state: it moves to cash exactly when the bear starts and comes back when it ends.

The grey dashed line knows the true model but only sees prices. It uses the exact Bayesian filter, which updates the probability of being in a bear market every day. Even this best possible investor reacts a few days late and gets pulled out by random bad days several times when nothing has changed.

Our learning agents, in colour, also have to estimate the model itself. With one year of data the error in μ is about 20%, and dividing by σ² turns that into an error of about ±5 in the Merton fraction. So their estimate swings wildly and they spend most of the time pinned at 0 or at 1.5.

So the key fact for everything that follows: the information in prices about the current regime is weak, and every adaptive rule pays a cost for estimating from noise.

## Slide 9 · H1 and H2: lag and smart combining (2:00)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b>
<ul>
<li><b>H1 (lag)</b>: we expected rolling-window agents to react later after a shock than the HMM agent, because a window only forgets old data slowly. Measured with <i>adaptation latency</i>: days until the agent's allocation gets back near the new optimum. Tested in 7 E1 shock markets.</li>
<li>Result: no clear difference in 3, rolling better in 2, worse in 2. After a −10% jump the rolling window "remembers" the jump for its full length, so it is slow; after a slow drift change nobody is fast.</li>
<li><b>H2 (allocators)</b>: we expected that weighting agents by their uncertainty (IU) or by past performance (EXP, exponential weights) would beat a plain equal-weight average (EW) and the best single agent.</li>
<li>Strongest test: we put the oracle policy itself into the group. The allocators still gave it only 25–48% of the weight. Equal weight was not beaten; risk (CVaR) was worse in every comparison for the gate.</li>
</ul>
</div>

**Say:**

Now the hypotheses. All four were written down, with their metric and pass rule, before we ran the test data.

H1 is about speed after a shock. The intuition: a rolling-window agent estimates μ from, say, the last year of returns, so after the market changes, it still averages in a lot of old data. A filter like the online HMM should switch faster because it explicitly models a regime change. So we predicted rolling agents would lag.

We measured adaptation latency, the number of days after the shock until the agent's allocation comes back close to the new optimal allocation, across seven shock markets: drift drops, volatility doubling, a single −10% jump, and crashes.

The result was mixed: no significant difference in three markets, rolling faster in two, slower in two. The pattern depends on the shock, not the agent type. After a −10% jump the rolling window keeps that one huge return for its full length, so it is slow. After a slow drift change, nobody is fast, because, as we just saw, a change in μ is nearly invisible in noisy prices.

H2 is about combining agents. Ensemble methods help in machine learning, so we asked: if we weight agents by how uncertain they are, or by recent performance using exponential weights, do we beat a plain average and the best single agent?

To give it the best chance, we put the information-matched oracle, the optimal policy, into the group. A good allocator should find it and put most weight on it. It didn't: the optimal member got only 25 to 48 percent of the weight. The reason is the same weak signal: two years of returns cannot statistically separate good members from bad ones. The smart allocators were no better than equal weights, and the disagreement-based gate was worse.

So: averaging helps only by cancelling independent estimation errors, a variance-reduction effect, not by identifying the better model.

## Slide 10 · H3: is disagreement an early warning? (1:45)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b>
<ul>
<li><b>H3</b>: when agents disagree a lot about the allocation, is a regime change or crash coming? Idea from ensemble uncertainty in ML.</li>
<li><b>AUROC</b>: treat each signal as an alarm and check how well it ranks "change is happening" days above normal days. 1.0 = perfect, 0.5 = random.</li>
<li>Rolling volatility: 0.85–1.00 wherever volatility changes or prices jump. Disagreement: 0.52–0.55.</li>
<li>Pure drift changes (shaded): nothing works, 0.49–0.52.</li>
<li>Also tested <i>incremental</i> value: adding disagreement to a logistic-regression alarm built on volatility never improved it. Before the precursor crashes its AUROC was 0.499 and 0.503.</li>
</ul>
</div>

**Say:**

H3 asks whether disagreement between agents is an early warning signal. The idea comes from machine learning, where disagreement within an ensemble is used as a measure of uncertainty. If our agents suddenly disagree, maybe the market is changing.

To test an alarm fairly we use AUROC. For each day we know from the simulator whether a change is actually happening. AUROC is the probability that the alarm gives a higher reading on a true change day than on a normal day. 1 is a perfect alarm, 0.5 is a coin flip.

We compared disagreement with standard baselines: rolling volatility and a CUSUM test on the mean.

The blue bars, plain rolling volatility, score 0.85 to 1 wherever volatility changes or prices jump. Disagreement, in orange, scores 0.52 to 0.55. And we also checked the stricter version: does disagreement add anything on top of volatility in a logistic-regression alarm? It never did. In the markets with a slow build-up before a crash, its AUROC was 0.499 and 0.503, pure chance.

Why? Agents disagree mainly when volatility moves, so disagreement is just an echo of volatility. And in the shaded rows, where only the drift changes, no signal works at all, around 0.5, which again is the weak-signal problem.

So H3 is not supported.

## Slide 11 · H4: when does adapting pay? (2:30)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> The main contribution. Turn the weak-signal story into a quantitative prediction.
<ul>
<li>Two hidden regimes. <b>d</b> = difference in Sharpe ratio between bull and bear (how different they are). <b>τ</b> = expected regime length in years (how long they last).</li>
<li>Trade-off: a short estimation window is noisy (error variance ~ σ²/L), a long one is stale (mixes old regime). Adapting only pays if the regime-dependent gain beats the estimation cost.</li>
<li>Without position limits the maths gives a clean threshold: flat (rolling) window pays only if <b>d²τ &gt; 13.4</b>; exponentially weighted rule needs <b>d²τ &gt; 4</b>.</li>
<li>With the [0, 1.5] limits, no closed form, so we computed the expected gain of rolling Merton numerically for all 25 (d, τ) markets <i>before</i> testing.</li>
<li>17 "deciding" cells: 12 predicted win, 5 predicted lose. Excluded: cells too close to zero, and cells seen in our pilot run.</li>
</ul>
</div>

**Say:**

So far: adapting mostly didn't help, combining didn't help, disagreement didn't warn. The natural question is whether this is just a failure of our agents, or something predictable. H4 says it is predictable.

The intuition. An adaptive rule estimates the current expected return from a window of recent data. If the window is short, the estimate is noisy: its error variance is roughly σ² divided by the window length. If the window is long, it mixes in data from the previous regime, so it's stale. Adapting pays only when the gain from tracking the regime is bigger than this estimation cost.

Two numbers control that. d, the gap in Sharpe ratio between bull and bear: how different the regimes are, so how much there is to gain. And τ, the expected length of a regime in years: how much data you get before it switches.

Without position limits you can solve this in closed form. The gain over a fixed allocation is positive only when d²τ is above 13.4 for a flat rolling window, and above 4 for an exponentially weighted rule, which uses data more efficiently. So at a Sharpe gap of 1, regimes must last over 13 years for a rolling rule to pay. That shows how demanding adaptation is.

Real investors have limits, and the limits actually help, because they cut off the worst estimation errors. With limits there is no closed formula, so we computed the predicted gain of rolling Merton numerically for 25 markets, five values of d times five of τ, and froze this map before running the test.

Blue cells should reward adapting, red should punish it. We decided in advance to judge only the 17 bold cells: we excluded cells whose prediction was too close to zero to call, and cells we had already looked at in a pilot. That leaves 12 "win" predictions and 5 "lose" predictions.

## Slide 12 · H4 result: right in all 17 markets (2:00)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b>
<ul>
<li>Fresh test split (test3): 1,000 paths per market, 8 years each, run once.</li>
<li><b>Correct</b> = the 95% paired-bootstrap interval of (agent − best fixed allocation) lies entirely on the predicted side of zero. Not just the point estimate.</li>
<li>Always guessing "win" would give 12/17, so both the 12/12 and the 5/5 were required.</li>
<li><b>H4a</b> rolling Merton (what the map was computed for): 12/12, 5/5.</li>
<li><b>H4b</b> out-of-sample agents — trend (EMA crossover) and BOCPD (Bayesian online change-point detection): both 12/12, 5/5. Narrowest call: BOCPD at d=1.5, τ=0.5, lower bound +0.16%/yr.</li>
<li><b>H4c</b>: in the 10 strongest markets, equal-weight average worse than best single agent in 8/10 (registered minimum was 8).</li>
</ul>
</div>

**Say:**

Then we ran the test once, on a fresh set of random seeds never used before: a thousand eight-year paths in each of the 25 markets.

The criterion was strict. We compute the agent's gain over the best fixed allocation, with a 95% paired-bootstrap confidence interval. A market counts as correct only if the whole interval is on the predicted side of zero. And because simply guessing "adapting wins" everywhere would already get 12 of 17, we required both counts: all wins and all losses.

H4a, rolling Merton, the rule our map was computed for: 12 of 12 wins and 5 of 5 losses.

H4b is the real out-of-sample test. A trend follower using moving-average crossovers, and BOCPD, Bayesian online change-point detection. Neither was used to build the map; they work very differently. Both also scored 12 of 12 and 5 of 5. The closest call was BOCPD at d = 1.5, τ = 0.5, where the lower end of the interval was still +0.16% a year.

That suggests the boundary is a property of the market, the signal-to-noise ratio, not of one particular algorithm.

H4c predicted that in the markets where adapting pays most, averaging the agents would cost money compared with the best single agent, because it dilutes the good ones. We registered at least 8 of the 10 strongest markets; we got exactly 8.

## Slide 13 · The size of the gain was predicted too (1:45)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b>
<ul>
<li>x = predicted gain (from the frozen map), y = measured gain on test3. Dashed = perfect match. Inset zooms near zero.</li>
<li>Rolling Merton: correlation <b>0.9994</b>, mean absolute error <b>0.11%/yr</b>, prediction inside the measured CI in <b>24/25</b>.</li>
<li>Trend beats rolling Merton in 21/25: consistent with theory (exponential threshold 4 &lt; flat 13.4).</li>
<li><b>Capture ratio</b> = agent's gain ÷ the information-matched oracle's gain. Rolling 89%, trend 95%, BOCPD 75%, online HMM only 28% (reported only, not in any verdict). The HMM must learn all transition and regime parameters, which needs a much stronger signal.</li>
</ul>
</div>

**Say:**

We also checked magnitude, not just sign. Each dot is one market: on the x axis, the gain we predicted before the run; on the y axis, what we measured. The dashed line is a perfect prediction.

For rolling Merton the correlation is 0.9994 and the average miss is 0.11% a year. The prediction falls inside the measured confidence interval in 24 of 25 markets.

Two more things fit the theory. The trend follower, which weights data exponentially, beats rolling Merton in 21 of 25 markets, as the lower threshold of 4 versus 13.4 suggests.

And we can measure what share of the achievable gain each agent captures, compared with the information-matched oracle, the best possible price-only investor. Rolling Merton captures 89%, trend 95%, BOCPD 75%. The online HMM, the grey dots, captures only 28%. It has the most flexible model, but it must estimate the regime means, volatilities and switching rates all from prices. More parameters need more signal, which this market doesn't have.

## Slide 14 · When averaging helps (1:30)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> Links H2 back to H4.
<ul>
<li>x = oracle's gain over fixed allocation (how much adapting can gain at all). y = equal-weight average minus best single agent.</li>
<li>Left (little to gain, the 5 "lose" markets): average beats best single by 0.08–0.20%/yr. Variance reduction: independent estimation errors partly cancel.</li>
<li>Right (lots to gain): average costs up to 2%/yr, mostly from mixing in the weak HMM. Without the HMM (orange) the cost is smaller but still exceeds the margin in 5 of 10 strong markets.</li>
<li>Explains H2: E2 markets sat on the left, so there was nothing for a smart allocator to find.</li>
</ul>
</div>

**Say:**

This chart connects the H2 result back to the boundary.

The x axis is how much adapting can gain at all, measured by the information-matched oracle. The y axis is the equal-weight average minus the best single agent.

On the left, where there is little to gain, the average beats every single agent, by 0.08 to 0.2% a year. That is pure variance reduction: each agent's estimation error is partly independent, so averaging cancels some of it.

On the right, where adapting pays a lot, averaging costs up to 2% a year. The good agents get diluted, mostly by the weak HMM. Even without the HMM, the cost exceeds our margin in half the strong markets.

So the rule is: averaging fixes noise, it does not find signal. And this explains H2: our earlier regime markets sat on the left side of this chart, so there simply was no signal for a clever allocator to discover.

## Slide 15 · Two harder markets and the ranked benchmark (1:45)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b>
<ul>
<li><b>E3</b>: E2b regimes + jumps (1/yr in bull, 6/yr in bear). Jumps make the bear regime easier to see. Oracle gain 2.9%/yr. Online HMM +0.8%/yr (28% capture), BOCPD +0.2%, rolling Merton −0.7%, trend −0.6% vs best fixed mix.</li>
<li><b>E4</b>: stochastic volatility (CIR, 7–33%). Even the information-matched oracle gains only 0.5%/yr; every adaptive agent loses 1.0–1.3%/yr because drift-estimation noise costs more than that.</li>
<li>Value of information: prices alone give 78% (E3) and 75% (E4) of the full-information gain.</li>
<li>Ranked benchmark: all price-only policies grouped into statistical tiers per market. No policy is top tier everywhere; the gated allocator is tier 1 in 7 of 11 markets.</li>
</ul>
</div>

**Say:**

Finally, we checked the story in two harder markets that are closer to real data.

E3 adds jumps to the regime model: about one jump a year in bull markets and six in bear markets. Jumps make the bear regime easier to detect. Here the oracle can gain 2.9% a year over a fixed mix, and the model-based online HMM is the best agent at +0.8% a year, BOCPD +0.2%, while rolling Merton and trend lose 0.6 to 0.7%. The rules that model the regimes benefit from the extra signal.

E4 has stochastic volatility: volatility drifts between about 7% and 33%. Even the oracle with the true model gains only 0.5% a year, and every adaptive agent loses 1 to 1.3%, because the cost of estimating the drift is larger than the available gain. Exactly what the boundary predicts.

Prices alone deliver 78% and 75% of what full information would give in these two markets, so most of the value is in principle reachable, but only by an investor who knows the model.

We also release a ranked benchmark: every price-only policy is grouped into statistically tied tiers in each market. No single policy is in the top tier everywhere, which is the point of having a benchmark.

## Slide 16 · Takeaways (1:15)

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
<b>What's happening:</b> Three lessons plus honest limits.
<ul>
<li>Adapting needs a large, lasting signal (d²τ large).</li>
<li>Position limits move the boundary in favour of adapting.</li>
<li>Averaging = variance reduction, not information.</li>
<li>Limits: one risky asset, no transaction costs, hyper-parameters tuned with the true score (helps all agents, so real-world adaptation would look even worse).</li>
</ul>
</div>

**Say:**

To summarise.

One: adapting to regimes pays only when the signal is large and lasting, which we can state precisely as d²τ above a threshold. At a Sharpe gap of one, regimes must last several years.

Two: position limits move that boundary. They cut off the worst estimation errors, so with realistic limits adapting starts paying earlier than the unconstrained theory says.

Three: averaging reduces variance but doesn't find information. It helps where there's little to gain and hurts where there's a lot.

And the method: a benchmark with an exact answer key lets you pre-register a quantitative prediction and test it cleanly, which is very hard with historical data.

Limitations: one risky asset, no transaction costs, and we tuned agents using the true score, which favours every agent equally, so real investors would do worse. Next we want multiple assets, trading costs, and markets calibrated to real bull and bear periods.

The code, data and a live dashboard are public. Thank you, and we're happy to take questions.

---

## If someone asks a question

<div style="background:#eaf2fc;border-left:4px solid #1d5aa8;padding:10px 14px;margin:8px 0;color:#0b2e55">
Simple answers you can give:
<ul>
<li><b>"Why not use real market data?"</b> Real data has no answer key. You never know what the right move was. Our fake market lets us measure exactly. Real data is our next step.</li>
<li><b>"Isn't your main test just checking your own formula?"</b> Partly, for the first strategy. That's why we also tested two strategies the formula was never built for, and they matched too.</li>
<li><b>"You tuned using information real investors don't have. Isn't that unfair?"</b> It helps every strategy equally. Real investors would do worse, which only makes our "adapting loses" result stronger.</li>
<li><b>"Why that scoring method (log utility)?"</b> It's the standard way to measure long-term growth of money, and it lets us calculate the perfect answer exactly.</li>
<li><b>"Other studies say market phases matter a lot."</b> Those use many stocks and markets where wildness also changes. Our E3 result agrees that gains can be bigger there.</li>
<li><b>"Where does 13.4 come from?"</b> It's the break-even point from the maths when there are no limits on investing. With limits, we calculate the map directly instead.</li>
</ul>
</div>
