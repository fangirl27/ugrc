# H4 (D-087): when does adapting pay? The registered test3 run

Results: `evals/boundary_final` (1000 `test3` paths per market, 25 markets). Code commit `7b753d4`, clean checkout, run once
on 2026-12-05. The settings are those chosen on `train` (`configs/boundary_selection.yaml`), identical to the practice run's.
The verdicts below were written by `scripts/run_boundary.py`, then recounted independently from `gains.parquet`, with the same answers.
The tables in sections 3 to 6 were generated from the saved parquet files by a short script, not typed by hand.

The rules, the prediction table and the 17 deciding markets were fixed in D-087 before any setting was chosen. The idea for this
experiment came after the H2 and H3 results were known (D-087 section 1); `test3` had never been used before.

## 1. Verdicts

| Claim | Rule (D-087 section 6) | Result | Verdict |
|---|---|---|---|
| H4a: the boundary lies where calculated (rolling Merton) | correct in >= 11 of 12 "win" and 5 of 5 "lose" markets | 12 of 12, 5 of 5 | **supported** |
| H4b: the boundary carries over to other agents (trend, BOCPD) | each correct in >= 10 of 12 "win" and >= 4 of 5 "lose" markets | trend 12 and 5, BOCPD 12 and 5 | **supported** |
| H4c: averaging is worse than the best single agent where adapting pays most | EW worse by >= 0.002 a year, interval below 0, in >= 8 of 10 strong markets | 8 of 10 | **supported** (at the minimum) |

A market is correct for an agent if the 95% paired-bootstrap interval (2000 replicates) of its gain over the fixed allocation lies
wholly on the predicted side of 0. H4a and H4b are the main claims; H4c is secondary. There is no combined verdict.

## 2. What the result says, and how far it goes

- **The calculated boundary held.** Rolling Merton's measured gain is within 0.0011 a year of the prediction on average over all 25
  markets (correlation 0.9994), and the prediction lies inside the measured 95% interval in 24 of 25.
- **Agents the calculation was not made for followed it too.** Trend and BOCPD were on the predicted side in all 17 deciding
  markets. The narrowest call was BOCPD at d = 1.5, tau = 0.5 (lower bound +0.0016 a year).
- **Smoother rules win earlier.** Trend beats rolling Merton in 21 of 25 markets and is already clearly ahead of the fixed allocation in
  both "too close" markets, where rolling Merton is not. That fits the literature review: for exponentially weighted rules the
  unconstrained threshold is d^2 tau > 4 rather than 13.4 (`docs/LITERATURE_H4.md`, section 4). This is a reading after the fact.
- **H4c passed with no margin, and mostly because of the HMM.** EW averages the four adaptive agents, as registered, and the online HMM
  is much weaker than the other three. The average of the other three (`EW_no_hmm`, reported but not registered) is worse than the best
  single agent by at least 0.002 with its interval below 0 in only 5 of the 10 strong markets. In all four markets with tau = 4 it is
  not worse, and in three of them (d = 1, 1.5, 2) it is better. So the supported claim is "averaging in a weak member costs you where
  the signal is strong"; that averaging *good* agents costs you is shown only where regimes last two years or less. The paper must say this.
- **Scope.** One simulated asset, two regimes with equal volatility and equal expected length, normal returns, no trading costs,
  allocation limits [0, 1.5], average Sharpe ratio 0.25. Settings were chosen with the true drift (a score no real investor has),
  which helps every agent equally. H4a is close to a check of the calculation, since rolling Merton is the rule it describes.
- **Link to H2 and H3.** In the markets where adapting loses, the gains at stake are a fraction of a percent a year even for the
  information-matched oracle. This makes a weak signal a likely reason for the H2 and H3 failures; it does not prove it (D-087 section 10).

## 3. Reported, never used for a verdict

- **Online HMM:** correct in 9 of 12 "win" and 5 of 5 "lose" markets. It needs a much stronger signal than the others, as in the trial:
  it also has to learn the whole model. Where the information-matched oracle gains more than 0.02 a year, the HMM captures a median of
  28% of that gain, against 89% for rolling Merton, 95% for trend and 75% for BOCPD.
- **Where adapting loses,** EW is *better* than the best single agent in all 5 "lose" markets (by 0.0008 to 0.0020 a year, every
  interval above 0), and so is EW without the HMM in 4 of them. Averaging helps a little exactly where adapting does not pay.
- **Disagreement as a warning signal:** adding disagreement to the five-signal baseline (D-081) has a 95% interval above 0 in 2 of 25
  markets (d = 2, tau = 2: +0.012; d = 3, tau = 2: +0.015, a market seen in the trial). Every other interval includes 0. No minimum
  effect was registered for this, so it is exploratory and weak.
- **e2a_regime and e2b_regime** are not placed on the map yet: their regimes have unequal lengths and e2b also changes volatility, so
  the calculation must be extended first (D-087 section 6).

## 4. Gain over the best fixed allocation, per year

Point estimate and 95% interval. "win, strong" = predicted gain >= 0.01, used for H4c. Markets marked "seen in trial" or "too close"
were run but never used for a verdict.

| d | tau | role | predicted | rolling Merton | trend | BOCPD | online HMM |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.25 | lose | -0.0127 | -0.0123 [-0.0129, -0.0117] | -0.0092 [-0.0096, -0.0087] | -0.0106 [-0.0114, -0.0100] | -0.0122 [-0.0129, -0.0115] |
| 0.5 | 0.5 | seen in trial | -0.0121 | -0.0123 [-0.0129, -0.0117] | -0.0081 [-0.0086, -0.0075] | -0.0109 [-0.0115, -0.0102] | -0.0119 [-0.0127, -0.0111] |
| 0.5 | 1 | lose | -0.0109 | -0.0101 [-0.0110, -0.0092] | -0.0068 [-0.0074, -0.0062] | -0.0089 [-0.0099, -0.0079] | -0.0109 [-0.0119, -0.0100] |
| 0.5 | 2 | lose | -0.0090 | -0.0093 [-0.0103, -0.0083] | -0.0066 [-0.0074, -0.0059] | -0.0075 [-0.0087, -0.0065] | -0.0097 [-0.0109, -0.0087] |
| 0.5 | 4 | lose | -0.0070 | -0.0061 [-0.0072, -0.0049] | -0.0046 [-0.0055, -0.0037] | -0.0043 [-0.0057, -0.0031] | -0.0073 [-0.0087, -0.0060] |
| 1 | 0.25 | lose | -0.0089 | -0.0085 [-0.0094, -0.0077] | -0.0052 [-0.0059, -0.0044] | -0.0079 [-0.0088, -0.0070] | -0.0112 [-0.0122, -0.0103] |
| 1 | 0.5 | seen in trial | -0.0059 | -0.0059 [-0.0069, -0.0048] | -0.0017 [-0.0026, -0.0008] | -0.0060 [-0.0073, -0.0048] | -0.0099 [-0.0112, -0.0087] |
| 1 | 1 | too close | -0.0018 | -0.0006 [-0.0020, +0.0007] | +0.0033 [+0.0021, +0.0045] | -0.0004 [-0.0020, +0.0012] | -0.0069 [-0.0085, -0.0053] |
| 1 | 2 | seen in trial | +0.0037 | +0.0028 [+0.0010, +0.0046] | +0.0058 [+0.0044, +0.0072] | +0.0032 [+0.0013, +0.0051] | -0.0028 [-0.0048, -0.0010] |
| 1 | 4 | win, strong | +0.0105 | +0.0117 [+0.0095, +0.0140] | +0.0115 [+0.0098, +0.0133] | +0.0128 [+0.0104, +0.0153] | +0.0050 [+0.0024, +0.0074] |
| 1.5 | 0.25 | too close | -0.0011 | -0.0007 [-0.0020, +0.0005] | +0.0032 [+0.0021, +0.0043] | -0.0028 [-0.0042, -0.0015] | -0.0095 [-0.0108, -0.0083] |
| 1.5 | 0.5 | win | +0.0055 | +0.0054 [+0.0039, +0.0069] | +0.0099 [+0.0085, +0.0112] | +0.0033 [+0.0016, +0.0049] | -0.0065 [-0.0083, -0.0049] |
| 1.5 | 1 | seen in trial | +0.0137 | +0.0155 [+0.0135, +0.0175] | +0.0192 [+0.0175, +0.0210] | +0.0126 [+0.0102, +0.0150] | -0.0008 [-0.0031, +0.0015] |
| 1.5 | 2 | win, strong | +0.0241 | +0.0225 [+0.0200, +0.0250] | +0.0255 [+0.0234, +0.0276] | +0.0205 [+0.0176, +0.0234] | +0.0070 [+0.0041, +0.0099] |
| 1.5 | 4 | win, strong | +0.0360 | +0.0372 [+0.0340, +0.0405] | +0.0361 [+0.0335, +0.0388] | +0.0366 [+0.0331, +0.0402] | +0.0217 [+0.0180, +0.0254] |
| 2 | 0.25 | win | +0.0095 | +0.0089 [+0.0074, +0.0103] | +0.0146 [+0.0132, +0.0161] | +0.0043 [+0.0024, +0.0060] | -0.0071 [-0.0087, -0.0054] |
| 2 | 0.5 | seen in trial | +0.0209 | +0.0208 [+0.0188, +0.0228] | +0.0241 [+0.0223, +0.0259] | +0.0143 [+0.0121, +0.0165] | -0.0019 [-0.0041, +0.0003] |
| 2 | 1 | win, strong | +0.0342 | +0.0366 [+0.0340, +0.0392] | +0.0401 [+0.0377, +0.0425] | +0.0297 [+0.0265, +0.0329] | +0.0069 [+0.0039, +0.0101] |
| 2 | 2 | win, strong | +0.0497 | +0.0478 [+0.0444, +0.0512] | +0.0509 [+0.0480, +0.0537] | +0.0402 [+0.0365, +0.0440] | +0.0183 [+0.0144, +0.0223] |
| 2 | 4 | win, strong | +0.0670 | +0.0681 [+0.0639, +0.0726] | +0.0669 [+0.0633, +0.0706] | +0.0658 [+0.0612, +0.0706] | +0.0405 [+0.0354, +0.0455] |
| 3 | 0.25 | win, strong | +0.0392 | +0.0384 [+0.0363, +0.0405] | +0.0456 [+0.0434, +0.0478] | +0.0238 [+0.0210, +0.0264] | +0.0010 [-0.0015, +0.0035] |
| 3 | 0.5 | win, strong | +0.0623 | +0.0637 [+0.0618, +0.0659] | +0.0676 [+0.0658, +0.0694] | +0.0432 [+0.0409, +0.0456] | +0.0130 [+0.0104, +0.0158] |
| 3 | 1 | win, strong | +0.0858 | +0.0918 [+0.0863, +0.0973] | +0.0956 [+0.0905, +0.1008] | +0.0751 [+0.0689, +0.0816] | +0.0289 [+0.0231, +0.0352] |
| 3 | 2 | seen in trial | +0.1102 | +0.1102 [+0.1073, +0.1130] | +0.1146 [+0.1120, +0.1173] | +0.0980 [+0.0944, +0.1017] | +0.0464 [+0.0416, +0.0511] |
| 3 | 4 | win, strong | +0.1375 | +0.1400 [+0.1312, +0.1490] | +0.1397 [+0.1314, +0.1481] | +0.1311 [+0.1217, +0.1404] | +0.0812 [+0.0711, +0.0913] |

## 5. Averaging against the best single agent, per year

EW = equal-weighted average of rolling Merton, trend, BOCPD and the online HMM (registered). EW without HMM is reported only.
Negative = the average is worse. The best single agent is the one with the best `train` score in that market. The last column is
the gain of the information-matched oracle over the fixed allocation: how much adapting can gain at all from prices.


| d | tau | role | best single (train) | EW minus best single | EW without HMM minus best single | oracle gain |
|---|---|---|---|---|---|---|
| 0.5 | 0.25 | lose | trend | +0.0013 [+0.0009, +0.0016] | +0.0008 [+0.0006, +0.0011] | +0.0001 |
| 0.5 | 0.5 | seen in trial | trend | +0.0011 [+0.0008, +0.0013] | -0.0001 [-0.0004, +0.0001] | +0.0003 |
| 0.5 | 1 | lose | trend | +0.0008 [+0.0004, +0.0012] | +0.0005 [+0.0002, +0.0009] | +0.0005 |
| 0.5 | 2 | lose | trend | +0.0014 [+0.0009, +0.0018] | +0.0009 [+0.0005, +0.0012] | +0.0008 |
| 0.5 | 4 | lose | trend | +0.0020 [+0.0015, +0.0025] | +0.0016 [+0.0012, +0.0020] | +0.0019 |
| 1 | 0.25 | lose | trend | +0.0008 [+0.0005, +0.0011] | -0.0002 [-0.0004, -0.0000] | +0.0016 |
| 1 | 0.5 | seen in trial | trend | -0.0004 [-0.0009, -0.0000] | -0.0010 [-0.0013, -0.0007] | +0.0032 |
| 1 | 1 | too close | trend | -0.0011 [-0.0016, -0.0006] | -0.0007 [-0.0011, -0.0003] | +0.0058 |
| 1 | 2 | seen in trial | trend | -0.0006 [-0.0012, +0.0001] | -0.0002 [-0.0007, +0.0003] | +0.0083 |
| 1 | 4 | win, strong | trend | +0.0015 [+0.0007, +0.0025] | +0.0024 [+0.0017, +0.0031] | +0.0156 |
| 1.5 | 0.25 | too close | trend | -0.0019 [-0.0023, -0.0015] | -0.0015 [-0.0018, -0.0012] | +0.0067 |
| 1.5 | 0.5 | win | trend | -0.0032 [-0.0038, -0.0026] | -0.0018 [-0.0022, -0.0014] | +0.0119 |
| 1.5 | 1 | seen in trial | trend | -0.0042 [-0.0049, -0.0036] | -0.0019 [-0.0024, -0.0014] | +0.0200 |
| 1.5 | 2 | win, strong | trend | -0.0037 [-0.0046, -0.0028] | -0.0012 [-0.0018, -0.0006] | +0.0269 |
| 1.5 | 4 | win, strong | rolling_merton | -0.0017 [-0.0026, -0.0008] | +0.0009 [+0.0003, +0.0014] | +0.0416 |
| 2 | 0.25 | win | trend | -0.0053 [-0.0059, -0.0047] | -0.0031 [-0.0035, -0.0026] | +0.0165 |
| 2 | 0.5 | seen in trial | trend | -0.0059 [-0.0066, -0.0053] | -0.0023 [-0.0028, -0.0019] | +0.0266 |
| 2 | 1 | win, strong | trend | -0.0085 [-0.0094, -0.0076] | -0.0032 [-0.0038, -0.0025] | +0.0414 |
| 2 | 2 | win, strong | trend | -0.0087 [-0.0097, -0.0076] | -0.0033 [-0.0040, -0.0026] | +0.0533 |
| 2 | 4 | win, strong | trend | -0.0041 [-0.0056, -0.0027] | +0.0013 [+0.0004, +0.0023] | +0.0740 |
| 3 | 0.25 | win, strong | trend | -0.0143 [-0.0152, -0.0135] | -0.0074 [-0.0080, -0.0068] | +0.0480 |
| 3 | 0.5 | win, strong | trend | -0.0171 [-0.0180, -0.0162] | -0.0078 [-0.0083, -0.0072] | +0.0709 |
| 3 | 1 | win, strong | trend | -0.0195 [-0.0207, -0.0182] | -0.0067 [-0.0075, -0.0059] | +0.0998 |
| 3 | 2 | seen in trial | trend | -0.0194 [-0.0208, -0.0180] | -0.0058 [-0.0067, -0.0050] | +0.1210 |

## 6. Disagreement as a warning signal (exploratory)

Detection AUROC of the five-signal logistic baseline (D-081) and with the disagreement of the four adaptive agents added.


| d | tau | AUROC base | AUROC base + D | gain [95%] |
|---|---|---|---|---|
| 0.5 | 0.25 | 0.482 | 0.481 | -0.001 [-0.012, +0.010] |
| 0.5 | 0.5 | 0.492 | 0.492 | +0.000 [-0.003, +0.003] |
| 0.5 | 1 | 0.518 | 0.519 | +0.001 [-0.014, +0.017] |
| 0.5 | 2 | 0.511 | 0.508 | -0.003 [-0.010, +0.004] |
| 0.5 | 4 | 0.518 | 0.518 | +0.000 [-0.000, +0.000] |
| 1 | 0.25 | 0.495 | 0.502 | +0.008 [-0.008, +0.022] |
| 1 | 0.5 | 0.509 | 0.507 | -0.002 [-0.010, +0.008] |
| 1 | 1 | 0.529 | 0.531 | +0.002 [-0.006, +0.010] |
| 1 | 2 | 0.520 | 0.520 | +0.000 [-0.001, +0.001] |
| 1 | 4 | 0.529 | 0.529 | +0.000 [-0.002, +0.002] |
| 1.5 | 0.25 | 0.504 | 0.511 | +0.007 [-0.008, +0.022] |
| 1.5 | 0.5 | 0.520 | 0.519 | -0.002 [-0.008, +0.005] |
| 1.5 | 1 | 0.541 | 0.542 | +0.001 [-0.006, +0.008] |
| 1.5 | 2 | 0.532 | 0.537 | +0.004 [-0.005, +0.013] |
| 1.5 | 4 | 0.544 | 0.545 | +0.000 [-0.002, +0.002] |
| 2 | 0.25 | 0.518 | 0.520 | +0.002 [-0.009, +0.013] |
| 2 | 0.5 | 0.537 | 0.535 | -0.001 [-0.007, +0.004] |
| 2 | 1 | 0.552 | 0.555 | +0.003 [-0.005, +0.011] |
| 2 | 2 | 0.544 | 0.557 | +0.012 [+0.000, +0.024] |
| 2 | 4 | 0.559 | 0.560 | +0.001 [-0.002, +0.004] |
| 3 | 0.25 | 0.543 | 0.542 | -0.001 [-0.007, +0.005] |
| 3 | 0.5 | 0.561 | 0.565 | +0.005 [-0.000, +0.010] |
| 3 | 1 | 0.577 | 0.585 | +0.007 [-0.001, +0.017] |
| 3 | 2 | 0.576 | 0.591 | +0.015 [+0.005, +0.025] |

## 7. Settings chosen on train

Trend chose its longest window (504) in 13 markets and BOCPD its longest segment (1008) in 2, so longer values might have scored better.
Rolling Merton chose the window the calculation predicts in 23 of 25 markets.

selected settings:
| d | tau | fixed | rolling | trend | BOCPD |
|---|---|---|---|---|---|
| 0.5 | 0.25 | 1.25 | 504 | 504 | 1008 |
| 0.5 | 0.5 | 1.25 | 126 | 504 | 42 |
| 0.5 | 1 | 1.25 | 504 | 504 | 1008 |
| 0.5 | 2 | 1.25 | 504 | 504 | 504 |
| 0.5 | 4 | 1.25 | 504 | 504 | 504 |
| 1 | 0.25 | 1.25 | 63 | 126 | 63 |
| 1 | 0.5 | 1.25 | 63 | 252 | 63 |
| 1 | 1 | 1.25 | 126 | 504 | 252 |
| 1 | 2 | 1.25 | 378 | 504 | 252 |
| 1 | 4 | 1.25 | 504 | 504 | 504 |
| 1.5 | 0.25 | 1.25 | 63 | 126 | 63 |
| 1.5 | 0.5 | 1.25 | 63 | 252 | 126 |
| 1.5 | 1 | 1.25 | 126 | 378 | 126 |
| 1.5 | 2 | 1.25 | 252 | 504 | 252 |
| 1.5 | 4 | 1.25 | 378 | 504 | 252 |
| 2 | 0.25 | 1.25 | 21 | 126 | 63 |
| 2 | 0.5 | 1.25 | 63 | 126 | 126 |
| 2 | 1 | 1.25 | 126 | 378 | 126 |
| 2 | 2 | 1.25 | 252 | 504 | 126 |
| 2 | 4 | 1.25 | 378 | 504 | 252 |
| 3 | 0.25 | 1.25 | 21 | 126 | 63 |
| 3 | 0.5 | 1.0 | 63 | 126 | 63 |
| 3 | 1 | 1.5 | 126 | 252 | 126 |
| 3 | 2 | 1.0 | 126 | 378 | 126 |
| 3 | 4 | 1.5 | 252 | 504 | 252 |
