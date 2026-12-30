# When Does Adapting Pay?

Code, data and results for the paper *When Does Adapting Pay? An Adaptation Boundary for Portfolio Strategies, Tested on a
Ground-Truth Benchmark* (QRD 2027). Rajavi Gujarathi, Ishan Burhade and Dr. Jayganthan, IIT Madras.


## What this is

An investor can keep a fixed allocation or adapt it as the market changes. Realised returns are too noisy to say which is
better. This repository builds simulated markets in which the best allocation is known at every step, scores every decision
of every strategy against it, and tests a formula, the **adaptation boundary**, that predicts in advance when adapting beats
the best fixed allocation.

## Results

| Question | Result
|---|---|---|---|
| H1: do rolling agents lag after shocks? | depends on the kind of shock, not the agent 
| H2: do uncertainty- or disagreement-aware allocators help? | no better than plain averaging 
| H3: is agent disagreement an early warning? | no (AUROC 0.52–0.55, rolling volatility 0.85–1.00)
| H4: does the adaptation boundary predict the gain? | supported: 17 of 17 markets for three agents, correlation 0.999 
| Robustness: fat tails, unequal regime lengths | supported for all three agents 
| Jumps and stochastic volatility (E3, E4) | only the HMM and BOCPD beat the fixed mix in E3; no agent in E4 
| Ranked benchmark | no policy is best everywhere 
| Markets calibrated to 24 real indices | every "adapt" call holds; near the boundary the formula is too pessimistic 

## Layout

| Folder | Contents |
|---|---|
| `src/bench/` | simulator (`env/`), oracles, agents, allocators, metrics, boundary formula, calibrated markets |
| `configs/` | every market, agent and experiment setting |
| `scripts/` | one script per experiment (`run_*.py`), reports (`report_*.py`), the live dashboard |
| `evals/` | saved results used by the paper |
| `data/market/` | frozen daily closes of the 24 indices and the US T-bill rate (Yahoo Finance), with checksum |
| `docs/` | detailed report for each part, numbered in paper order |
| `paper/` | paper source, figure script and build script |
| `tests/` | test suite |

## Setup

Python 3.11 or later.

```
pip install -e .[dev]
pytest
```

## Reproduce

Every path has its own seed, and each run can be stopped and resumed with identical results. Final runs refuse to start from
an uncommitted checkout and run once per test split.

```
python scripts/run_boundary.py          # H4 (Section 6.4)
python scripts/run_boundary_robust.py   # robustness (Section 6.4)
python scripts/run_hidden.py            # E3 and E4 (Section 6.5)
python scripts/benchmark_o3.py          # ranking (Section 6.6)
python scripts/run_calibrated.py        # calibrated markets (Section 6.7)
```

A live simulator with an interactive dashboard shows the markets and agents (`python scripts/dashboard.py`). It is a
demonstration, not a source of results.
