"""Plain-Python tools the LLM agent can call, for one path at one decision step.

A ToolBox is built from the prices the agent has seen up to the decision (S_0..S_t) and the
public constants (r, dt, allocation bounds, the agent's own current allocation). It holds
nothing else, so there is nothing hidden to reach: no market parameters, no regime path, no
shock times, no later prices, no oracle. Estimation tools use only the observed returns, and
the regime tool fits its own two-state model by Baum-Welch on those returns, never the true one.

A tool never raises on a bad request. It returns {"error": ...} so the model sees what went
wrong, and the error is counted in the trace. Arguments reach a tool already validated by
bench.llm.protocol (types and ranges), so the checks here cover only what depends on the data
(window longer than the history, too little data for the regime fit, quadrature domain).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from bench.agents import OnlineHMMAgent, rolling_estimates
from bench.agents.config import HMMOnlineSettings
from bench.llm.config import AgentSettings
from bench.optimize import mixture_log_growth, mixture_optimum


TOOL_NAMES = frozenset({"estimate_returns", "estimate_volatility", "estimate_regime_probabilities",
                        "optimise_allocation", "evaluate_position"})


class ToolBox:
    def __init__(self, prices: np.ndarray, r: float, dt: float, pi_min: float, pi_max: float,
                 settings: AgentSettings, hmm: HMMOnlineSettings, gh_nodes: int = 64, xtol: float = 1e-12):
        prices = np.asarray(prices, float)
        if prices.ndim != 1 or prices.size < 2 or not np.all(np.isfinite(prices)) or np.any(prices <= 0):
            raise ValueError("a ToolBox needs one path's observed prices, S_0..S_t with t >= 1, all finite and positive")
        self.prices = np.array(prices, copy=True)
        self.prices.setflags(write=False)
        self.log_returns = np.diff(np.log(self.prices))
        self.r, self.dt, self.pi_min, self.pi_max = r, dt, pi_min, pi_max
        self.s, self.hmm, self.n_nodes, self.xtol = settings, hmm, gh_nodes, xtol

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict) -> dict:
        if name not in TOOL_NAMES:
            return {"error": f"{name} is not an estimation tool"}
        fn = getattr(self, f"_{name}")
        try:
            out = fn(**args)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
            return {"error": str(e)}
        return out

    # ------------------------------------------------------------------ estimation
    def _window(self, window: int) -> np.ndarray:
        n = self.log_returns.size
        if window > n:
            raise ValueError(f"window {window} is longer than the {n} returns observed so far")
        return self.log_returns[-window:]

    def _estimate_returns(self, window: int) -> dict:
        lr = self._window(window)
        mu_hat, sigma_hat = (float(x[0]) for x in rolling_estimates(lr[None, :], self.dt))
        out = {"window": window, "mu_hat": mu_hat, "sigma_hat": sigma_hat, "mean_daily_log_return": float(lr.mean())}
        if self.s.use_uncertainty:
            out["mu_hat_std_error"] = float(sigma_hat / np.sqrt(window * self.dt))
        return out

    def _estimate_volatility(self, window: int) -> dict:
        lr = self._window(window)
        sigma_hat = float(np.sqrt(lr.var(ddof=1) / self.dt))
        out = {"window": window, "sigma_hat": sigma_hat, "daily_std": float(lr.std(ddof=1))}
        if self.s.use_uncertainty:
            out["sigma_hat_std_error"] = float(sigma_hat / np.sqrt(2.0 * (window - 1)))
        return out

    def _estimate_regime_probabilities(self) -> dict:
        n = self.log_returns.size
        if n < self.s.regime_min_returns:
            raise ValueError(f"the regime fit needs {self.s.regime_min_returns} returns, only {n} observed so far")
        h = self.hmm
        agent = OnlineHMMAgent(n, 1, self.s.warmup_pi, h.n_iter, h.init_switch, h.kappa, h.var_floor_frac, h.p0,
                               h.tol, self.n_nodes, self.xtol)
        # one fit on every return seen so far: warm-up = n returns, so the agent's first (and only)
        # fit happens at t = n and its belief is the predictive probability for the next day
        view = SimpleNamespace(t=n, prices=self.prices[None, :], r=self.r, dt=self.dt, pi_min=self.pi_min,
                               pi_max=self.pi_max, n_paths=1)
        agent.decide(view)
        _, q, mu, sigma, _ = agent.belief
        A = agent.fits[-1][1].A[0]
        vals = np.concatenate([q[0], mu[0], sigma[0], np.diag(A)])
        if not np.all(np.isfinite(vals)):
            raise ValueError("the regime fit did not converge to finite values")
        stay = np.clip(np.diag(A), 0.0, 1.0 - 1e-9)
        return {"n_returns": n, "prob_state0": float(q[0, 0]), "prob_state1": float(q[0, 1]),
                "state_mu": [float(x) for x in mu[0]], "state_sigma": [float(x) for x in sigma[0]],
                "expected_duration_days": [float(x) for x in 1.0 / (1.0 - stay)]}

    # ------------------------------------------------------------------ optimisation
    def _beliefs(self, args: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if "probs" in args:
            q = np.asarray(args["probs"], float)
            return (q / q.sum())[None, :], np.asarray(args["mus"], float), np.asarray(args["sigmas"], float)
        return np.ones((1, 1)), np.array([args["mu"]], float), np.array([args["sigma"]], float)

    def _optimise_allocation(self, **args) -> dict:
        q, mu, sigma = self._beliefs(args)
        pi = mixture_optimum(q, mu, sigma, self.r, self.dt, self.pi_min, self.pi_max, self.n_nodes, self.xtol)
        g = mixture_log_growth(pi, q, mu, sigma, self.r, self.dt, self.n_nodes)
        return {"allocation": float(pi[0]), "expected_growth_per_year": float(g[0] / self.dt)}

    def _evaluate_position(self, allocation: float, mu: float, sigma: float) -> dict:
        q, m, s = self._beliefs({"mu": mu, "sigma": sigma})
        g = mixture_log_growth(np.array([allocation]), q, m, s, self.r, self.dt, self.n_nodes)
        best = mixture_optimum(q, m, s, self.r, self.dt, self.pi_min, self.pi_max, self.n_nodes, self.xtol)
        gb = mixture_log_growth(best, q, m, s, self.r, self.dt, self.n_nodes)
        return {"allocation": allocation, "expected_growth_per_year": float(g[0] / self.dt),
                "best_allocation": float(best[0]), "best_expected_growth_per_year": float(gb[0] / self.dt)}


def final_allocation(args: dict, r: float, dt: float, pi_min: float, pi_max: float, gh_nodes: int = 64,
                     xtol: float = 1e-12) -> float:
    """The hybrid agent's allocation from a submitted view: the exact log-optimal fraction at (mu, sigma),
    kept inside the range the model allowed. Raises ValueError if the optimiser cannot evaluate the view."""
    pi = mixture_optimum(np.ones((1, 1)), np.array([args["mu"]]), np.array([args["sigma"]]), r, dt, pi_min, pi_max,
                         gh_nodes, xtol)
    return float(np.clip(pi[0], args["min_allocation"], args["max_allocation"]))
