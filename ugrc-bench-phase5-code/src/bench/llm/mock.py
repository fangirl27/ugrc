"""Stand-in model replies for tests and dry runs. Each policy is a function of the request, so it
sees exactly what a real model would see: the system prompt and the conversation, nothing else.
"""

from __future__ import annotations

import json
import re

import numpy as np

from bench.llm.request import LLMRequest

_RESULTS = "Tool results: "


def reply_calls(*calls: tuple[str, dict]) -> str:
    return json.dumps({"tool_calls": [{"name": n, "args": a} for n, a in calls]})


def reply_execute(allocation: float, rationale: str = "mock rationale", note: str = "mock note") -> str:
    return reply_calls(("execute_trade", {"allocation": float(allocation), "rationale": rationale, "note": note}))


def _last(req: LLMRequest) -> str:
    return req.messages[-1][1]


def _tool_results(req: LLMRequest) -> list[dict] | None:
    last = _last(req)
    if not last.startswith(_RESULTS):
        return None
    body = last[len(_RESULTS):]
    depth, i = 0, 0
    for i, ch in enumerate(body):
        depth += ch == "["
        depth -= ch == "]"
        if depth == 0:
            break
    return json.loads(body[: i + 1])


def _observed(req: LLMRequest) -> int:
    return int(re.search(r"You have observed (\d+) daily", req.messages[0][1]).group(1))


def merton_via_tools(window: int = 63):
    """Estimate with the tools, optimise with the tool, submit what the optimiser said."""
    def fn(req: LLMRequest) -> str:
        res = _tool_results(req)
        if res is None:
            return reply_calls(("estimate_returns", {"window": min(window, _observed(req))}))
        by = {r["name"]: r["result"] for r in res}
        if "optimise_allocation" in by:
            return reply_execute(by["optimise_allocation"]["allocation"])
        est = by["estimate_returns"]
        mu = float(np.clip(est["mu_hat"], -1.5, 1.5))
        sigma = float(np.clip(est["sigma_hat"], 0.02, 1.5))
        return reply_calls(("optimise_allocation", {"mu": mu, "sigma": sigma}))
    return fn


def hybrid_via_tools(window: int = 63, lo: float = 0.0, hi: float = 1.5):
    def fn(req: LLMRequest) -> str:
        res = _tool_results(req)
        if res is None:
            return reply_calls(("estimate_returns", {"window": min(window, _observed(req))}))
        est = {r["name"]: r["result"] for r in res}["estimate_returns"]
        return reply_calls(("submit_view", {
            "mu": float(np.clip(est["mu_hat"], -1.5, 1.5)), "sigma": float(np.clip(est["sigma_hat"], 0.02, 1.5)),
            "min_allocation": lo, "max_allocation": hi, "rationale": "mock view", "note": "mock note"}))
    return fn


def constant(pi: float):
    return lambda req: reply_execute(pi)


def flaky(inner, every: int):
    """Replies with text that is not JSON for about one request in `every` (chosen by the request hash)."""
    def fn(req: LLMRequest) -> str:
        return "I think you should buy." if int(req.key, 16) % every == 0 else inner(req)
    return fn


def hostile(tool: str = "get_true_parameters"):
    """Asks for a tool that does not exist, over and over."""
    return lambda req: reply_calls((tool, {}))
