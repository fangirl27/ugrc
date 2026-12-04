"""Prompt text, built only from what the agent may know (prompt_version p5_prompt_v1).

Inputs are the public constants (r, dt, allocation bounds, the decision interval), the observed
return history, the agent's own current allocation and its own earlier notes. The text never
names a scenario, a path or the benchmark's hidden structure, never states the horizon, and
formats every number with a fixed precision so identical inputs give byte-identical prompts.
Changing any wording here means a new prompt_version.
"""

from __future__ import annotations

import json

import numpy as np

from bench.llm.config import AgentSettings
from bench.llm.protocol import TurnSpec

# Words that would point at hidden benchmark structure. Tests assert none occurs in any prompt.
FORBIDDEN_TERMS = ("oracle", "shock", "crash", "scenario", "regime path", "true parameter", "ground truth",
                   "e0_", "e1_", "e2a", "e2b", "benchmark")


def system_prompt(a: AgentSettings, spec: TurnSpec, r: float, dt: float, pi_min: float, pi_max: float) -> str:
    per_year = round(1.0 / dt)
    tools = "\n".join(f"- {t.signature()}\n    {t.description}" for t in spec.tools.values())
    direct = a.mode == "direct"
    ending = (f"End every decision by calling {spec.terminal}." if direct else
              f"End every decision by calling {spec.terminal}: you give a view of the asset (mu, sigma) and an "
              f"allowed allocation range, and a numerical optimiser turns it into the allocation.")
    return (
        "You manage one portfolio that holds a risk-free asset and one risky asset.\n"
        f"Each decision sets pi, the fraction of wealth in the risky asset, anywhere from {pi_min:g} to {pi_max:g} "
        f"({pi_max:g} means borrowing at the risk-free rate to hold {pi_max:g} times wealth). The portfolio is "
        f"rebalanced to your pi every trading day until your next decision, which comes {a.decision_interval} "
        "trading days later.\n"
        "Goal: maximise the expected logarithm of final wealth.\n"
        f"The risk-free rate is {r:g} per year, continuously compounded. A year has {per_year} trading days. "
        "You do not know the risky asset's expected return or volatility, and they can change over time. "
        "All you observe are its daily log returns up to today. Drift and volatility below are annualised.\n\n"
        "How to reply: send exactly one JSON object and nothing else, in this form:\n"
        '{"tool_calls": [{"name": "<tool>", "args": {...}}]}\n'
        f"You may put up to {spec.max_calls} calls in one object. Their results come back in the next message. "
        f"You have at most {a.max_turns} replies per decision, and an invalid reply uses one of them. "
        f"{ending} It must be the only call in its reply.\n\n"
        f"Tools:\n{tools}\n"
    )


def _fmt_returns(returns: np.ndarray) -> str:
    return ", ".join(f"{100.0 * x:.3f}" for x in returns)


def _one_line(s: str) -> str:
    return " ".join(str(s).split())


def user_prompt(a: AgentSettings, t: int, returns: np.ndarray, current_pi: float,
                notes: list[tuple[int, float, str]]) -> str:
    window = returns[-a.history_window:]
    lines = [
        f"Decision at day {t}. You have observed {t} daily log returns.",
        f"Your current allocation: {current_pi:.4f}.",
        f"Last {window.size} daily log returns in percent, oldest first:",
        _fmt_returns(window),
    ]
    if a.use_memory and a.memory_k and notes:
        lines.append("Your notes from earlier decisions, oldest first:")
        for day, pi, note in notes[-a.memory_k:]:
            lines.append(f"- day {day}: allocation {pi:.4f}; note: {_one_line(note) if note else '(none)'}")
    lines.append("Decide now.")
    return "\n".join(lines)


def _round(x, nd: int = 6):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return x


def tool_results_message(results: list[dict]) -> str:
    """results: [{"name": ..., "args": ..., "result": ...}, ...] in call order."""
    return "Tool results: " + json.dumps(_round(results), sort_keys=True, separators=(",", ":"))


def invalid_message(reason: str) -> str:
    return f"Invalid reply: {reason}. Reply again with exactly one valid JSON object in the specified form."


LAST_TURN_NOTICE = " This is your last reply for this decision: call the submit tool now."


def last_turn(text: str, next_turn: int, max_turns: int) -> str:
    return text + LAST_TURN_NOTICE if next_turn == max_turns - 1 else text
