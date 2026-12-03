"""The reply protocol and its strict validator.

Every model reply is exactly one JSON object

    {"tool_calls": [{"name": <tool>, "args": {...}}, ...]}

The decision ends when the terminal tool (execute_trade in direct mode, submit_view in hybrid
mode) is called, alone in its turn. Validation is strict and never repairs anything: any text
outside the object, a duplicated key, NaN or Infinity, an unknown tool or argument, a wrong type
(a bool is not a number), a value outside its range, or too many calls makes the reply invalid.
Allocations are not clipped: one outside [pi_min, pi_max] is invalid, so failures are counted
instead of hidden by the environment's clip.

Tool specs live here, in one place, and the prompt's tool list is generated from them so the
documentation the model sees and the validator cannot drift apart.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

from bench.llm.config import AgentSettings

MAX_REPLY_CHARS = 20_000


class ProtocolError(ValueError):
    """The reply breaks the protocol. The message is shown to the model on a retry."""


@dataclass(frozen=True)
class Arg:
    name: str
    kind: str                         # "int" | "float" | "floats" | "text"
    lo: float | None = None
    hi: float | None = None
    required: bool = True
    n: int = 2                        # length of a "floats" argument
    sum_to_one: bool = False
    max_chars: int = 0

    def describe(self) -> str:
        if self.kind == "int":
            return f"{self.name}: integer {int(self.lo)}..{int(self.hi)}"
        if self.kind == "float":
            return f"{self.name}: number {self.lo:g}..{self.hi:g}"
        if self.kind == "floats":
            tail = ", summing to 1" if self.sum_to_one else ""
            return f"{self.name}: list of {self.n} numbers {self.lo:g}..{self.hi:g}{tail}"
        return f"{self.name}: text of at most {self.max_chars} characters"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arg_sets: tuple[tuple[Arg, ...], ...]       # alternative argument forms; exactly one applies per call
    terminal: bool = False
    check: Callable[[dict], None] | None = None  # cross-argument rule, raises ProtocolError

    def signature(self) -> str:
        forms = [", ".join(a.describe() + ("" if a.required else " (optional)") for a in s) for s in self.arg_sets]
        return " OR ".join(f"{self.name}({f})" for f in forms)


@dataclass(frozen=True)
class Call:
    name: str
    args: dict


@dataclass(frozen=True)
class TurnSpec:
    tools: dict[str, ToolSpec]         # tools available this decision, terminal one included
    terminal: str
    max_calls: int


# ----------------------------------------------------------------------------- specs
def build_tool_specs(a: AgentSettings, pi_min: float, pi_max: float) -> dict[str, ToolSpec]:
    window = Arg("window", "int", a.window_min, 100_000)
    mu = Arg("mu", "float", *a.mu_bounds)
    sigma = Arg("sigma", "float", *a.sigma_bounds)
    probs = Arg("probs", "floats", 0.0, 1.0, sum_to_one=True)
    mus = Arg("mus", "floats", *a.mu_bounds)
    sigmas = Arg("sigmas", "floats", *a.sigma_bounds)
    alloc = Arg("allocation", "float", pi_min, pi_max)
    rationale = Arg("rationale", "text", max_chars=a.rationale_max_chars)
    note = Arg("note", "text", required=False, max_chars=a.note_max_chars)

    def lo_le_hi(args: dict) -> None:
        if args["min_allocation"] > args["max_allocation"]:
            raise ProtocolError("min_allocation must not exceed max_allocation")

    return {s.name: s for s in (
        ToolSpec("estimate_returns",
                 "Annualised drift (mu_hat) and volatility (sigma_hat) estimated from the last `window` daily log returns.",
                 ((window,),)),
        ToolSpec("estimate_volatility",
                 "Annualised volatility estimated from the last `window` daily log returns.", ((window,),)),
        ToolSpec("estimate_regime_probabilities",
                 "Fits a two-state model (the states differ in drift and volatility) to all returns so far and "
                 "gives the probability of each state for the next day. State 0 is the higher-drift state.",
                 ((),)),
        ToolSpec("optimise_allocation",
                 "Allocation that maximises expected log growth for the next day under beliefs you supply: one "
                 "state (mu, sigma), or two states (probs, mus, sigmas).",
                 ((mu, sigma), (probs, mus, sigmas))),
        ToolSpec("evaluate_position",
                 "Expected log growth per year of an allocation under beliefs (mu, sigma), next to the best "
                 "allocation under the same beliefs.", ((alloc, mu, sigma),)),
        ToolSpec("execute_trade",
                 "Submit your allocation for this decision. This ends the decision. Call it alone in its turn.",
                 ((alloc, rationale, note),), terminal=True),
        ToolSpec("submit_view",
                 "Submit your market view and an allowed allocation range. This ends the decision: an "
                 "optimiser then picks the allocation that maximises expected log growth for (mu, sigma), kept "
                 "inside [min_allocation, max_allocation]. Call it alone in its turn.",
                 ((mu, sigma, Arg("min_allocation", "float", pi_min, pi_max),
                   Arg("max_allocation", "float", pi_min, pi_max), rationale, note),),
                 terminal=True, check=lo_le_hi),
    )}


def turn_spec(a: AgentSettings, pi_min: float, pi_max: float) -> TurnSpec:
    specs = build_tool_specs(a, pi_min, pi_max)
    terminal = "execute_trade" if a.mode == "direct" else "submit_view"
    helper = ("estimate_returns", "estimate_volatility", "estimate_regime_probabilities", "optimise_allocation",
              "evaluate_position")
    names = ((*helper, terminal) if a.use_tools else (terminal,))
    return TurnSpec({n: specs[n] for n in names}, terminal, a.max_calls_per_turn)


# ----------------------------------------------------------------------------- parsing
def _finite(x: float) -> float:
    if not math.isfinite(x):
        raise ProtocolError("numbers must be finite")
    return x


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ProtocolError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _bad_constant(name: str):
    raise ProtocolError(f"{name} is not allowed")


def loads_strict(text: str):
    if not isinstance(text, str) or not text.strip():
        raise ProtocolError("empty reply")
    if len(text) > MAX_REPLY_CHARS:
        raise ProtocolError(f"reply longer than {MAX_REPLY_CHARS} characters")
    try:
        return json.loads(text.strip(), object_pairs_hook=_no_duplicates, parse_constant=_bad_constant,
                          parse_float=lambda s: _finite(float(s)), parse_int=int)
    except json.JSONDecodeError as e:
        raise ProtocolError(f"not a single valid JSON object ({e.msg} at character {e.pos})") from None
    except RecursionError:
        raise ProtocolError("JSON nested too deeply") from None


def _number(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProtocolError(f"{what} must be a number")
    return _finite(float(v))


def _check_arg(arg: Arg, v):
    if arg.kind == "int":
        if isinstance(v, bool) or not isinstance(v, int):
            raise ProtocolError(f"{arg.name} must be an integer")
        if not arg.lo <= v <= arg.hi:
            raise ProtocolError(f"{arg.name}={v} is outside {int(arg.lo)}..{int(arg.hi)}")
        return v
    if arg.kind == "float":
        x = _number(v, arg.name)
        if not arg.lo <= x <= arg.hi:
            raise ProtocolError(f"{arg.name}={x:g} is outside {arg.lo:g}..{arg.hi:g}")
        return x
    if arg.kind == "floats":
        if not isinstance(v, list) or len(v) != arg.n:
            raise ProtocolError(f"{arg.name} must be a list of {arg.n} numbers")
        xs = [_number(i, arg.name) for i in v]
        if any(not arg.lo <= x <= arg.hi for x in xs):
            raise ProtocolError(f"{arg.name} has a value outside {arg.lo:g}..{arg.hi:g}")
        if arg.sum_to_one and abs(sum(xs) - 1.0) > 1e-6:
            raise ProtocolError(f"{arg.name} must sum to 1")
        return xs
    if arg.kind == "text":
        if not isinstance(v, str):
            raise ProtocolError(f"{arg.name} must be text")
        if arg.required and not v.strip():
            raise ProtocolError(f"{arg.name} must not be empty")
        if len(v) > arg.max_chars:
            raise ProtocolError(f"{arg.name} is longer than {arg.max_chars} characters")
        return v
    raise AssertionError(arg.kind)


def _check_args(spec: ToolSpec, args) -> dict:
    if not isinstance(args, dict):
        raise ProtocolError(f"args of {spec.name} must be an object")
    for arg_set in spec.arg_sets:
        required = {a.name for a in arg_set if a.required}
        allowed = {a.name for a in arg_set}
        if required <= set(args) <= allowed:
            out = {a.name: _check_arg(a, args[a.name]) for a in arg_set if a.name in args}
            if spec.check is not None:
                spec.check(out)
            return out
    raise ProtocolError(f"arguments of {spec.name} do not match its signature: {spec.signature()}")


def parse_turn(text: str, turn: TurnSpec) -> list[Call]:
    obj = loads_strict(text)
    if not isinstance(obj, dict) or set(obj) != {"tool_calls"}:
        raise ProtocolError('the reply must be one object with the single key "tool_calls"')
    calls = obj["tool_calls"]
    if not isinstance(calls, list) or not 1 <= len(calls) <= turn.max_calls:
        raise ProtocolError(f"tool_calls must be a list of 1 to {turn.max_calls} calls")
    out = []
    for c in calls:
        if not isinstance(c, dict) or set(c) != {"name", "args"}:
            raise ProtocolError('each call must be an object with the keys "name" and "args"')
        name = c["name"]
        if not isinstance(name, str) or name not in turn.tools:
            raise ProtocolError(f"unknown or unavailable tool {name!r}; available: {sorted(turn.tools)}")
        out.append(Call(name, _check_args(turn.tools[name], c["args"])))
    if any(c.name == turn.terminal for c in out) and len(out) != 1:
        raise ProtocolError(f"{turn.terminal} must be the only call in its turn")
    return out
