"""Phase 3 protocol: the agent population, allocators, signals and labels (D-034 to D-043).

    population   the three Phase 2 agents at their selected settings, run with
                 run_observed so the allocator can read u and p_bear (D-034, D-035)
    allocators   EW, IU(kappa), EXP(eta), gated(c), on the population's observables only
    tuning       every candidate on train seeds (val as a check), scored by mean terminal
                 log wealth with every Phase 2 scenario weighted equally (D-037)
    signals      D_t, D_t (all agents), D-tilde, rolling vol, CUSUMs, HMM P(bear) (D-039, D-040)
    labels       detection labels with the burn-in rule of D-041, the observation
                 lag of D-071 and, in E2, the first switch at or after B (D-072);
                 time-matched precursor cells of D-042
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bench.agents import FAMILIES, FilterAgent, load_agents_config, make_agent
from bench.config import Config
from bench.ensemble import (
    ALLOCATOR_FAMILIES, AgentRecord, AllocatorConfig, EarlyWarningConfig, all_signals, combine,
    load_allocator_config, load_early_warning_config, record_from_rollout, run_combined, run_observed,
)
from bench.ensemble.allocators import Combined
from bench.ensemble.signals import agent_disagreement
from bench.env.gbm import MarketPaths
from bench.metrics._shape import NO_SHOCK
from bench.metrics.early_warning import labels
from bench.metrics.evaluate import shock_times
from bench.portfolio import Rollout

ROOT = Path(__file__).resolve().parents[2]
ACFG = load_agents_config(ROOT / "configs" / "agents.yaml")


def load_configs() -> tuple[AllocatorConfig, EarlyWarningConfig]:
    return (load_allocator_config(ROOT / "configs" / "allocator.yaml"),
            load_early_warning_config(ROOT / "configs" / "early_warning.yaml"))


def phase2_selection() -> tuple[dict[str, float], int]:
    d = yaml.safe_load((ROOT / "configs" / "phase2_selection.yaml").read_text(encoding="utf-8"))
    return {k: float(v) for k, v in d["selection"].items()}, int(d["burn_in"])


# ------------------------------------------------------------------ population
@dataclass
class Population:
    families: list[str]                  # population order; a checkpoint member is appended last
    records: list[AgentRecord]
    D: np.ndarray                        # (P, T) primary disagreement (D-039), learners only
    p_bear: np.ndarray                   # (P, T) online HMM agent's P(low-drift state)
    extra: dict = field(default_factory=dict)

    @property
    def pi(self) -> np.ndarray:
        return np.stack([r.rollout.pi for r in self.records], axis=2)

    @property
    def u(self) -> np.ndarray:
        return np.stack([r.u for r in self.records], axis=2)

    @property
    def lw(self) -> np.ndarray:
        return np.stack([r.rollout.log_wealth for r in self.records], axis=2)

    def u_with_no_data(self, value: float) -> np.ndarray:
        """(P, T, N) u with every no-belief cell set to `value` (D-077 sensitivity)."""
        return np.stack([r.u_with_no_data(value) for r in self.records], axis=2)

    def by_family(self) -> dict[str, np.ndarray]:
        return {f: r.rollout.pi for f, r in zip(self.families, self.records)}

    @property
    def rollouts(self) -> list[Rollout]:
        return [r.rollout for r in self.records]

    def with_member(self, family: str, rec: AgentRecord) -> "Population":
        """The checkpoint population (D-038): D and p_bear stay those of the learners."""
        return Population(self.families + [family], self.records + [rec], self.D, self.p_bear, dict(self.extra))


def population(market: MarketPaths, sel: dict[str, float], ew: EarlyWarningConfig) -> Population:
    cfg = market.cfg
    recs = {f: run_observed(market, make_agent(ACFG, f, sel[f], cfg)) for f in FAMILIES}
    D = agent_disagreement({f: r.rollout.pi for f, r in recs.items()}, ew.disagreement_agents)
    return Population(list(FAMILIES), [recs[f] for f in FAMILIES], D, recs["hmm_online"].p_bear)


def hmm_true_record(market: MarketPaths) -> AgentRecord:
    return run_observed(market, FilterAgent.from_config(market.cfg))


def oracle_member_record(oracle_rollout: Rollout) -> AgentRecord:
    ro = Rollout(name="oracle_member", pi_raw=oracle_rollout.pi_raw, pi=oracle_rollout.pi,
                 wealth=oracle_rollout.wealth)
    return record_from_rollout(ro, 0.0)


# ------------------------------------------------------------------ allocators
def candidates(al: AllocatorConfig) -> list[tuple[str, float | None]]:
    out: list[tuple[str, float | None]] = [("equal_weight", None)]
    for fam in ALLOCATOR_FAMILIES[1:]:
        out += [(fam, v) for v in al.grid(fam)]
    return out


def allocate(pop: Population, al: AllocatorConfig, family: str, value, no_data_u: float | None = None) -> Combined:
    """no_data_u overrides the pre-registered no-data uncertainty (pi_max - pi_min)/2
    (D-075, D-077); used only by the sensitivity check."""
    u = pop.u if no_data_u is None else pop.u_with_no_data(no_data_u)
    return combine(family, value, pop.pi, u, pop.lw, pop.D, al.u_floor, al.exp_half_life)


def run_allocator(market: MarketPaths, pop: Population, al: AllocatorConfig, family: str, value,
                  no_data_u: float | None = None) -> tuple[Combined, Rollout]:
    c = allocate(pop, al, family, value, no_data_u)
    return c, run_combined(market, c)


def selected(sel3: dict) -> list[tuple[str, float | None]]:
    return [("equal_weight", None)] + [(f, sel3[f]) for f in ALLOCATOR_FAMILIES[1:]]


def load_phase3_selection() -> dict:
    d = yaml.safe_load((ROOT / "configs" / "phase3_selection.yaml").read_text(encoding="utf-8"))
    return {k: float(v) for k, v in d["selection"].items()}


def load_best_agent() -> str:
    """The H2 comparator: the agent family chosen ex ante on train seeds (D-074)."""
    d = yaml.safe_load((ROOT / "configs" / "phase3_selection.yaml").read_text(encoding="utf-8"))
    if "best_agent" not in d:
        raise KeyError("configs/phase3_selection.yaml has no best_agent; re-run scripts/tune_phase3.py (D-074)")
    fam = d["best_agent"]["family"]
    if fam not in FAMILIES:
        raise ValueError(f"best_agent {fam!r} is not an agent family")
    return fam


def best_agent(agent_scores: pd.DataFrame, split: str = "train") -> str:
    """Agent family with the highest tuning score (mean terminal log wealth, every
    scenario weighted equally) on `split`; ties go to the first family (D-074).
    agent_scores has columns split, family, score."""
    s = agent_scores[agent_scores.split == split].set_index("family").loc[list(FAMILIES)]
    return FAMILIES[int(np.argmax(s.score.to_numpy()))]


# the side of each grid that is NOT the equal-weight limit: a selection there means
# the grid may not contain the optimum (kappa, eta -> 0 and c -> inf all give EW)
NON_EW_EDGE = {"inverse_uncertainty": "high", "exp_weights": "high", "disagreement_gated": "low"}


def grid_edge_hits(sel: dict[str, float], al: AllocatorConfig) -> dict[str, bool]:
    """True where the selection sits on the non-equal-weight end of its grid (D-076)."""
    out = {}
    for fam, side in NON_EW_EDGE.items():
        g = list(al.grid(fam))
        out[fam] = bool(sel[fam] == (g[-1] if side == "high" else g[0]))
    return out


# ------------------------------------------------------------------ tuning
def tuning_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Per (split, family, value): mean over scenarios of the per-scenario mean terminal log wealth."""
    per = df.groupby(["split", "family", "value", "allocator", "scenario"]).terminal_log_wealth.mean().reset_index()
    return per.groupby(["split", "family", "value", "allocator"]).terminal_log_wealth.mean().rename(
        "score").reset_index()


def select(scores: pd.DataFrame, al: AllocatorConfig, split: str = "train") -> dict[str, float]:
    """Argmax per tunable family; ties go to the first grid value (D-037)."""
    out = {}
    for fam in ALLOCATOR_FAMILIES[1:]:
        s = scores[(scores.split == split) & (scores.family == fam)]
        s = s.set_index("value").loc[list(al.grid(fam))]          # grid order
        out[fam] = float(s.index[int(np.argmax(s.score.to_numpy()))])
    return out


# ------------------------------------------------------------------ signals and labels
def signals(market: MarketPaths, pop: Population, ew: EarlyWarningConfig) -> dict[str, np.ndarray]:
    return all_signals(market.log_ret, pop.by_family(), pop.p_bear, ew, market.cfg.market.dt)


E2_DIRECTIONS = ("bull_to_bear", "bear_to_bull", "any")


def detection_events(market: MarketPaths, B: int, h: int, lag: int = 1, direction: str = "bull_to_bear"
                     ) -> tuple[np.ndarray, np.ndarray, int]:
    """Change step used for detection per path, cells to leave unscored, and the
    number of paths whose only usable change fell inside the burn-in.

    E1 (D-041): the scheduled shock tau; paths with tau < B are dropped entirely.
    E2 (D-072, D-078): the first regime switch k >= B in `direction` (a switch at k
    means s_k != s_{k-1}; regime 0 = bull, 1 = bear). The primary H3 event is
    bull_to_bear (deterioration); bear_to_bull is reported separately, "any" is the
    D-072 pooled definition. Cells within h steps after any other switch (observable
    from k + lag) are ambiguous and left unscored. Paths with no such switch at or
    after B are negative from B on, outside those windows.
    """
    if direction not in E2_DIRECTIONS:
        raise ValueError(f"direction must be one of {E2_DIRECTIONS}")
    P, T = market.n_paths, market.n_steps
    ignore = np.zeros((P, T), bool)
    s = market.schedule.regime
    if s is None:
        tau = shock_times(market)
        drop = (tau != NO_SHOCK) & (tau < B)
        ignore[drop] = True
        return np.where(drop, NO_SHOCK, tau), ignore, int(drop.sum())
    s = np.asarray(s)
    k = np.arange(T)[None, :]
    sw = np.zeros((P, T), bool)
    sw[:, 1:] = s[:, 1:] != s[:, :-1]
    target = sw if direction == "any" else sw & (s == (1 if direction == "bull_to_bear" else 0))
    post = target & (k >= B)
    event = np.where(post.any(axis=1), np.argmax(post, axis=1), NO_SHOCK).astype(np.int64)
    other = sw & (k != event[:, None])
    last = np.maximum.accumulate(np.where(other, k, -10 * T), axis=1)     # last other switch <= t
    if lag:
        last = np.concatenate([np.full((P, lag), -10 * T), last[:, :-lag]], axis=1)   # ... observable by t
    ignore |= (k - lag - last >= 0) & (k - lag - last < h)
    dropped = int(((target & (k < B)).any(axis=1) & (event == NO_SHOCK)).sum())
    return event, ignore, dropped


def detection_labels(market: MarketPaths, B: int, h: int, lag: int = 1, direction: str = "bull_to_bear"
                     ) -> tuple[np.ndarray, np.ndarray, int]:
    """int8 (P, T) labels (D-041, D-071, D-072, D-078), the per-path change step used
    (NO_SHOCK if none), and the dropped-path count of detection_events.
    Positives [tau + lag, tau + lag + h); cells with t < B never scored."""
    event, ignore, dropped = detection_events(market, B, h, lag, direction)
    lab = labels(event, market.n_steps, h, "detection", lag).copy()
    lab[:, :B] = -1
    lab[ignore] = -1
    return lab, event, dropped


def feature_matrix(sig: dict[str, np.ndarray], names) -> np.ndarray:
    """(P, T, k) predictors for the logistic models; log_rolling_vol = log(rolling_vol)."""
    cols = []
    for n in names:
        cols.append(np.log(sig["rolling_vol"]) if n == "log_rolling_vol" else sig[n])
    return np.stack(cols, axis=2)
