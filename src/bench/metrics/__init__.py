"""Metrics module (Phase 1).

Array convention: agents (paths, time, agents); oracle (paths, time); wealth has
time + 1 entries; shock time tau is per path, -1 for no shock. See _shape.py.
Definitions, windows and edge cases are documented in each submodule and in
DECISIONS.md (D-009 to D-015). Parameters live in configs/metrics.yaml.
"""

from bench.metrics.config import MetricsConfig, load_metrics_config
from bench.metrics.disagreement import disagreement
from bench.metrics.early_warning import auroc, detection_delay, false_alarm, labels, lead_time
from bench.metrics.policy import cumulative_decision_error, mean_policy_error, policy_error
from bench.metrics.regret import expected_step_regret, terminal_regret, window_regret
from bench.metrics.risk import cvar, gross_exposure, max_drawdown, turnover, window_return
from bench.metrics.shock import (
    Censored, Recovery, adaptation_latency, kaplan_meier, km_median, max_post_shock_deviation, recovery_quality,
)
from bench.metrics.stats import bootstrap, mean_ci

__all__ = [
    "MetricsConfig", "load_metrics_config", "policy_error", "cumulative_decision_error", "mean_policy_error",
    "terminal_regret", "window_regret", "expected_step_regret", "max_post_shock_deviation", "adaptation_latency",
    "Censored", "kaplan_meier", "km_median", "recovery_quality", "Recovery", "disagreement", "max_drawdown", "cvar",
    "window_return", "gross_exposure", "turnover", "labels", "auroc", "detection_delay", "lead_time", "false_alarm",
    "bootstrap", "mean_ci",
]
