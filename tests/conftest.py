from pathlib import Path

import pytest

from bench.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
PHASE0_CONFIGS = ["e0_base", "e1_drift", "e1_vol", "e1_jump", "e1_drift_random"]
E2_CONFIGS = ["e2a_regime", "e2b_regime"]
# Phase 2 adds e1_crash and the hidden-regime E2 configs; every generic test runs on them too.
# Phase 3 adds the precursor family (ramp shocks, D-032, D-033).
PRECURSOR_CONFIGS = ["e1p_ctrl", "e1p_drift", "e1p_vol"]
ALL_CONFIGS = PHASE0_CONFIGS + ["e1_crash"] + E2_CONFIGS + PRECURSOR_CONFIGS

# Phase 0 validation uses the dev split only; train/val/test stay untouched.
SPLIT = "dev"
N_MC = 2000  # Monte Carlo paths for statistical tests


def cfg_of(name: str):
    return load_config(CONFIG_DIR / f"{name}.yaml")


@pytest.fixture(scope="session")
def e0():
    return cfg_of("e0_base")


@pytest.fixture(scope="session", params=ALL_CONFIGS)
def any_cfg(request):
    return cfg_of(request.param)
