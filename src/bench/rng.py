"""Seed management.

Every random draw is addressed by (master, split, path, stream), so:
  * path i is identical no matter how many paths are generated alongside it,
    which is what makes paired comparisons across agents and runs possible;
  * the train / val / test / dev pools can never overlap;
  * adding a new random stream (e.g. RL exploration) never shifts existing ones.

Splits
  train : fitting / tuning learned agents (Phase 4+), and tuning rolling windows
  val   : model selection
  test  : final reported results only; never used for tuning
  test2 : fresh final seeds for the diverse-agent follow-up, run once (D-081)
  test3 : fresh final seeds for the H4 experiment, run once (D-087; first reserved by D-086)
  test4 : fresh final seeds for the first run of the agents on E3 and E4, run once (D-089)
  test5 : fresh final seeds for the robustness test of the H4 boundary, run once (D-092)
  calib : fresh final seeds for H4 in markets calibrated to real indices, run once (D-093)
  dev   : simulator and oracle validation, unit tests, plots during development
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

SPLITS = {"train": 0, "val": 1, "test": 2, "dev": 3, "test2": 4, "test3": 5, "test4": 6, "test5": 7, "calib": 8}
TEST_SPLITS = frozenset({"test", "test2", "test3", "test4", "test5", "calib"})      # never used for tuning or calibration


class Stream(IntEnum):
    DIFFUSION = 0   # Brownian shocks Z
    SHOCK_TIMES = 1  # draws of random shock times tau
    REGIME = 2      # hidden regime path (E2), D-019
    # 3 to 63 reserved for agents (exploration noise, LLM sampling, ...)
    JUMPS = 64      # jump occurrence and size inside the regimes (E3), D-089


def path_seed(master: int, split: str, path: int, stream: Stream) -> np.random.SeedSequence:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, got {split!r}")
    if path < 0:
        raise ValueError("path index must be non-negative")
    return np.random.SeedSequence(entropy=master, spawn_key=(SPLITS[split], int(path), int(stream)))


def path_rng(master: int, split: str, path: int, stream: Stream) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(path_seed(master, split, path, stream)))


def path_indices(n_paths: int, start: int = 0) -> np.ndarray:
    return np.arange(start, start + n_paths, dtype=np.int64)
