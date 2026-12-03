"""Write-once parquet logging."""

import numpy as np
import pytest

from bench.env import simulate
from bench.io import load_run, write_run
from bench.oracle import FullInfoOracle
from bench.portfolio import FixedMix, run_agent, run_oracle
from conftest import SPLIT, cfg_of


def test_run_roundtrip_and_metadata(tmp_path):
    cfg = cfg_of("e1_drift_random")
    m = simulate(cfg, SPLIT, 4)
    ros = [run_oracle(m, FullInfoOracle(cfg)), run_agent(m, FixedMix(1.0))]
    d = load_run(write_run(m, ros, root=tmp_path))

    meta = d["meta"]
    assert meta["config_hash"] == cfg.hash and meta["seed_master"] == cfg.seeds.master
    assert meta["split"] == SPLIT and meta["n_paths"] == 4 and meta["agents"] == ["oracle_full", "fixed_1.000"]

    T = cfg.market.n_steps
    prices = d["market"].pivot(index="path", columns="t", values="price").to_numpy()
    np.testing.assert_array_equal(prices, m.prices)
    np.testing.assert_array_equal(d["shocks"]["tau"].to_numpy(), m.schedule.tau[:, 0])
    pol = d["policies"]
    oracle_pi = pol[pol.agent == "oracle_full"].pivot(index="path", columns="t", values="pi").to_numpy()
    np.testing.assert_array_equal(oracle_pi, ros[0].pi)
    assert len(pol) == 2 * 4 * T


def test_refuses_to_overwrite(tmp_path):
    cfg = cfg_of("e0_base")
    m = simulate(cfg, SPLIT, 2)
    ros = [run_agent(m, FixedMix(0.5))]
    write_run(m, ros, root=tmp_path, run_id="fixed")
    with pytest.raises(FileExistsError):
        write_run(m, ros, root=tmp_path, run_id="fixed")
