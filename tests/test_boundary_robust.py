import numpy as np
import pytest

from bench import boundary as bd
from bench import boundary_robust as br


@pytest.mark.parametrize("cell", [(0.5, 0.25), (1.0, 1.0), (3.0, 4.0)])
def test_general_prediction_reproduces_h4_map(cell):
    g, W = bd.predict(cell)
    assert br.predict_general(cell, (cell[1], cell[1]), W, 100_000, 1) == pytest.approx(g, abs=1e-3)


def test_unequal_market_keeps_mean_drift_and_gap():
    cfg = br.market_config("unequal", (1.0, 1.0))
    p = np.array(cfg.regime.expected_duration) / sum(cfg.regime.expected_duration)
    assert p @ np.array(cfg.regime.mu) == pytest.approx(0.08)
    assert cfg.regime.mu[0] - cfg.regime.mu[1] == pytest.approx(cfg.market.sigma)
    assert br.best_constant("unequal", (1.0, 1.0)) == pytest.approx(1.25)


def test_fat_noise_has_unit_variance_and_heavy_tails():
    m = br.make_market("fat", (1.0, 1.0), "dev", np.arange(25))
    z = m.z.ravel()
    assert z.var() == pytest.approx(1.0, abs=0.05)
    assert (z**4).mean() / z.var() ** 2 > 5


def test_fat_market_keeps_regime_path():
    a = br.make_market("fat", (1.0, 1.0), "dev", np.arange(5))
    b = bd.simulate(bd.market_config((1.0, 1.0)), "dev", paths=np.arange(5))
    assert np.array_equal(a.schedule.regime, b.schedule.regime)
    assert not np.allclose(a.log_ret, b.log_ret)


def test_unequal_map_in_config_matches_code():
    p = br.prediction("unequal")
    for cell in [(1.0, 2.0), (3.0, 0.25)]:
        assert br.predict_unequal(cell)[0] == pytest.approx(p[cell], abs=5e-4)
