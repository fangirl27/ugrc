"""Tests of the calibrated simulation (D-093). H4 markets, simulated series and the dev split only; nothing on calib."""

import numpy as np
import pandas as pd
import pytest

from bench import boundary as bd
from bench import calibrated as cb


def _h4_as_calibration(cell) -> dict:
    """The calibration entry that describes H4 market `cell`."""
    m = bd.market_config(cell)
    return {"mu_excess": [x - m.market.r for x in m.regime.mu], "sigma": list(m.regime.sigma),
            "duration_days": list(m.regime.expected_duration)}


@pytest.mark.parametrize("cell", [(0.5, 0.25), (1.5, 1.0), (3.0, 4.0)])
def test_builder_reproduces_h4_market(cell):
    a, b = cb.market_config("x", _h4_as_calibration(cell)), bd.market_config(cell)
    assert a.environment == b.environment == "E2"
    assert np.allclose(a.regime.mu, b.regime.mu) and np.allclose(a.regime.sigma, b.regime.sigma)
    assert np.allclose(a.regime.expected_duration, b.regime.expected_duration)
    assert np.allclose(a.regime.p0, b.regime.p0)
    assert a.market.r == b.market.r and a.market.n_steps == b.market.n_steps
    assert a.portfolio.pi_max == b.portfolio.pi_max


@pytest.mark.parametrize("cell", [(0.5, 0.25), (1.0, 1.0), (2.0, 0.5), (3.0, 4.0)])
def test_prediction_reproduces_h4_map(cell):
    c = _h4_as_calibration(cell)
    q = cb.map_point(c)
    assert q["d"] == pytest.approx(cell[0]) and q["tau"] == pytest.approx(cell[1])
    assert q["sharpe"] == pytest.approx(0.25)
    g, W = bd.predict(cell)
    dur = tuple(x / 252 for x in c["duration_days"])
    assert cb.predict_gain(q["d"], dur, q["sharpe"], 1.5 * q["sigma_pool"], W, n=100_000) == pytest.approx(g, abs=1e-3)


def test_builder_accepts_a_longer_bear_regime():
    c = {"mu_excess": [0.30, 0.05], "sigma": [0.60, 0.22], "duration_days": [29.0, 127.0]}      # like ^BVSP
    cfg = cb.market_config("x", c)
    assert (cfg.market.mu, cfg.market.sigma) == (cfg.regime.mu[1], cfg.regime.sigma[1])


def test_starting_state_fields_do_not_change_e2_paths():
    from dataclasses import replace
    from bench.env import simulate
    cfg = cb.market_config("x", _h4_as_calibration((1.0, 1.0)))
    alt = replace(cfg, market=replace(cfg.market, mu=0.5, sigma=0.9))
    a, b = simulate(cfg, "dev", paths=np.arange(3)), simulate(alt, "dev", paths=np.arange(3))
    assert np.array_equal(a.prices, b.prices) and np.array_equal(a.schedule.mu, b.schedule.mu)


def test_best_constant_of_h4_market():
    cfg = cb.market_config("x", _h4_as_calibration((1.0, 1.0)))
    assert cb.best_constant(cfg) == pytest.approx(1.25, abs=0.01)


def test_best_constant_with_two_volatilities():
    c = {"mu_excess": [0.10, -0.10], "sigma": [0.12, 0.30], "duration_days": [189.0, 63.0]}
    p = np.array([0.75, 0.25])
    want = (p @ np.array(c["mu_excess"])) / (p @ np.array(c["sigma"]) ** 2)       # continuous-time optimum
    assert cb.best_constant(cb.market_config("x", c)) == pytest.approx(want, abs=0.02)


def test_fit_recovers_two_volatility_regimes():
    rng = np.random.default_rng(1)
    n, s = 252 * 60, np.empty(252 * 60, int)
    s[0] = 0
    flips = rng.random(n)
    for k in range(1, n):
        s[k] = 1 - s[k - 1] if flips[k] < 1 / (126 if s[k - 1] == 0 else 63) else s[k - 1]
    mu, sig = np.where(s == 0, 0.12, -0.15), np.where(s == 0, 0.12, 0.30)
    x = (mu - 0.5 * sig**2) * cb.DT + sig * np.sqrt(cb.DT) * rng.standard_normal(n)
    c = cb.fit(x)
    assert c["sigma"][0] == pytest.approx(0.12, rel=0.1) and c["sigma"][1] == pytest.approx(0.30, rel=0.1)
    assert c["duration_days"][0] == pytest.approx(126, rel=0.35) and c["duration_days"][1] == pytest.approx(63, rel=0.35)
    assert c["mu_excess"][0] > c["mu_excess"][1]


def test_excess_returns_use_previous_days_rate():
    d = pd.to_datetime(["2000-01-03", "2000-01-04", "2000-01-05", "2000-01-06"])
    data = pd.concat([
        pd.DataFrame({"date": d[[0, 2, 3]], "ticker": "^IRX", "close": [2.52, 5.04, 5.04]}),
        *[pd.DataFrame({"date": d, "ticker": t, "close": [100.0, 101.0, 102.0, 103.0]}) for t in cb.TICKERS]])
    x = cb.excess_returns(data)["^GSPC"]
    assert np.allclose(x, np.diff(np.log([100.0, 101.0, 102.0, 103.0])) - np.array([2.52, 2.52, 5.04]) / 100 / 252)


def test_piece_runs_on_dev(tmp_path, monkeypatch):
    c = _h4_as_calibration((2.0, 1.0)) | {"cell": "gap2_tau1"}
    monkeypatch.setattr(cb, "load_calibration", lambda: {"^GSPC": c})
    monkeypatch.setattr(cb, "BLOCK", 4)
    cb.run_piece((str(tmp_path), ("dev", "^GSPC", 0)))
    z = np.load(cb.piece_file(tmp_path, ("dev", "^GSPC", 0)))
    assert set(z.files) == {"rolling_merton", "trend", "bocpd", "EW", "fixed", "oracle"}
    assert all(z[k].shape == (4,) and np.all(np.isfinite(z[k])) for k in z.files)


def _table(rows):
    out = []
    for i, (pred, lo, hi) in enumerate(rows):
        for f in cb.FAMILIES:
            out.append({"ticker": f"m{i}", "policy": f, "prediction": pred, "diff": (lo + hi) / 2, "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def test_verdict_rules():
    win, lose, bad, close = (0.01, 0.001, 0.02), (-0.01, -0.02, -0.001), (-0.01, -0.01, 0.01), (0.001, 0.0, 0.01)
    assert cb.verdicts(_table([win] * 3 + [lose] * 5))["overall"] == "supported"
    assert cb.verdicts(_table([win] * 3 + [lose] * 3 + [bad] * 2))["overall"] == "supported"        # 6 of 8 = 75%
    assert cb.verdicts(_table([win] * 3 + [lose] * 2 + [bad] * 3))["overall"] == "not supported"    # 5 of 8
    v = cb.verdicts(_table([win] * 2 + [lose] * 6 + [close] * 4))
    assert v["agents"]["trend"]["judged_sides"] == ["lose"] and v["overall"] == "supported"
    assert cb.verdicts(_table([win] * 2 + [lose] * 2))["overall"] == "not judged"


def test_frozen_data_matches_manifest():
    assert len(cb.check_data()) == 64
