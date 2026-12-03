"""Configs load, validate and hash deterministically; seed pools never overlap."""

import numpy as np
import pytest

from bench.config import from_dict, load_config
from bench.env import simulate
from bench.rng import SPLITS, Stream, path_seed
from conftest import ALL_CONFIGS, CONFIG_DIR, SPLIT, cfg_of


def test_all_configs_load_and_hash_is_stable():
    hashes = {}
    for name in ALL_CONFIGS:
        a, b = cfg_of(name), cfg_of(name)
        assert a == b and a.hash == b.hash
        hashes[name] = a.hash
    assert len(set(hashes.values())) == len(ALL_CONFIGS), "distinct configs must hash differently"


def test_config_is_frozen(e0):
    with pytest.raises(Exception):
        e0.market.mu = 0.5


def _raw(**shock):
    import yaml
    raw = yaml.safe_load((CONFIG_DIR / "_base.yaml").read_text())
    raw |= {"name": "x", "environment": "E1", "shocks": [shock] if shock else []}
    return raw


@pytest.mark.parametrize("shock, msg", [
    ({"type": "drift", "value": 0.0, "tau": 0}, "shock time"),
    ({"type": "drift", "value": 0.0, "tau": 504}, "shock time"),
    ({"type": "vol", "value": -0.1, "tau": 10}, "positive"),
    ({"type": "jump", "value": -1.0, "tau": 10}, "exceed -1"),
    ({"type": "jump", "value": -0.7, "tau": 10}, "wealth could go negative"),
    ({"type": "crash", "value": -0.1, "tau": 10}, "shock type"),
    ({"type": "drift", "value": 0.0, "tau": 10, "tau_range": [5, 20]}, "exactly one"),
    ({"type": "drift", "value": 0.0}, "exactly one"),
    ({"type": "drift", "value": 0.0, "tau": 10, "when": 3}, "unknown shock keys"),
])
def test_invalid_shocks_rejected(shock, msg):
    with pytest.raises(ValueError, match=msg):
        from_dict(_raw(**shock))


def test_unknown_top_level_key_rejected():
    raw = _raw()
    raw["windo"] = 20
    with pytest.raises(ValueError, match="unknown top-level"):
        from_dict(raw)


def test_seed_pools_are_disjoint(e0):
    states = {}
    for split in SPLITS:
        for p in range(50):
            for s in Stream:
                key = tuple(path_seed(e0.seeds.master, split, p, s).generate_state(4))
                assert key not in states, f"seed collision {split}/{p}/{s} with {states.get(key)}"
                states[key] = (split, p, s)


def test_path_is_independent_of_batch(e0):
    big = simulate(e0, SPLIT, 50)
    sub = simulate(e0, SPLIT, paths=np.array([7, 31, 49]))
    np.testing.assert_array_equal(big.prices[[7, 31, 49]], sub.prices)


def test_splits_produce_different_paths(e0):
    a, b = simulate(e0, "train", 5), simulate(e0, "test", 5)
    assert not np.any(np.isclose(a.z, b.z).all(axis=1))


def test_config_loads_from_path_string():
    cfg = load_config(str(CONFIG_DIR / "e0_base.yaml"))
    assert cfg.market.n_steps == 504 and cfg.market.dt == pytest.approx(1 / 252)
