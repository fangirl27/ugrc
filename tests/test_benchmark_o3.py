"""O3 tier rule (D-091 section 2)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_o3 as bo  # noqa: E402


def test_tiers_group_policies_that_cannot_be_told_apart():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 2000)
    x = {"a": base + 1.00, "b": base + 1.00 + rng.normal(0, 0.01, 2000),     # same as a
         "c": base + 1.20, "d": base + 1.21, "e": base + 2.0}          # c, d differ by a noiseless 0.01
    t = bo.tiers(x, lower_better=True, n_boot=500).set_index("policy").tier.to_dict()
    assert t == {"a": 1, "b": 1, "c": 2, "d": 3, "e": 4}
    hi = bo.tiers(x, lower_better=False, n_boot=500).set_index("policy").tier.to_dict()
    assert hi == {"e": 1, "d": 2, "c": 3, "a": 4, "b": 4}


def test_every_policy_gets_exactly_one_tier_and_the_leader_has_no_gap():
    rng = np.random.default_rng(1)
    x = {f"p{i}": rng.normal(i * 0.03, 1, 300) for i in range(8)}
    t = bo.tiers(x, lower_better=True, n_boot=300)
    assert sorted(t.policy) == sorted(x) and t.policy.is_unique
    lead = t[t.policy == t.leader]
    assert (lead.vs_leader == 0).all() and lead.tier.tolist() == sorted(lead.tier)
    assert t.tier.min() == 1 and set(t.tier) == set(range(1, t.tier.max() + 1))
