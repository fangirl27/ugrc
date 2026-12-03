"""Phase 4: RL training environment, observation, agent adapter and leakage (D-048 to D-056).

The central claims:
  * the training environment is the benchmark: summed rewards / scale = log W_T of
    the same allocations under run_agent, and a constant action reproduces FixedMix;
  * the environment and the evaluation agent see bit-identical observations, so a
    policy behaves the same in training and in evaluation;
  * the observation reads only prices up to t (poison and no-lookahead tests);
  * the training distribution covers every test scenario (no held-out types).
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")      # Phase 4 needs the RL extras; skip cleanly without them
torch = pytest.importorskip("torch")

from bench.env import simulate
from bench.env.gbm import MarketPaths
from bench.portfolio import FixedMix, run_agent
from bench.rl.agent import RLAgent
from bench.rl.config import load_phase4_config
from bench.rl.env import MarketVecEnv
from bench.rl.features import action_to_pi, observation, window_returns
from bench.rl.scenarios import EPISODES_PER_SEED, FAMILIES, EpisodeSource, sample_scenario
from bench.rng import path_rng
from conftest import ALL_CONFIGS, CONFIG_DIR, SPLIT, cfg_of

C4 = load_phase4_config(CONFIG_DIR / "phase4.yaml")
BASE = cfg_of("e0_base")


class LinearPolicy:
    """Deterministic stand-in for an SB3 policy: a = tanh(obs @ w + b)."""

    def __init__(self, dim: int, seed: int = 0):
        g = np.random.default_rng(seed)
        self.w = torch.as_tensor(g.normal(0, 0.3, (dim, 1)), dtype=torch.float32)
        self.b = torch.tensor([0.2])

    def set_training_mode(self, mode: bool) -> None:
        pass

    def _predict(self, obs, deterministic=True):
        return torch.tanh(obs @ self.w + self.b)


def _run_env(env: MarketVecEnv, policy, steps: int):
    obs = env.reset()
    acts, obss, rews = [], [], []
    for _ in range(steps):
        with torch.no_grad():
            a = policy._predict(torch.as_tensor(obs)).numpy()
        obss.append(obs)
        acts.append(a[:, 0].astype(float))
        obs, r, d, info = env.step(a)
        rews.append(r)
    return np.array(obss), np.array(acts), np.array(rews), env


# ------------------------------------------------------------------ config
def test_config_hash_is_stable_and_budget_matches_other_families():
    c2 = load_phase4_config(CONFIG_DIR / "phase4.yaml")
    assert c2.hash == C4.hash
    assert len(C4.grid) == 6 and C4.gamma == 0.0 and C4.reward_scale > 0


def test_config_rejects_wrong_budget(tmp_path):
    import yaml
    raw = C4.to_dict()
    raw["tuning"]["grid"] = raw["tuning"]["grid"][:5]
    p = tmp_path / "x.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="six candidates"):
        load_phase4_config(p)


# ------------------------------------------------------------------ training distribution
def test_sampled_scenarios_are_valid_and_cover_every_family():
    seen = set()
    for e in range(1500):
        rng = path_rng(BASE.seeds.master, "train", e, 3)
        cfg = sample_scenario(rng, BASE, C4.dist)      # from_dict validates every draw
        seen.add(cfg.name.removeprefix("rl_train_"))
        assert cfg.market.n_steps == BASE.market.n_steps and cfg.portfolio == BASE.portfolio
    assert seen == set(FAMILIES)


def test_every_test_scenario_lies_inside_the_training_distribution():
    d = C4.dist
    inside = lambda x, lo_hi: lo_hi[0] <= x <= lo_hi[1]
    for name in ALL_CONFIGS:
        cfg = cfg_of(name)
        if cfg.regime is not None:
            g = cfg.regime
            assert inside(g.mu[0], d["regime"]["mu_bull"]) and inside(g.mu[1], d["regime"]["mu_bear"])
            assert inside(g.sigma[0], d["regime"]["sigma_bull"])
            assert inside(g.sigma[1] / g.sigma[0], d["regime"]["sigma_bear_ratio"])
            assert inside(g.expected_duration[0], d["regime"]["duration_bull"])
            assert inside(g.expected_duration[1], d["regime"]["duration_bear"])
            continue
        assert inside(cfg.market.mu, d["base_mu"]) and inside(cfg.market.sigma, d["base_sigma"])
        for s in cfg.shocks:
            lo, hi = s.tau_range if s.tau_range else (s.tau, s.tau)
            if s.type == "drift" and not name.startswith("e1p"):
                assert inside(s.value, d["drift_new_mu"]) and inside(lo, d["tau"]) and inside(hi, d["tau"])
            elif s.type == "vol":
                key = "crash_sigma" if (name == "e1_crash" or name.startswith("e1p")) else "vol_new_sigma"
                assert inside(s.value, d[key]) and inside(lo, d["precursor"]["crash_tau"] if key == "crash_sigma"
                                                          else d["tau"])
            elif s.type == "jump":
                assert inside(s.value, d["jump_value"])
                assert inside(s.tau, d["precursor"]["crash_tau"] if name.startswith("e1p") else d["tau"])
            elif s.type == "drift_ramp":
                assert inside(s.value, d["precursor"]["drift_ramp_end"]) and inside(s.length, d["precursor"]["lead_in"])
            elif s.type == "vol_ramp":
                assert inside(s.value - cfg.market.sigma, d["precursor"]["vol_ramp_rise"])
                assert inside(s.length, d["precursor"]["lead_in"])


def test_episode_source_is_deterministic_and_seeds_are_disjoint():
    a = EpisodeSource(BASE, seed=0, dist=C4.dist)
    b = EpisodeSource(BASE, seed=0, dist=C4.dist)
    c = EpisodeSource(BASE, seed=1, dist=C4.dist)
    for e in (0, 5, 77):
        np.testing.assert_array_equal(a.market(e).prices, b.market(e).prices)
        assert a.path_index(e) != c.path_index(e)
        assert not np.array_equal(a.market(e).prices, c.market(e).prices)
    assert c.path_index(0) == EPISODES_PER_SEED and a.split == "train"


def test_fixed_source_draws_only_the_given_configs():
    cfgs = tuple(cfg_of(n) for n in ("e1_drift", "e2b_regime"))
    src = EpisodeSource(BASE, seed=3, fixed=cfgs)
    names = {src.config(e).name for e in range(40)}
    assert names == {"e1_drift", "e2b_regime"}


# ------------------------------------------------------------------ observation
def test_window_returns_match_hand_computation_and_zero_pad():
    m = simulate(cfg_of("e1_vol"), SPLIT, 3)
    w = window_returns(m.prices, 5, 8)
    np.testing.assert_array_equal(w[:, :3], 0.0)
    np.testing.assert_allclose(w[:, 3:], m.log_ret[:, 0:5], atol=1e-14)
    w2 = window_returns(m.prices, 300, 21)
    np.testing.assert_allclose(w2, m.log_ret[:, 279:300], atol=1e-14)
    assert np.all(window_returns(m.prices, 0, 4) == 0)


def test_observation_reads_no_price_after_t():
    m = simulate(cfg_of("e1_crash"), SPLIT, 4)
    for t in (0, 1, 62, 63, 251, 252, 503):
        buf = np.full_like(m.prices, np.nan)
        buf[:, : t + 1] = m.prices[:, : t + 1]
        o = observation(buf, t, np.full(4, 0.7), 63, 0.0126, 504, 0.0, 1.5)
        assert np.all(np.isfinite(o))
        np.testing.assert_array_equal(o, observation(m.prices, t, np.full(4, 0.7), 63, 0.0126, 504, 0.0, 1.5))


def test_action_map_endpoints():
    np.testing.assert_allclose(action_to_pi(np.array([-1.0, 0.0, 1.0]), 0.0, 1.5), [0.0, 0.75, 1.5])


# ------------------------------------------------------------------ environment = benchmark
def _fixed_env(name: str, n_envs: int, window: int = 21, seed: int = 0):
    src = EpisodeSource(BASE, seed=seed, fixed=(cfg_of(name),))
    return MarketVecEnv(src, n_envs, window, C4.obs, C4.reward_scale), src


@pytest.mark.parametrize("c", [0.0, 0.25, 1.0, 1.5])
def test_constant_action_reproduces_fixed_mix_and_rewards_telescope(c):
    env, src = _fixed_env("e1_crash", 3)
    obs = env.reset()
    eps = env.episodes.copy()
    a = np.full((3, 1), 2 * c / 1.5 - 1, dtype=np.float32)
    T = env.T
    total = np.zeros(3)
    for t in range(T):
        obs, r, d, info = env.step(a)
        total += r.astype(float)
        if t == T - 1:
            assert d.all() and "terminal_observation" in info[0]
            ep_total = np.array([i["episode"]["r"] for i in info])
    for i, e in enumerate(eps):
        m = src.market(int(e))
        ro = run_agent(m, FixedMix(float(action_to_pi(a[0, 0], 0, 1.5))))
        np.testing.assert_allclose(ep_total[i] / C4.reward_scale, ro.log_wealth[0, -1] - ro.log_wealth[0, 0],
                                   rtol=0, atol=1e-10)
        np.testing.assert_allclose(total[i] / C4.reward_scale, ro.log_wealth[0, -1], rtol=0, atol=1e-5)  # float32


@pytest.mark.parametrize("name, window", [("e2b_regime", 63), ("e1p_drift", 189), ("e1_jump", 21)])
def test_environment_and_evaluation_agent_see_identical_inputs_and_act_identically(name, window):
    """Train-time trajectory == evaluation rollout of the same policy on the same paths."""
    pol = LinearPolicy(window + 3, seed=window)
    env, src = _fixed_env(name, 4, window)
    obs, acts, rews, env = _run_env(env, pol, BASE.market.n_steps)
    eps = np.arange(4)
    m = simulate(cfg_of(name), "train", paths=np.array([src.path_index(int(e)) for e in eps]))
    agent = RLAgent(pol, window, C4.obs, name="rl_test")
    seen = []
    orig = agent.mean_action
    agent.mean_action = lambda o: (seen.append(o.copy()), orig(o))[1]
    ro = run_agent(m, agent)
    np.testing.assert_array_equal(np.array(seen), obs)                       # bit-identical observations
    np.testing.assert_array_equal(ro.pi_raw.T, action_to_pi(acts, 0, 1.5))
    lw_env = np.cumsum(rews.astype(float), axis=0)[-1] / C4.reward_scale
    np.testing.assert_allclose(lw_env, ro.log_wealth[:, -1], atol=1e-5)    # rewards are float32 in SB3


def test_environment_is_deterministic():
    a = _run_env(_fixed_env("e2a_regime", 2)[0], LinearPolicy(24), 600)
    b = _run_env(_fixed_env("e2a_regime", 2)[0], LinearPolicy(24), 600)
    for x, y in zip(a[:3], b[:3]):
        np.testing.assert_array_equal(x, y)
    assert a[3].next_episode == 4        # two resets of two envs after crossing T = 504


# ------------------------------------------------------------------ leakage through the agent
def _poisoned(m: MarketPaths) -> MarketPaths:
    s = m.schedule
    nan = np.full(s.mu.shape, np.nan)
    sched = replace(s, mu=nan, sigma=nan.copy(), log_jump=nan.copy(), tau=np.full(s.tau.shape, 7),
                    regime=None if s.regime is None else np.full(s.regime.shape, -9, dtype=np.int8))
    return replace(m, schedule=sched, z=np.full(m.z.shape, np.nan))


def _perturbed(m: MarketPaths, t0: int) -> MarketPaths:
    lr = m.log_ret.copy()
    lr[:, t0:] += np.random.default_rng(t0).normal(0, 0.02, lr[:, t0:].shape)
    log_s = np.log(m.prices[:, :1]) + np.concatenate([np.zeros((m.n_paths, 1)), np.cumsum(lr, axis=1)], axis=1)
    return replace(m, log_ret=lr, prices=np.exp(log_s))


def _agents():
    from bench.rl.train import make_ppo, make_sac
    env, _ = _fixed_env("e0_base", 2, 63)
    ppo = make_ppo(C4, C4.grid[3], env, seed=1)
    sac = make_sac(C4, C4.grid[3], env, seed=1)
    return [RLAgent(LinearPolicy(66, 1), 63, C4.obs, "rl_linear"), RLAgent(ppo.policy, 63, C4.obs, "rl_ppo_init"),
            RLAgent(sac.policy, 63, C4.obs, "rl_sac_init")]


@pytest.mark.parametrize("name", ["e2b_regime", "e1p_drift", "e1_crash"])
def test_poisoned_market_gives_identical_rl_decisions(name):
    m = simulate(cfg_of(name), SPLIT, 8)
    for ag in _agents():
        np.testing.assert_array_equal(run_agent(m, ag).pi_raw, run_agent(_poisoned(m), ag).pi_raw)


@pytest.mark.parametrize("name, t0", [("e2b_regime", 250), ("e1_crash", 200), ("e1p_vol", 400)])
def test_changing_returns_after_t0_leaves_rl_decisions_up_to_t0_unchanged(name, t0):
    m = simulate(cfg_of(name), SPLIT, 6)
    for ag in _agents():
        a, b = run_agent(m, ag).pi_raw, run_agent(_perturbed(m, t0), ag).pi_raw
        np.testing.assert_array_equal(a[:, : t0 + 1], b[:, : t0 + 1])
        assert not np.allclose(a[:, t0 + 1:], b[:, t0 + 1:])


def test_agent_refuses_to_start_mid_episode():
    from bench.views import MarketView
    m = simulate(cfg_of("e0_base"), SPLIT, 2)
    ag = RLAgent(LinearPolicy(24), 21, C4.obs)
    with pytest.raises(ValueError):
        ag.decide(MarketView(m, 10))


# ------------------------------------------------------------------ SB3 smoke tests
def test_config_is_sac_after_the_ppo_gate_failure():
    assert C4.algorithm == "sac" and C4.name == "phase4_v2"      # D-059, D-060


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_rl_trains_saves_resumes_and_loads(tmp_path, algo):
    from bench.rl.train import train, fixed_source
    import yaml
    raw = C4.to_dict()
    raw["algorithm"] = algo
    raw["ppo"] |= {"n_envs": 4, "n_steps": 16, "batch_size": 32, "n_epochs": 1}
    raw["sac"] |= {"n_envs": 4, "buffer_size": 1000, "learning_starts": 32, "batch_size": 32}
    raw["budget"] = {"timesteps": 128, "checkpoint_every": 64}
    p = tmp_path / "p4.yaml"
    p.write_text(yaml.safe_dump(raw))
    c = load_phase4_config(p)
    src = fixed_source(BASE, (cfg_of("e1_vol"),), seed=9)
    quiet = lambda *a, **k: None
    # interrupted run: stop after the first checkpoint, then resume
    first = train(c, c.grid[0], 9, src, "smoke", root=tmp_path, timesteps=64, log=quiet)
    first.unlink()                                        # pretend the run was cut off after ckpt 64
    final = train(c, c.grid[0], 9, src, "smoke", root=tmp_path, log=quiet)
    meta = __import__("json").loads((final.parent / "meta.json").read_text())
    assert final.exists() and len(list(final.parent.glob("ckpt_*.zip"))) == 2 and len(meta["resumes"]) == 1
    ag = RLAgent.load(final, c.grid[0].window, c.obs, algorithm=algo)
    ro = run_agent(simulate(cfg_of("e1_vol"), SPLIT, 3), ag)
    assert np.all(np.isfinite(ro.pi))
    again = train(c, c.grid[0], 9, src, "smoke", root=tmp_path, log=quiet)   # finished: skipped
    assert again == final
