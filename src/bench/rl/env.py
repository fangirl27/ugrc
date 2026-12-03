"""Vectorised training environment for Stable-Baselines3 (D-049, D-050).

`MarketVecEnv` runs n_envs market paths side by side. All of them start together and
last exactly T steps, so they stay in lockstep and the observation is one vectorised
call. Each env is a single path of the simulator (bench.env.simulate) drawn by an
EpisodeSource; the wealth update is the one in bench.portfolio, so

    sum_t reward_t / scale = log W_T - log W_0

for the executed (clipped) allocations, exactly as in run_agent (tested).

Action a in [-1, 1] -> pi = action_to_pi(a), clipped to [pi_min, pi_max] like any agent's
action. Reward = scale * log((1 - pi) e^{r dt} + pi S_{t+1}/S_t). No transaction costs,
as in the simulator. The observation never contains mu, sigma, the regime, the shock
schedule or anything at or after S_{t+1}.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from bench.portfolio import clip, step_growth
from bench.rl.features import action_to_pi, obs_dim, observation
from bench.rl.scenarios import EpisodeSource


class MarketVecEnv(VecEnv):
    def __init__(self, source: EpisodeSource, n_envs: int, window: int, obs_cfg: dict, reward_scale: float,
                 first_episode: int = 0):
        base = source.base
        self.source = source
        self.window = int(window)
        self.return_scale = float(obs_cfg["return_scale"])
        self.horizon = int(obs_cfg["horizon"])
        self.prev0 = float(obs_cfg["initial_prev_pi"])
        self.scale = float(reward_scale)
        self.r, self.dt = base.market.r, base.market.dt
        self.lo, self.hi = base.portfolio.pi_min, base.portfolio.pi_max
        self.T = base.market.n_steps
        if self.T != self.horizon:
            raise ValueError("observation horizon must equal the episode length")
        obs_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim(self.window),), dtype=np.float32)
        act_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.render_mode = None
        super().__init__(n_envs, obs_space, act_space)
        self.next_episode = int(first_episode)
        self.episodes = np.full(n_envs, -1, dtype=np.int64)
        self.prices = np.empty((n_envs, self.T + 1))
        self.gross = np.empty((n_envs, self.T))
        self.t = 0
        self.prev_pi = np.full(n_envs, self.prev0)
        self.ep_reward = np.zeros(n_envs)
        self._actions = None

    # ------------------------------------------------------------------ episodes
    def _load(self, i: int) -> None:
        m = self.source.market(self.next_episode)
        if m.n_steps != self.T:
            raise ValueError("every training scenario must have the base episode length")
        self.prices[i] = m.prices[0]
        self.gross[i] = m.gross_ret[0]
        self.episodes[i] = self.next_episode
        self.next_episode += 1

    def _obs(self) -> np.ndarray:
        return observation(self.prices, self.t, self.prev_pi, self.window, self.return_scale, self.horizon,
                           self.lo, self.hi)

    def reset(self) -> np.ndarray:
        for i in range(self.num_envs):
            self._load(i)
        self.t = 0
        self.prev_pi[:] = self.prev0
        self.ep_reward[:] = 0.0
        return self._obs()

    # ------------------------------------------------------------------ stepping
    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions, float).reshape(self.num_envs, -1)[:, 0]

    def step_wait(self):
        t = self.t
        pi = clip(action_to_pi(self._actions, self.lo, self.hi), self.lo, self.hi)
        growth = step_growth(pi, self.gross[:, t], self.r, self.dt)
        if np.any(growth <= 0):
            raise RuntimeError("wealth <= 0 in the training environment")
        rew = self.scale * np.log(growth)
        self.ep_reward += rew
        self.prev_pi = pi
        self.t = t + 1
        done = self.t >= self.T
        infos = [{} for _ in range(self.num_envs)]
        if done:
            term = self._obs()
            for i in range(self.num_envs):
                infos[i]["terminal_observation"] = term[i]
                infos[i]["episode"] = {"r": float(self.ep_reward[i]), "l": self.T}
                infos[i]["TimeLimit.truncated"] = False
            obs = self.reset()
        else:
            obs = self._obs()
        return obs, rew.astype(np.float32), np.full(self.num_envs, done), infos

    # ------------------------------------------------------------------ SB3 plumbing
    def close(self) -> None:
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._idx(indices))

    def set_attr(self, attr_name, value, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs) for _ in self._idx(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._idx(indices))

    def _idx(self, indices):
        if indices is None:
            return range(self.num_envs)
        return [indices] if isinstance(indices, int) else list(indices)

    def seed(self, seed=None):
        return [None] * self.num_envs
