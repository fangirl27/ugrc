"""The trained RL policy as an ordinary benchmark agent.

`RLAgent.decide(view)` sees only a MarketView, builds the same observation as the
training environment (bench.rl.features.observation) and returns the allocation of
the policy's mean action (deterministic evaluation, D-048; for SAC the tanh of the
Gaussian mean, D-060). It remembers its own
previous executed allocation, which it can compute itself: the clip to
[pi_min, pi_max] is public. Like the Phase 2 agents it is stateful for speed but its
state is reset before every rollout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from bench.portfolio import clip
from bench.rl.features import action_to_pi, observation
from bench.views import MarketView


class RLAgent:
    def __init__(self, policy, window: int, obs_cfg: dict, name: str = "rl_ppo"):
        self.policy = policy
        self.policy.set_training_mode(False)
        self.window = int(window)
        self.return_scale = float(obs_cfg["return_scale"])
        self.horizon = int(obs_cfg["horizon"])
        self.prev0 = float(obs_cfg["initial_prev_pi"])
        self.name = name
        self._prev = None
        self._t = -1

    @classmethod
    def load(cls, model_path: str | Path, window: int, obs_cfg: dict, name: str = "rl",
             algorithm: str = "sac") -> "RLAgent":
        from stable_baselines3 import PPO, SAC
        algo = {"ppo": PPO, "sac": SAC}[algorithm]
        model = algo.load(Path(model_path), device="cpu")
        return cls(model.policy, window, obs_cfg, name)

    def reset(self, n_paths: int) -> None:
        self._prev, self._t = np.full(n_paths, self.prev0), -1

    def mean_action(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            a = self.policy._predict(torch.as_tensor(obs), deterministic=True)
        return a.cpu().numpy().reshape(obs.shape[0], -1)[:, 0].astype(float)

    def decide(self, view: MarketView) -> np.ndarray:
        t = view.t
        if self._prev is None or self._prev.shape[0] != view.n_paths or t != self._t + 1:
            if t != 0:
                raise ValueError("RLAgent must be rolled forward from t = 0 (it remembers its own last allocation)")
            self.reset(view.n_paths)
        obs = observation(view.prices, t, self._prev, self.window, self.return_scale, self.horizon,
                          view.pi_min, view.pi_max)
        pi_raw = action_to_pi(self.mean_action(obs), view.pi_min, view.pi_max)
        self._prev = clip(pi_raw, view.pi_min, view.pi_max)
        self._t = t
        return pi_raw
