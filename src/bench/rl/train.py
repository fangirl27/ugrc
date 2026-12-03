"""PPO / SAC training runs with checkpoints, resume and a write-once log (D-052 to D-054).

A run is identified by (phase4 config hash, candidate, training seed, episode source).
Its directory under runs/phase4/ holds checkpoints, the final model, a per-update
training log (parquet) and meta.json. A finished run is never retrained; an
interrupted one resumes from its last checkpoint and says so in its meta.json
(SB3 does not save optimiser RNG state, so a resumed run is not bit-identical to an
uninterrupted one; the episodes it sees are, because the episode counter is saved).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from bench.config import Config
from bench.io import REPO_ROOT, git_state
from bench.rl.config import Candidate, Phase4Config
from bench.rl.env import MarketVecEnv
from bench.rl.scenarios import EpisodeSource

RL_SEED_KEY = 5      # SeedSequence spawn key for network init / exploration seeds


def sb3_seed(master: int, training_seed: int) -> int:
    return int(np.random.SeedSequence(entropy=master, spawn_key=(RL_SEED_KEY, int(training_seed))).generate_state(1)[0]
               % (2**31 - 1))


def make_ppo(cfg4: Phase4Config, cand: Candidate, env: MarketVecEnv, seed: int) -> PPO:
    p, net = cfg4.ppo, cfg4.network
    act = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[net["activation"]]
    return PPO(
        "MlpPolicy", env, learning_rate=cand.learning_rate, n_steps=int(p["n_steps"]),
        batch_size=int(p["batch_size"]), n_epochs=int(p["n_epochs"]), gamma=cfg4.gamma,
        gae_lambda=float(p["gae_lambda"]), clip_range=float(p["clip_range"]), ent_coef=float(p["ent_coef"]),
        vf_coef=float(p["vf_coef"]), max_grad_norm=float(p["max_grad_norm"]),
        policy_kwargs=dict(net_arch=dict(pi=list(net["hidden"]), vf=list(net["hidden"])), activation_fn=act,
                           log_std_init=float(net["log_std_init"])),
        seed=seed, device="cpu", verbose=0,
    )


def make_sac(cfg4: Phase4Config, cand: Candidate, env: MarketVecEnv, seed: int) -> SAC:
    """D-060. With gamma = 0 the critic target is r_t, so the critic regresses the one-step
    reward on (o_t, a_t), and next observations are never used: the memory-saving replay
    buffer (which stores each observation once) is therefore exact here."""
    s, net = cfg4.sac, cfg4.network
    act = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[net["activation"]]
    return SAC(
        "MlpPolicy", env, learning_rate=cand.learning_rate, buffer_size=int(s["buffer_size"]),
        learning_starts=int(s["learning_starts"]), batch_size=int(s["batch_size"]), tau=float(s["tau"]),
        gamma=cfg4.gamma, train_freq=int(s["train_freq"]), gradient_steps=int(s["gradient_steps"]),
        ent_coef=s["ent_coef"], target_entropy=s["target_entropy"],
        optimize_memory_usage=True, replay_buffer_kwargs=dict(handle_timeout_termination=False),
        policy_kwargs=dict(net_arch=dict(pi=list(net["hidden"]), qf=list(net["hidden"])), activation_fn=act),
        seed=seed, device="cpu", verbose=0,
    )


def make_model(cfg4: Phase4Config, cand: Candidate, env: MarketVecEnv, seed: int):
    return make_sac(cfg4, cand, env, seed) if cfg4.algorithm == "sac" else make_ppo(cfg4, cand, env, seed)


def algo_class(cfg4: Phase4Config):
    return SAC if cfg4.algorithm == "sac" else PPO


def _exploration(model) -> float:
    """PPO: policy std in action space. SAC: entropy temperature alpha."""
    pol = model.policy
    if hasattr(pol, "log_std"):
        return float(torch.exp(pol.log_std.detach()).mean())
    if getattr(model, "log_ent_coef", None) is not None:
        return float(torch.exp(model.log_ent_coef.detach()).mean())
    return float("nan")


class _Log(BaseCallback):
    """One row per PPO rollout (or, for SAC, per completed episode batch): timesteps,
    mean episode reward of episodes that ended, exploration (PPO policy std, SAC entropy
    temperature), and wall time."""

    def __init__(self, env: MarketVecEnv, rows: list):
        super().__init__()
        self.env, self.rows, self.t0 = env, rows, time.time()
        self._ep = []

    def _on_step(self) -> bool:
        ended = False
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._ep.append(info["episode"]["r"])
                ended = True
        if ended and isinstance(self.model, SAC):     # SAC has no rollouts: log at every episode end
            self._on_rollout_end()
        return True

    def _on_rollout_end(self) -> None:
        self.rows.append({"timesteps": int(self.model.num_timesteps),
                          "ep_reward_mean": float(np.mean(self._ep)) if self._ep else np.nan,
                          "n_episodes": len(self._ep), "exploration": _exploration(self.model),
                          "next_episode": int(self.env.next_episode), "seconds": time.time() - self.t0})
        self._ep = []


def run_dir(root: Path, cfg4: Phase4Config, cand: Candidate, seed: int, kind: str) -> Path:
    return root / f"{kind}_{cand.tag}_seed{seed}_{cfg4.short_hash}"


def train(cfg4: Phase4Config, cand: Candidate, seed: int, source: EpisodeSource, kind: str,
          root: Path = REPO_ROOT / "runs" / "phase4", timesteps: int | None = None, log=print) -> Path:
    """Train (or resume, or skip if finished). Returns the path of the final model zip."""
    torch.set_num_threads(1)
    total = cfg4.timesteps if timesteps is None else int(timesteps)
    d = run_dir(root, cfg4, cand, seed, kind)
    final = d / "model_final.zip"
    if final.exists():
        log(f"  {d.name}: finished earlier, not retrained")
        return final
    d.mkdir(parents=True, exist_ok=True)
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "run": d.name, "kind": kind, "candidate": asdict(cand), "training_seed": seed,
        "sb3_seed": sb3_seed(source.base.seeds.master, seed), "phase4_config_hash": cfg4.hash,
        "phase4_config": cfg4.to_dict(), "episode_source": {"seed": source.seed, "random": source.dist is not None,
                                                           "fixed": [c.name for c in source.fixed]},
        "timesteps_target": total, "created_utc": datetime.now(timezone.utc).isoformat(), "git": git_state(),
        "torch": torch.__version__, "resumes": []}
    ckpts = sorted(d.glob("ckpt_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
    rows: list = []
    if ckpts:
        state = json.loads((d / f"{ckpts[-1].stem}.json").read_text())
        env = MarketVecEnv(source, cfg4.n_envs, cand.window, cfg4.obs, cfg4.reward_scale,
                           first_episode=state["next_episode"])
        model = algo_class(cfg4).load(ckpts[-1], env=env, device="cpu")
        done = int(state["timesteps"])
        meta["resumes"].append({"from_timesteps": done, "utc": datetime.now(timezone.utc).isoformat()})
        old = sorted(d.glob("trainlog_*.parquet"))
        log(f"  {d.name}: resuming at {done:,} timesteps")
    else:
        env = MarketVecEnv(source, cfg4.n_envs, cand.window, cfg4.obs, cfg4.reward_scale)
        model = make_model(cfg4, cand, env, meta["sb3_seed"])
        done, old = 0, []
    meta_path.write_text(json.dumps(meta, indent=2))
    cb = _Log(env, rows)
    every = cfg4.checkpoint_every
    while done < total:
        chunk = min(every - done % every, total - done)
        model.learn(chunk, callback=cb, reset_num_timesteps=False, progress_bar=False)
        done = int(model.num_timesteps)
        tag = f"ckpt_{done}"
        model.save(d / f"{tag}.zip")
        (d / f"{tag}.json").write_text(json.dumps({"timesteps": done, "next_episode": int(env.next_episode)}))
        pd.DataFrame(rows).to_parquet(d / f"trainlog_{len(old):02d}.parquet", index=False)
        last = rows[-1] if rows else {}
        log(f"  {d.name}: {done:,}/{total:,} steps, ep reward {last.get('ep_reward_mean', float('nan')):+.3f}, "
            f"exploration {last.get('exploration', float('nan')):.4f}, {last.get('seconds', 0):.0f}s", flush=True)
    model.save(final)
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["timesteps_done"] = done
    meta["episodes_seen"] = int(env.next_episode)
    meta_path.write_text(json.dumps(meta, indent=2))
    return final


def train_log(d: Path) -> pd.DataFrame:
    parts = sorted(Path(d).glob("trainlog_*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()


def random_source(base: Config, cfg4: Phase4Config, seed: int) -> EpisodeSource:
    return EpisodeSource(base=base, seed=seed, dist=cfg4.dist)


def fixed_source(base: Config, configs: tuple[Config, ...], seed: int) -> EpisodeSource:
    return EpisodeSource(base=base, seed=seed, fixed=tuple(configs))
