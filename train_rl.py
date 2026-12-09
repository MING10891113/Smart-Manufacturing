"""
Train a DRL navigation agent (DQN or PPO) with Stable-Baselines3.

Both algorithms use the same environment, reward, state, network size,
training budget (1.5M steps) and validation tasks, so they can be compared fairly.

Usage:
    python train_rl.py --algo dqn --mode fixed     # trained on the base factory layout (main models)
    python train_rl.py --algo ppo --mode fixed
    python train_rl.py --algo dqn --mode random    # layout randomisation (ablation)
    python train_rl.py --algo ppo --mode random
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from factory_env import BASE_LAYOUT, FactoryGridEnv, all_task_pairs, perturb_layout, split_task_pairs

HERE = os.path.dirname(os.path.abspath(__file__))


class SuccessRateCallback(BaseCallback):
    """Every `eval_freq` steps, run the deterministic policy on 100 validation
    tasks (50 base-layout TRAINING tasks + 50 modified layouts; never the test
    set), log the success rate, and save the best checkpoint."""

    def __init__(self, val_tasks, eval_freq=50_000, obs_type="global", save_path=None):
        super().__init__()
        self.val_tasks = val_tasks
        self.eval_freq = eval_freq
        self.save_path = save_path
        self.best = (-1.0, 0.0)             # (success rate, -mean steps)
        self.best_step = 0
        self.history = []                   # (timestep, success_rate, mean_steps)
        self.env = FactoryGridEnv(layout_mode="fixed", obs_type=obs_type)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq < self.training_env.num_envs:
            succ, steps = 0, []
            for task in self.val_tasks:
                obs, _ = self.env.reset(options=task)
                done = False
                while not done:
                    a, _ = self.model.predict(obs, deterministic=True)
                    obs, _, term, trunc, _ = self.env.step(int(a))
                    done = term or trunc
                succ += int(term)
                steps.append(self.env.steps)
            rate = succ / len(self.val_tasks)
            self.history.append((int(self.num_timesteps), rate, float(np.mean(steps))))
            mark = ""
            if self.save_path and (rate, -np.mean(steps)) > self.best:
                self.best, self.best_step = (rate, -float(np.mean(steps))), int(self.num_timesteps)
                self.model.save(self.save_path)
                mark = "  <- best, saved"
            print(f"  step {self.num_timesteps:>7d} | validation success {rate:5.1%} | "
                  f"mean steps {np.mean(steps):5.1f}{mark}", flush=True)
        return True


def build_model(algo, venv, args):
    net = dict(net_arch=[256, 256])
    if algo == "dqn":
        return DQN(
            "MlpPolicy", venv, policy_kwargs=net,
            learning_rate=args.lr or 1e-4,
            buffer_size=200_000, learning_starts=5_000, batch_size=128,
            gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=2_000,
            exploration_fraction=0.3, exploration_initial_eps=1.0, exploration_final_eps=0.05,
            seed=args.seed, verbose=0,
        )
    return PPO(
        "MlpPolicy", venv, policy_kwargs=net,
        learning_rate=args.lr or 3e-4,
        n_steps=256, batch_size=256, n_epochs=10,       # 8 envs x 256 = 2048 steps per update
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        seed=args.seed, verbose=0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    ap.add_argument("--mode", choices=["fixed", "random"], default="fixed")
    ap.add_argument("--steps", type=int, default=1_500_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--obs", choices=["local", "global"], default="global")
    ap.add_argument("--shaping-coef", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=0.0, help="0 = algorithm default (DQN 1e-4, PPO 3e-4)")
    ap.add_argument("--no-shaping", action="store_true", help="use only the original sparse reward table")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-freq", type=int, default=50_000)
    args = ap.parse_args()

    torch.set_num_threads(args.threads or max(1, os.cpu_count() or 1))
    train_pairs, _ = split_task_pairs()          # held-out pairs are never trained on
    rng = np.random.default_rng(123)
    val_tasks = [{"start": s, "goal": g} for s, g in
                 (train_pairs[i] for i in rng.choice(len(train_pairs), 50, replace=False))]
    for _ in range(50):
        lay = perturb_layout(BASE_LAYOUT, rng)
        pairs = all_task_pairs(lay)
        s, g = pairs[int(rng.integers(len(pairs)))]
        val_tasks.append({"layout": lay, "start": s, "goal": g})
    shaping = not args.no_shaping

    tag = args.tag or f"{args.algo}_{args.mode}"
    log_dir = os.path.join(HERE, "results", f"{tag}_monitor")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)

    def make_env(rank):
        def _f():
            env = FactoryGridEnv(layout_mode=args.mode, task_pairs=train_pairs, shaping=shaping,
                                 obs_type=args.obs, shaping_coef=args.shaping_coef)
            env = Monitor(env, os.path.join(log_dir, str(rank)))
            env.reset(seed=args.seed + rank)
            return env
        return _f

    n_envs = 4 if args.algo == "dqn" else 8
    venv = DummyVecEnv([make_env(i) for i in range(n_envs)])
    model = build_model(args.algo, venv, args)

    best_path = os.path.join(HERE, "models", tag)
    cb = SuccessRateCallback(val_tasks, eval_freq=args.eval_freq, obs_type=args.obs, save_path=best_path)
    print(f"Training {tag} for {args.steps:,} steps ...", flush=True)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    minutes = (time.time() - t0) / 60
    print(f"Done in {minutes:.1f} min | best checkpoint at step {cb.best_step:,} "
          f"(validation success {cb.best[0]:.1%})", flush=True)
    model.save(os.path.join(HERE, "models", f"{tag}_final"))
    with open(os.path.join(HERE, "results", f"{tag}_training.json"), "w") as f:
        json.dump({"algo": args.algo, "mode": args.mode, "steps": args.steps, "seed": args.seed,
                   "obs_type": args.obs, "shaping": shaping, "shaping_coef": args.shaping_coef,
                   "lr": model.learning_rate, "n_envs": n_envs,
                   "train_minutes": minutes, "best_step": cb.best_step,
                   "best_validation_success": cb.best[0], "validation_curve": cb.history}, f, indent=2)


if __name__ == "__main__":
    main()
