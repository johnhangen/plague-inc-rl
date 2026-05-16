"""Train a MaskablePPO agent on the Plague Inc env.

Usage:
    python train.py                       # default 2M steps
    python train.py --steps 10000000      # longer run
    python train.py --n-envs 16 --steps 5000000

Outputs:
    ./tb_logs/<run_name>/          TensorBoard logs   (tensorboard --logdir tb_logs)
    ./checkpoints/<run_name>/      periodic checkpoints + best_model.zip
    ./checkpoints/<run_name>/final.zip   final policy
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Callable

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from plague_env import PlagueIncEnv


def mask_fn(env: PlagueIncEnv) -> np.ndarray:
    return env.legal_actions()


def make_env(seed: int) -> Callable[[], ActionMasker]:
    def _init():
        env = PlagueIncEnv(seed=seed)
        env = ActionMasker(env, mask_fn)
        return env
    return _init


def linear_schedule(start: float, end: float) -> Callable[[float], float]:
    """SB3 schedules receive progress remaining (1.0 -> 0.0)."""
    def f(progress_remaining: float) -> float:
        return end + (start - end) * progress_remaining
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps",   type=int, default=2_000_000)
    ap.add_argument("--n-envs",  type=int, default=8)
    ap.add_argument("--seed",    type=int, default=0)
    ap.add_argument("--n-steps", type=int, default=1024,
                    help="rollout length per env per update")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr",      type=float, default=3e-4)
    ap.add_argument("--gamma",   type=float, default=0.997,
                    help="long horizon: 1500-day episodes")
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--device",  type=str, default="auto")
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--resume",  type=str, default=None,
                    help="path to a .zip to continue training from")
    args = ap.parse_args()

    run_name = args.run_name or f"plague_ppo_{int(time.time())}"
    tb_dir = os.path.join("tb_logs", run_name)
    ckpt_dir = os.path.join("checkpoints", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Vectorized training envs (subproc for true parallelism)
    env_fns = [make_env(args.seed + i) for i in range(args.n_envs)]
    if args.n_envs > 1:
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        vec_env = DummyVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)

    # Eval env (single, deterministic-ish, different seeds)
    eval_env = DummyVecEnv([make_env(args.seed + 10_000)])
    eval_env = VecMonitor(eval_env)

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        activation_fn=torch.nn.Tanh,
    )

    if args.resume:
        print(f"Resuming from {args.resume}")
        model = MaskablePPO.load(args.resume, env=vec_env, device=args.device,
                                 tensorboard_log=tb_dir)
    else:
        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            learning_rate=linear_schedule(args.lr, args.lr * 0.1),
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_dir,
            verbose=1,
            device=args.device,
            seed=args.seed,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1),
        save_path=ckpt_dir,
        name_prefix="ppo",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    eval_cb = MaskableEvalCallback(
        eval_env,
        best_model_save_path=ckpt_dir,
        log_path=ckpt_dir,
        eval_freq=max(25_000 // args.n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        verbose=1,
    )
    callbacks = CallbackList([checkpoint_cb, eval_cb])

    print(f"Run: {run_name}")
    print(f"TensorBoard: tensorboard --logdir {tb_dir}")
    print(f"Checkpoints: {ckpt_dir}")
    print(f"Device: {model.device}")
    print(f"n_envs={args.n_envs}  total_steps={args.steps}")

    try:
        model.learn(
            total_timesteps=args.steps,
            callback=callbacks,
            tb_log_name="ppo",
            reset_num_timesteps=(args.resume is None),
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nInterrupted — saving current model.")

    final_path = os.path.join(ckpt_dir, "final.zip")
    model.save(final_path)
    print(f"Saved final model to {final_path}")
    print(f"Best model (by eval): {os.path.join(ckpt_dir, 'best_model.zip')}")


if __name__ == "__main__":
    main()
