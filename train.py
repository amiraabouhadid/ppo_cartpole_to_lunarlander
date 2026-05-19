#!/usr/bin/env python3
"""
Train PPO on CartPole or LunarLander.

Usage:
    uv run python train.py --env CartPole-v1 --timesteps 100000
    uv run python train.py --env LunarLander-v2 --timesteps 500000
    uv run python train.py --env LunarLanderContinuous-v2 --continuous --timesteps 1000000
"""

import argparse
import os
import torch
import gymnasium as gym

from ppo import PPOTrainer, PPOConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env",        type=str,   default="LunarLander-v2")
    p.add_argument("--timesteps",  type=int,   default=500_000)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--hidden",     type=int,   default=64)
    p.add_argument("--n-steps",    type=int,   default=2048)
    p.add_argument("--batch-size", type=int,   default=64)
    p.add_argument("--clip-eps",   type=float, default=0.2)
    p.add_argument("--ent-coef",   type=float, default=0.01)
    p.add_argument("--continuous", action="store_true")
    p.add_argument("--save-dir",   type=str,   default="checkpoints")
    p.add_argument("--run-name",   type=str,   default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    env = gym.make(args.env)

    run_name = args.run_name or f"{args.env}_seed{args.seed}"

    cfg = PPOConfig(
        env_id=args.env,
        continuous=args.continuous,
        total_timesteps=args.timesteps,
        seed=args.seed,
        lr=args.lr,
        hidden_size=args.hidden,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        clip_eps=args.clip_eps,
        ent_coef=args.ent_coef,
    )

    trainer = PPOTrainer(cfg, device=device)
    model, rewards = trainer.train(env, run_name=run_name)

    # Save checkpoint
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"{run_name}.pt")
    torch.save({"model_state": model.state_dict(), "config": cfg}, ckpt_path)
    print(f"\nSaved checkpoint → {ckpt_path}")

    env.close()


if __name__ == "__main__":
    main()
