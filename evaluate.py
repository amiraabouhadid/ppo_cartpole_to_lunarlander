#!/usr/bin/env python3
"""
Evaluate a saved PPO checkpoint and (optionally) record a GIF.

Usage:
    uv run python evaluate.py --checkpoint checkpoints/LunarLander-v2_seed42.pt
    uv run python evaluate.py --checkpoint checkpoints/LunarLander-v2_seed42.pt --record --gif-path assets/agent.gif
"""

import argparse
import torch
import numpy as np
import gymnasium as gym


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--episodes",   type=int, default=10)
    p.add_argument("--record",     action="store_true", help="Save a GIF of the agent")
    p.add_argument("--gif-path",   type=str, default="assets/agent.gif")
    return p.parse_args()


def load_model(ckpt_path: str, device: str):
    from ppo import ActorCritic, PPOConfig
    torch.serialization.add_safe_globals([PPOConfig])
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg: PPOConfig = ckpt["config"]

    env_probe = gym.make(cfg.env_id)
    obs_dim = env_probe.observation_space.shape[0]
    act_dim = env_probe.action_space.shape[0] if cfg.continuous \
              else env_probe.action_space.n
    env_probe.close()

    model = ActorCritic(obs_dim, act_dim, cfg.hidden_size, cfg.continuous).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg


def evaluate(model, env, n_episodes: int, device: str, record: bool = False):
    frames = []
    rewards = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            if record and ep == 0:
                frames.append(env.render())

            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                dist, _ = model(obs_t)
                action = dist.probs.argmax() if hasattr(dist, "probs") \
                         else dist.mean
                action = action.squeeze()
            obs, reward, terminated, truncated, _ = env.step(action.cpu().numpy())
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)
        print(f"  Episode {ep + 1:>2}: reward = {ep_reward:.2f}")

    print(f"\nMean reward over {n_episodes} episodes: {np.mean(rewards):.2f} "
          f"± {np.std(rewards):.2f}")
    return frames, rewards


def save_gif(frames, path: str):
    try:
        from PIL import Image
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(path, save_all=True, append_images=imgs[1:],
                     duration=30, loop=0)
        print(f"GIF saved → {path}")
    except ImportError:
        print("Install Pillow to save GIFs:  pip install Pillow")


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, cfg = load_model(args.checkpoint, device)

    render_mode = "rgb_array" if args.record else "human"
    env = gym.make(cfg.env_id, render_mode=render_mode)

    print(f"Evaluating {cfg.env_id} for {args.episodes} episodes...\n")
    frames, _ = evaluate(model, env, args.episodes, device, record=args.record)

    if args.record and frames:
        save_gif(frames, args.gif_path)

    env.close()


if __name__ == "__main__":
    main()
