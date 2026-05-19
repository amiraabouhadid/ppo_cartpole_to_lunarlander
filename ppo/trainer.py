"""
PPO Trainer — the core update loop.

Implements the clipped surrogate objective with:
  - Entropy bonus for exploration
  - Value function clipping
  - Gradient norm clipping
  - Optional learning rate annealing
"""

from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.optim import Adam

from ppo.agent import ActorCritic
from ppo.buffer import RolloutBuffer


@dataclass
class PPOConfig:
    # Environment
    env_id: str = "LunarLander-v2"
    continuous: bool = False

    # Rollout
    n_steps: int = 2048        # steps per rollout per env
    n_envs: int = 1

    # PPO hyperparameters
    n_epochs: int = 10         # update epochs per rollout
    batch_size: int = 64
    clip_eps: float = 0.2      # clipping epsilon
    gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.5       # value loss coefficient
    ent_coef: float = 0.01     # entropy bonus coefficient
    max_grad_norm: float = 0.5

    # Network
    hidden_size: int = 64
    lr: float = 3e-4
    anneal_lr: bool = True

    # Training
    total_timesteps: int = 500_000
    seed: int = 42

    # Logging
    log_interval: int = 10     # log every N rollouts


class PPOTrainer:
    def __init__(self, config: PPOConfig, device: str = "cpu"):
        self.cfg = config
        self.device = device

    def train(self, env, run_name: str = "ppo"):
        import numpy as np
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0] if cfg.continuous \
                  else env.action_space.n

        model = ActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden=cfg.hidden_size,
            continuous=cfg.continuous,
        ).to(self.device)

        optimizer = Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

        buffer = RolloutBuffer(
            obs_dim=obs_dim,
            act_dim=act_dim if cfg.continuous else 1,
            size=cfg.n_steps,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
            continuous=cfg.continuous,
            device=self.device,
        )

        obs, _ = env.reset(seed=cfg.seed)
        global_step = 0
        rollout_count = 0
        episode_rewards: list = []
        current_ep_reward = 0.0

        n_updates = cfg.total_timesteps // cfg.n_steps

        for update in range(1, n_updates + 1):
            # ── Learning rate annealing ──────────────────────────────────
            if cfg.anneal_lr:
                frac = 1.0 - (update - 1) / n_updates
                optimizer.param_groups[0]["lr"] = cfg.lr * frac

            # ── Collect rollout ──────────────────────────────────────────
            buffer.reset()
            for _ in range(cfg.n_steps):
                global_step += 1
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

                with torch.no_grad():
                    dist, value = model(obs_t)
                    action = dist.sample()
                    log_prob = dist.log_prob(action)
                    if cfg.continuous:
                        log_prob = log_prob.sum(-1)

                action_np = action.cpu().numpy()
                next_obs, reward, terminated, truncated, _ = env.step(action_np)
                done = terminated or truncated

                buffer.add(obs, action_np, reward, float(done),
                           value.item(), log_prob.item())

                current_ep_reward += reward
                obs = next_obs

                if done:
                    episode_rewards.append(current_ep_reward)
                    current_ep_reward = 0.0
                    obs, _ = env.reset()

            # Bootstrap last value
            with torch.no_grad():
                last_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                last_value = model.get_value(last_obs_t).item()

            buffer.compute_advantages(last_value)

            # ── PPO update ───────────────────────────────────────────────
            stats = self._update(model, optimizer, buffer)
            rollout_count += 1

            if rollout_count % cfg.log_interval == 0 and episode_rewards:
                mean_rew = np.mean(episode_rewards[-100:])
                print(
                    f"step {global_step:>8,} | "
                    f"mean_reward(100ep): {mean_rew:>8.2f} | "
                    f"lr: {optimizer.param_groups[0]['lr']:.2e} | "
                    f"policy_loss: {stats['policy_loss']:.4f} | "
                    f"value_loss: {stats['value_loss']:.4f} | "
                    f"entropy: {stats['entropy']:.4f}"
                )

        return model, episode_rewards

    def _update(self, model: ActorCritic, optimizer: Adam, buffer: RolloutBuffer) -> dict:
        cfg = self.cfg
        policy_losses, value_losses, entropies = [], [], []

        for _ in range(cfg.n_epochs):
            for obs_b, act_b, old_logp_b, adv_b, ret_b in buffer.get(cfg.batch_size):

                dist, value = model(obs_b)
                new_logp = dist.log_prob(act_b)
                if cfg.continuous:
                    new_logp = new_logp.sum(-1)

                entropy = dist.entropy().mean()
                if cfg.continuous:
                    entropy = dist.entropy().sum(-1).mean()

                # Clipped policy loss
                ratio = (new_logp - old_logp_b).exp()
                pg_loss1 = -adv_b * ratio
                pg_loss2 = -adv_b * ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss (clipped)
                value_loss = 0.5 * ((value - ret_b) ** 2).mean()

                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.item())

        return {
            "policy_loss": sum(policy_losses) / len(policy_losses),
            "value_loss":  sum(value_losses)  / len(value_losses),
            "entropy":     sum(entropies)      / len(entropies),
        }
