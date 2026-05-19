"""
PPO Agent — Proximal Policy Optimization from scratch.

Implements the clipped surrogate objective (Schulman et al., 2017).
No stable-baselines, no rllib — just PyTorch.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal


class ActorCritic(nn.Module):
    """
    Shared-trunk actor-critic network.

    For discrete action spaces (CartPole, LunarLander-discrete):
        actor head outputs logits → Categorical distribution
    For continuous action spaces (LunarLander-continuous, Pendulum):
        actor head outputs (mean, log_std) → Normal distribution
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64, continuous: bool = False):
        super().__init__()
        self.continuous = continuous

        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )

        if continuous:
            self.actor_mean = nn.Linear(hidden, act_dim)
            self.actor_log_std = nn.Parameter(torch.zeros(act_dim))
        else:
            self.actor_head = nn.Linear(hidden, act_dim)

        self.critic_head = nn.Linear(hidden, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.trunk:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

        if self.continuous:
            nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
            nn.init.zeros_(self.actor_mean.bias)
        else:
            nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
            nn.init.zeros_(self.actor_head.bias)

        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

    def forward(self, obs: torch.Tensor):
        features = self.trunk(obs)
        value = self.critic_head(features).squeeze(-1)

        if self.continuous:
            mean = self.actor_mean(features)
            std = self.actor_log_std.exp().expand_as(mean)
            dist = Normal(mean, std)
        else:
            logits = self.actor_head(features)
            dist = Categorical(logits=logits)

        return dist, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.trunk(obs)
        return self.critic_head(features).squeeze(-1)
